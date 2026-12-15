# Inference-only extract. Origin: GeoRIME-DA v6 online single-step model
from __future__ import annotations


from dataclasses import dataclass


from pathlib import Path


from typing import Mapping, Optional, Tuple


import torch


from torch import Tensor, nn




from .highres_satellite_encoder import (
    HighResolutionSatelliteEncoder,
)


from .schema import OBSERVATION_STATE_INDICES




from .adaf_adapter import ADAFC2Adapter


from .fd_adapter import FDVarFormerAdapter




@dataclass
class JointOADAFOutput:
    analysis: Tensor
    fused_increment: Tensor
    candidate_increment: Tensor
    residual_correction: Tensor
    source_weights: Tensor
    strength_gate: Tensor
    increment_4d: Tensor
    increment_adaf: Tensor
    analysis_4d: Tensor
    analysis_adaf: Tensor
    innovation_4d: Tensor
    router_logits: Tensor
    router_adaf_weight: Tensor
    expert_gates: Tensor
    expert_corrections: Tensor
    satellite_feature: Tensor
    satellite_availability: Tensor
    satellite_temporal_weights: Tensor
    satellite_adaf_confidence: Tensor
    satellite_oadaf_confidence: Tensor
    satellite_adaf_state_confidence: Tensor
    satellite_oadaf_state_confidence: Tensor
    satellite_observed_coarse_normalized: Tensor
    satellite_predicted_coarse_normalized: Tensor
    satellite_innovation_mask: Tensor
    adaf_highres_gate: Tensor
    adaf_log_scale: Tensor
    adaf_reliability: Tensor
    oadaf_highres_scale: Tensor
    analysis_4d_phase1_teacher: Optional[Tensor] = None


class JointOADAFSystem(nn.Module):
    """Generate both candidate increments online, then call anchored OADAF."""

    def __init__(
        self,
        oadaf: nn.Module,
        fdvarformer: FDVarFormerAdapter,
        adaf: ADAFC2Adapter,
        satellite_encoder: HighResolutionSatelliteEncoder,
        coarse_satellite_mean: Optional[Tensor] = None,
        coarse_satellite_std: Optional[Tensor] = None,
    ) -> None:
        super().__init__()
        self.oadaf = oadaf
        self.fdvarformer = fdvarformer
        self.adaf = adaf
        self.satellite_encoder = satellite_encoder
        coarse_mean = (
            torch.zeros(4, 8, dtype=torch.float32)
            if coarse_satellite_mean is None
            else torch.as_tensor(coarse_satellite_mean, dtype=torch.float32)
        )
        coarse_std = (
            torch.ones(4, 8, dtype=torch.float32)
            if coarse_satellite_std is None
            else torch.as_tensor(coarse_satellite_std, dtype=torch.float32)
        )
        if tuple(coarse_mean.shape) != (4, 8) or tuple(coarse_std.shape) != (4, 8):
            raise ValueError("coarse satellite statistics must have shape (4, 8)")
        if (
            not torch.isfinite(coarse_mean).all()
            or not torch.isfinite(coarse_std).all()
            or torch.any(coarse_std <= 0)
        ):
            raise ValueError("invalid coarse satellite normalization statistics")
        self.register_buffer(
            "coarse_satellite_mean",
            coarse_mean.view(1, 4, 8, 1, 1),
        )
        self.register_buffer(
            "coarse_satellite_std",
            coarse_std.view(1, 4, 8, 1, 1),
        )
        self.fdvarformer_scope = "frozen"
        self.adaf_scope = "frozen"
        self.satellite_encoder_scope = "frozen"
        self.train_oadaf_enabled = False
        self.propagate_oadaf_to_candidates = True
        self.candidate_gradient_scale = 1.0
        self.candidate_only = False
        self.oadaf_adaptation_stage = "all"






    def forward(
        self,
        background: Tensor,
        observations_4d: Tensor,
        observations_4d_mask: Tensor,
        satellite_highres: Tensor,
        satellite_highres_mask: Tensor,
        satellite_orbit_id: Tensor,
        topography_raw: Tensor,
    ) -> JointOADAFOutput:
        satellite = self.satellite_encoder(
            satellite_highres,
            satellite_highres_mask,
            satellite_orbit_id,
            background,
        )
        # Keep test doubles and legacy exported encoders readable while the
        # formal v6 encoder supplies all multi-scale/innovation products.
        if not hasattr(satellite, "adaf_pyramid"):
            satellite.adaf_pyramid = (satellite.adaf_feature,) * 3
        if not hasattr(satellite, "oadaf_pyramid"):
            satellite.oadaf_pyramid = (satellite.oadaf_feature,) * 3
        if not hasattr(satellite, "adaf_state_confidence"):
            satellite.adaf_state_confidence = (
                satellite.adaf_availability.expand(-1, 24, -1, -1)
            )
        if not hasattr(satellite, "oadaf_state_confidence"):
            satellite.oadaf_state_confidence = (
                satellite.oadaf_availability.expand(-1, 24, -1, -1)
            )
        if not hasattr(satellite, "observed_coarse_normalized"):
            batch = background.shape[0]
            satellite.observed_coarse_normalized = background.new_zeros(
                batch, 32, *background.shape[-2:]
            )
            satellite.predicted_coarse_normalized = torch.zeros_like(
                satellite.observed_coarse_normalized
            )
            satellite.satellite_innovation = torch.zeros_like(
                satellite.observed_coarse_normalized
            )
            satellite.satellite_innovation_mask = background.new_ones(
                batch, 32, *background.shape[-2:]
            )
        if self.satellite_encoder_scope == "frozen":
            satellite.feature = satellite.feature.detach()
            satellite.adaf_feature = satellite.adaf_feature.detach()
            satellite.oadaf_feature = satellite.oadaf_feature.detach()
            satellite.adaf_pyramid = tuple(
                value.detach() for value in satellite.adaf_pyramid
            )
            satellite.oadaf_pyramid = tuple(
                value.detach() for value in satellite.oadaf_pyramid
            )
            satellite.availability = satellite.availability.detach()
            satellite.adaf_availability = satellite.adaf_availability.detach()
            satellite.oadaf_availability = satellite.oadaf_availability.detach()
            satellite.adaf_state_confidence = (
                satellite.adaf_state_confidence.detach()
            )
            satellite.oadaf_state_confidence = (
                satellite.oadaf_state_confidence.detach()
            )
            satellite.temporal_weights = satellite.temporal_weights.detach()
            satellite.coarse_brightness_temperature = (
                satellite.coarse_brightness_temperature.detach()
            )
            satellite.coarse_valid_mask = satellite.coarse_valid_mask.detach()
            satellite.quality = satellite.quality.detach()
            satellite.observed_coarse_normalized = (
                satellite.observed_coarse_normalized.detach()
            )
            satellite.predicted_coarse_normalized = (
                satellite.predicted_coarse_normalized.detach()
            )
            satellite.satellite_innovation = (
                satellite.satellite_innovation.detach()
            )
            satellite.satellite_innovation_mask = (
                satellite.satellite_innovation_mask.detach()
            )

        coarse_raw_time_major = satellite.coarse_brightness_temperature.float()
        coarse_mask_time_major = satellite.coarse_valid_mask.float()
        coarse_raw_variable_major = coarse_raw_time_major.permute(
            0, 2, 1, 3, 4
        ).reshape(background.shape[0], 32, *background.shape[-2:])
        coarse_mask_variable_major = coarse_mask_time_major.permute(
            0, 2, 1, 3, 4
        ).reshape_as(coarse_raw_variable_major)
        coarse_oadaf = (
            (coarse_raw_time_major - self.coarse_satellite_mean)
            / self.coarse_satellite_std
        )
        coarse_oadaf = torch.where(
            coarse_mask_time_major.bool(),
            coarse_oadaf,
            torch.zeros_like(coarse_oadaf),
        ).reshape(background.shape[0], 32, *background.shape[-2:])
        coarse_oadaf_mask = coarse_mask_time_major.reshape_as(coarse_oadaf)
        fd = self.fdvarformer(
            background,
            observations_4d,
            observations_4d_mask,
            detach_output=self.fdvarformer_scope == "frozen",
        )
        precision_context = (
            torch.autocast(device_type="cuda", enabled=False)
            if background.device.type == "cuda"
            else torch.no_grad() if self.adaf_scope == "frozen" else torch.enable_grad()
        )
        if background.device.type == "cuda":
            with precision_context:
                adaf = self.adaf(
                    background.float(),
                    coarse_raw_variable_major.float(),
                    coarse_mask_variable_major.float(),
                    satellite.adaf_feature.float(),
                    satellite.adaf_availability.float(),
                    topography_raw.float(),
                    highres_detail_pyramid=tuple(
                        value.float() for value in satellite.adaf_pyramid
                    ),
                    highres_state_confidence=(
                        satellite.adaf_state_confidence.float()
                    ),
                )
        else:
            # CPU tests and validation keep normal autograd semantics.
            adaf = self.adaf(
                background.float(),
                coarse_raw_variable_major.float(),
                coarse_mask_variable_major.float(),
                satellite.adaf_feature.float(),
                satellite.adaf_availability.float(),
                topography_raw.float(),
                highres_detail_pyramid=tuple(
                    value.float() for value in satellite.adaf_pyramid
                ),
                highres_state_confidence=(
                    satellite.adaf_state_confidence.float()
                ),
            )
        if self.adaf_scope == "frozen":
            adaf = {name: value.detach() for name, value in adaf.items()}
        adaf_log_scale = adaf.get("log_scale", torch.zeros_like(background))
        adaf_reliability = adaf.get(
            "reliability",
            torch.ones_like(background),
        )

        if self.candidate_only:
            zero = torch.zeros_like(background)
            detail_scale = torch.cat(
                [
                    self.oadaf.config.satellite_detail_scale_max
                    * torch.tanh(value).reshape(-1)
                    for value in self.oadaf.satellite_detail_scale
                ]
            )
            return JointOADAFOutput(
                analysis=background.detach(),
                fused_increment=zero,
                candidate_increment=zero,
                residual_correction=zero,
                source_weights=background.new_zeros(
                    (background.shape[0], 2, 24, *background.shape[-2:])
                ),
                strength_gate=zero,
                increment_4d=fd["increment"],
                increment_adaf=adaf["increment"],
                analysis_4d=fd["analysis"],
                analysis_adaf=adaf["analysis"],
                innovation_4d=fd["innovation"],
                router_logits=zero,
                router_adaf_weight=zero,
                expert_gates=background.new_zeros(
                    (background.shape[0], 3, 24, *background.shape[-2:])
                ),
                expert_corrections=background.new_zeros(
                    (background.shape[0], 4, 24, *background.shape[-2:])
                ),
                satellite_feature=satellite.feature,
                satellite_availability=satellite.availability,
                satellite_temporal_weights=satellite.temporal_weights,
                satellite_adaf_confidence=satellite.adaf_availability,
                satellite_oadaf_confidence=satellite.oadaf_availability,
                satellite_adaf_state_confidence=(
                    satellite.adaf_state_confidence
                ),
                satellite_oadaf_state_confidence=(
                    satellite.oadaf_state_confidence
                ),
                satellite_observed_coarse_normalized=(
                    satellite.observed_coarse_normalized
                ),
                satellite_predicted_coarse_normalized=(
                    satellite.predicted_coarse_normalized
                ),
                satellite_innovation_mask=(
                    satellite.satellite_innovation_mask
                ),
                adaf_highres_gate=adaf["highres_detail_gate"],
                adaf_log_scale=adaf_log_scale,
                adaf_reliability=adaf_reliability,
                oadaf_highres_scale=detail_scale,
            )

        obs_4d = torch.cat(
            (
                observations_4d.reshape(background.shape[0], 40, *background.shape[-2:]),
                fd["innovation"].reshape(background.shape[0], 40, *background.shape[-2:]),
            ),
            dim=1,
        )
        obs_4d_mask = torch.cat(
            (
                observations_4d_mask.reshape(
                    background.shape[0], 40, *background.shape[-2:]
                ),
                observations_4d_mask.reshape(
                    background.shape[0], 40, *background.shape[-2:]
                ),
            ),
            dim=1,
        )
        candidate_validity = torch.ones_like(background, dtype=torch.float32)
        # Dataset validation rejects a wholly absent ADAF channel/time.  Retain
        # the explicit tensor dependency so corrupt caller inputs cannot appear valid.
        adaf_available = (
            satellite_highres_mask.flatten(1).sum(1) > 0
        ).to(background.dtype).view(-1, 1, 1, 1)
        adaf_validity = candidate_validity * adaf_available

        if self.train_oadaf_enabled and self.propagate_oadaf_to_candidates:
            gradient_scale = self.candidate_gradient_scale
            oadaf_increment_4d = fd["increment"].detach() + gradient_scale * (
                fd["increment"] - fd["increment"].detach()
            )
            oadaf_increment_adaf = adaf["increment"].detach() + gradient_scale * (
                adaf["increment"] - adaf["increment"].detach()
            )
        else:
            oadaf_increment_4d = fd["increment"].detach()
            oadaf_increment_adaf = adaf["increment"].detach()
        fused = self.oadaf(
            background=background,
            increment_4d=oadaf_increment_4d,
            increment_adaf=oadaf_increment_adaf,
            obs_4d=obs_4d,
            obs_sat=coarse_oadaf,
            obs_sat_detail=satellite.oadaf_feature,
            increment_4d_mask=candidate_validity,
            increment_adaf_mask=adaf_validity,
            obs_4d_mask=obs_4d_mask,
            obs_sat_mask=coarse_oadaf_mask,
            obs_sat_detail_mask=satellite.oadaf_availability.expand(
                -1, satellite.oadaf_feature.shape[1], -1, -1
            ),
            satellite_state_confidence=(
                satellite.oadaf_state_confidence
            ),
            adaf_reliability=adaf_reliability,
        )
        detail_scale = torch.cat(
            [
                self.oadaf.config.satellite_detail_scale_max
                * torch.tanh(value).reshape(-1)
                for value in self.oadaf.satellite_detail_scale
            ]
        )
        return JointOADAFOutput(
            analysis=fused.analysis,
            fused_increment=fused.fused_increment,
            candidate_increment=fused.candidate_increment,
            residual_correction=fused.residual_correction,
            source_weights=fused.source_weights,
            strength_gate=fused.strength_gate,
            increment_4d=fd["increment"],
            increment_adaf=adaf["increment"],
            analysis_4d=fd["analysis"],
            analysis_adaf=adaf["analysis"],
            innovation_4d=fd["innovation"],
            router_logits=fused.router_logits,
            router_adaf_weight=fused.router_adaf_weight,
            expert_gates=fused.expert_gates,
            expert_corrections=fused.expert_corrections,
            satellite_feature=satellite.feature,
            satellite_availability=satellite.availability,
            satellite_temporal_weights=satellite.temporal_weights,
            satellite_adaf_confidence=satellite.adaf_availability,
            satellite_oadaf_confidence=satellite.oadaf_availability,
            satellite_adaf_state_confidence=(
                satellite.adaf_state_confidence
            ),
            satellite_oadaf_state_confidence=(
                satellite.oadaf_state_confidence
            ),
            satellite_observed_coarse_normalized=(
                satellite.observed_coarse_normalized
            ),
            satellite_predicted_coarse_normalized=(
                satellite.predicted_coarse_normalized
            ),
            satellite_innovation_mask=(
                satellite.satellite_innovation_mask
            ),
            adaf_highres_gate=adaf["highres_detail_gate"],
            adaf_log_scale=adaf_log_scale,
            adaf_reliability=adaf_reliability,
            oadaf_highres_scale=detail_scale,
            # Retained only as a backwards-compatible diagnostic field.  V6
            # does not keep a fixed phase-one teacher in memory or in loss.
            analysis_4d_phase1_teacher=None,
        )
