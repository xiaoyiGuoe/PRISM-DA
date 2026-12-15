# Inference-only extract. Origin: GeoRIME-DA v6 models/oadaf_ifnet_v24.py
"""OADAF-IFNet v2.4 dual-resolution anchored fusion network.

This implementation keeps the source-aware evidence encoders and adds direct
multi-expert corrections around the strong 4DVarFormer anchor:

1. candidate-to-native-observation evidence attention;
2. background-conditioned candidate evidence;
3. direct ADAF-disagreement, satellite-innovation, and 4D-innovation experts;
4. reliability-conditioned expert gates; and
5. a separate bounded dynamics residual.

The final increment is anchored to the 4DVarFormer candidate:

    delta = delta_4d + g_A*C_A + g_S*C_S + g_O*C_O + C_R

All correction heads are exactly zero at initialization.  Useful satellite or
ADAF evidence can therefore correct the anchor without importing the complete
weaker ADAF increment.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Optional, Sequence, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .blocks import DecoderStage, MultiScaleEncoder, WindowCrossAttention
from .oadaf_ifnet_v2 import (
    FOURCASTNET_STATE_VARIABLES,
    FOUR_D_OBSERVATION_STATE_INDICES,
    FOUR_D_OBSERVATION_VARIABLES,
    FOUR_D_OFFSETS_HOURS,
    SATELLITE_CHANNELS,
    SATELLITE_OFFSETS_HOURS,
)


def _group_count(channels: int) -> int:
    for groups in (32, 16, 8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


@dataclass(frozen=True)
class OADAFIFNetV24Config:
    """Architecture contract for the v2.4 multi-expert fusion model."""

    image_size: Tuple[int, int] = (160, 160)
    state_channels: int = 24
    obs_4d_channels: int = 80
    # Stable 4-times x 8-channels coarse super-observation anchor.
    satellite_channels: int = 32
    # Learned, geographically aligned 4-km residual evidence.
    satellite_detail_channels: int = 64
    satellite_detail_scale_max: float = 0.50
    widths: Tuple[int, ...] = (64, 128, 256, 384, 512)
    encoder_depths: Tuple[int, ...] = (0, 2, 2, 2, 4)
    attention_heads: Tuple[int, ...] = (4, 4, 8, 8, 8)
    window_sizes: Tuple[int, ...] = (8, 8, 8, 10, 10)
    decoder_depth: int = 2
    router_decoder_depth: int = 1
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    attention_dropout: float = 0.0
    drop_path: float = 0.0
    expert_initial_gate: float = 0.10
    expert_scale_init: float = 0.02
    expert_scale_max: float = 1.0
    gradient_checkpointing: bool = False

    @classmethod
    def base(cls, **overrides: object) -> "OADAFIFNetV24Config":
        return cls(**overrides)

    @classmethod
    def compact(cls, **overrides: object) -> "OADAFIFNetV24Config":
        values: Dict[str, object] = {
            "widths": (32, 64, 128, 192, 256),
            "encoder_depths": (0, 1, 1, 1, 2),
            "attention_heads": (4, 4, 4, 6, 8),
            "decoder_depth": 1,
            "router_decoder_depth": 1,
            "gradient_checkpointing": True,
        }
        values.update(overrides)
        return cls(**values)

    @classmethod
    def tiny_for_tests(cls) -> "OADAFIFNetV24Config":
        return cls(
            image_size=(32, 32),
            widths=(8, 16, 24, 32, 40),
            encoder_depths=(0, 1, 1, 1, 1),
            attention_heads=(1, 2, 3, 4, 5),
            window_sizes=(4, 4, 2, 2, 2),
            decoder_depth=1,
            router_decoder_depth=1,
        )

    def validate(self) -> None:
        sequences: Sequence[Tuple[int, ...]] = (
            self.widths,
            self.encoder_depths,
            self.attention_heads,
            self.window_sizes,
        )
        if any(len(values) != 5 for values in sequences):
            raise ValueError("widths, depths, heads, and windows must have five levels")
        if any(size % 16 for size in self.image_size):
            raise ValueError("each image dimension must be divisible by 16")
        if self.state_channels != len(FOURCASTNET_STATE_VARIABLES):
            raise ValueError("state_channels must remain 24")
        if self.obs_4d_channels != 80 or self.satellite_channels != 32:
            raise ValueError(
                "the observation contracts require 80 innovation channels "
                "and 32 coarse satellite channels"
            )
        if self.satellite_detail_channels < 8:
            raise ValueError("satellite_detail_channels is too small")
        if not 0.0 < self.satellite_detail_scale_max <= 1.0:
            raise ValueError("satellite_detail_scale_max must be in (0, 1]")
        if not 0.0 < self.expert_initial_gate < 1.0:
            raise ValueError("expert_initial_gate must be in (0, 1)")
        if not 0.0 < self.expert_scale_init < self.expert_scale_max:
            raise ValueError(
                "expert_scale_init must be positive and below expert_scale_max"
            )
        if self.router_decoder_depth < 1:
            raise ValueError("router_decoder_depth must be positive")
        for level, (channels, heads, window) in enumerate(
            zip(self.widths, self.attention_heads, self.window_sizes)
        ):
            resolution = tuple(size // (2**level) for size in self.image_size)
            if channels % heads:
                raise ValueError(
                    f"level {level}: channels={channels} is not divisible by heads={heads}"
                )
            if any(size % window for size in resolution):
                raise ValueError(
                    f"level {level}: resolution {resolution} is not divisible "
                    f"by window size {window}"
                )


@dataclass
class OADAFIFNetV24Output:
    analysis: Tensor
    fused_increment: Tensor
    candidate_increment: Tensor
    residual_correction: Tensor
    source_weights: Tensor
    # Compatibility diagnostic.  The v2.1 computation has no strength gate;
    # this tensor is identically one and is never used in the forward equation.
    strength_gate: Tensor
    router_logits: Tensor
    router_adaf_weight: Tensor
    expert_gates: Tensor
    expert_corrections: Tensor
    multi_scale_fusion_weights: Optional[Tuple[Tensor, ...]] = None


class ProjectionBlock(nn.Module):
    """Channel projection used for gate and expert feature pyramids."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.GroupNorm(_group_count(out_channels), out_channels),
            nn.GELU(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class CandidateEvidenceLevel(nn.Module):
    """Match each candidate to its native observations, then to background."""

    def __init__(
        self,
        channels: int,
        heads: int,
        window_size: int,
        resolution: Tuple[int, int],
        attention_dropout: float,
        projection_dropout: float,
    ) -> None:
        super().__init__()
        attention_kwargs = {
            "channels": channels,
            "heads": heads,
            "window_size": window_size,
            "input_resolution": resolution,
            "attention_dropout": attention_dropout,
            "projection_dropout": projection_dropout,
        }
        self.increment_4d_to_observation = WindowCrossAttention(**attention_kwargs)
        self.increment_adaf_to_satellite = WindowCrossAttention(**attention_kwargs)
        self.background_to_4d_evidence = WindowCrossAttention(**attention_kwargs)
        self.background_to_adaf_evidence = WindowCrossAttention(**attention_kwargs)

    def forward(
        self,
        background: Tensor,
        increment_4d: Tensor,
        increment_adaf: Tensor,
        obs_4d: Tensor,
        obs_sat: Tensor,
        increment_4d_availability: Tensor,
        increment_adaf_availability: Tensor,
        obs_4d_availability: Tensor,
        obs_sat_availability: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        evidence_4d = increment_4d + self.increment_4d_to_observation(
            increment_4d,
            obs_4d,
            key_validity=obs_4d_availability,
        )
        evidence_adaf = increment_adaf + self.increment_adaf_to_satellite(
            increment_adaf,
            obs_sat,
            key_validity=obs_sat_availability,
        )
        conditioned_4d = background + self.background_to_4d_evidence(
            background,
            evidence_4d,
            key_validity=increment_4d_availability,
        )
        conditioned_adaf = background + self.background_to_adaf_evidence(
            background,
            evidence_adaf,
            key_validity=increment_adaf_availability,
        )
        return evidence_4d, evidence_adaf, conditioned_4d, conditioned_adaf


class MultiExpertOutputHead(nn.Module):
    """Predict four bounded corrections and three reliability-aware gates.

    Expert order is ADAF disagreement, direct satellite innovation, direct
    4D-observation innovation, and dynamics residual.  The first three are
    gated; the dynamics residual is an always-available reject-both path.
    """

    EXPERTS = ("adaf", "satellite", "observation_4d", "dynamics")

    def __init__(
        self,
        feature_channels: int,
        state_channels: int,
        initial_gate: float,
        scale_init: float,
        scale_max: float,
    ) -> None:
        super().__init__()
        self.state_channels = int(state_channels)
        self.scale_max = float(scale_max)
        self.gate_head = nn.Sequential(
            nn.Conv2d(feature_channels, feature_channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(feature_channels, 3 * state_channels, 1),
        )
        self.correction_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(feature_channels, feature_channels, 3, padding=1),
                    nn.GELU(),
                    nn.Conv2d(feature_channels, state_channels, 1),
                )
                for _ in self.EXPERTS
            ]
        )
        gate_bias = math.log(initial_gate / (1.0 - initial_gate))
        nn.init.zeros_(self.gate_head[-1].weight)
        nn.init.constant_(self.gate_head[-1].bias, gate_bias)
        for head in self.correction_heads:
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
        ratio = scale_init / scale_max
        scale_bias = math.log(ratio / (1.0 - ratio))
        self.scale_logits = nn.Parameter(
            torch.full((4, state_channels, 1, 1), scale_bias)
        )
        # An explicit zero-initialized carrier lets the ADAF expert move along
        # the physically meaningful candidate disagreement immediately.  The
        # learned correction head remains free to add departures from that
        # direction.  tanh(0) preserves the exact 4DVarFormer anchor.
        self.disagreement_mix_logits = nn.Parameter(
            torch.zeros(state_channels, 1, 1)
        )

    @property
    def expert_scales(self) -> Tensor:
        return self.scale_max * torch.sigmoid(self.scale_logits)

    def forward(
        self,
        gate_feature: Tensor,
        expert_feature: Tensor,
        increment_4d: Tensor,
        increment_adaf: Tensor,
        increment_4d_mask: Tensor,
        increment_adaf_mask: Tensor,
        satellite_state_confidence: Tensor,
        adaf_reliability: Tensor,
        observation_4d_availability: Tensor,
    ) -> Tuple[Tensor, ...]:
        batch, _, height, width = increment_4d.shape
        gate_logits = self.gate_head(gate_feature).reshape(
            batch, 3, self.state_channels, height, width
        )
        raw_gates = torch.sigmoid(gate_logits.float()).to(expert_feature.dtype)
        available_4d = (increment_4d_mask > 0).to(raw_gates.dtype)
        available_adaf = (increment_adaf_mask > 0).to(raw_gates.dtype)
        both_candidates = available_4d * available_adaf
        gate_adaf = (
            raw_gates[:, 0]
            * both_candidates
            * adaf_reliability.clamp(0.0, 1.0)
        )
        gate_satellite = (
            raw_gates[:, 1]
            * satellite_state_confidence.clamp(0.0, 1.0)
            * available_4d
        )
        gate_observation = (
            raw_gates[:, 2]
            * observation_4d_availability.clamp(0.0, 1.0)
            * available_4d
        )
        gates = torch.stack(
            (gate_adaf, gate_satellite, gate_observation),
            dim=1,
        )
        raw = torch.stack(
            [head(expert_feature) for head in self.correction_heads],
            dim=1,
        )
        disagreement_carrier = torch.tanh(
            increment_adaf - increment_4d
        )
        raw = torch.cat(
            (
                (
                    raw[:, 0]
                    + torch.tanh(self.disagreement_mix_logits)
                    * disagreement_carrier
                ).unsqueeze(1),
                raw[:, 1:],
            ),
            dim=1,
        )
        bounded = self.expert_scales.unsqueeze(0) * torch.tanh(raw)
        corrections = torch.stack(
            (
                bounded[:, 0] * both_candidates,
                bounded[:, 1] * available_4d,
                bounded[:, 2] * available_4d,
                bounded[:, 3]
                * torch.maximum(available_4d, available_adaf),
            ),
            dim=1,
        )

        only_adaf = (1.0 - available_4d) * available_adaf
        anchor = increment_4d * available_4d + increment_adaf * only_adaf
        gated = torch.cat(
            (gates, torch.ones_like(gates[:, :1])),
            dim=1,
        ) * corrections
        residual_correction = gated.sum(dim=1)
        fused_increment = anchor + residual_correction
        candidate_increment = anchor + gated[:, 0]
        # Compatibility diagnostics: these are anchor/correction reliance, not
        # convex mixture coefficients and therefore need not sum to one.
        source_weights = torch.stack(
            (available_4d, gates[:, 0]),
            dim=1,
        )
        return (
            fused_increment,
            candidate_increment,
            residual_correction,
            source_weights,
            gate_logits[:, 0],
            gates[:, 0],
            gates,
            corrections,
        )


class OADAFIFNetV24(nn.Module):
    """Multi-scale, reliability-aware correction model anchored to 4DVarFormer."""

    def __init__(self, config: Optional[OADAFIFNetV24Config] = None) -> None:
        super().__init__()
        self.config = config or OADAFIFNetV24Config.base()
        self.config.validate()
        cfg = self.config

        encoder_kwargs = {
            "widths": cfg.widths,
            "depths": cfg.encoder_depths,
            "heads": cfg.attention_heads,
            "windows": cfg.window_sizes,
            "image_size": cfg.image_size,
            "mlp_ratio": cfg.mlp_ratio,
            "dropout": cfg.dropout,
            "attention_dropout": cfg.attention_dropout,
            "drop_path": cfg.drop_path,
            "gradient_checkpointing": cfg.gradient_checkpointing,
        }
        self.background_encoder = MultiScaleEncoder(
            in_channels=cfg.state_channels, use_mask=False, **encoder_kwargs
        )
        self.increment_4d_encoder = MultiScaleEncoder(
            in_channels=cfg.state_channels, use_mask=True, **encoder_kwargs
        )
        self.increment_adaf_encoder = MultiScaleEncoder(
            in_channels=cfg.state_channels, use_mask=True, **encoder_kwargs
        )
        self.obs_4d_encoder = MultiScaleEncoder(
            in_channels=cfg.obs_4d_channels, use_mask=True, **encoder_kwargs
        )
        self.satellite_encoder = MultiScaleEncoder(
            in_channels=cfg.satellite_channels, use_mask=True, **encoder_kwargs
        )
        self.satellite_detail_encoder = MultiScaleEncoder(
            in_channels=cfg.satellite_detail_channels,
            use_mask=True,
            **encoder_kwargs,
        )
        # An exact zero means the new path cannot disturb the coarse anchor at
        # initialization; tanh keeps every later correction bounded.
        self.satellite_detail_scale = nn.ParameterList(
            [
                nn.Parameter(torch.zeros(1, channels, 1, 1))
                for channels in cfg.widths
            ]
        )

        self.evidence_levels = nn.ModuleList(
            [
                CandidateEvidenceLevel(
                    channels=channels,
                    heads=cfg.attention_heads[level],
                    window_size=cfg.window_sizes[level],
                    resolution=tuple(size // (2**level) for size in cfg.image_size),
                    attention_dropout=cfg.attention_dropout,
                    projection_dropout=cfg.dropout,
                )
                for level, channels in enumerate(cfg.widths)
            ]
        )
        self.gate_projections = nn.ModuleList(
            [ProjectionBlock(4 * channels, channels) for channels in cfg.widths]
        )
        self.expert_projections = nn.ModuleList(
            [ProjectionBlock(10 * channels, channels) for channels in cfg.widths]
        )

        self.gate_decoder = nn.ModuleList(
            [
                DecoderStage(
                    in_channels=cfg.widths[level],
                    skip_channels=cfg.widths[level - 1],
                    out_channels=cfg.widths[level - 1],
                    depth=cfg.router_decoder_depth,
                    mlp_ratio=cfg.mlp_ratio,
                    drop_path=cfg.drop_path,
                )
                for level in range(4, 0, -1)
            ]
        )
        self.expert_decoder = nn.ModuleList(
            [
                DecoderStage(
                    in_channels=cfg.widths[level],
                    skip_channels=cfg.widths[level - 1],
                    out_channels=cfg.widths[level - 1],
                    depth=cfg.decoder_depth,
                    mlp_ratio=cfg.mlp_ratio,
                    drop_path=cfg.drop_path,
                )
                for level in range(4, 0, -1)
            ]
        )
        self.output_head = MultiExpertOutputHead(
            feature_channels=cfg.widths[0],
            state_channels=cfg.state_channels,
            initial_gate=cfg.expert_initial_gate,
            scale_init=cfg.expert_scale_init,
            scale_max=cfg.expert_scale_max,
        )

    @staticmethod
    def _prepare_masked_source(
        value: Tensor,
        mask: Optional[Tensor],
    ) -> Tuple[Tensor, Tensor]:
        finite = torch.isfinite(value)
        if mask is None:
            mask = finite.to(dtype=value.dtype)
        else:
            if mask.shape != value.shape:
                raise ValueError(
                    f"mask shape {tuple(mask.shape)} does not match "
                    f"value shape {tuple(value.shape)}"
                )
            mask = torch.nan_to_num(mask.to(dtype=value.dtype), nan=0.0)
            mask = mask.clamp(0.0, 1.0) * finite.to(dtype=value.dtype)
        value = torch.nan_to_num(value) * mask
        return value, mask

    def _validate_input(self, name: str, value: Tensor, channels: int) -> None:
        expected_tail = (channels, *self.config.image_size)
        if value.ndim != 4 or tuple(value.shape[1:]) != expected_tail:
            raise ValueError(
                f"{name} must have shape B x {channels} x "
                f"{self.config.image_size[0]} x {self.config.image_size[1]}, "
                f"got {tuple(value.shape)}"
            )

    @staticmethod
    def _availability_pyramid(
        mask: Tensor,
        features: Tuple[Tensor, ...],
    ) -> Tuple[Tensor, ...]:
        availability = mask.mean(dim=1, keepdim=True)
        return tuple(
            F.adaptive_avg_pool2d(availability, output_size=feature.shape[-2:])
            for feature in features
        )

    @staticmethod
    def _decode(
        decoder: nn.ModuleList,
        pyramid: Sequence[Tensor],
    ) -> Tensor:
        decoded = pyramid[-1]
        for decoder_stage, skip in zip(decoder, reversed(pyramid[:-1])):
            decoded = decoder_stage(decoded, skip)
        return decoded

    def forward(
        self,
        background: Tensor,
        increment_4d: Tensor,
        increment_adaf: Tensor,
        obs_4d: Tensor,
        obs_sat: Tensor,
        obs_sat_detail: Optional[Tensor] = None,
        increment_4d_mask: Optional[Tensor] = None,
        increment_adaf_mask: Optional[Tensor] = None,
        obs_4d_mask: Optional[Tensor] = None,
        obs_sat_mask: Optional[Tensor] = None,
        obs_sat_detail_mask: Optional[Tensor] = None,
        satellite_state_confidence: Optional[Tensor] = None,
        adaf_reliability: Optional[Tensor] = None,
        return_fusion_weights: bool = False,
    ) -> OADAFIFNetV24Output:
        self._validate_input("background", background, self.config.state_channels)
        self._validate_input(
            "increment_4d", increment_4d, self.config.state_channels
        )
        self._validate_input(
            "increment_adaf", increment_adaf, self.config.state_channels
        )
        self._validate_input("obs_4d", obs_4d, self.config.obs_4d_channels)
        self._validate_input("obs_sat", obs_sat, self.config.satellite_channels)
        if obs_sat_detail is None:
            obs_sat_detail = obs_sat.new_zeros(
                obs_sat.shape[0],
                self.config.satellite_detail_channels,
                *self.config.image_size,
            )
            obs_sat_detail_mask = torch.zeros_like(obs_sat_detail)
        self._validate_input(
            "obs_sat_detail",
            obs_sat_detail,
            self.config.satellite_detail_channels,
        )
        batch = background.shape[0]
        if any(
            value.shape[0] != batch
            for value in (
                increment_4d,
                increment_adaf,
                obs_4d,
                obs_sat,
                obs_sat_detail,
            )
        ):
            raise ValueError("all inputs must have the same batch dimension")

        increment_4d, increment_4d_mask = self._prepare_masked_source(
            increment_4d, increment_4d_mask
        )
        increment_adaf, increment_adaf_mask = self._prepare_masked_source(
            increment_adaf, increment_adaf_mask
        )
        obs_4d, obs_4d_mask = self._prepare_masked_source(obs_4d, obs_4d_mask)
        obs_sat, obs_sat_mask = self._prepare_masked_source(obs_sat, obs_sat_mask)
        obs_sat_detail, obs_sat_detail_mask = self._prepare_masked_source(
            obs_sat_detail,
            obs_sat_detail_mask,
        )
        if satellite_state_confidence is None:
            satellite_state_confidence = obs_sat_detail_mask.mean(
                dim=1,
                keepdim=True,
            ).expand(-1, self.config.state_channels, -1, -1)
        if adaf_reliability is None:
            adaf_reliability = increment_adaf_mask
        self._validate_input(
            "satellite_state_confidence",
            satellite_state_confidence,
            self.config.state_channels,
        )
        self._validate_input(
            "adaf_reliability",
            adaf_reliability,
            self.config.state_channels,
        )
        satellite_state_confidence = torch.nan_to_num(
            satellite_state_confidence.float()
        ).clamp(0.0, 1.0)
        adaf_reliability = torch.nan_to_num(
            adaf_reliability.float()
        ).clamp(0.0, 1.0)

        background_features = self.background_encoder(background)
        increment_4d_features = self.increment_4d_encoder(
            increment_4d, increment_4d_mask
        )
        increment_adaf_features = self.increment_adaf_encoder(
            increment_adaf, increment_adaf_mask
        )
        obs_4d_features = self.obs_4d_encoder(obs_4d, obs_4d_mask)
        coarse_obs_sat_features = self.satellite_encoder(obs_sat, obs_sat_mask)
        detail_obs_sat_features = self.satellite_detail_encoder(
            obs_sat_detail,
            obs_sat_detail_mask,
        )
        obs_sat_features = tuple(
            coarse + self.config.satellite_detail_scale_max
            * torch.tanh(scale)
            * detail
            for coarse, detail, scale in zip(
                coarse_obs_sat_features,
                detail_obs_sat_features,
                self.satellite_detail_scale,
            )
        )

        feature_sets = {
            "increment_4d": increment_4d_features,
            "increment_adaf": increment_adaf_features,
            "obs_4d": obs_4d_features,
            "obs_sat": obs_sat_features,
        }
        mask_pyramids = {
            "increment_4d": self._availability_pyramid(
                increment_4d_mask, increment_4d_features
            ),
            "increment_adaf": self._availability_pyramid(
                increment_adaf_mask, increment_adaf_features
            ),
            "obs_4d": self._availability_pyramid(obs_4d_mask, obs_4d_features),
            "obs_sat": tuple(
                torch.maximum(coarse, detail)
                for coarse, detail in zip(
                    self._availability_pyramid(
                        obs_sat_mask,
                        coarse_obs_sat_features,
                    ),
                    self._availability_pyramid(
                        obs_sat_detail_mask,
                        detail_obs_sat_features,
                    ),
                )
            ),
        }

        gate_pyramid = []
        expert_pyramid = []
        diagnostic_weights = []
        for level, evidence_level in enumerate(self.evidence_levels):
            evidence_4d, evidence_adaf, conditioned_4d, conditioned_adaf = (
                evidence_level(
                    background_features[level],
                    feature_sets["increment_4d"][level],
                    feature_sets["increment_adaf"][level],
                    feature_sets["obs_4d"][level],
                    feature_sets["obs_sat"][level],
                    mask_pyramids["increment_4d"][level],
                    mask_pyramids["increment_adaf"][level],
                    mask_pyramids["obs_4d"][level],
                    mask_pyramids["obs_sat"][level],
                )
            )
            difference = conditioned_adaf - conditioned_4d
            gate_pyramid.append(
                self.gate_projections[level](
                    torch.cat(
                        (
                            conditioned_4d,
                            conditioned_adaf,
                            difference,
                            difference.abs(),
                        ),
                        dim=1,
                    )
                )
            )
            expert_pyramid.append(
                self.expert_projections[level](
                    torch.cat(
                        (
                            background_features[level],
                            increment_4d_features[level],
                            increment_adaf_features[level],
                            increment_adaf_features[level]
                            - increment_4d_features[level],
                            obs_4d_features[level],
                            obs_sat_features[level],
                            evidence_4d,
                            evidence_adaf,
                            conditioned_4d,
                            conditioned_adaf,
                        ),
                        dim=1,
                    )
                )
            )
            if return_fusion_weights:
                availability = torch.stack(
                    (
                        mask_pyramids["increment_4d"][level],
                        mask_pyramids["increment_adaf"][level],
                    ),
                    dim=1,
                )
                normalizer = availability.sum(dim=1, keepdim=True).clamp_min(1.0e-6)
                diagnostic_weights.append(availability / normalizer)

        gate_feature = self._decode(self.gate_decoder, gate_pyramid)
        expert_feature = self._decode(self.expert_decoder, expert_pyramid)
        observation_4d_availability = obs_4d_mask.mean(
            dim=1,
            keepdim=True,
        ).expand(-1, self.config.state_channels, -1, -1)
        (
            fused_increment,
            candidate_increment,
            residual_correction,
            source_weights,
            router_logits,
            router_adaf_weight,
            expert_gates,
            expert_corrections,
        ) = self.output_head(
            gate_feature,
            expert_feature,
            increment_4d,
            increment_adaf,
            increment_4d_mask,
            increment_adaf_mask,
            satellite_state_confidence,
            adaf_reliability,
            observation_4d_availability,
        )
        analysis = background + fused_increment
        strength_gate = torch.ones_like(fused_increment)
        return OADAFIFNetV24Output(
            analysis=analysis,
            fused_increment=fused_increment,
            candidate_increment=candidate_increment,
            residual_correction=residual_correction,
            source_weights=source_weights,
            strength_gate=strength_gate,
            router_logits=router_logits,
            router_adaf_weight=router_adaf_weight,
            expert_gates=expert_gates,
            expert_corrections=expert_corrections,
            multi_scale_fusion_weights=(
                tuple(diagnostic_weights) if return_fusion_weights else None
            ),
        )


# Public aliases keep the existing project imports and checkpoint tooling
# stable while v6 builds the multi-expert v2.4 architecture by default.
OADAFIFNetV2Config = OADAFIFNetV24Config
OADAFIFNetOutput = OADAFIFNetV24Output
OADAFIFNetV2 = OADAFIFNetV24
OADAFIFNetV21Config = OADAFIFNetV24Config
OADAFIFNetV21Output = OADAFIFNetV24Output
OADAFIFNetV21 = OADAFIFNetV24
OADAFIFNetV22Config = OADAFIFNetV24Config
OADAFIFNetV22Output = OADAFIFNetV24Output
OADAFIFNetV22 = OADAFIFNetV24
