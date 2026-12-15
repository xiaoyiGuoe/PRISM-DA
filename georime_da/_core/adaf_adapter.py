# Inference-only extract. Origin: GeoRIME-DA frozen ADAF-C2 adapter
from __future__ import annotations






from pathlib import Path


from types import SimpleNamespace


from typing import Dict, Optional, Sequence, Tuple


import torch


from torch import Tensor, nn


import torch.nn.functional as F




from .blocks import WindowCrossAttention
from .adaf_backbone import EncDec


from .adaf_normalization import ADAFMinMaxTransform


class ADAFC2Adapter(nn.Module):
    """Run dual-resolution ADAF in native min/max and return common z-scores.

    The exported ADAF-C2 model, including its trained structured input stem,
    remains intact.  A separate zero-initialized adapter injects only the
    learned 4-km residual evidence.  At construction time the adapter therefore
    reproduces the coarse-super-observation path instead of replacing it.
    """

    def __init__(self, settings, stats_path, common_mean, common_std, satellite_feature_channels):
        super().__init__()
        self.params = SimpleNamespace(**settings)
        if not self.params.use_adaf_c2 or not self.params.learn_residual:
            raise ValueError("Expected the trained ADAF-C2 residual architecture")
        self.model = EncDec(self.params)
        self.detail_adapter = HighResolutionADAFResidualAdapter(
            satellite_feature_channels=int(satellite_feature_channels),
            embed_dim=int(self.params.embed_dim),
            stages=len(self.model.layers),
            window_size=int(self.params.window_size),
        )
        self.transform = ADAFMinMaxTransform(stats_path)
        self.register_buffer("common_mean", common_mean.reshape(1, 24, 1, 1).float())
        self.register_buffer("common_std", common_std.reshape(1, 24, 1, 1).float())
        self.trainable_scope = "frozen"
        self.requires_grad_(False)




    def forward(
        self,
        background_common: Tensor,
        coarse_satellite_raw_variable_major: Tensor,
        coarse_satellite_mask_variable_major: Tensor,
        highres_detail_feature: Tensor,
        highres_detail_confidence: Tensor,
        topography_raw: Tensor,
        highres_detail_pyramid: Optional[Sequence[Tensor]] = None,
        highres_state_confidence: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        background_raw = background_common.float() * self.common_std + self.common_mean
        background_native = self.transform.normalize_background(background_raw)
        satellite_native = self.transform.normalize_satellite(
            coarse_satellite_raw_variable_major.float()
        )
        satellite_native = torch.where(
            coarse_satellite_mask_variable_major.bool(),
            satellite_native,
            torch.zeros_like(satellite_native),
        )
        topography_native = self.transform.normalize_topography(topography_raw.float())
        model_input = torch.cat(
            (background_native, satellite_native, topography_native),
            dim=1,
        )
        if model_input.shape[1] != int(self.params.in_chans):
            raise ValueError(
                "ADAF input has {} channels".format(model_input.shape[1])
            )
        (
            body_input,
            background_feature,
            coarse_satellite_feature,
            coarse_innovation_signed,
            _coarse_innovation_abs,
        ) = self.model.input_stem(model_input)
        (
            satellite_delta,
            body_delta,
            input_detail_gate,
        ) = self.detail_adapter(
            highres_detail_feature.float(),
            highres_detail_confidence.float(),
        )
        satellite_projected = coarse_satellite_feature + satellite_delta
        background_observation = (
            coarse_satellite_feature - coarse_innovation_signed
        )
        innovation_signed = satellite_projected - background_observation
        innovation_abs = innovation_signed.abs()
        body_input = body_input + body_delta
        height, width = body_input.shape[-2:]
        body_input = self.model.check_image_size(body_input)
        if highres_detail_pyramid is None:
            highres_detail_pyramid = (highres_detail_feature,) * len(
                self.model.layers
            )
        if len(highres_detail_pyramid) != len(self.model.layers):
            raise ValueError(
                "ADAF satellite pyramid must match the number of RSTB stages"
            )
        if highres_state_confidence is None:
            highres_state_confidence = highres_detail_confidence.expand(
                -1, 24, -1, -1
            )
        body_deep, stage_gates = self._forward_features_with_satellite_adapters(
            body_input,
            highres_detail_pyramid,
            highres_detail_confidence,
        )
        body_feature = self.model.conv_after_body(body_deep) + body_input
        increment_background = self.model.background_increment_branch(
            body_feature
        )
        observation_input = torch.cat(
            (
                body_feature,
                satellite_projected,
                innovation_signed,
                innovation_abs,
            ),
            dim=1,
        )
        increment_observation = self.model.observation_increment_branch(
            observation_input
        )
        gate_input = torch.cat(
            (
                body_feature,
                background_feature,
                satellite_projected,
                innovation_signed,
                innovation_abs,
            ),
            dim=1,
        )
        gate = self.model.obs_gate(
            gate_input,
            output_size=increment_background.shape[-2:],
        )
        predicted_increment_native = (
            increment_background + gate * increment_observation
        )[:, :, :height, :width]
        self.model.latest_increment_bg = increment_background.detach()
        self.model.latest_increment_obs = increment_observation.detach()
        self.model.latest_confidence_gate = gate.detach()
        analysis_native = (
            background_native + predicted_increment_native
            if bool(self.params.learn_residual)
            else predicted_increment_native
        )
        analysis_raw = self.transform.denormalize_target(analysis_native)
        increment_raw = analysis_raw - background_raw
        increment_common = increment_raw / self.common_std
        analysis_common = (analysis_raw - self.common_mean) / self.common_std
        adaf_log_scale = self.detail_adapter.predict_log_scale(
            body_feature[:, :, :height, :width],
            satellite_projected[:, :, :height, :width],
            highres_state_confidence[:, :, :height, :width],
        )
        adaf_reliability = torch.sigmoid(-adaf_log_scale)
        return {
            "increment": increment_common.float(),
            "analysis": analysis_common.float(),
            "increment_raw": increment_raw.float(),
            "observation_gate": gate[:, :, :height, :width].float(),
            "highres_detail_gate": torch.cat(
                (input_detail_gate, *stage_gates),
                dim=1,
            ).float(),
            "log_scale": adaf_log_scale.float(),
            "reliability": adaf_reliability.float(),
        }

    def _forward_features_with_satellite_adapters(
        self,
        body_input: Tensor,
        satellite_pyramid: Sequence[Tensor],
        confidence: Tensor,
    ) -> Tuple[Tensor, Tuple[Tensor, ...]]:
        """Run the untouched ADAF RSTBs with zero-safe inter-stage adapters."""

        x_size = (body_input.shape[2], body_input.shape[3])
        tokens = self.model.patch_embed(body_input)
        if self.model.ape:
            tokens = tokens + self.model.absolute_pos_embed
        tokens = self.model.pos_drop(tokens)
        gates = []
        for index, layer in enumerate(self.model.layers):
            tokens = layer(tokens, x_size)
            image = self.model.patch_unembed(tokens, x_size)
            image, gate = self.detail_adapter.inject_stage(
                index,
                image,
                satellite_pyramid[index],
                confidence,
            )
            tokens = image.flatten(2).transpose(1, 2)
            gates.append(gate)
        tokens = self.model.norm(tokens)
        return self.model.patch_unembed(tokens, x_size), tuple(gates)


class _ADAFStageSatelliteAdapter(nn.Module):
    """Windowed cross-attention adapter inserted after one ADAF RSTB."""

    def __init__(
        self,
        satellite_channels: int,
        embed_dim: int,
        window_size: int,
        maximum_scale: float,
    ) -> None:
        super().__init__()
        heads = 4 if embed_dim % 4 == 0 else 1
        self.maximum_scale = float(maximum_scale)
        self.context = nn.Sequential(
            nn.Conv2d(satellite_channels, embed_dim, 1),
            nn.GroupNorm(8 if embed_dim % 8 == 0 else 1, embed_dim),
            nn.SiLU(),
        )
        self.attention = WindowCrossAttention(
            channels=embed_dim,
            heads=heads,
            window_size=window_size,
            input_resolution=(160, 160),
        )
        self.dynamic_gate = nn.Sequential(
            nn.Conv2d(embed_dim * 2 + 1, embed_dim, 1),
            nn.SiLU(),
            nn.Conv2d(embed_dim, embed_dim, 1),
        )
        self.scale_logit = nn.Parameter(torch.zeros(1, embed_dim, 1, 1))

    def forward(
        self,
        body_feature: Tensor,
        satellite_feature: Tensor,
        confidence: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        context = self.context(
            F.interpolate(
                satellite_feature,
                size=body_feature.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        )
        valid = F.interpolate(
            confidence,
            size=body_feature.shape[-2:],
            mode="bilinear",
            align_corners=False,
        ).clamp(0.0, 1.0)
        attended = self.attention(
            body_feature,
            context,
            key_validity=valid,
        )
        dynamic = torch.sigmoid(
            self.dynamic_gate(
                torch.cat((body_feature, context, valid), dim=1)
            ).float()
        ).to(body_feature.dtype)
        scale = self.maximum_scale * torch.tanh(self.scale_logit)
        gate = scale * dynamic * valid.to(dynamic.dtype)
        return body_feature + gate * attended, gate


class HighResolutionADAFResidualAdapter(nn.Module):
    """Inject 4-km evidence before and inside the ADAF-C2 RSTB stack."""

    def __init__(
        self,
        satellite_feature_channels: int,
        embed_dim: int,
        stages: int,
        window_size: int,
        maximum_scale: float = 0.50,
    ) -> None:
        super().__init__()
        if maximum_scale <= 0:
            raise ValueError("maximum_scale must be positive")
        self.maximum_scale = float(maximum_scale)
        self.embed_dim = int(embed_dim)
        groups = 8 if embed_dim % 8 == 0 else 1
        self.detail_project = nn.Sequential(
            nn.Conv2d(satellite_feature_channels, embed_dim, 3, 1, 1),
            nn.GroupNorm(groups, embed_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(embed_dim, embed_dim, 3, 1, 1),
            nn.SiLU(inplace=True),
        )
        self.body_project = nn.Sequential(
            nn.Conv2d(embed_dim * 2 + 1, embed_dim, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(embed_dim, embed_dim, 3, 1, 1),
        )
        self.input_dynamic_gate = nn.Sequential(
            nn.Conv2d(embed_dim + 1, embed_dim, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(embed_dim, embed_dim, 1),
        )
        self.stage_adapters = nn.ModuleList(
            [
                _ADAFStageSatelliteAdapter(
                    satellite_feature_channels,
                    embed_dim,
                    window_size,
                    maximum_scale,
                )
                for _ in range(int(stages))
            ]
        )
        self.uncertainty_head = nn.Sequential(
            nn.Conv2d(embed_dim * 2 + 24, embed_dim, 3, padding=1),
            nn.GroupNorm(groups, embed_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(embed_dim, 24, 1),
        )
        # tanh(0) gives an exact coarse-path initialization while still
        # allowing gradients to open the residual gate on the first update.
        self.scale_logit = nn.Parameter(
            torch.zeros(1, embed_dim, 1, 1)
        )

    def forward(
        self,
        highres_detail_feature: Tensor,
        highres_detail_confidence: Tensor,
    ):
        if highres_detail_confidence.shape[1] != 1:
            raise ValueError("high-resolution confidence must have one channel")
        raw_detail = self.detail_project(highres_detail_feature)
        raw_detail = raw_detail * highres_detail_confidence.to(raw_detail.dtype)
        dynamic = torch.sigmoid(
            self.input_dynamic_gate(
                torch.cat(
                    (raw_detail, highres_detail_confidence.to(raw_detail.dtype)),
                    dim=1,
                )
            ).float()
        ).to(raw_detail.dtype)
        gate = (
            self.maximum_scale
            * torch.tanh(self.scale_logit)
            * dynamic
            * highres_detail_confidence.to(raw_detail.dtype)
        )
        satellite_delta = gate * raw_detail
        body_raw = self.body_project(
            torch.cat(
                (
                    raw_detail,
                    raw_detail.abs(),
                    highres_detail_confidence.to(raw_detail.dtype),
                ),
                dim=1,
            )
        )
        body_delta = gate * body_raw
        return satellite_delta, body_delta, gate

    def inject_stage(
        self,
        index: int,
        body_feature: Tensor,
        satellite_feature: Tensor,
        confidence: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        return self.stage_adapters[index](
            body_feature,
            satellite_feature,
            confidence,
        )

    def predict_log_scale(
        self,
        body_feature: Tensor,
        satellite_feature: Tensor,
        state_confidence: Tensor,
    ) -> Tensor:
        if tuple(state_confidence.shape[1:]) != (
            24,
            *body_feature.shape[-2:],
        ):
            raise ValueError("ADAF state confidence must have 24 channels")
        value = self.uncertainty_head(
            torch.cat(
                (body_feature, satellite_feature, state_confidence),
                dim=1,
            )
        )
        return value.clamp(-4.0, 3.0)
