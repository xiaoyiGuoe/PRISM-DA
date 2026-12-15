# Inference-only extract. Origin: GeoRIME-DA v6 models/highres_satellite_encoder.py
"""Multi-token, multi-scale FY-4B/AGRI encoder for OADAF-IFNet v2.4.

The retained 4-km pixels serve two deliberately different purposes:

* a deterministic 0.25-degree cell mean recreates the stable super-observation
  contract used by the original ADAF-C2/OADAF pipeline; and
* a learned residual branch describes sub-grid spectral, geometric, spatial,
  and temporal structure that the cell mean cannot represent.

The learned branch never replaces the coarse anchor.  Its consumers add it
through zero-initialized bounded residual gates, so a newly constructed v2.4
system starts from the coarse-satellite behaviour instead of a random stem.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Mapping, Optional, Tuple

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .schema import ORBIT_TO_ID, SATELLITE_ORBITS


@dataclass
class HighResolutionSatelliteOutput:
    """All satellite products needed by the two downstream tasks."""

    # Compatibility alias: OADAF-specific high-resolution evidence.
    feature: Tensor
    adaf_feature: Tensor
    oadaf_feature: Tensor
    adaf_pyramid: Tuple[Tensor, Tensor, Tensor]
    oadaf_pyramid: Tuple[Tensor, Tensor, Tensor]
    availability: Tensor
    adaf_availability: Tensor
    oadaf_availability: Tensor
    adaf_state_confidence: Tensor
    oadaf_state_confidence: Tensor
    temporal_weights: Tensor
    coarse_brightness_temperature: Tensor
    coarse_valid_mask: Tensor
    observed_coarse_normalized: Tensor
    predicted_coarse_normalized: Tensor
    satellite_innovation: Tensor
    satellite_innovation_mask: Tensor
    quality: Tensor


class _OrbitGeometry(nn.Module):
    """Fingerprint-backed static mapping from retained pixels to grid cells."""

    def __init__(self, path: Path) -> None:
        super().__init__()
        with np.load(path, allow_pickle=False) as values:
            slot_index = np.asarray(values["cell_slot_index"], dtype=np.int32)
            relative_latitude = np.asarray(
                values["relative_latitude"], dtype=np.float32
            )
            relative_longitude = np.asarray(
                values["relative_longitude"], dtype=np.float32
            )
            zenith = np.asarray(values["satellite_zenith"], dtype=np.float32)
            target_shape = tuple(
                int(value) for value in values["target_shape"].tolist()
            )
            grid_step = float(np.asarray(values["grid_step_degrees"]).item())
            zenith_max = float(
                np.asarray(values["zenith_max_degrees"]).item()
            )
        if target_shape != (160, 160):
            raise ValueError("{} target shape is {}".format(path, target_shape))
        if slot_index.shape[0] != 160 * 160:
            raise ValueError("{} has invalid cell_slot_index".format(path))
        safe_index = np.maximum(slot_index, 0)
        if safe_index.max(initial=0) >= relative_latitude.size:
            raise ValueError("{} slot index exceeds retained pixels".format(path))
        slot_valid = slot_index >= 0
        half_cell = grid_step / 2.0
        latitude = relative_latitude[safe_index] / half_cell
        longitude = relative_longitude[safe_index] / half_cell
        geometry = np.stack(
            (
                latitude,
                longitude,
                zenith[safe_index] / zenith_max,
                np.square(latitude),
                np.square(longitude),
                latitude * longitude,
            ),
            axis=-1,
        ).astype(np.float32)
        geometry[~slot_valid] = 0.0
        self.num_pixels = int(relative_latitude.size)
        self.max_pixels_per_cell = int(slot_index.shape[1])
        self.register_buffer(
            "slot_index",
            torch.from_numpy(slot_index),
            persistent=False,
        )
        self.register_buffer(
            "slot_geometry",
            torch.from_numpy(geometry),
            persistent=False,
        )
        self.register_buffer(
            "slot_valid",
            torch.from_numpy(slot_valid),
            persistent=False,
        )


class _SpatialResidualBlock(nn.Module):
    """ConvNeXt-style grid refinement after geographic alignment."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        hidden = channels * 2
        groups = 8 if channels % 8 == 0 else 1
        self.depthwise = nn.Conv2d(
            channels,
            channels,
            kernel_size=5,
            padding=2,
            groups=channels,
        )
        self.norm = nn.GroupNorm(groups, channels)
        self.pointwise = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(hidden, channels, kernel_size=1),
        )
        self.layer_scale = nn.Parameter(
            torch.full((1, channels, 1, 1), 1.0e-3)
        )

    def forward(self, value: Tensor) -> Tensor:
        residual = self.pointwise(self.norm(self.depthwise(value)))
        return value + self.layer_scale * residual


class _MultiScaleSpatialPyramid(nn.Module):
    """Preserve 160-grid detail while adding 80/40-grid context.

    The original v2.3 encoder collapsed every cell descriptor into one
    full-resolution tensor and only applied same-scale convolutions.  This
    lightweight FPN keeps the geographically aligned fine representation and
    gives both downstream tasks explicit synoptic-scale context.
    """

    def __init__(self, channels: int, depth: int) -> None:
        super().__init__()
        blocks = max(1, int(depth))
        self.fine = nn.Sequential(
            *[_SpatialResidualBlock(channels) for _ in range(blocks)]
        )
        self.down_medium = nn.Conv2d(
            channels, channels, kernel_size=3, stride=2, padding=1
        )
        self.medium = nn.Sequential(
            *[_SpatialResidualBlock(channels) for _ in range(blocks)]
        )
        self.down_coarse = nn.Conv2d(
            channels, channels, kernel_size=3, stride=2, padding=1
        )
        self.coarse = nn.Sequential(
            *[_SpatialResidualBlock(channels) for _ in range(blocks)]
        )
        self.medium_lateral = nn.Conv2d(channels, channels, kernel_size=1)
        self.fine_lateral = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, value: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        fine = self.fine(value)
        medium = self.medium(self.down_medium(fine))
        coarse = self.coarse(self.down_coarse(medium))
        medium = medium + F.interpolate(
            self.medium_lateral(coarse),
            size=medium.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        fine = fine + F.interpolate(
            self.fine_lateral(medium),
            size=fine.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        return fine, medium, coarse


class _BackgroundConditionedTemporalFusion(nn.Module):
    """Use the background as query while preserving four distinct times."""

    def __init__(
        self,
        background_channels: int,
        feature_channels: int,
        quality_channels: int,
        heads: int,
        state_confidence_channels: int = 24,
    ) -> None:
        super().__init__()
        if feature_channels % heads:
            raise ValueError("feature_channels must be divisible by heads")
        self.feature_channels = int(feature_channels)
        self.heads = int(heads)
        self.head_channels = feature_channels // heads
        self.state_confidence_channels = int(state_confidence_channels)
        self.background_query = nn.Sequential(
            nn.Conv2d(background_channels, feature_channels, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(feature_channels, feature_channels, 1),
        )
        self.key = nn.Conv3d(feature_channels, feature_channels, 1)
        self.value = nn.Conv3d(feature_channels, feature_channels, 1)
        self.quality_bias = nn.Conv3d(quality_channels, heads, 1)
        self.output = nn.Sequential(
            nn.Conv2d(feature_channels, feature_channels, 3, padding=1),
            nn.GroupNorm(
                8 if feature_channels % 8 == 0 else 1,
                feature_channels,
            ),
            nn.SiLU(),
            nn.Conv2d(feature_channels, feature_channels, 1),
        )
        self.confidence = nn.Sequential(
            nn.Conv2d(feature_channels + quality_channels, feature_channels, 1),
            nn.SiLU(),
            nn.Conv2d(feature_channels, self.state_confidence_channels, 1),
        )

    def forward(
        self,
        background: Tensor,
        time_features: Tensor,
        time_availability: Tensor,
        quality: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        # time_features: B, T, C, H, W; Conv3d: B, C, T, H, W.
        feature_5d = time_features.permute(0, 2, 1, 3, 4).contiguous()
        quality_5d = quality.permute(0, 2, 1, 3, 4).contiguous()
        batch, _, time, height, width = feature_5d.shape
        query = self.background_query(background).reshape(
            batch,
            self.heads,
            self.head_channels,
            height,
            width,
        )
        key = self.key(feature_5d).reshape(
            batch,
            self.heads,
            self.head_channels,
            time,
            height,
            width,
        )
        value = self.value(feature_5d).reshape_as(key)
        scores = torch.einsum("bhdxy,bhdtxy->bhtxy", query.float(), key.float())
        scores = scores / math.sqrt(float(self.head_channels))
        scores = scores + self.quality_bias(quality_5d).float()
        valid = time_availability.permute(0, 2, 1, 3, 4).bool()
        scores = scores.masked_fill(~valid, -1.0e4)
        weights = torch.softmax(scores, dim=2)
        weights = weights * valid.to(weights.dtype)
        weights = weights / weights.sum(dim=2, keepdim=True).clamp_min(1.0e-6)
        fused = torch.sum(
            value.float() * weights.unsqueeze(2),
            dim=3,
        ).reshape(batch, self.feature_channels, height, width)
        fused = self.output(fused.to(time_features.dtype))

        available = time_availability.amax(dim=1)
        quality_summary = torch.sum(
            quality.float()
            * weights.mean(dim=1).unsqueeze(2),
            dim=1,
        ).to(fused.dtype)
        confidence = torch.sigmoid(
            self.confidence(torch.cat((fused, quality_summary), dim=1)).float()
        ).to(fused.dtype)
        confidence = confidence * available.to(confidence.dtype)
        return fused * available.to(fused.dtype), confidence, weights


class HighResolutionSatelliteEncoder(nn.Module):
    """Create a coarse anchor and learned sub-grid evidence from 4-km pixels.

    Inputs are train-statistics-normalized brightness temperatures with shape
    ``[B, 4, 8, N]``.  The physical cell mean is reconstructed exactly through
    the stored high-resolution normalization statistics.  The learned detail
    features are background-conditioned and use independent ADAF/OADAF heads.
    """

    def __init__(
        self,
        geometry_paths: Mapping[str, Path],
        output_channels: int = 64,
        pixel_hidden_channels: int = 64,
        pool_queries: int = 4,
        spatial_depth: int = 3,
        temporal_heads: int = 4,
        cell_chunk_size: int = 1024,
        gradient_checkpointing: bool = True,
        highres_mean: Optional[Tensor] = None,
        highres_std: Optional[Tensor] = None,
        coarse_mean: Optional[Tensor] = None,
        coarse_std: Optional[Tensor] = None,
    ) -> None:
        super().__init__()
        if tuple(sorted(geometry_paths)) != tuple(sorted(SATELLITE_ORBITS)):
            raise ValueError(
                "geometry_paths must contain {}".format(SATELLITE_ORBITS)
            )
        if output_channels < 8 or pixel_hidden_channels < 8:
            raise ValueError("satellite encoder dimensions are too small")
        if pool_queries < 1 or spatial_depth < 1:
            raise ValueError("pool_queries and spatial_depth must be positive")
        if cell_chunk_size < 1:
            raise ValueError("cell_chunk_size must be positive")
        if output_channels % temporal_heads:
            raise ValueError("output_channels must be divisible by temporal_heads")
        self.output_channels = int(output_channels)
        self.pixel_hidden_channels = int(pixel_hidden_channels)
        self.pool_queries = int(pool_queries)
        self.cell_chunk_size = int(cell_chunk_size)
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.time_steps = 4
        self.quality_channels = 24

        self.geometry = nn.ModuleDict(
            {
                str(ORBIT_TO_ID[orbit]): _OrbitGeometry(geometry_paths[orbit])
                for orbit in SATELLITE_ORBITS
            }
        )
        mean = torch.zeros(8, dtype=torch.float32) if highres_mean is None else torch.as_tensor(highres_mean, dtype=torch.float32)
        std = torch.ones(8, dtype=torch.float32) if highres_std is None else torch.as_tensor(highres_std, dtype=torch.float32)
        if tuple(mean.shape) != (8,) or tuple(std.shape) != (8,):
            raise ValueError("high-resolution mean/std must have shape (8,)")
        if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or torch.any(std <= 0):
            raise ValueError("invalid high-resolution normalization statistics")
        self.register_buffer("highres_mean", mean.view(1, 1, 8))
        self.register_buffer("highres_std", std.view(1, 1, 8))
        coarse_mean_tensor = (
            torch.zeros(4, 8, dtype=torch.float32)
            if coarse_mean is None
            else torch.as_tensor(coarse_mean, dtype=torch.float32)
        )
        coarse_std_tensor = (
            torch.ones(4, 8, dtype=torch.float32)
            if coarse_std is None
            else torch.as_tensor(coarse_std, dtype=torch.float32)
        )
        if (
            tuple(coarse_mean_tensor.shape) != (4, 8)
            or tuple(coarse_std_tensor.shape) != (4, 8)
            or not torch.isfinite(coarse_mean_tensor).all()
            or not torch.isfinite(coarse_std_tensor).all()
            or torch.any(coarse_std_tensor <= 0)
        ):
            raise ValueError("coarse satellite mean/std must have shape (4, 8)")
        self.register_buffer(
            "coarse_mean",
            coarse_mean_tensor.view(1, 4, 8, 1, 1),
        )
        self.register_buffer(
            "coarse_std",
            coarse_std_tensor.view(1, 4, 8, 1, 1),
        )

        # normalized BT, within-cell anomaly, mask, and six geometry terms.
        pixel_input_channels = 8 + 8 + 8 + 6
        self.pixel_mlp = nn.Sequential(
            nn.Linear(pixel_input_channels, pixel_hidden_channels),
            nn.LayerNorm(pixel_hidden_channels),
            nn.SiLU(),
            nn.Linear(pixel_hidden_channels, pixel_hidden_channels),
            nn.SiLU(),
        )
        self.pixel_key = nn.Linear(
            pixel_hidden_channels,
            pixel_hidden_channels,
            bias=False,
        )
        self.pool_query = nn.Parameter(
            torch.empty(pool_queries, pixel_hidden_channels)
        )
        descriptor_channels = (
            pool_queries * pixel_hidden_channels
            + 8  # valid fraction
            + 8  # normalized within-cell standard deviation
            + 8  # normalized within-cell range
            + 1  # any-valid indicator
        )
        self.cell_projection = nn.Sequential(
            nn.Conv1d(descriptor_channels, output_channels, kernel_size=1),
            nn.SiLU(),
        )
        self.spatial_refinement = nn.Sequential(
            *[_SpatialResidualBlock(output_channels) for _ in range(spatial_depth)]
        )
        # Orbit-specific affine calibration is applied in latent space so the
        # deterministic physical cell mean remains bit-for-bit unchanged.
        self.orbit_feature_scale = nn.Parameter(
            torch.zeros(len(SATELLITE_ORBITS), output_channels)
        )
        self.orbit_feature_bias = nn.Parameter(
            torch.zeros(len(SATELLITE_ORBITS), output_channels)
        )
        # A learned observation operator predicts normalized coarse AGRI BT
        # from the common FourCastNet state.  The explicit innovation is then
        # encoded alongside the retained-pixel evidence.
        self.background_bt_emulator = nn.Sequential(
            nn.Conv2d(24, output_channels, 3, padding=1),
            nn.GroupNorm(
                8 if output_channels % 8 == 0 else 1,
                output_channels,
            ),
            nn.SiLU(),
            _SpatialResidualBlock(output_channels),
            nn.Conv2d(output_channels, 32, 1),
        )
        self.innovation_projection = nn.Sequential(
            nn.Conv2d(8, output_channels, 3, padding=1),
            nn.GroupNorm(
                8 if output_channels % 8 == 0 else 1,
                output_channels,
            ),
            nn.SiLU(),
        )
        self.time_embedding = nn.Parameter(
            torch.zeros(1, self.time_steps, output_channels, 1, 1)
        )
        self.orbit_embedding = nn.Embedding(
            len(SATELLITE_ORBITS),
            output_channels,
        )
        self.adaf_temporal_fusion = _BackgroundConditionedTemporalFusion(
            24,
            output_channels,
            self.quality_channels,
            temporal_heads,
        )
        self.oadaf_temporal_fusion = _BackgroundConditionedTemporalFusion(
            24,
            output_channels,
            self.quality_channels,
            temporal_heads,
        )
        self.adaf_head = _SpatialResidualBlock(output_channels)
        self.oadaf_head = _SpatialResidualBlock(output_channels)
        self.adaf_pyramid = _MultiScaleSpatialPyramid(
            output_channels,
            max(1, spatial_depth // 2),
        )
        self.oadaf_pyramid = _MultiScaleSpatialPyramid(
            output_channels,
            max(1, spatial_depth // 2),
        )

        nn.init.trunc_normal_(self.pool_query, std=0.02)
        nn.init.normal_(self.time_embedding, std=0.02)
        nn.init.normal_(self.orbit_embedding.weight, std=0.02)
        self.trainable_scope = "all"



    def _pool_chunk(
        self,
        values: Tensor,
        mask: Tensor,
        slot_index: Tensor,
        slot_geometry: Tensor,
        slot_valid: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        safe_index = slot_index.clamp_min(0).long()
        pixels = values[:, :, safe_index].permute(0, 2, 3, 1)
        channel_valid = (
            mask[:, :, safe_index].permute(0, 2, 3, 1).bool()
            & slot_valid.view(1, *slot_valid.shape, 1)
        )
        pixels = torch.where(channel_valid, pixels, torch.zeros_like(pixels))
        counts = channel_valid.sum(dim=2).clamp_min(1)
        cell_mean = pixels.sum(dim=2) / counts.to(pixels.dtype)
        anomaly = torch.where(
            channel_valid,
            pixels - cell_mean.unsqueeze(2),
            torch.zeros_like(pixels),
        )
        variance = anomaly.float().square().sum(dim=2) / counts.float()
        cell_std = torch.sqrt(variance.clamp_min(0.0)).to(pixels.dtype)
        positive = torch.finfo(pixels.dtype).max
        negative = torch.finfo(pixels.dtype).min
        minimum = pixels.masked_fill(~channel_valid, positive).amin(dim=2)
        maximum = pixels.masked_fill(~channel_valid, negative).amax(dim=2)
        channel_available = channel_valid.any(dim=2)
        cell_range = torch.where(
            channel_available,
            maximum - minimum,
            torch.zeros_like(maximum),
        )

        geometry = slot_geometry.to(values.dtype).unsqueeze(0).expand(
            values.shape[0], -1, -1, -1
        )
        pixel_input = torch.cat(
            (
                pixels,
                anomaly,
                channel_valid.to(values.dtype),
                geometry,
            ),
            dim=-1,
        )
        pixel_feature = self.pixel_mlp(pixel_input)
        key = self.pixel_key(pixel_feature)
        score = torch.einsum(
            "bcpd,kd->bckp",
            key.float(),
            self.pool_query.float(),
        ) / math.sqrt(float(self.pixel_hidden_channels))
        pixel_valid = channel_valid.any(dim=-1)
        score = score.masked_fill(~pixel_valid.unsqueeze(2), -1.0e4)
        weights = torch.softmax(score, dim=-1)
        weights = weights * pixel_valid.unsqueeze(2).to(weights.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1.0e-6)
        pooled = torch.einsum(
            "bckp,bcpd->bckd",
            weights.to(pixel_feature.dtype),
            pixel_feature,
        ).flatten(2)

        channel_fraction = channel_valid.float().mean(dim=2).to(pooled.dtype)
        availability = pixel_valid.any(dim=-1).to(pooled.dtype)
        descriptor = torch.cat(
            (
                pooled,
                channel_fraction,
                cell_std,
                cell_range,
                availability.unsqueeze(-1),
            ),
            dim=-1,
        ).transpose(1, 2)
        coarse_raw = (
            cell_mean * self.highres_std.to(cell_mean.dtype)
            + self.highres_mean.to(cell_mean.dtype)
        )
        coarse_raw = torch.where(
            channel_available,
            coarse_raw,
            torch.zeros_like(coarse_raw),
        )
        quality = torch.cat(
            (channel_fraction, cell_std, cell_range),
            dim=-1,
        )
        return (
            descriptor,
            availability.unsqueeze(1),
            coarse_raw,
            channel_available,
            quality,
        )

    def _encode_time(
        self,
        values: Tensor,
        mask: Tensor,
        geometry: _OrbitGeometry,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        descriptors = []
        availability = []
        coarse_values = []
        coarse_masks = []
        quality = []
        cells = geometry.slot_index.shape[0]
        for start in range(0, cells, self.cell_chunk_size):
            end = min(start + self.cell_chunk_size, cells)
            arguments = (
                values,
                mask,
                geometry.slot_index[start:end],
                geometry.slot_geometry[start:end],
                geometry.slot_valid[start:end],
            )
            if self.gradient_checkpointing and self.training:
                result = checkpoint(
                    self._pool_chunk,
                    *arguments,
                    use_reentrant=False,
                )
            else:
                result = self._pool_chunk(*arguments)
            descriptor, valid, coarse, coarse_mask, quality_chunk = result
            descriptors.append(descriptor)
            availability.append(valid)
            coarse_values.append(coarse)
            coarse_masks.append(coarse_mask)
            quality.append(quality_chunk)

        descriptor = torch.cat(descriptors, dim=-1)
        valid = torch.cat(availability, dim=-1).reshape(
            values.shape[0], 1, 160, 160
        )
        feature = self.cell_projection(descriptor).reshape(
            values.shape[0], self.output_channels, 160, 160
        )
        feature = self.spatial_refinement(feature) * valid
        coarse = torch.cat(coarse_values, dim=1).permute(0, 2, 1).reshape(
            values.shape[0], 8, 160, 160
        )
        coarse_mask = torch.cat(coarse_masks, dim=1).permute(0, 2, 1).reshape(
            values.shape[0], 8, 160, 160
        )
        quality_tensor = torch.cat(quality, dim=1).permute(0, 2, 1).reshape(
            values.shape[0], self.quality_channels, 160, 160
        )
        return feature, valid, coarse, coarse_mask, quality_tensor

    def forward(
        self,
        brightness_temperature: Tensor,
        valid_mask: Tensor,
        orbit_id: Tensor,
        background: Optional[Tensor] = None,
    ) -> HighResolutionSatelliteOutput:
        if brightness_temperature.ndim != 4:
            raise ValueError(
                "satellite_highres must have shape [B,4,8,N], got {}"
                .format(tuple(brightness_temperature.shape))
            )
        batch, time, channels, pixels = brightness_temperature.shape
        if time != self.time_steps or channels != 8:
            raise ValueError("satellite_highres requires 4 times and 8 channels")
        if valid_mask.shape != brightness_temperature.shape:
            raise ValueError("satellite high-resolution value/mask shapes differ")
        if background is None:
            # Tests may omit the state; the formal joint runtime always supplies it.
            background = brightness_temperature.new_zeros(batch, 24, 160, 160)
        if tuple(background.shape) != (batch, 24, 160, 160):
            raise ValueError("background must have shape [B,24,160,160]")
        orbit_id = orbit_id.reshape(-1).long()
        if orbit_id.numel() != batch:
            raise ValueError("satellite_orbit_id must have shape [B]")
        unique_orbits = torch.unique(orbit_id)
        if unique_orbits.numel() != 1:
            raise ValueError("one physical batch must contain a single satellite orbit")
        selected_orbit = int(unique_orbits.item())
        if str(selected_orbit) not in self.geometry:
            raise ValueError("unsupported satellite orbit id {}".format(selected_orbit))
        geometry = self.geometry[str(selected_orbit)]
        if pixels != geometry.num_pixels:
            raise ValueError(
                "orbit {} expects {} retained pixels, got {}"
                .format(selected_orbit, geometry.num_pixels, pixels)
            )

        values = torch.nan_to_num(brightness_temperature)
        mask = valid_mask.bool() & torch.isfinite(brightness_temperature)
        time_features = []
        time_availability = []
        coarse_values = []
        coarse_masks = []
        quality = []
        orbit_feature = self.orbit_embedding(orbit_id).view(
            batch, self.output_channels, 1, 1
        )
        orbit_scale = self.orbit_feature_scale[orbit_id].view(
            batch, self.output_channels, 1, 1
        )
        orbit_bias = self.orbit_feature_bias[orbit_id].view(
            batch, self.output_channels, 1, 1
        )
        for slot in range(self.time_steps):
            feature, available, coarse, coarse_mask, quality_slot = self._encode_time(
                values[:, slot], mask[:, slot], geometry
            )
            feature = (
                feature * (1.0 + orbit_scale.to(feature.dtype))
                + orbit_bias.to(feature.dtype)
                + orbit_feature.to(feature.dtype)
                + self.time_embedding[:, slot].to(feature.dtype)
            ) * available
            time_features.append(feature)
            time_availability.append(available)
            coarse_values.append(coarse)
            coarse_masks.append(coarse_mask)
            quality.append(quality_slot)

        coarse_tensor = torch.stack(coarse_values, dim=1)
        coarse_mask_tensor = torch.stack(coarse_masks, dim=1)
        observed_coarse_normalized = (
            coarse_tensor - self.coarse_mean.to(coarse_tensor.dtype)
        ) / self.coarse_std.to(coarse_tensor.dtype)
        observed_coarse_normalized = torch.where(
            coarse_mask_tensor.bool(),
            observed_coarse_normalized,
            torch.zeros_like(observed_coarse_normalized),
        )
        predicted_coarse_normalized = self.background_bt_emulator(
            background
        ).reshape(batch, self.time_steps, 8, 160, 160)
        satellite_innovation_time = (
            observed_coarse_normalized - predicted_coarse_normalized
        ) * coarse_mask_tensor.to(observed_coarse_normalized.dtype)
        innovation_features = torch.stack(
            [
                self.innovation_projection(satellite_innovation_time[:, slot])
                for slot in range(self.time_steps)
            ],
            dim=1,
        )
        time_feature_tensor = torch.stack(time_features, dim=1)
        time_feature_tensor = time_feature_tensor + innovation_features
        time_availability_tensor = torch.stack(time_availability, dim=1)
        quality_tensor = torch.stack(quality, dim=1)
        adaf_feature, adaf_state_confidence, adaf_weights = self.adaf_temporal_fusion(
            background,
            time_feature_tensor,
            time_availability_tensor,
            quality_tensor,
        )
        oadaf_feature, oadaf_state_confidence, oadaf_weights = self.oadaf_temporal_fusion(
            background,
            time_feature_tensor,
            time_availability_tensor,
            quality_tensor,
        )
        # Confidence is applied exactly once by each downstream consumer: the
        # ADAF residual adapter and OADAF's mask-aware detail encoder.  Baking
        # it into the feature here as well would square the confidence and
        # unnecessarily suppress useful high-resolution evidence.
        adaf_feature = self.adaf_head(adaf_feature)
        oadaf_feature = self.oadaf_head(oadaf_feature)
        adaf_pyramid = self.adaf_pyramid(adaf_feature)
        oadaf_pyramid = self.oadaf_pyramid(oadaf_feature)
        adaf_feature = adaf_pyramid[0]
        oadaf_feature = oadaf_pyramid[0]
        adaf_confidence = adaf_state_confidence.mean(dim=1, keepdim=True)
        oadaf_confidence = oadaf_state_confidence.mean(dim=1, keepdim=True)
        temporal_weights = torch.stack((adaf_weights, oadaf_weights), dim=1)
        return HighResolutionSatelliteOutput(
            feature=oadaf_feature,
            adaf_feature=adaf_feature,
            oadaf_feature=oadaf_feature,
            adaf_pyramid=adaf_pyramid,
            oadaf_pyramid=oadaf_pyramid,
            availability=oadaf_confidence,
            adaf_availability=adaf_confidence,
            oadaf_availability=oadaf_confidence,
            adaf_state_confidence=adaf_state_confidence,
            oadaf_state_confidence=oadaf_state_confidence,
            temporal_weights=temporal_weights,
            coarse_brightness_temperature=coarse_tensor,
            coarse_valid_mask=coarse_mask_tensor,
            observed_coarse_normalized=observed_coarse_normalized.reshape(
                batch, 32, 160, 160
            ),
            predicted_coarse_normalized=predicted_coarse_normalized.reshape(
                batch, 32, 160, 160
            ),
            satellite_innovation=satellite_innovation_time.reshape(
                batch, 32, 160, 160
            ),
            satellite_innovation_mask=coarse_mask_tensor.reshape(
                batch, 32, 160, 160
            ),
            quality=quality_tensor,
        )
