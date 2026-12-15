# Inference-only extract. Origin: GeoRIME-DA frozen ADAF-C2 transforms
"""Differentiable reproduction of the trained ADAF-C2 min/max transforms."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Sequence, Tuple

import torch
from torch import Tensor, nn


def _load_stats(path: Path) -> Dict[str, Tuple[float, float]]:
    result: Dict[str, Tuple[float, float]] = {}
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            name = str(row["variable"])
            minimum = float(row["min"])
            maximum = float(row["max"])
            if not minimum < maximum:
                raise ValueError("invalid ADAF min/max for {}".format(name))
            result[name] = (minimum, maximum)
    if not result:
        raise ValueError("empty ADAF stats file: {}".format(path))
    return result


def _select(
    stats: Dict[str, Tuple[float, float]], names: Sequence[str]
) -> Tuple[Tensor, Tensor]:
    missing = [name for name in names if name not in stats]
    if missing:
        raise KeyError("ADAF statistics missing {}".format(missing))
    minimum = torch.tensor([stats[name][0] for name in names], dtype=torch.float32)
    maximum = torch.tensor([stats[name][1] for name in names], dtype=torch.float32)
    return minimum, maximum


class ADAFMinMaxTransform(nn.Module):
    """Keep every conversion explicit so normalization spaces cannot mix."""

    def __init__(self, stats_path: Path, satellite_time_steps: int = 4) -> None:
        super().__init__()
        stats = _load_stats(stats_path)
        background_names = ["fcn_{:02d}".format(index) for index in range(24)]
        target_names = ["era5_{:02d}".format(index) for index in range(24)]
        satellite_names = ["agri_ch{:02d}".format(index) for index in range(8, 16)]
        topography_names = ["z"]

        bg_min, bg_max = _select(stats, background_names)
        target_min, target_max = _select(stats, target_names)
        sat_min, sat_max = _select(stats, satellite_names)
        topo_min, topo_max = _select(stats, topography_names)
        sat_min = sat_min.repeat_interleave(satellite_time_steps)
        sat_max = sat_max.repeat_interleave(satellite_time_steps)

        for name, value in (
            ("background_min", bg_min),
            ("background_max", bg_max),
            ("target_min", target_min),
            ("target_max", target_max),
            ("satellite_min", sat_min),
            ("satellite_max", sat_max),
            ("topography_min", topo_min),
            ("topography_max", topo_max),
        ):
            self.register_buffer(name, value.view(1, -1, 1, 1))

    @staticmethod
    def _normalize(value: Tensor, minimum: Tensor, maximum: Tensor) -> Tensor:
        normalized = (value - minimum) * 2.0 / (maximum - minimum) - 1.0
        normalized = normalized.clamp(-1.0, 1.0)
        return torch.nan_to_num(normalized, nan=0.0, posinf=1.0, neginf=-1.0)

    def normalize_background(self, value: Tensor) -> Tensor:
        return self._normalize(value, self.background_min, self.background_max)

    def normalize_satellite(self, value: Tensor) -> Tensor:
        return self._normalize(value, self.satellite_min, self.satellite_max)

    def normalize_topography(self, value: Tensor) -> Tensor:
        return self._normalize(value, self.topography_min, self.topography_max)

    def denormalize_target(self, value: Tensor) -> Tensor:
        return (value + 1.0) * (self.target_max - self.target_min) / 2.0 + self.target_min
