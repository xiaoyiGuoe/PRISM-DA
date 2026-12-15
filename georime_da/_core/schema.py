# Inference-only extract. Origin: GeoRIME-DA state schema
"""Shared data contracts and time split definitions."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Iterator, Optional, Sequence, Tuple


TIME_FORMAT = "%Y-%m-%d_%H"
GRID_SHAPE: Tuple[int, int] = (160, 160)

STATE_VARIABLES: Tuple[str, ...] = (
    "z@50",
    "z@500",
    "z@850",
    "z@1000",
    "r@50",
    "r@500",
    "r@850",
    "r@1000",
    "t@50",
    "t@500",
    "t@850",
    "t@1000",
    "u@50",
    "u@500",
    "u@850",
    "u@1000",
    "v@50",
    "v@500",
    "v@850",
    "v@1000",
    "u10",
    "v10",
    "t2m",
    "msl",
)

OBSERVATION_VARIABLES: Tuple[str, ...] = (
    "r@50",
    "r@500",
    "r@850",
    "r@1000",
    "t@50",
    "t@500",
    "t@850",
    "t@1000",
    "u10",
    "v10",
)
OBSERVATION_STATE_INDICES: Tuple[int, ...] = tuple(
    STATE_VARIABLES.index(name) for name in OBSERVATION_VARIABLES
)

FOUR_D_OFFSETS_HOURS: Tuple[int, ...] = (0, 6, 12, 18)
SATELLITE_OFFSETS_HOURS: Tuple[int, ...] = (-6, 0, 6, 12)
SATELLITE_VARIABLES: Tuple[str, ...] = tuple(
    "agri_ch{:02d}".format(channel) for channel in range(8, 16)
)



SATELLITE_ORBITS = ("1330E", "1050E")
ORBIT_TO_ID = {name: i for i, name in enumerate(SATELLITE_ORBITS)}
