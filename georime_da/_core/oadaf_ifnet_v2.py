# Inference-only extract. Origin: GeoRIME-DA observation and variable definitions
from typing import Tuple

FOURCASTNET_STATE_VARIABLES: Tuple[str, ...] = (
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

FOUR_D_OBSERVATION_VARIABLES: Tuple[str, ...] = (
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

FOUR_D_OBSERVATION_STATE_INDICES: Tuple[int, ...] = (
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    20,
    21,
)

FOUR_D_OFFSETS_HOURS: Tuple[int, ...] = (0, 6, 12, 18)
SATELLITE_OFFSETS_HOURS: Tuple[int, ...] = (-6, 0, 6, 12)
SATELLITE_CHANNELS: Tuple[str, ...] = tuple(
    f"agri_ch{channel:02d}" for channel in range(8, 16)
)
