#!/usr/bin/env python3
"""Prepare FY-4B/AGRI 4 km pixels for a learned local satellite encoder.

The script deliberately does *not* interpolate or average the source pixels.
For one nominal FY-4B longitude at a time it:

1. validates the orbit-specific GEO and satellite-zenith lookup tables;
2. assigns every valid 4 km source pixel to the fixed 160 x 160, 0.25-degree
   analysis grid;
3. stores the static source-to-target mapping once;
4. validates every FDI HDF, calibrates NOMChannel08--15 from DN to brightness
   temperature in kelvin, and writes only the regional source pixels.

The per-time output and the static mapping together preserve all usable
sub-grid pixels.  A future Dataset can gather ``cell_slot_index`` from the
geometry file and construct:

    [time=4, lat=160, lon=160, local_pixel, channel=8]

without reopening the original HDF or performing a geographic interpolation.

Run the script separately for 1330E and 1050E.  It is self-contained and does
not import the original ADAF project.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
import re
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

try:
    import tables
except ImportError as error:  # pragma: no cover - exercised on deployment
    raise ImportError(
        "PyTables is required. Install it with `python -m pip install tables`."
    ) from error


SOURCE_SHAPE = (2748, 2748)
CHANNELS = tuple(range(8, 16))
TIME_FORMAT = "%Y-%m-%d_%H"

_WORKER_SOURCE_INDEX: Optional[np.ndarray] = None
_WORKER_CONFIG: Optional[Dict[str, Any]] = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Calibrate and retain regional FY-4B/AGRI 4 km pixels for a "
            "learned, geographically aligned local encoder."
        )
    )
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--orbit", choices=("1050E", "1330E"), required=True)
    parser.add_argument("--nominal-longitude", type=float, required=True)
    parser.add_argument("--geolocation-lut", type=Path, required=True)
    parser.add_argument("--satellite-zenith-lut", type=Path, required=True)
    parser.add_argument("--sample-glob", default="*.HDF")
    parser.add_argument(
        "--hours",
        default="0,6,12,18",
        help="Comma-separated UTC hours to retain.",
    )
    parser.add_argument("--minute", type=int, default=0)
    parser.add_argument(
        "--start-time",
        default=None,
        help="Optional inclusive UTC start, for example 2022-06-01_00.",
    )
    parser.add_argument(
        "--end-time",
        default=None,
        help="Optional exclusive UTC end, for example 2026-06-01_00.",
    )
    parser.add_argument("--lat-start", type=float, default=50.0)
    parser.add_argument("--lat-end", type=float, default=10.25)
    parser.add_argument("--lon-start", type=float, default=100.0)
    parser.add_argument("--lon-end", type=float, default=139.75)
    parser.add_argument("--grid-step", type=float, default=0.25)
    parser.add_argument("--zenith-max-degrees", type=float, default=80.0)
    parser.add_argument(
        "--storage-dtype",
        choices=("float32", "float16"),
        default="float32",
        help=(
            "float32 is the scientific default. float16 saves space but has "
            "roughly 0.125 K resolution near 250 K."
        ),
    )
    parser.add_argument(
        "--compression",
        choices=("compressed", "none"),
        default="compressed",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--failure-policy",
        choices=("error", "skip"),
        default="error",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--geometry-only",
        action="store_true",
        help="Build and validate the static mapping without opening FDI files.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Process only the first N files; 0 means all.",
    )
    parser.add_argument(
        "--hash-outputs",
        action="store_true",
        help="Record SHA256 for every output (adds extra I/O).",
    )
    args = parser.parse_args()

    if not args.input_dir.is_dir():
        parser.error(f"--input-dir is not a directory: {args.input_dir}")
    if not args.geolocation_lut.is_file():
        parser.error(f"--geolocation-lut not found: {args.geolocation_lut}")
    if not args.satellite_zenith_lut.is_file():
        parser.error(
            f"--satellite-zenith-lut not found: {args.satellite_zenith_lut}"
        )
    expected_longitude = 105.0 if args.orbit == "1050E" else 133.0
    if not math.isclose(
        args.nominal_longitude, expected_longitude, abs_tol=0.05
    ):
        parser.error(
            f"{args.orbit} requires nominal longitude {expected_longitude}, "
            f"got {args.nominal_longitude}"
        )
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.limit < 0:
        parser.error("--limit cannot be negative")
    if not 0 <= args.minute <= 59:
        parser.error("--minute must be between 0 and 59")
    if args.grid_step <= 0:
        parser.error("--grid-step must be positive")
    if not 0 < args.zenith_max_degrees <= 90:
        parser.error("--zenith-max-degrees must be in (0, 90]")
    return args


def parse_time(value: Optional[str]) -> Optional[dt.datetime]:
    if value is None:
        return None
    for fmt in (
        TIME_FORMAT,
        "%Y-%m-%d_%H:%M",
        "%Y%m%d%H",
        "%Y%m%d%H%M",
        "%Y%m%d%H%M%S",
    ):
        try:
            return dt.datetime.strptime(value, fmt)
        except ValueError:
            continue
    raise ValueError(f"unsupported UTC time {value!r}")


def parse_hours(value: str) -> Tuple[int, ...]:
    result = tuple(sorted({int(item.strip()) for item in value.split(",")}))
    if not result or any(hour < 0 or hour > 23 for hour in result):
        raise ValueError(f"invalid --hours value {value!r}")
    return result


def parse_fdi_filename(path: Path) -> Tuple[str, dt.datetime, str]:
    name = path.name
    orbit_match = re.search(r"_DISK_(\d{4})E_", name)
    time_match = re.search(r"_NOM_(20\d{12})_", name)
    resolution_match = re.search(r"_(\d{4}M)_V\d+", name)
    if not orbit_match or not time_match or not resolution_match:
        raise ValueError(f"unsupported FY-4B AGRI FDI filename: {name}")
    orbit = orbit_match.group(1) + "E"
    timestamp = dt.datetime.strptime(time_match.group(1), "%Y%m%d%H%M%S")
    return orbit, timestamp, resolution_match.group(1)


def sha256_file(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(block_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _atomic_npz(
    path: Path,
    arrays: Mapping[str, np.ndarray],
    compressed: bool,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=path.name + ".",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            if compressed:
                np.savez_compressed(handle, **arrays)
            else:
                np.savez(handle, **arrays)
        os.replace(temporary, path)
    except BaseException:
        if temporary is not None and temporary.exists():
            temporary.unlink()
        raise


def _attr_scalar(attrs: Any, name: str) -> Any:
    if name not in attrs._v_attrnames:
        raise KeyError(f"missing HDF attribute {name!r}")
    value = np.asarray(attrs[name]).reshape(-1)
    if value.size != 1:
        raise ValueError(f"attribute {name} is not scalar: {value.shape}")
    return value[0]


def numeric_attr(
    attrs: Any,
    name: str,
    *,
    expected: Optional[float] = None,
    valid_range: Optional[Tuple[float, float]] = None,
) -> np.ndarray:
    if name not in attrs._v_attrnames:
        raise KeyError(f"missing HDF attribute {name!r}")
    value = np.asarray(attrs[name]).reshape(-1)
    if value.dtype.kind not in "iuf":
        raise TypeError(f"attribute {name} is not numeric")
    candidates: List[np.ndarray] = []
    if value.dtype.itemsize > 1:
        candidates.append(value.byteswap())
    candidates.append(value)
    if expected is not None:
        selected = min(
            candidates,
            key=lambda candidate: abs(
                float(candidate[0]) - float(expected)
            ),
        )
    elif valid_range is not None:
        lower, upper = valid_range
        plausible = [
            candidate
            for candidate in candidates
            if np.all(
                (candidate.astype(np.float64) >= lower)
                & (candidate.astype(np.float64) <= upper)
            )
        ]
        selected = plausible[0] if plausible else candidates[0]
    else:
        selected = candidates[0]
    return np.asarray(selected)


def string_attr(attrs: Any, name: str) -> str:
    value = _attr_scalar(attrs, name)
    if isinstance(value, bytes):
        return value.decode("ascii").rstrip("\x00")
    return str(value)


def load_geometry(
    geolocation_lut: Path,
    zenith_lut: Path,
    nominal_longitude: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    expected_bytes = (
        int(np.prod(SOURCE_SHAPE)) * 2 * np.dtype("<f8").itemsize
    )
    if geolocation_lut.stat().st_size != expected_bytes:
        raise ValueError(
            f"{geolocation_lut} has {geolocation_lut.stat().st_size} bytes; "
            f"expected {expected_bytes}"
        )
    geo = np.memmap(
        geolocation_lut,
        dtype="<f8",
        mode="r",
        shape=SOURCE_SHAPE + (2,),
    )
    latitude = np.asarray(geo[:, :, 0])
    longitude = np.asarray(geo[:, :, 1])
    with np.load(zenith_lut, allow_pickle=False) as values:
        if "satellite_zenith" not in values:
            raise KeyError(f"{zenith_lut} has no satellite_zenith")
        zenith = np.asarray(values["satellite_zenith"], dtype=np.float32)
        if "nominal_longitude" in values:
            stored = float(
                np.asarray(values["nominal_longitude"]).reshape(-1)[0]
            )
            if not math.isclose(
                stored, nominal_longitude, abs_tol=0.05
            ):
                raise ValueError(
                    f"{zenith_lut} nominal longitude {stored} does not "
                    f"match {nominal_longitude}"
                )
    if zenith.shape != SOURCE_SHAPE:
        raise ValueError(
            f"zenith shape {zenith.shape} != {SOURCE_SHAPE}"
        )
    return latitude, longitude, zenith


def target_coordinates(
    lat_start: float,
    lat_end: float,
    lon_start: float,
    lon_end: float,
    step: float,
) -> Tuple[np.ndarray, np.ndarray]:
    rows = int(round((lat_start - lat_end) / step)) + 1
    columns = int(round((lon_end - lon_start) / step)) + 1
    latitude = lat_start - np.arange(rows, dtype=np.float32) * step
    longitude = lon_start + np.arange(columns, dtype=np.float32) * step
    if not math.isclose(float(latitude[-1]), lat_end, abs_tol=1.0e-6):
        raise ValueError("latitude limits are not divisible by grid step")
    if not math.isclose(float(longitude[-1]), lon_end, abs_tol=1.0e-6):
        raise ValueError("longitude limits are not divisible by grid step")
    if (rows, columns) != (160, 160):
        raise ValueError(
            f"target grid is {(rows, columns)}, expected (160, 160)"
        )
    return latitude, longitude


def build_mapping(
    latitude: np.ndarray,
    longitude: np.ndarray,
    zenith: np.ndarray,
    *,
    lat_start: float,
    lat_end: float,
    lon_start: float,
    lon_end: float,
    step: float,
    zenith_max: float,
) -> Dict[str, np.ndarray]:
    target_lat, target_lon = target_coordinates(
        lat_start, lat_end, lon_start, lon_end, step
    )
    half_step = step / 2.0
    valid = (
        np.isfinite(latitude)
        & np.isfinite(longitude)
        & np.isfinite(zenith)
        & (np.abs(latitude) <= 90.0)
        & (np.abs(longitude) <= 180.0)
        & (zenith >= 0.0)
        & (zenith <= zenith_max)
        & (latitude >= lat_end - half_step)
        & (latitude <= lat_start + half_step)
        & (longitude >= lon_start - half_step)
        & (longitude <= lon_end + half_step)
    )
    source_index = np.flatnonzero(valid).astype(np.int64)
    if source_index.size == 0:
        raise ValueError("geometry maps no pixels into the target domain")
    flat_lat = latitude.reshape(-1)[source_index]
    flat_lon = longitude.reshape(-1)[source_index]
    flat_zenith = zenith.reshape(-1)[source_index]
    row = np.floor(
        (lat_start + half_step - flat_lat) / step
    ).astype(np.int64)
    column = np.floor(
        (flat_lon - (lon_start - half_step)) / step
    ).astype(np.int64)
    inside = (
        (row >= 0)
        & (row < target_lat.size)
        & (column >= 0)
        & (column < target_lon.size)
    )
    source_index = source_index[inside]
    flat_lat = flat_lat[inside]
    flat_lon = flat_lon[inside]
    flat_zenith = flat_zenith[inside]
    row = row[inside]
    column = column[inside]
    target_index = row * target_lon.size + column

    order = np.lexsort((source_index, target_index))
    source_index = source_index[order]
    target_index = target_index[order].astype(np.int32)
    flat_lat = flat_lat[order].astype(np.float32)
    flat_lon = flat_lon[order].astype(np.float32)
    flat_zenith = flat_zenith[order].astype(np.float32)
    row = row[order]
    column = column[order]

    cell_center_lat = target_lat[row]
    cell_center_lon = target_lon[column]
    relative_lat = ((flat_lat - cell_center_lat) / step).astype(np.float32)
    relative_lon = ((flat_lon - cell_center_lon) / step).astype(np.float32)

    cell_count = target_lat.size * target_lon.size
    counts = np.bincount(
        target_index.astype(np.int64),
        minlength=cell_count,
    ).astype(np.int32)
    offsets = np.zeros(cell_count + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(counts, dtype=np.int64)
    maximum = int(counts.max())
    slots = np.full((cell_count, maximum), -1, dtype=np.int32)
    for cell in np.flatnonzero(counts):
        begin = int(offsets[cell])
        end = int(offsets[cell + 1])
        slots[cell, : end - begin] = np.arange(
            begin, end, dtype=np.int32
        )

    source_row = source_index // SOURCE_SHAPE[1]
    source_column = source_index % SOURCE_SHAPE[1]
    crop_bounds = np.asarray(
        [
            int(source_row.min()),
            int(source_row.max()) + 1,
            int(source_column.min()),
            int(source_column.max()) + 1,
        ],
        dtype=np.int32,
    )
    return {
        "source_index": source_index,
        "target_index": target_index,
        "cell_offsets": offsets,
        "cell_count": counts,
        "cell_slot_index": slots,
        "relative_latitude": relative_lat,
        "relative_longitude": relative_lon,
        "satellite_zenith": flat_zenith,
        "target_latitude": target_lat,
        "target_longitude": target_lon,
        "crop_bounds_row0_row1_col0_col1": crop_bounds,
        "source_shape": np.asarray(SOURCE_SHAPE, dtype=np.int32),
        "target_shape": np.asarray(
            (target_lat.size, target_lon.size), dtype=np.int32
        ),
        "grid_step_degrees": np.asarray(step, dtype=np.float32),
        "zenith_max_degrees": np.asarray(
            zenith_max, dtype=np.float32
        ),
    }


def validate_mapping(mapping: Mapping[str, np.ndarray]) -> None:
    source_index = mapping["source_index"]
    target_index = mapping["target_index"]
    offsets = mapping["cell_offsets"]
    counts = mapping["cell_count"]
    slots = mapping["cell_slot_index"]
    if source_index.ndim != 1 or source_index.size == 0:
        raise ValueError("source_index must be a non-empty vector")
    if target_index.shape != source_index.shape:
        raise ValueError("target_index shape mismatch")
    if np.any(np.diff(target_index.astype(np.int64)) < 0):
        raise ValueError("target_index is not sorted")
    if offsets.shape != (160 * 160 + 1,):
        raise ValueError("cell_offsets shape mismatch")
    if int(offsets[-1]) != source_index.size:
        raise ValueError("cell_offsets do not cover source pixels")
    if int(counts.sum()) != source_index.size:
        raise ValueError("cell counts do not cover source pixels")
    if slots.shape[0] != 160 * 160:
        raise ValueError("cell_slot_index row count mismatch")
    for cell in range(160 * 160):
        count = int(counts[cell])
        expected = np.arange(
            int(offsets[cell]),
            int(offsets[cell + 1]),
            dtype=np.int32,
        )
        if not np.array_equal(slots[cell, :count], expected):
            raise ValueError(f"slot mapping mismatch for cell {cell}")
        if np.any(slots[cell, count:] != -1):
            raise ValueError(f"slot padding mismatch for cell {cell}")


def geometry_metadata(
    args: argparse.Namespace,
    mapping: Mapping[str, np.ndarray],
    geometry_path: Path,
) -> Dict[str, Any]:
    counts = mapping["cell_count"]
    return {
        "format_version": 1,
        "description": (
            "Static FY-4B AGRI 4 km source-pixel mapping to the "
            "160x160 0.25-degree analysis grid; no interpolation."
        ),
        "orbit": args.orbit,
        "nominal_longitude": args.nominal_longitude,
        "geolocation_lut": str(args.geolocation_lut.resolve()),
        "geolocation_lut_sha256": sha256_file(args.geolocation_lut),
        "satellite_zenith_lut": str(
            args.satellite_zenith_lut.resolve()
        ),
        "satellite_zenith_lut_sha256": sha256_file(
            args.satellite_zenith_lut
        ),
        "geometry_file": str(geometry_path.resolve()),
        "source_shape": list(SOURCE_SHAPE),
        "target_shape": [160, 160],
        "target_latitude": [args.lat_start, args.lat_end],
        "target_longitude": [args.lon_start, args.lon_end],
        "grid_step_degrees": args.grid_step,
        "zenith_max_degrees": args.zenith_max_degrees,
        "selected_source_pixels": int(
            mapping["source_index"].size
        ),
        "cells_with_pixels": int(np.count_nonzero(counts)),
        "cells_without_pixels": int(np.count_nonzero(counts == 0)),
        "pixels_per_cell_min_nonzero": int(
            counts[counts > 0].min()
        ),
        "pixels_per_cell_mean": float(counts.mean()),
        "pixels_per_cell_p50": float(np.percentile(counts, 50)),
        "pixels_per_cell_p90": float(np.percentile(counts, 90)),
        "pixels_per_cell_p99": float(np.percentile(counts, 99)),
        "pixels_per_cell_max": int(counts.max()),
        "crop_bounds_row0_row1_col0_col1": (
            mapping["crop_bounds_row0_row1_col0_col1"]
            .astype(int)
            .tolist()
        ),
    }


def build_or_load_geometry(args: argparse.Namespace) -> Tuple[Path, Dict[str, Any]]:
    orbit_root = args.output_root / args.orbit
    geometry_path = orbit_root / "geometry" / "local_pixel_mapping.npz"
    metadata_path = orbit_root / "geometry" / "local_pixel_mapping.json"
    if geometry_path.is_file() and metadata_path.is_file() and not args.overwrite:
        with np.load(geometry_path, allow_pickle=False) as values:
            mapping = {name: np.asarray(values[name]) for name in values.files}
        validate_mapping(mapping)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        expected = {
            "orbit": args.orbit,
            "nominal_longitude": args.nominal_longitude,
            "geolocation_lut_sha256": sha256_file(args.geolocation_lut),
            "satellite_zenith_lut_sha256": sha256_file(
                args.satellite_zenith_lut
            ),
        }
        for key, value in expected.items():
            if metadata.get(key) != value:
                raise ValueError(
                    f"existing geometry metadata {key}={metadata.get(key)!r} "
                    f"does not match {value!r}; use a new output root"
                )
        return geometry_path, metadata

    latitude, longitude, zenith = load_geometry(
        args.geolocation_lut,
        args.satellite_zenith_lut,
        args.nominal_longitude,
    )
    mapping = build_mapping(
        latitude,
        longitude,
        zenith,
        lat_start=args.lat_start,
        lat_end=args.lat_end,
        lon_start=args.lon_start,
        lon_end=args.lon_end,
        step=args.grid_step,
        zenith_max=args.zenith_max_degrees,
    )
    validate_mapping(mapping)
    _atomic_npz(geometry_path, mapping, compressed=True)
    metadata = geometry_metadata(args, mapping, geometry_path)
    metadata["geometry_file_sha256"] = sha256_file(geometry_path)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return geometry_path, metadata


def read_quality_flags(
    file_obj: tables.File,
    node_path: str,
) -> Optional[np.ndarray]:
    try:
        values = np.asarray(file_obj.get_node(node_path).read()).reshape(-1)
    except tables.NoSuchNodeError:
        return None
    if values.dtype.itemsize > 1:
        swapped = values.byteswap()
        if np.count_nonzero(swapped) < np.count_nonzero(values):
            values = swapped
    return values


def validate_quality_flags(file_obj: tables.File, path: Path) -> None:
    quality = int(
        numeric_attr(
            file_obj.root._v_attrs,
            "Data Quality",
            valid_range=(0, 255),
        )[0]
    )
    if quality != 0:
        raise ValueError(
            f"{path}: root Data Quality={quality}, expected 0"
        )
    for node_path in (
        "/QA/NavQualityFlag",
        "/QA/CalQualityFlag",
        "/QA/L1QualityFlag",
    ):
        flags = read_quality_flags(file_obj, node_path)
        if flags is None:
            continue
        if flags.size < max(CHANNELS):
            raise ValueError(
                f"{path}: {node_path} has {flags.size} values"
            )
        selected = flags[np.asarray(CHANNELS) - 1]
        if np.any(selected != 0):
            raise ValueError(
                f"{path}: non-zero {node_path} for channels 08-15: "
                f"{selected.tolist()}"
            )


def validate_fdi(
    file_obj: tables.File,
    path: Path,
    orbit: str,
    nominal_longitude: float,
) -> dt.datetime:
    actual_orbit, timestamp, resolution = parse_fdi_filename(path)
    errors: List[str] = []
    if actual_orbit != orbit:
        errors.append(f"filename orbit {actual_orbit} != {orbit}")
    if resolution != "4000M":
        errors.append(f"resolution {resolution} != 4000M")
    attrs = file_obj.root._v_attrs
    if string_attr(attrs, "Satellite Name") != "FY-4B":
        errors.append("Satellite Name is not FY-4B")
    if string_attr(attrs, "Sensor Name") != "AGRI":
        errors.append("Sensor Name is not AGRI")
    if string_attr(attrs, "OBIType") != "DISK":
        errors.append("OBIType is not DISK")
    center = float(
        numeric_attr(
            attrs,
            "NOMCenterLon",
            expected=nominal_longitude,
        )[0]
    )
    if not math.isclose(center, nominal_longitude, abs_tol=0.05):
        errors.append(
            f"NOMCenterLon {center} != {nominal_longitude}"
        )
    length = int(
        round(
            float(
                numeric_attr(
                    attrs, "RegLength", expected=SOURCE_SHAPE[0]
                )[0]
            )
        )
    )
    width = int(
        round(
            float(
                numeric_attr(
                    attrs, "RegWidth", expected=SOURCE_SHAPE[1]
                )[0]
            )
        )
    )
    if (length, width) != SOURCE_SHAPE:
        errors.append(
            f"registered shape {(length, width)} != {SOURCE_SHAPE}"
        )
    for channel in CHANNELS:
        data_node = file_obj.get_node(
            f"/Data/NOMChannel{channel:02d}"
        )
        calibration_node = file_obj.get_node(
            f"/Calibration/CALChannel{channel:02d}"
        )
        if tuple(data_node.shape) != SOURCE_SHAPE:
            errors.append(
                f"NOMChannel{channel:02d} shape "
                f"{tuple(data_node.shape)} != {SOURCE_SHAPE}"
            )
        if calibration_node.ndim != 1:
            errors.append(
                f"CALChannel{channel:02d} is not one-dimensional"
            )
    if errors:
        raise ValueError(f"{path}: " + "; ".join(errors))
    return timestamp


def calibrate_channel(
    file_obj: tables.File,
    channel: int,
    source_index: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    data_node = file_obj.get_node(f"/Data/NOMChannel{channel:02d}")
    calibration_node = file_obj.get_node(
        f"/Calibration/CALChannel{channel:02d}"
    )
    dn = np.asarray(data_node.read()).reshape(-1)[source_index]
    calibration = np.asarray(
        calibration_node.read(), dtype=np.float32
    )
    fill = int(
        numeric_attr(
            data_node.attrs,
            "FillValue",
            valid_range=(0, 65535),
        )[0]
    )
    dn_range = numeric_attr(
        data_node.attrs,
        "valid_range",
        valid_range=(0, 65535),
    ).astype(np.int64)
    minimum = max(0, int(dn_range[0]))
    maximum = min(int(dn_range[-1]), calibration.size - 1)
    valid = (
        (dn != fill)
        & (dn >= minimum)
        & (dn <= maximum)
    )
    values = np.zeros(dn.shape, dtype=np.float32)
    values[valid] = calibration[dn[valid].astype(np.int64)]
    calibration_range = numeric_attr(
        calibration_node.attrs,
        "valid_range",
        valid_range=(-1000.0, 1000.0),
    ).astype(np.float32)
    calibration_fill = float(
        numeric_attr(
            calibration_node.attrs,
            "FillValue",
            valid_range=(-1.0e6, 1.0e6),
        )[0]
    )
    valid &= (
        np.isfinite(values)
        & (values != calibration_fill)
        & (values >= float(calibration_range[0]))
        & (values <= float(calibration_range[-1]))
    )
    values[~valid] = 0.0
    return values, valid


def _worker_initialize(
    geometry_path: str,
    config: Dict[str, Any],
) -> None:
    global _WORKER_SOURCE_INDEX, _WORKER_CONFIG
    with np.load(geometry_path, allow_pickle=False) as values:
        _WORKER_SOURCE_INDEX = np.asarray(
            values["source_index"], dtype=np.int64
        )
    _WORKER_CONFIG = dict(config)


def _worker_process(path_text: str) -> Dict[str, Any]:
    if _WORKER_SOURCE_INDEX is None or _WORKER_CONFIG is None:
        raise RuntimeError("worker was not initialized")
    path = Path(path_text)
    config = _WORKER_CONFIG
    _, filename_time, _ = parse_fdi_filename(path)
    output = (
        Path(config["orbit_root"])
        / "samples"
        / f"{filename_time:%Y}"
        / f"{filename_time:%m}"
        / f"{filename_time:%Y-%m-%d_%H}.npz"
    )
    if output.is_file() and not config["overwrite"]:
        return {
            "timestamp_utc": filename_time.strftime(TIME_FORMAT),
            "orbit": config["orbit"],
            "source_hdf": str(path.resolve()),
            "output_file": str(output.resolve()),
            "status": "existing",
            "valid_fraction": "",
            "valid_count_by_channel": "",
            "output_bytes": output.stat().st_size,
            "output_sha256": (
                sha256_file(output) if config["hash_outputs"] else ""
            ),
            "message": "",
        }

    with tables.open_file(path, mode="r") as file_obj:
        timestamp = validate_fdi(
            file_obj,
            path,
            config["orbit"],
            float(config["nominal_longitude"]),
        )
        if timestamp != filename_time:
            raise ValueError(
                f"{path}: parsed timestamps disagree"
            )
        validate_quality_flags(file_obj, path)
        channel_values: List[np.ndarray] = []
        channel_masks: List[np.ndarray] = []
        for channel in CHANNELS:
            values, valid = calibrate_channel(
                file_obj,
                channel,
                _WORKER_SOURCE_INDEX,
            )
            channel_values.append(values)
            channel_masks.append(valid)

    values = np.stack(channel_values, axis=0)
    mask = np.stack(channel_masks, axis=0)
    output_dtype = np.dtype(config["storage_dtype"])
    arrays = {
        "brightness_temperature": values.astype(
            output_dtype, copy=False
        ),
        "valid_mask": mask.astype(np.uint8, copy=False),
        "channels": np.asarray(CHANNELS, dtype=np.int16),
        "timestamp_utc": np.asarray(
            timestamp.strftime(TIME_FORMAT)
        ),
        "orbit": np.asarray(config["orbit"]),
        "nominal_longitude": np.asarray(
            config["nominal_longitude"], dtype=np.float32
        ),
        "geometry_sha256": np.asarray(config["geometry_sha256"]),
    }
    _atomic_npz(
        output,
        arrays,
        compressed=config["compression"] == "compressed",
    )
    valid_counts = mask.sum(axis=1).astype(np.int64)
    return {
        "timestamp_utc": timestamp.strftime(TIME_FORMAT),
        "orbit": config["orbit"],
        "source_hdf": str(path.resolve()),
        "output_file": str(output.resolve()),
        "status": "written",
        "valid_fraction": f"{float(mask.mean()):.9f}",
        "valid_count_by_channel": json.dumps(
            valid_counts.tolist(), separators=(",", ":")
        ),
        "output_bytes": output.stat().st_size,
        "output_sha256": (
            sha256_file(output) if config["hash_outputs"] else ""
        ),
        "message": "",
    }


def discover_files(args: argparse.Namespace) -> List[Path]:
    hours = parse_hours(args.hours)
    start = parse_time(args.start_time)
    end = parse_time(args.end_time)
    if start is not None and end is not None and end <= start:
        raise ValueError("--end-time must be later than --start-time")
    selected: Dict[dt.datetime, Path] = {}
    duplicates: Dict[dt.datetime, List[Path]] = {}
    for path in sorted(args.input_dir.rglob(args.sample_glob)):
        if not path.is_file():
            continue
        orbit, timestamp, resolution = parse_fdi_filename(path)
        if orbit != args.orbit:
            raise ValueError(
                f"{path}: orbit {orbit} appears in {args.orbit} input"
            )
        if resolution != "4000M":
            raise ValueError(f"{path}: resolution is {resolution}")
        if timestamp.hour not in hours or timestamp.minute != args.minute:
            continue
        if start is not None and timestamp < start:
            continue
        if end is not None and timestamp >= end:
            continue
        if timestamp in selected:
            duplicates.setdefault(
                timestamp, [selected[timestamp]]
            ).append(path)
        else:
            selected[timestamp] = path
    if duplicates:
        details = "; ".join(
            f"{time.strftime(TIME_FORMAT)}: "
            + ", ".join(str(path) for path in paths)
            for time, paths in sorted(duplicates.items())
        )
        raise ValueError(f"duplicate FDI times: {details}")
    result = [selected[time] for time in sorted(selected)]
    if args.limit:
        result = result[: args.limit]
    if not result and not args.geometry_only:
        raise ValueError("no FDI files matched the requested selection")
    return result


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    fields = (
        "timestamp_utc",
        "orbit",
        "source_hdf",
        "output_file",
        "status",
        "valid_fraction",
        "valid_count_by_channel",
        "output_bytes",
        "output_sha256",
        "message",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def process_files(
    args: argparse.Namespace,
    geometry_path: Path,
    geometry: Mapping[str, Any],
    files: Sequence[Path],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    orbit_root = args.output_root / args.orbit
    config = {
        "orbit_root": str(orbit_root.resolve()),
        "orbit": args.orbit,
        "nominal_longitude": args.nominal_longitude,
        "storage_dtype": args.storage_dtype,
        "compression": args.compression,
        "overwrite": args.overwrite,
        "hash_outputs": args.hash_outputs,
        "geometry_sha256": geometry["geometry_file_sha256"],
    }
    records: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []

    def record_failure(path: Path, error: BaseException) -> None:
        orbit, timestamp, _ = parse_fdi_filename(path)
        failure = {
            "timestamp_utc": timestamp.strftime(TIME_FORMAT),
            "orbit": orbit,
            "source_hdf": str(path.resolve()),
            "output_file": "",
            "status": "failed",
            "valid_fraction": "",
            "valid_count_by_channel": "",
            "output_bytes": "",
            "output_sha256": "",
            "message": f"{type(error).__name__}: {error}",
        }
        failures.append(failure)
        print(
            f"FAILED {failure['timestamp_utc']} {failure['message']}",
            file=sys.stderr,
            flush=True,
        )

    if args.workers == 1:
        _worker_initialize(str(geometry_path), config)
        for index, path in enumerate(files, start=1):
            try:
                record = _worker_process(str(path))
                records.append(record)
                print(
                    f"{args.orbit} {index}/{len(files)} "
                    f"{record['timestamp_utc']} {record['status']} "
                    f"bytes={record['output_bytes']}",
                    flush=True,
                )
            except BaseException as error:
                record_failure(path, error)
                if args.failure_policy == "error":
                    raise
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_worker_initialize,
            initargs=(str(geometry_path), config),
        ) as pool:
            future_to_path = {
                pool.submit(_worker_process, str(path)): path
                for path in files
            }
            completed = 0
            for future in as_completed(future_to_path):
                path = future_to_path[future]
                completed += 1
                try:
                    record = future.result()
                    records.append(record)
                    print(
                        f"{args.orbit} {completed}/{len(files)} "
                        f"{record['timestamp_utc']} {record['status']} "
                        f"bytes={record['output_bytes']}",
                        flush=True,
                    )
                except BaseException as error:
                    record_failure(path, error)
                    if args.failure_policy == "error":
                        for pending in future_to_path:
                            pending.cancel()
                        raise
    records.sort(key=lambda row: row["timestamp_utc"])
    failures.sort(key=lambda row: row["timestamp_utc"])
    return records, failures


def main() -> None:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    geometry_path, geometry = build_or_load_geometry(args)
    print(
        json.dumps(
            {
                "geometry": str(geometry_path.resolve()),
                "orbit": args.orbit,
                "selected_source_pixels": geometry[
                    "selected_source_pixels"
                ],
                "pixels_per_cell_max": geometry[
                    "pixels_per_cell_max"
                ],
                "cells_without_pixels": geometry[
                    "cells_without_pixels"
                ],
                "crop_bounds": geometry[
                    "crop_bounds_row0_row1_col0_col1"
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    if args.geometry_only:
        print("FY4B_HIGHRES_GEOMETRY=PASS", flush=True)
        return

    files = discover_files(args)
    records, failures = process_files(
        args, geometry_path, geometry, files
    )
    orbit_root = args.output_root / args.orbit
    manifest_path = orbit_root / "manifest.csv"
    failures_path = orbit_root / "failures.csv"
    write_csv(manifest_path, records)
    write_csv(failures_path, failures)
    summary = {
        "format_version": 1,
        "orbit": args.orbit,
        "input_dir": str(args.input_dir.resolve()),
        "output_root": str(args.output_root.resolve()),
        "geometry": geometry,
        "selection": {
            "hours": list(parse_hours(args.hours)),
            "minute": args.minute,
            "start_time_inclusive": args.start_time,
            "end_time_exclusive": args.end_time,
        },
        "storage": {
            "dtype": args.storage_dtype,
            "compression": args.compression,
        },
        "discovered_and_selected": len(files),
        "written": sum(row["status"] == "written" for row in records),
        "existing": sum(row["status"] == "existing" for row in records),
        "failed": len(failures),
        "output_bytes": int(
            sum(int(row["output_bytes"]) for row in records)
        ),
    }
    summary_path = orbit_root / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "manifest": str(manifest_path.resolve()),
                "failures": str(failures_path.resolve()),
                "summary": str(summary_path.resolve()),
                "written": summary["written"],
                "existing": summary["existing"],
                "failed": summary["failed"],
                "output_bytes": summary["output_bytes"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    if failures:
        print("FY4B_HIGHRES_PREPROCESS=FAIL", flush=True)
        raise SystemExit(1)
    print("FY4B_HIGHRES_PREPROCESS=PASS", flush=True)


if __name__ == "__main__":
    main()
