import argparse
import csv
import datetime as dt
import json
import logging
import re
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import tables
import xarray as xr
from ruamel.yaml import YAML


LOG_FORMAT = "%(asctime)s - %(levelname)s - %(message)s"
CHANNELS = tuple(range(8, 16))
SOURCE_SHAPE = (2748, 2748)

def parse_args(argv=None):
    # Portable release: input and output paths must be supplied explicitly.
    parser = argparse.ArgumentParser(
        description=(
            "Calibrate FY-4B AGRI channels 08-15 and create 0.25-degree "
            "East China super-observations using orbit-specific GEO and "
            "satellite-zenith LUTs."
        )
    )
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "--geometry_config",
        default=str(Path(__file__).resolve().parent / "config" / "fy4b_geometry.yaml"),
    )
    parser.add_argument(
        "--geometry_profile",
        required=True,
        help="Profile name such as FY4B_1330E or FY4B_1050E.",
    )
    parser.add_argument(
        "--geolocation_lut",
        default="",
        help="Optional GEO LUT path overriding the selected YAML profile.",
    )
    parser.add_argument(
        "--satellite_zenith_lut",
        default="",
        help=(
            "Optional satellite-zenith NPZ path overriding the selected "
            "YAML profile."
        ),
    )
    parser.add_argument(
        "--sample_glob",
        default="*.HDF",
        help="Recursive glob used to discover AGRI FDI files.",
    )
    parser.add_argument(
        "--hours",
        nargs="+",
        type=int,
        default=[0, 6, 12, 18],
        help="UTC observation hours to process.",
    )
    parser.add_argument(
        "--minute",
        type=int,
        default=0,
        help="UTC observation minute to process.",
    )
    parser.add_argument(
        "--expected_times_csv",
        default="",
        help=(
            "Optional CSV containing the expected UTC observation times. "
            "The preferred column is satellite_time_utc. Missing HDF files "
            "are recorded instead of terminating the batch."
        ),
    )
    parser.add_argument(
        "--start_time",
        default="",
        help=(
            "Optional inclusive expected UTC start time, for example "
            "2022-06-01_00. Use together with --end_time when no CSV is used."
        ),
    )
    parser.add_argument(
        "--end_time",
        default="",
        help=(
            "Optional exclusive expected UTC end time, for example "
            "2024-01-01_12."
        ),
    )
    parser.add_argument(
        "--interval_hours",
        type=int,
        default=6,
        help="Expected time interval used with --start_time/--end_time.",
    )
    parser.add_argument(
        "--missing_policy",
        choices=("skip", "error"),
        default="skip",
        help="Skip and report missing expected times, or fail before processing.",
    )
    parser.add_argument(
        "--failure_policy",
        choices=("skip", "error"),
        default="skip",
        help=(
            "Skip and report unreadable/quality-failed HDF files, or stop at "
            "the first failed file."
        ),
    )
    parser.add_argument(
        "--output_engine",
        default="scipy",
        help="xarray NetCDF output engine. The default writes NetCDF3 files.",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Validate filenames, geometry, metadata and quality flags only.",
    )
    args = parser.parse_args(argv)
    args.code_geometry_profile = None
    return args


def load_profile(config_path, profile_name):
    with open(config_path, "rb") as file_obj:
        config = YAML(typ="safe").load(file_obj)

    defaults = dict(config.get("defaults", {}))
    profiles = config.get("profiles", {})
    if profile_name not in profiles:
        raise KeyError(
            f"Geometry profile {profile_name!r} not found in {config_path}"
        )
    defaults.update(dict(profiles[profile_name]))
    defaults["profile_name"] = profile_name
    return defaults


def load_runtime_profile(args):
    code_profile = getattr(args, "code_geometry_profile", None)
    if code_profile is not None:
        return deepcopy(code_profile)

    profile = load_profile(args.geometry_config, args.geometry_profile)
    if args.geolocation_lut:
        profile["geolocation_lut"] = args.geolocation_lut
    if args.satellite_zenith_lut:
        profile["satellite_zenith_lut"] = args.satellite_zenith_lut
    for key in ("geolocation_lut", "satellite_zenith_lut"):
        if not profile.get(key) or not Path(profile[key]).is_file():
            raise FileNotFoundError(
                f"Supply an authorized local file for --{key} or edit the geometry profile."
            )
    return profile


def parse_fdi_filename(path):
    name = Path(path).name
    longitude_match = re.search(r"_DISK_(\d{4})E_", name)
    timestamp_match = re.search(r"_NOM_(20\d{12})_", name)
    resolution_match = re.search(r"_(\d{4}M)_V\d+", name)
    if not longitude_match or not timestamp_match or not resolution_match:
        raise ValueError(f"Unsupported FY-4B AGRI FDI filename: {name}")

    longitude_tag = longitude_match.group(1) + "E"
    timestamp = dt.datetime.strptime(timestamp_match.group(1), "%Y%m%d%H%M%S")
    return longitude_tag, timestamp, resolution_match.group(1)


def parse_timestamp(value):
    value = str(value).strip()
    for fmt in (
        "%Y-%m-%d_%H",
        "%Y-%m-%d_%H:%M",
        "%Y%m%d%H",
        "%Y%m%d%H%M",
        "%Y%m%d%H%M%S",
    ):
        try:
            return dt.datetime.strptime(value, fmt)
        except ValueError:
            pass
    raise ValueError(f"Unsupported UTC timestamp: {value!r}")


def unique_sorted(values):
    return sorted(set(values))


def read_expected_times_csv(path):
    csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Expected-times CSV not found: {csv_path}")

    with csv_path.open("r", newline="", encoding="utf-8-sig") as file_obj:
        reader = csv.DictReader(file_obj)
        if not reader.fieldnames:
            raise ValueError(f"Expected-times CSV has no header: {csv_path}")

        preferred_columns = (
            "satellite_time_utc",
            "timestamp_utc",
            "time_utc",
            "timestamp",
            "time",
        )
        time_column = next(
            (name for name in preferred_columns if name in reader.fieldnames),
            reader.fieldnames[0],
        )
        values = []
        for row_number, row in enumerate(reader, start=2):
            value = str(row.get(time_column, "")).strip()
            if not value:
                continue
            try:
                values.append(parse_timestamp(value))
            except ValueError as exc:
                raise ValueError(
                    f"{csv_path}:{row_number}: invalid {time_column}={value!r}"
                ) from exc

    if not values:
        raise ValueError(f"No expected times found in {csv_path}")
    return unique_sorted(values)


def generate_expected_times(start_time, end_time, interval_hours):
    if not start_time and not end_time:
        return None
    if not start_time or not end_time:
        raise ValueError("--start_time and --end_time must be supplied together")
    if interval_hours <= 0:
        raise ValueError("--interval_hours must be positive")

    start = parse_timestamp(start_time)
    end = parse_timestamp(end_time)
    if end <= start:
        raise ValueError("--end_time must be later than --start_time")

    step = dt.timedelta(hours=interval_hours)
    values = []
    timestamp = start
    while timestamp < end:
        values.append(timestamp)
        timestamp += step
    return values


def load_expected_times(args):
    if args.expected_times_csv and (args.start_time or args.end_time):
        raise ValueError(
            "Use either --expected_times_csv or --start_time/--end_time, not both"
        )
    if args.expected_times_csv:
        return read_expected_times_csv(args.expected_times_csv)
    return generate_expected_times(
        args.start_time,
        args.end_time,
        args.interval_hours,
    )


def _attr_scalar(attrs, name):
    value = np.asarray(attrs[name]).reshape(-1)
    if value.size != 1:
        raise ValueError(f"Attribute {name} is not scalar: shape={value.shape}")
    return value[0]


def numeric_attr(attrs, name, expected=None, valid_range=None):
    value = np.asarray(attrs[name]).reshape(-1)
    if value.dtype.kind not in "iuf":
        raise TypeError(f"Attribute {name} is not numeric")

    candidates = []
    if value.dtype.itemsize > 1:
        # FY-4B HDF numeric attributes are stored big-endian. PyTables
        # converts dataset values but exposes these attribute bytes in native
        # dtype order, so the byte-swapped interpretation must be preferred.
        candidates.append(value.byteswap())
    candidates.append(value)

    if expected is not None:
        selected = min(
            candidates,
            key=lambda candidate: abs(float(candidate[0]) - float(expected)),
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


def string_attr(attrs, name):
    value = _attr_scalar(attrs, name)
    if isinstance(value, bytes):
        return value.decode("ascii").rstrip("\x00")
    return str(value)


def validate_fdi(file_obj, path, profile):
    longitude_tag, timestamp, resolution = parse_fdi_filename(path)
    expected_tag = str(profile["filename_longitude_tag"])
    expected_lon = float(profile["nominal_longitude"])
    expected_resolution = str(profile.get("spatial_resolution", "4000M"))

    errors = []
    if longitude_tag != expected_tag:
        errors.append(f"filename longitude {longitude_tag} != {expected_tag}")
    if resolution != expected_resolution:
        errors.append(f"resolution {resolution} != {expected_resolution}")

    attrs = file_obj.root._v_attrs
    satellite = string_attr(attrs, "Satellite Name")
    instrument = string_attr(attrs, "Sensor Name")
    coverage = string_attr(attrs, "OBIType")
    center_lon = float(
        numeric_attr(attrs, "NOMCenterLon", expected=expected_lon)[0]
    )
    reg_length = int(
        round(float(numeric_attr(attrs, "RegLength", expected=SOURCE_SHAPE[0])[0]))
    )
    reg_width = int(
        round(float(numeric_attr(attrs, "RegWidth", expected=SOURCE_SHAPE[1])[0]))
    )

    if satellite != "FY-4B":
        errors.append(f"satellite {satellite} != FY-4B")
    if instrument != "AGRI":
        errors.append(f"instrument {instrument} != AGRI")
    if coverage != "DISK":
        errors.append(f"coverage {coverage} != DISK")
    if not np.isclose(center_lon, expected_lon, atol=0.05):
        errors.append(f"NOMCenterLon {center_lon} != {expected_lon}")
    if (reg_length, reg_width) != SOURCE_SHAPE:
        errors.append(
            f"registered shape {(reg_length, reg_width)} != {SOURCE_SHAPE}"
        )

    for channel in CHANNELS:
        node = file_obj.get_node(f"/Data/NOMChannel{channel:02d}")
        if tuple(node.shape) != SOURCE_SHAPE:
            errors.append(
                f"NOMChannel{channel:02d} shape {node.shape} != {SOURCE_SHAPE}"
            )

    if errors:
        raise ValueError(f"{path}: " + "; ".join(errors))
    return timestamp


def load_geometry(profile):
    shape = tuple(profile.get("source_shape", SOURCE_SHAPE))
    if shape != SOURCE_SHAPE:
        raise ValueError(
            f"Only AGRI 4000M shape {SOURCE_SHAPE} is supported; got {shape}"
        )

    geo_path = Path(profile["geolocation_lut"])
    expected_bytes = int(np.prod(shape)) * 2 * np.dtype("<f8").itemsize
    if geo_path.stat().st_size != expected_bytes:
        raise ValueError(
            f"{geo_path} size {geo_path.stat().st_size} does not match "
            f"interleaved float64 lat/lon shape {shape}"
        )
    geo = np.memmap(geo_path, dtype="<f8", mode="r", shape=shape + (2,))
    latitude = geo[:, :, 0]
    longitude = geo[:, :, 1]

    zenith_path = Path(profile["satellite_zenith_lut"])
    with np.load(zenith_path, allow_pickle=False) as lut:
        if "satellite_zenith" not in lut:
            raise KeyError(
                f"{zenith_path} does not contain satellite_zenith"
            )
        zenith = np.asarray(lut["satellite_zenith"], dtype=np.float32)
        lut_lon = (
            float(np.asarray(lut["nominal_longitude"]).reshape(-1)[0])
            if "nominal_longitude" in lut
            else None
        )

    if zenith.shape != shape:
        raise ValueError(
            f"Satellite zenith shape {zenith.shape} does not match {shape}"
        )
    expected_lon = float(profile["nominal_longitude"])
    if lut_lon is not None and not np.isclose(lut_lon, expected_lon, atol=0.05):
        raise ValueError(
            f"Satellite zenith LUT longitude {lut_lon} != {expected_lon}"
        )
    return latitude, longitude, zenith


def build_superobservation_index(latitude, longitude, zenith, profile):
    target = profile["target_grid"]
    lat_start = float(target["lat_start"])
    lat_end = float(target["lat_end"])
    lon_start = float(target["lon_start"])
    lon_end = float(target["lon_end"])
    step = float(target["step_degrees"])
    half_step = step / 2.0

    target_lat = np.arange(
        lat_start,
        lat_end - step / 2.0,
        -step,
        dtype=np.float32,
    )
    target_lon = np.arange(
        lon_start,
        lon_end + step / 2.0,
        step,
        dtype=np.float32,
    )
    expected_shape = tuple(target.get("shape", [len(target_lat), len(target_lon)]))
    if (len(target_lat), len(target_lon)) != expected_shape:
        raise ValueError(
            f"Target grid evaluates to {(len(target_lat), len(target_lon))}, "
            f"expected {expected_shape}"
        )

    zenith_max = float(profile.get("zenith_max_degrees", 90.0))
    weighting = str(profile.get("zenith_weighting", "none")).lower()
    if weighting not in ("none", "cosine"):
        raise ValueError("zenith_weighting must be 'none' or 'cosine'")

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

    source_index = np.flatnonzero(valid)
    source_lat = np.asarray(latitude).reshape(-1)[source_index]
    source_lon = np.asarray(longitude).reshape(-1)[source_index]
    source_zenith = np.asarray(zenith).reshape(-1)[source_index]

    row = np.floor((lat_start + half_step - source_lat) / step).astype(np.int64)
    col = np.floor((source_lon - (lon_start - half_step)) / step).astype(np.int64)
    inside = (
        (row >= 0)
        & (row < expected_shape[0])
        & (col >= 0)
        & (col < expected_shape[1])
    )
    source_index = source_index[inside]
    target_index = row[inside] * expected_shape[1] + col[inside]
    source_zenith = source_zenith[inside]

    if weighting == "cosine":
        weights = np.cos(np.deg2rad(source_zenith)).astype(np.float64)
    else:
        weights = np.ones(source_index.size, dtype=np.float64)

    return {
        "source_index": source_index,
        "target_index": target_index,
        "weights": weights,
        "target_lat": target_lat,
        "target_lon": target_lon,
        "target_shape": expected_shape,
        "zenith_max_degrees": zenith_max,
        "zenith_weighting": weighting,
    }


def read_quality_flags(file_obj, node_path):
    try:
        values = np.asarray(file_obj.get_node(node_path).read()).reshape(-1)
    except tables.NoSuchNodeError:
        return None
    if values.dtype.itemsize > 1:
        swapped = values.byteswap()
        if np.count_nonzero(swapped) < np.count_nonzero(values):
            values = swapped
    return values


def validate_quality_flags(file_obj, path, profile):
    if not bool(profile.get("require_zero_quality_flags", True)):
        return

    data_quality = int(
        numeric_attr(
            file_obj.root._v_attrs,
            "Data Quality",
            valid_range=(0, 255),
        )[0]
    )
    if data_quality != 0:
        raise ValueError(
            f"{path}: root Data Quality is {data_quality}, expected 0"
        )

    for quality_path in (
        "/QA/NavQualityFlag",
        "/QA/CalQualityFlag",
        "/QA/L1QualityFlag",
    ):
        flags = read_quality_flags(file_obj, quality_path)
        if flags is None:
            continue
        if flags.size < max(CHANNELS):
            raise ValueError(
                f"{path}: {quality_path} has {flags.size} entries, "
                f"expected at least {max(CHANNELS)}"
            )
        selected = flags[np.asarray(CHANNELS) - 1]
        if np.any(selected != 0):
            raise ValueError(
                f"{path}: non-zero {quality_path} for channels 08-15: "
                f"{selected.tolist()}"
            )


def calibrate_selected_channel(file_obj, channel, source_index):
    data_node = file_obj.get_node(f"/Data/NOMChannel{channel:02d}")
    calibration_node = file_obj.get_node(
        f"/Calibration/CALChannel{channel:02d}"
    )

    dn = np.asarray(data_node.read()).reshape(-1)[source_index]
    calibration = np.asarray(calibration_node.read(), dtype=np.float32)

    dn_fill = int(
        numeric_attr(data_node.attrs, "FillValue", valid_range=(0, 65535))[0]
    )
    dn_range = numeric_attr(
        data_node.attrs,
        "valid_range",
        valid_range=(0, 65535),
    ).astype(np.int64)
    dn_min = max(0, int(dn_range[0]))
    dn_max = min(int(dn_range[-1]), calibration.size - 1)

    valid = (
        (dn != dn_fill)
        & (dn >= dn_min)
        & (dn <= dn_max)
    )
    brightness_temperature = np.full(dn.shape, np.nan, dtype=np.float32)
    brightness_temperature[valid] = calibration[dn[valid].astype(np.int64)]

    cal_range = numeric_attr(
        calibration_node.attrs,
        "valid_range",
        valid_range=(-1000.0, 1000.0),
    ).astype(np.float32)
    cal_fill = float(
        numeric_attr(
            calibration_node.attrs,
            "FillValue",
            valid_range=(-1.0e6, 1.0e6),
        )[0]
    )
    valid &= (
        np.isfinite(brightness_temperature)
        & (brightness_temperature != cal_fill)
        & (brightness_temperature >= float(cal_range[0]))
        & (brightness_temperature <= float(cal_range[-1]))
    )
    brightness_temperature[~valid] = np.nan
    return brightness_temperature


def aggregate_superobservation(values, index, minimum_observations):
    finite = np.isfinite(values)
    target_index = index["target_index"][finite]
    weights = index["weights"][finite]
    weighted_values = values[finite].astype(np.float64) * weights
    size = int(np.prod(index["target_shape"]))

    count = np.bincount(target_index, minlength=size)
    weight_sum = np.bincount(target_index, weights=weights, minlength=size)
    value_sum = np.bincount(
        target_index,
        weights=weighted_values,
        minlength=size,
    )

    output = np.full(size, np.nan, dtype=np.float32)
    usable = (count >= minimum_observations) & (weight_sum > 0.0)
    output[usable] = (value_sum[usable] / weight_sum[usable]).astype(np.float32)
    return output.reshape(index["target_shape"]), count.reshape(
        index["target_shape"]
    )


def process_fdi(path, profile, index):
    minimum_observations = int(profile.get("minimum_observations", 1))

    with tables.open_file(path, mode="r") as file_obj:
        timestamp = validate_fdi(file_obj, path, profile)
        validate_quality_flags(file_obj, path, profile)

        data_vars = {}
        counts = []
        for channel in CHANNELS:
            values = calibrate_selected_channel(
                file_obj,
                channel,
                index["source_index"],
            )
            superobservation, count = aggregate_superobservation(
                values,
                index,
                minimum_observations,
            )
            data_vars[f"agri_ch{channel:02d}"] = (
                ("lat", "lon"),
                superobservation,
                {
                    "long_name": (
                        f"FY-4B AGRI channel {channel:02d} brightness temperature"
                    ),
                    "units": "K",
                },
            )
            counts.append(count)

    dataset = xr.Dataset(
        data_vars=data_vars,
        coords={
            "lat": index["target_lat"],
            "lon": index["target_lon"],
            "time": np.datetime64(timestamp, "ns"),
        },
        attrs={
            "description": "FY-4B AGRI East China super-observations",
            "source_fdi": str(Path(path).resolve()),
            "time_standard": "UTC",
            "satellite": "FY-4B",
            "instrument": "AGRI",
            "satellite_coverage": "DISK",
            "satellite_nominal_longitude": float(profile["nominal_longitude"]),
            "satellite_longitude_tag": str(profile["filename_longitude_tag"]),
            "satellite_geometry_profile": str(profile["profile_name"]),
            "spatial_resolution_source": str(
                profile.get("spatial_resolution", "4000M")
            ),
            "target_resolution_degrees": float(
                profile["target_grid"]["step_degrees"]
            ),
            "satellite_zenith_max_degrees": index["zenith_max_degrees"],
            "satellite_zenith_weighting": index["zenith_weighting"],
            "minimum_observations_per_cell": minimum_observations,
            "superobservation_method": (
                "weighted mean of valid source pixels within each target cell"
            ),
            "valid_count_min": int(np.min(np.stack(counts))),
            "valid_count_max": int(np.max(np.stack(counts))),
        },
    )
    return timestamp, dataset


def discover_files(input_dir, sample_glob, hours, minute):
    files_by_time = {}
    duplicates = {}
    for path in sorted(Path(input_dir).rglob(sample_glob)):
        if not path.is_file():
            continue
        _, timestamp, _ = parse_fdi_filename(path)
        if timestamp.hour not in hours or timestamp.minute != minute:
            continue
        if timestamp in files_by_time:
            duplicates.setdefault(timestamp, [files_by_time[timestamp]]).append(path)
            continue
        files_by_time[timestamp] = path
    return files_by_time, duplicates


def write_csv(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_reports(output_dir, manifest, missing_times, summary):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_fields = (
        "satellite_time_utc",
        "input_file",
        "output_file",
        "status",
        "message",
    )
    write_csv(
        output_dir / "preprocess_manifest.csv",
        manifest_fields,
        manifest,
    )
    write_csv(
        output_dir / "missing_satellite_times.csv",
        ("satellite_time_utc", "expected_filename"),
        [
            {
                "satellite_time_utc": timestamp.strftime("%Y-%m-%d_%H"),
                "expected_filename": timestamp.strftime("%Y-%m-%d_%H.nc"),
            }
            for timestamp in missing_times
        ],
    )
    with (output_dir / "preprocess_summary.json").open(
        "w",
        encoding="utf-8",
    ) as file_obj:
        json.dump(summary, file_obj, ensure_ascii=False, indent=2)


def manifest_row(timestamp, input_path, output_path, status, message=""):
    return {
        "satellite_time_utc": timestamp.strftime("%Y-%m-%d_%H"),
        "input_file": str(input_path) if input_path else "",
        "output_file": str(output_path) if output_path else "",
        "status": status,
        "message": str(message),
    }


def validate_file_without_calibration(path, profile):
    with tables.open_file(path, mode="r") as file_obj:
        timestamp = validate_fdi(file_obj, path, profile)
        validate_quality_flags(file_obj, path, profile)
    return timestamp


def write_dataset(dataset, output_path, engine):
    dataset.to_netcdf(Path(output_path), engine=engine, mode="w")


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
    profile = load_runtime_profile(args)

    latitude, longitude, zenith = load_geometry(profile)
    index = build_superobservation_index(
        latitude,
        longitude,
        zenith,
        profile,
    )
    logging.info(
        "Geometry profile %s maps %s source pixels to target shape %s",
        args.geometry_profile,
        index["source_index"].size,
        index["target_shape"],
    )

    expected_times = load_expected_times(args)
    files_by_time, duplicates = discover_files(
        args.input_dir,
        args.sample_glob,
        args.hours,
        args.minute,
    )
    if duplicates:
        examples = "; ".join(
            f"{timestamp:%Y-%m-%d_%H}: "
            + ", ".join(str(path) for path in paths)
            for timestamp, paths in list(sorted(duplicates.items()))[:5]
        )
        raise ValueError(
            f"Found duplicate HDF files for {len(duplicates)} timestamps. "
            f"Resolve duplicates before processing. Examples: {examples}"
        )

    if expected_times is None:
        selected_times = sorted(files_by_time)
        missing_times = []
        extra_times = []
    else:
        expected_set = set(expected_times)
        selected_times = [
            timestamp for timestamp in expected_times if timestamp in files_by_time
        ]
        missing_times = [
            timestamp for timestamp in expected_times if timestamp not in files_by_time
        ]
        extra_times = sorted(set(files_by_time) - expected_set)

    if missing_times:
        logging.warning(
            "Missing %s expected satellite times. They will be %s.",
            len(missing_times),
            "reported and skipped"
            if args.missing_policy == "skip"
            else "treated as an error",
        )
        for timestamp in missing_times[:20]:
            logging.warning("Missing satellite time: %s UTC", timestamp)
        if len(missing_times) > 20:
            logging.warning(
                "... and %s additional missing times",
                len(missing_times) - 20,
            )
        if args.missing_policy == "error":
            raise FileNotFoundError(
                f"Missing {len(missing_times)} expected FY-4B HDF files"
            )

    if args.limit > 0:
        selected_times = selected_times[: args.limit]
    if not selected_times:
        raise FileNotFoundError(
            f"No matching FDI files found under {args.input_dir}"
        )

    output_dir = Path(args.output_dir)
    if not args.dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)

    manifest = [
        manifest_row(timestamp, "", "", "missing", "source HDF not found")
        for timestamp in missing_times
    ]
    status_counts = {
        "written": 0,
        "existing": 0,
        "validated": 0,
        "failed": 0,
        "missing": len(missing_times),
    }

    for timestamp in selected_times:
        path = files_by_time[timestamp]
        output_path = output_dir / f"{timestamp:%Y-%m-%d_%H}.nc"
        if output_path.exists() and not args.overwrite:
            logging.info("Skipping existing %s", output_path)
            status_counts["existing"] += 1
            manifest.append(
                manifest_row(
                    timestamp,
                    path,
                    output_path,
                    "existing",
                    "output already exists",
                )
            )
            continue

        logging.info("Processing %s", path)
        try:
            if args.dry_run:
                validated_timestamp = validate_file_without_calibration(
                    path,
                    profile,
                )
                if validated_timestamp != timestamp:
                    raise ValueError(
                        f"Discovered timestamp {timestamp} does not match "
                        f"validated timestamp {validated_timestamp}"
                    )
                status_counts["validated"] += 1
                manifest.append(
                    manifest_row(
                        timestamp,
                        path,
                        output_path,
                        "validated",
                    )
                )
                continue

            processed_timestamp, dataset = process_fdi(path, profile, index)
            try:
                if processed_timestamp != timestamp:
                    raise ValueError(
                        f"Discovered timestamp {timestamp} does not match "
                        f"processed timestamp {processed_timestamp}"
                    )
                write_dataset(
                    dataset,
                    output_path,
                    args.output_engine,
                )
            finally:
                dataset.close()
            status_counts["written"] += 1
            manifest.append(
                manifest_row(timestamp, path, output_path, "written")
            )
            logging.info("Wrote %s", output_path)
        except Exception as exc:
            status_counts["failed"] += 1
            manifest.append(
                manifest_row(timestamp, path, output_path, "failed", exc)
            )
            logging.exception("Failed to process %s", path)
            if args.failure_policy == "error":
                if not args.dry_run:
                    summary = {
                        "geometry_profile": args.geometry_profile,
                        "input_dir": str(Path(args.input_dir).resolve()),
                        "output_dir": str(output_dir.resolve()),
                        "expected_times": (
                            len(expected_times) if expected_times is not None else None
                        ),
                        "discovered_times": len(files_by_time),
                        "selected_times": len(selected_times),
                        "extra_discovered_times": len(extra_times),
                        "status_counts": status_counts,
                    }
                    write_reports(output_dir, manifest, missing_times, summary)
                raise

    summary = {
        "geometry_profile": args.geometry_profile,
        "input_dir": str(Path(args.input_dir).resolve()),
        "output_dir": str(output_dir.resolve()),
        "expected_times_csv": (
            str(Path(args.expected_times_csv).resolve())
            if args.expected_times_csv
            else ""
        ),
        "expected_times": (
            len(expected_times) if expected_times is not None else None
        ),
        "discovered_times": len(files_by_time),
        "selected_times": len(selected_times),
        "extra_discovered_times": len(extra_times),
        "status_counts": status_counts,
    }
    if not args.dry_run:
        write_reports(output_dir, manifest, missing_times, summary)
        logging.info(
            "Reports: %s, %s, %s",
            output_dir / "preprocess_manifest.csv",
            output_dir / "missing_satellite_times.csv",
            output_dir / "preprocess_summary.json",
        )

    logging.info("Summary: %s", summary)
    logging.info("Done.")


if __name__ == "__main__":
    main()
