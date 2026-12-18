import argparse
import datetime as dt
import re
import sys
from pathlib import Path

import numpy as np
import tables


SOURCE_SHAPE = (2748, 2748)

def parse_args(argv=None):
    # Portable release: input and output paths must be supplied explicitly.
    parser = argparse.ArgumentParser(
        description=(
            "Extract FY-4B AGRI NOMSatelliteZenith from a GEO HDF file and "
            "save the preprocessing-compatible NPZ lookup table."
        )
    )
    parser.add_argument("--geo_hdf", required=True)
    parser.add_argument("--output_npz", required=True)
    parser.add_argument("--nominal_longitude", type=float, required=True)
    parser.add_argument("--longitude_tag", required=True)
    parser.add_argument("--spatial_resolution", default="4000M")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args(argv)


def attr_scalar(attrs, name):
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
    value = attr_scalar(attrs, name)
    if isinstance(value, bytes):
        return value.decode("ascii").rstrip("\x00")
    return str(value)


def parse_geo_filename(path):
    name = Path(path).name
    longitude_match = re.search(r"_DISK_(\d{4})E_", name)
    timestamp_match = re.search(r"_NOM_(20\d{12})_", name)
    resolution_match = re.search(r"_(\d{4}M)_V\d+", name)
    if not longitude_match or not timestamp_match or not resolution_match:
        raise ValueError(f"Unsupported FY-4B AGRI GEO filename: {name}")

    longitude_tag = longitude_match.group(1) + "E"
    timestamp = dt.datetime.strptime(timestamp_match.group(1), "%Y%m%d%H%M%S")
    return longitude_tag, timestamp, resolution_match.group(1)


def validate_geo(file_obj, path, args):
    longitude_tag, timestamp, resolution = parse_geo_filename(path)
    errors = []
    if longitude_tag != args.longitude_tag:
        errors.append(f"filename longitude {longitude_tag} != {args.longitude_tag}")
    if resolution != args.spatial_resolution:
        errors.append(f"resolution {resolution} != {args.spatial_resolution}")

    attrs = file_obj.root._v_attrs
    satellite = string_attr(attrs, "Satellite Name")
    instrument = string_attr(attrs, "Sensor Name")
    coverage = string_attr(attrs, "OBIType")
    center_lon = float(
        numeric_attr(
            attrs,
            "NOMCenterLon",
            expected=args.nominal_longitude,
        )[0]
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
    if not np.isclose(center_lon, args.nominal_longitude, atol=0.05):
        errors.append(f"NOMCenterLon {center_lon} != {args.nominal_longitude}")
    if (reg_length, reg_width) != SOURCE_SHAPE:
        errors.append(
            f"registered shape {(reg_length, reg_width)} != {SOURCE_SHAPE}"
        )

    node = file_obj.get_node("/Navigation/NOMSatelliteZenith")
    if tuple(node.shape) != SOURCE_SHAPE:
        errors.append(
            f"NOMSatelliteZenith shape {node.shape} != {SOURCE_SHAPE}"
        )

    if errors:
        raise ValueError(f"{path}: " + "; ".join(errors))
    return timestamp


def extract_satellite_zenith(path, args):
    with tables.open_file(path, mode="r") as file_obj:
        timestamp = validate_geo(file_obj, path, args)
        node = file_obj.get_node("/Navigation/NOMSatelliteZenith")
        satellite_zenith = np.asarray(node.read(), dtype=np.float32)

    valid_mask = (
        np.isfinite(satellite_zenith)
        & (satellite_zenith >= 0.0)
        & (satellite_zenith <= 180.0)
    )
    fill_values = satellite_zenith[~valid_mask]
    fill_value_source = (
        float(fill_values.reshape(-1)[0]) if fill_values.size else np.nan
    )
    satellite_zenith = satellite_zenith.copy()
    satellite_zenith[~valid_mask] = np.nan

    return timestamp, satellite_zenith, valid_mask, fill_value_source


def main():
    args = parse_args()
    geo_hdf = Path(args.geo_hdf)
    output_npz = Path(args.output_npz)

    if not geo_hdf.is_file():
        raise FileNotFoundError(f"GEO HDF not found: {geo_hdf}")
    if output_npz.exists() and not args.overwrite and not args.dry_run:
        raise FileExistsError(
            f"Output already exists: {output_npz}. Use --overwrite to replace it."
        )

    timestamp, satellite_zenith, valid_mask, fill_value_source = (
        extract_satellite_zenith(geo_hdf, args)
    )

    finite = np.isfinite(satellite_zenith)
    print(f"Input GEO: {geo_hdf}")
    print(f"Output NPZ: {output_npz}")
    print(f"source_time_utc: {timestamp:%Y-%m-%d_%H:%M:%S}")
    print(f"shape: {satellite_zenith.shape}")
    print(f"valid_ratio: {float(finite.mean()):.12f}")
    print(
        "satellite_zenith_min_max: "
        f"{float(np.nanmin(satellite_zenith)):.6f}, "
        f"{float(np.nanmax(satellite_zenith)):.6f}"
    )
    print(f"fill_value_source: {fill_value_source}")

    if args.dry_run:
        print("dry_run=True; not writing output.")
        return

    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_npz,
        satellite_zenith=satellite_zenith.astype(np.float32),
        valid_mask=valid_mask.astype(np.bool_),
        units=np.asarray("degree", dtype="U16"),
        fill_value_source=np.asarray(fill_value_source, dtype=np.float32),
        satellite=np.asarray("FY-4B", dtype="U16"),
        instrument=np.asarray("AGRI", dtype="U16"),
        coverage=np.asarray("DISK", dtype="U16"),
        nominal_longitude=np.asarray(args.nominal_longitude, dtype=np.float32),
        spatial_resolution=np.asarray(args.spatial_resolution, dtype="U16"),
        geometry=np.asarray("NOM", dtype="U16"),
        source_dataset=np.asarray(str(geo_hdf.resolve()), dtype="U512"),
        source_time_utc=np.asarray(timestamp.strftime("%Y-%m-%d_%H:%M:%S")),
    )
    print(f"Wrote {output_npz}")


if __name__ == "__main__":
    main()
