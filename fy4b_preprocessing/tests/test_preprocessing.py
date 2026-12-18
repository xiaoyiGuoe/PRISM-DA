"""Synthetic-only checks; no FY-4B product or derived observation is distributed."""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import tables
import xarray as xr

from fy4b_preprocessing import extract_fy4b_satellite_zenith_lut as geo
from fy4b_preprocessing import preprocess_fy4b_agri as coarse
from fy4b_preprocessing import preprocess_fy4b_agri_highres_local as native


SHAPE = (2, 4)
STAMP = "2099-01-01_00"


def filename(orbit, product):
    # Invented time and arrays solely for testing the filename/HDF contract.
    return f"FY4B-_AGRI--_N_DISK_{orbit}_L1-_{product}-_MULT_NOM_20990101000000_20990101001459_4000M_V0001.HDF"


def attributes(hdf, nominal_longitude):
    values = {
        "Satellite Name": "FY-4B",
        "Sensor Name": "AGRI",
        "OBIType": "DISK",
        "NOMCenterLon": np.float32(nominal_longitude),
        "RegLength": np.int32(SHAPE[0]),
        "RegWidth": np.int32(SHAPE[1]),
        "Data Quality": np.uint8(0),
    }
    for key, value in values.items():
        hdf.root._v_attrs[key] = value


def write_geo(path, nominal_longitude):
    with tables.open_file(path, mode="w") as hdf:
        attributes(hdf, nominal_longitude)
        navigation = hdf.create_group("/", "Navigation")
        hdf.create_array(
            navigation, "NOMSatelliteZenith",
            np.array([[30, 30, 80, 81], [30, 30, 30, 999]], dtype=np.float32),
        )


def write_fdi(path, nominal_longitude):
    with tables.open_file(path, mode="w") as hdf:
        attributes(hdf, nominal_longitude)
        data = hdf.create_group("/", "Data")
        calibration = hdf.create_group("/", "Calibration")
        qa = hdf.create_group("/", "QA")
        for key in ("NavQualityFlag", "CalQualityFlag", "L1QualityFlag"):
            hdf.create_array(qa, key, np.zeros(16, dtype=np.uint8))
        for channel in range(8, 16):
            values = hdf.create_array(
                data, f"NOMChannel{channel:02d}",
                np.array([[0, 1, 2, 3], [65535, 4, 5, 0]], dtype=np.uint16),
            )
            values.attrs["FillValue"] = np.uint16(65535)
            values.attrs["valid_range"] = np.array([0, 5], dtype=np.uint8)
            lookup = hdf.create_array(
                calibration, f"CALChannel{channel:02d}",
                np.array([220, 240, 260, 280, np.nan, -9999], dtype=np.float32),
            )
            # Emulate the provider attribute-byte interpretation handled by
            # the original PyTables reader. Every numeric value is artificial.
            lookup.attrs["valid_range"] = np.array([180, 300], dtype=np.float32).byteswap()
            lookup.attrs["FillValue"] = np.array([-9999], dtype=np.float32).byteswap()


def run_main(module, args):
    with patch.object(sys, "argv", [module.__file__, *map(str, args)]):
        with contextlib.redirect_stdout(io.StringIO()):
            module.main()


class FY4BPreprocessTests(unittest.TestCase):
    def test_synthetic_end_to_end_for_both_orbits(self):
        for orbit, longitude in (("1050E", 105.0), ("1330E", 133.0)):
            with self.subTest(orbit=orbit), tempfile.TemporaryDirectory(prefix="fy4b_synthetic_") as tmp:
                root = Path(tmp)
                raw = root / "raw"
                raw.mkdir()
                fdi = raw / filename(orbit, "FDI")
                geo_hdf = root / filename(orbit, "GEO")
                write_geo(geo_hdf, longitude)
                write_fdi(fdi, longitude)
                latlon = np.array([
                    [[50.0, 100.0], [50.0, 100.05], [50.0, 100.25], [50.0, 100.50]],
                    [[49.75, 100.0], [49.75, 100.0], [49.75, 100.25], [0.0, 100.0]],
                ], dtype="<f8")
                lut = root / "synthetic_latlon.raw"
                latlon.tofile(lut)
                zenith = root / "synthetic_zenith.npz"

                with patch.object(geo, "SOURCE_SHAPE", SHAPE), patch.object(
                    native, "SOURCE_SHAPE", SHAPE
                ), patch.object(coarse, "SOURCE_SHAPE", SHAPE):
                    run_main(geo, [
                        "--geo_hdf", geo_hdf, "--output_npz", zenith,
                        "--nominal_longitude", longitude, "--longitude_tag", orbit,
                    ])
                    with np.load(zenith, allow_pickle=False) as values:
                        self.assertEqual(values["satellite_zenith"].shape, SHAPE)
                        self.assertTrue(np.isnan(values["satellite_zenith"][1, 3]))
                        self.assertFalse(values["valid_mask"][1, 3])

                    native_root = root / "native"
                    run_main(native, [
                        "--input-dir", raw, "--output-root", native_root,
                        "--orbit", orbit, "--nominal-longitude", longitude,
                        "--geolocation-lut", lut, "--satellite-zenith-lut", zenith,
                        "--start-time", STAMP, "--end-time", "2099-01-01_06",
                        "--storage-dtype", "float32", "--workers", 1,
                    ])
                    mapping_path = native_root / orbit / "geometry/local_pixel_mapping.npz"
                    sample_path = native_root / orbit / "samples/2099/01" / f"{STAMP}.npz"
                    with np.load(mapping_path, allow_pickle=False) as mapping:
                        np.testing.assert_array_equal(mapping["source_index"], [0, 1, 2, 4, 5, 6])
                        np.testing.assert_array_equal(mapping["target_index"], [0, 0, 1, 160, 160, 161])
                        np.testing.assert_array_equal(mapping["cell_slot_index"][0, :2], [0, 1])
                    with np.load(sample_path, allow_pickle=False) as sample:
                        self.assertEqual(sample["brightness_temperature"].dtype, np.float32)
                        np.testing.assert_array_equal(
                            sample["brightness_temperature"],
                            np.tile(np.array([220, 240, 260, 0, 0, 0], np.float32), (8, 1)),
                        )
                        np.testing.assert_array_equal(
                            sample["valid_mask"], np.tile([1, 1, 1, 0, 0, 0], (8, 1)),
                        )
                        self.assertEqual(sample["geometry_sha256"].item(), native.sha256_file(mapping_path))
                        self.assertEqual(sample["orbit"].item(), orbit)

                    # JSON is also valid YAML; only temporary synthetic paths
                    # and source dimensions are substituted for this test.
                    profile = coarse.load_profile(
                        Path(coarse.__file__).parent / "config/fy4b_geometry.yaml",
                        f"FY4B_{orbit}",
                    )
                    profile["source_shape"] = list(SHAPE)
                    profile["geolocation_lut"] = str(lut)
                    profile["satellite_zenith_lut"] = str(zenith)
                    config = root / "synthetic_profile.yaml"
                    config.write_text(json.dumps({"profiles": {"test": profile}}), encoding="utf-8")
                    coarse_root = root / "coarse"
                    run_main(coarse, [
                        "--input_dir", raw, "--output_dir", coarse_root,
                        "--geometry_config", config, "--geometry_profile", "test",
                        "--start_time", STAMP, "--end_time", "2099-01-01_06",
                        "--failure_policy", "error", "--missing_policy", "error",
                    ])
                    nc_files = list(coarse_root.rglob("*.nc"))
                    self.assertEqual(len(nc_files), 1)
                    with xr.open_dataset(nc_files[0]) as result:
                        expected = np.full((160, 160), np.nan, dtype=np.float32)
                        expected[0, 0] = 230.0
                        expected[0, 1] = 260.0
                        for channel in range(8, 16):
                            np.testing.assert_array_equal(
                                result[f"agri_ch{channel:02d}"].values, expected
                            )
                        self.assertEqual(result.attrs["satellite_nominal_longitude"], longitude)

                    with tables.open_file(fdi, mode="a") as hdf:
                        hdf.get_node("/QA/NavQualityFlag")[7] = 1
                    with tables.open_file(fdi, mode="r") as hdf:
                        with self.assertRaises(ValueError):
                            native.validate_quality_flags(hdf, fdi)
                        with self.assertRaises(ValueError):
                            coarse.validate_quality_flags(hdf, fdi, profile)

    def test_expected_time_selection_is_end_exclusive(self):
        times = coarse.generate_expected_times(STAMP, "2099-01-02_00", 6)
        self.assertEqual([x.hour for x in times], [0, 6, 12, 18])
        self.assertEqual(native.parse_fdi_filename(Path(filename("1050E", "FDI")))[0], "1050E")


if __name__ == "__main__":
    unittest.main()
