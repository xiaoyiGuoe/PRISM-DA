# FY-4B/AGRI preprocessing

This source-only package contains the satellite preprocessing used for the
regional assimilation system and the coarse-grid satellite baseline. It does
not provide the FY-4B observations, provider-supplied geolocation tables or
satellite-derived arrays. Obtain the required files independently under the
applicable terms of the [National Satellite Meteorological Center (NSMC)](https://data.nsmc.org.cn/DataPortal/cn/code/FY4B.html).

There are three entry points:

| Script | Result |
| :-- | :-- |
| `extract_fy4b_satellite_zenith_lut.py` | Extract the satellite-zenith angles and validity mask from an authorized GEO HDF |
| `preprocess_fy4b_agri_highres_local.py` | Calibrate and retain the usable native AGRI infrared pixels, their masks, and the static local-pixel mapping |
| `preprocess_fy4b_agri.py` | Calibrate and average valid source pixels within the target weather cells (the coarse-grid mean-observation path) |

## 1. Inputs and environment

Obtain, for each required nominal longitude (`1050E` or `1330E`):

- FY-4B AGRI full-disk 4000M L1 FDI HDF files with channels 08–15 and their original calibration tables.
- The matching full-disk 4000M latitude/longitude lookup file. The reader expects interleaved little-endian float64 latitude then longitude values on the 2748 × 2748 source grid.
- A matching full-disk 4000M GEO HDF with `/Navigation/NOMSatelliteZenith`, from which the first script can generate the zenith lookup.

Keep the provider filenames and use the correct geometry inputs for each nominal longitude. A file from a different field of view, orbit or resolution is not interchangeable. The original source files and lookup tables are not bundled here.

From the repository root, create an isolated Python 3.12 environment and install:

```bash
python -m pip install -r fy4b_preprocessing/requirements.txt
```

The original algorithms use the existing HDF calibration lookup tables, handle the original numeric-attribute byte interpretation, and validate metadata and available quality flags. NumPy, PyTables, SciPy, xarray and ruamel.yaml are installed as external dependencies.

## 2. Extract the zenith lookup

These Bash examples assume that the reader sets the following variables to files they have obtained independently. Keep the working data outside the code checkout. In particular, `GEO_HDF` must point to an authentic, orbit-matched provider filename.

```bash
ORBIT=1050E
NOMINAL=105.0
FDI_DIR="/path/to/authorized/FDI-1050E"
GEO_HDF="/path/to/original/provider/GEO-file.HDF"
LATLON="/path/to/authorized/1050E-geolocation.raw"
WORK="/path/to/local/preprocessing-output"
ZENITH="$WORK/$ORBIT-zenith.npz"

python fy4b_preprocessing/extract_fy4b_satellite_zenith_lut.py \
  --geo_hdf "$GEO_HDF" --output_npz "$ZENITH" \
  --nominal_longitude "$NOMINAL" --longitude_tag "$ORBIT"
```

The GEO extraction checks the original FDI/GEO registration contract and
records valid zenith angles in degrees. Do not interpret the raw digital
numbers in FDI data as brightness temperatures.

## 3. Generate the native-pixel inputs

```bash
python fy4b_preprocessing/preprocess_fy4b_agri_highres_local.py \
  --input-dir "$FDI_DIR" --output-root "$WORK/north/highres_local_pixels" \
  --orbit "$ORBIT" --nominal-longitude "$NOMINAL" \
  --geolocation-lut "$LATLON" --satellite-zenith-lut "$ZENITH" \
  --start-time 2025-09-01_00 --end-time 2025-10-01_00 \
  --lat-start 50.0 --lat-end 10.25 \
  --lon-start 100.0 --lon-end 139.75 --grid-step 0.25 \
  --zenith-max-degrees 80 --storage-dtype float32 \
  --compression compressed --workers 1 --hash-outputs
```

The default retained hours are 00, 06, 12 and 18 UTC (minute 00); the end time
is exclusive. The example date range is a processing request, not a list of
available scenes. Actual availability depends on the authorized FDI files.
Run separately for each orbit, setting `ORBIT=1330E`, `NOMINAL=133.0` and the
corresponding FDI directory, GEO HDF, latitude/longitude lookup and zenith file
when processing that orbit. A fresh output root and `--limit 1` are useful for
the first check. Enabling `--hash-outputs` only adds provenance checksums.

For the northern region, the target grid centers are 50.00°N to 10.25°N and
100.00°E to 139.75°E. The code filters invalid geometry and zenith angles above
80°, assigns retained native pixels to the target cell containing the pixel
center, and stores a deterministic cell-local ordering. It does **not** perform
spatial averaging or interpolation. For the southern 160 × 160 grid use
`--lat-start 10.0 --lat-end -29.75` with a separate output root.

Outputs are written locally as:

- `<orbit>/geometry/local_pixel_mapping.npz` and accompanying JSON: source
  indices, target cell indices, local slot indices, relative positions and
  other geometry metadata.
- `<orbit>/samples/YYYY/MM/YYYY-MM-DD_HH.npz`: calibrated
  `brightness_temperature[8, N]` (kelvin before network normalization) and
  uint8 `valid_mask[8, N]`, channel IDs, timestamp, orbit, and geometry hash.
  Invalid native values are zero-filled **only with their validity mask cleared**.
- Manifest, failure and summary files identify the processed source scenes
  and available samples. Check them before choosing complete observation windows.

`N` is determined by the input geometry and the selected grid, not a
hard-coded satellite-pixel count. These generated files are not included in
the public repository or the software archive.

## 4. Generate coarse-grid mean observations

For the same raw files and geometry, the alternative preprocessing is:

```bash
python fy4b_preprocessing/preprocess_fy4b_agri.py \
  --input_dir "$FDI_DIR" --output_dir "$WORK/north/coarse/$ORBIT" \
  --geometry_config fy4b_preprocessing/config/fy4b_geometry.yaml \
  --geometry_profile "FY4B_$ORBIT" \
  --geolocation_lut "$LATLON" --satellite_zenith_lut "$ZENITH" \
  --start_time 2025-09-01_00 --end_time 2025-10-01_00 \
  --interval_hours 6 --missing_policy skip --failure_policy error
```

The northern profiles use the original numerical settings: no zenith
weighting, zenith limit 80°, zero required quality flags, and a minimum of one
valid source pixel per cell. Thus the stored `agri_ch08`–`agri_ch15` values
are arithmetic means of valid native brightness temperatures on the 0.25°
grid. Cells without sufficient valid pixels remain missing (NaN). For the
southern grid, the additional `FY4B_SOUTH_1050E` and `FY4B_SOUTH_1330E`
profiles express the southern extent with the same processing settings.
An explicit `--expected_times_csv` can be used instead of the time range.
The original default NetCDF engine is SciPy. For a first validation,
`--limit 1 --dry_run` checks the file and geometry without writing a field.

## 5. Reproducibility and boundaries

The native-pixel preprocessor is the original project script. The coarse
mean and GEO extractors retain their original processing functions; only
personal direct-run paths and command-line portability were adjusted.

To reproduce a previously generated satellite sample, use the same revisions
of the FDI HDF, geolocation table and GEO input, the same nominal longitude,
regional grid, valid-time selection, quality criteria and float32 storage.
New or different provider geometries or missing scenes may change the result.
Compare the output arrays, validity masks and mappings. Byte-level archive
identity also depends on the original serialization and provenance metadata.

The code processes satellite observations in physical units. It is not a
replacement for the authorized model-specific normalization, background,
model-variable observation windows and other runtime assets. In particular,
it does not supply the withheld September 2025 demonstration bundle or
enable evaluation or training by itself.

Run the synthetic-only checks from the repository root:

```bash
python -m unittest discover -s fy4b_preprocessing/tests -v
```

The tests generate small artificial HDF and geolocation fixtures in a
temporary directory. They check both orbit identifiers, the original
calibration/masking path, the static cell mapping, the coarse means and
quality-flag rejection. No provider observations are used by the tests.

For code licensing and third-party terms see
[`LICENSE`](../LICENSE) and [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md).
Code availability does not confer a license to the raw or derived satellite
data.
