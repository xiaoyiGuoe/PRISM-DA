# Model and dataset assets

The root source-code license does not grant rights to checkpoint tensors, normalization files, pixel mappings, terrain, or demonstration inputs. This candidate bundle was prepared for local validation. Obtain and document the relevant permissions or applicable terms before hosting it or distributing it to anyone else. This notice is not an independent grant of a license.

| Asset | Origin and attribution |
| :-- | :-- |
| Project model tensor export | Final trained northern v6 (OADAF) model. This export contains tensors needed for inference, not optimizer state or standalone upstream pretraining checkpoints. Confirm that the project and any upstream weight terms permit the intended distribution. |
| Model-variable observation inputs | Modified [Copernicus Climate Change Service ERA5 pressure-level](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-pressure-levels) and [single-level](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels) data, valid in 2025. The prepared inputs are regional, perturbed and normalized; they are not the original ERA5 files or a verification target set. Include [the provider's attribution](https://confluence.ecmwf.int/pages/viewpage.action?pageId=242075393) and the applicable terms when publishing. |
| Forecast background | Regional 24-hour forecasts from the project's FourCastNet configuration. Describe them as model outputs, separate from ERA5 observations. Confirm input and upstream model asset terms. |
| FY-4B/AGRI inputs and mapping | National Satellite Meteorological Center, China Meteorological Administration · [FY-4B product catalogue](https://data.nsmc.org.cn/DataPortal/cn/code/FY4B.html). Includes selected native infrared pixels, validity masks and static grid mappings as required by the model. Cropping or normalizing the values is not proof of a redistribution right. Confirm the conditions for the specific FY-4B products and the derived data with [the data provider](https://data.nsmc.org.cn/DataPortal/cn/support/faq.html). |
| Terrain and other static inputs | Local terrain and normalization assets used by the north configuration. Verify and record geographic-data attribution and terms before publishing. |

The only physically time-varying samples in the demo are the selected inputs for September 2025. No verification labels, evaluation results, or training examples are included.
