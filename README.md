# PRISM-DA · Single-step inference

**A regional atmospheric analysis from one background and one observation window.**

`Northern domain` · `0.25° grid` · `24 state variables` · `September 2025 demo`

![Single-step design: the 24-hour forecast background, ERA5-derived model-variable observations, and FY-4B native pixels enter the frozen v6 PRISM-DA system, which returns one 24-channel analysis.](docs/prism-da-single-step.png)

[Quick start](#quick-start) · [Output format](#output-format) · [Demo inputs](#demo-inputs) · [Licensing](#licensing) · [Vector diagram](docs/single-step.svg)

## What this release does

PRISM-DA combines two candidate analysis increments with a learned, observation-aware correction. The supplied weights come from the final **northern-region v6** OADAF checkpoint. The command takes a prepared observation window and a background valid at the requested time, and writes **one analysis field**. This is a retrospective assimilation demo with the original observation windows, not a real-time forecast at the cutoff time.

The release does not contain a trainer, scoring code, ERA5 verification targets, or scripts for cycling and longer forecasts. The example month was selected after examining held-out results: use it to try the interface, not as an independent benchmark.

## Quick start

**1. Set up Python.** Use an isolated environment and install matching builds of PyTorch and torchvision using the [PyTorch install instructions](https://pytorch.org/get-started/locally/). The locally checked combination was Python 3.9.23, PyTorch 2.7.0 and torchvision 0.22.0 (CUDA 12.8 wheels). Then, from this repository:

```bash
python -m pip install -r requirements.txt
```

To install that framework combination, use the matching CUDA or CPU command for 2.7.0 in the [PyTorch version archive](https://pytorch.org/get-started/previous-versions/#v270).

**2. Get the matching assets.** When the matching [release](../../releases) is available, download the two archives and `SHA256SUMS`. They are separate from the Git checkout. Do not substitute the training checkpoint.

The Python entry point (`georime_da`) and the asset filenames retain their existing identifiers so that the tested commands and checksums remain valid.

| Release asset | Purpose |
| :-- | :-- |
| `georime-da-north-v6-inference-weights.tar` | Tensor-only model, build configuration, normalization and static satellite grid mappings |
| `georime-da-demo-2025-09-part01.tar` | A single month's prepared, normalized inputs and masks |
| `SHA256SUMS` | Integrity check for both archives |

In Linux or Git Bash, put these three files at the checkout root, check and extract them:

```bash
sha256sum -c SHA256SUMS
mkdir -p runtime
tar -xf georime-da-north-v6-inference-weights.tar -C runtime
tar -xf georime-da-demo-2025-09-part01.tar -C runtime
```

**3. Run an analysis.** List the valid UTC times, then choose one. The two commands below also work in PowerShell. If no compatible accelerator is available, try `--device cpu`; it may take substantially longer.

```bash
python -m georime_da --demo runtime/demo/2025-09 --list-times
python -m georime_da --demo runtime/demo/2025-09 --weights runtime/weights --time 2025-09-19_00 --device cuda --output outputs/analysis_2025-09-19_00.npz
```

The interface uses FP32 and a single sample at a time. It does not download files, read a target field, or compute a score. Choose a fresh output filename for each run.

## Output format

`analysis` is a `float32` NumPy array of shape **(24, 160, 160)** in the original physical units, ordered as variable × latitude × longitude. Each cell is a scalar. The latitude runs north to south from 50.00°N to 10.25°N, and longitude from 100.00°E to 139.75°E. The variable order, corresponding units, coordinates and UTC time are stored in the same file.

```python
import numpy as np

with np.load("outputs/analysis_2025-09-19_00.npz", allow_pickle=False) as result:
    print(result["analysis"].shape)   # (24, 160, 160)
    print(result["variables"])        # e.g. t@850 = temperature at 850 hPa
    print(result["units"])
```

## Demo inputs

The bundle contains **112** eligible analysis times, from September 1 06:00 through September 30 00:00 UTC. The selected observation frames are all from September 2025. Within the archive, cases can reuse the same underlying observation frame.

| Input at analysis time `t` | Time offsets | Data |
| :-- | :-- | :-- |
| Forecast background | 0 h | 24-hour regional FourCastNet forecast, valid at `t` |
| Model-variable observations | 0, +6, +12, +18 h | 10 ERA5-derived, originally perturbed variables and validity masks |
| Satellite observations | −6, 0, +6, +12 h | FY-4B/AGRI channels 8–15, native pixels at 105.0°E and validity masks |
| Static topography and grid mappings | — | Terrain input and the mappings expected by the frozen model |

The 133.0°E mapping is a static model asset, not another month or a second set of time-varying satellite observations. No new noise was added in preparing this demo.

## Licensing

[Apache License 2.0](LICENSE) applies to the project-owned inference code. [Third-party notices](THIRD_PARTY_NOTICES.md) identify upstream source and terms. The checkpoint, normalization, terrain and demo inputs do **not** inherit the code license; see [asset terms](ASSET_TERMS.md).
