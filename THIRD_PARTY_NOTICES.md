# Third-party notices

The root [LICENSE](LICENSE) covers the original PRISM-DA inference code and documentation. This release retains upstream terms for reused material; it does not relicense third-party work. The `_core` modules have been extracted and adapted for standalone single-step inference. Changes include relative imports, construction from the final tensor-only checkpoint, and removal of training and evaluation entry points.

| Component | Source and applicable notice |
| :-- | :-- |
| 4DVarFormer candidate solver | [wuxinwang1997/4DVarFormer](https://github.com/wuxinwang1997/4DVarFormer) · [Apache-2.0](licenses/4DVarFormer-Apache-2.0.txt) · adapted in `georime_da/_core/fdvarformer.py` and the regional forecast integration |
| ADAF-C2 candidate backbone | Adapted from [Microsoft/ADAF](https://github.com/microsoft/ADAF) · [MIT](licenses/ADAF-MIT.txt) · `georime_da/_core/adaf_backbone.py` |
| FourCastNet / AFNO component | [NVlabs/FourCastNet](https://github.com/NVlabs/FourCastNet) · [upstream BSD-3-Clause notice](licenses/FourCastNet-BSD-3-Clause.txt). The inherited header in `georime_da/_core/afnonet.py` also cites [NVlabs/AFNO-transformer](https://github.com/NVlabs/AFNO-transformer), whose [repository license](https://github.com/NVlabs/AFNO-transformer/blob/master/LICENSE) is CC BY-NC-SA 4.0. Confirm the exact source and terms of the retained implementation before external distribution; the root Apache license does not resolve this. |
| FY-4B preprocessing | `fy4b_preprocessing/` contains the project-native pixel preprocessor and the original GEO and coarse-mean preprocessing utilities from the ADAF-based preprocessing project. The existing [ADAF MIT notice](licenses/ADAF-MIT.txt) is retained for the reused code. NumPy, PyTables, xarray, SciPy and ruamel.yaml are external dependencies. No provider data or lookup tables are distributed with these utilities. |

PyTorch, torchvision, NumPy, timm and einops are installed separately and are not bundled. For model weights, normalization and input data, see [ASSET_TERMS.md](ASSET_TERMS.md).
