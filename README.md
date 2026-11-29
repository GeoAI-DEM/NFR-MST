# NFR-MST

**Reliability-Aware Fuzzy Learning for Coastal DEM Correction Using ICESat-2 ATL24 Bathymetry**

## Overview

NFR-MST corrects coastal GEBCO elevations using supervision derived from ICESat-2
ATL24 bathymetric observations. The model learns contextual features from
six-channel terrain patches and predicts the center-cell elevation residual.
For a GEBCO elevation $z_{\mathrm{GEBCO}}$ and an ATL24 reference
$z_{\mathrm{ATL24}}$, the residual convention is
$r = z_{\mathrm{GEBCO}} - z_{\mathrm{ATL24}}$. The corrected elevation is
$z_{\mathrm{corr}} = z_{\mathrm{GEBCO}} - \hat{r}$.

## Highlights

- **Multi-cue supervision reliability.** The neuro-fuzzy module combines mean
  observation confidence, observation count, and within-cell residual variability.
- **Reliability-aware learning.** The full configuration uses a learned scalar to
  weight each sample's residual loss and a learned feature gate to modulate the
  representation before regression.
- **Contextual feature learning.** Swin Transformer blocks encode spatial
  neighborhoods, and Mamba blocks model relationships across the patch tokens.

## Data Sources

| Dataset | Role | DOI |
| --- | --- | --- |
| GEBCO 2026 | 15 arc-second input elevation grid | [10.5285/4f68d5c7-45eb-f999-e063-7086abc036fa](https://doi.org/10.5285/4f68d5c7-45eb-f999-e063-7086abc036fa) |
| ICESat-2 ATL24 Version 1 | Bathymetric observations used in the original experiments | [10.5067/ATLAS/ATL24.001](https://doi.org/10.5067/ATLAS/ATL24.001) |
| NOAA NCEI Coastal Relief Models | Reference data for the US external validation regions | [10.25921/5ZN5-KN44](https://doi.org/10.25921/5ZN5-KN44) |
| AusBathyTopo Bass Strait | Reference data for the Bass Strait external validation region | [10.26186/147043](https://doi.org/10.26186/147043) |

The latest ATL24 release is [Version 3](https://doi.org/10.5067/ATLAS/ATL24.003).
The original experiments used Version 1. Changing a data release can change
the constructed samples and the resulting experiments. Obtain the source
datasets separately from their providers.

## Repository Structure

```text
models/                                      NFR-MST and backbone ablation models
scripts/                                     Preprocessing, patch construction, and reference preparation
train_mamba_swin.py                           Main training entry point
evaluate_test_mamba_swin.py                   Held-out region evaluation
train_backbone_ablation.py                    Backbone ablation training
evaluate_backbone_ablation.py                 Backbone ablation evaluation
train_nonlinear_regression_baseline.py        Nonlinear regression
train_rf_baseline.py                          Random Forest
train_ert_baseline.py                         Extra Trees
train_lightgbm_baseline.py                    LightGBM
extract_gebco_2026new_shallow_minus50_0.py     Shallow-band extraction
correct_global_coastal_mamba_swin.py          Tiled raster inference
requirements.txt                             Core Python dependencies
mamba-main/                                  Vendored Mamba source and license
Swin-Transformer-main/                       Vendored Swin Transformer source and license
```

## Installation

The reference environment uses Linux, Python 3.10, PyTorch 2.5.1 with CUDA 12.1,
and timm 0.9.16. Use a CUDA-capable NVIDIA GPU and a compatible CUDA toolkit
with `nvcc` to build the vendored selective-scan extension. Run commands from
the repository root in the active environment.

```sh
python -m pip install setuptools wheel packaging ninja
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
MAMBA_FORCE_BUILD=TRUE python -m pip install ./mamba-main --no-build-isolation --no-deps
```

The model imports Mamba v1 directly. The installation command skips dependencies
declared upstream for newer Mamba variants. Install compatible GDAL Python
bindings (`osgeo`) for geospatial preparation and Rasterio for raster inference.
When using Conda, these can be installed with
`conda install -c conda-forge gdal rasterio` in the active environment.

## Data Preparation

Place the genuine 15 arc-second GEBCO 2026 GeoTIFF at
`data/GEBCO_2026.tif`. Prepare `ATL24.h5` at the repository root before running
the scripts. Download the required ATL24 V1 granules, select the seafloor
observations and corresponding confidences, check units and the vertical
reference against the GEBCO input, and consolidate the records into four
equal-length, one-dimensional root datasets.

| HDF5 field | Expected content |
| --- | --- |
| `lat`, `lon` | Observation latitude and longitude in geographic degrees, with longitude compatible with the GEBCO grid |
| `value` | Seafloor elevation in metres, with the same sign convention and a compatible vertical reference as GEBCO |
| `confidence` | ATL24 observation-level confidence score |

The repository starts from this consolidated HDF5. Granule selection,
extraction of ATL24 fields, and vertical reference harmonization are upstream
steps. The code compares the supplied elevation values directly.

```sh
python scripts/filter_atl24_by_gebco_error.py
python scripts/build_cell_level_labels.py
python scripts/assign_train_val_split.py
python scripts/build_feature_stack.py
python scripts/build_patch_dataset.py
```

The workflow first retains point residuals within [-20, 20] m and then
aggregates confidence-weighted target residuals for cells with at least
three retained observations. `conf` is the mean observation confidence,
`n_points` counts retained observations, and `residual_std` is the within-cell
population standard deviation of the retained point residuals. The split
reserves nine geographical blocks and assigns 10% of the remaining cells
to validation with a fixed seed. The Red Sea block remains held out and is
excluded from the eight-region evaluation.

The intermediate cell labels, split labels, and GEBCO feature stack are written
under `Data/`. Run all preparation steps with the same GEBCO 2026 input and
keep intermediates from different releases separate. Changing an input path
alone does not change the data lineage of an existing patch file or checkpoint.

## Model Training

Use the generated `train_patches.h5` and `val_patches.h5`. Each patch file
contains `x` with shape `[N, 6, 33, 33]` and the channels elevation, slope,
curvature, roughness, latitude, and longitude. The remaining fields are `y`
(target residual), `conf`, `n_points`, `residual_std`, `weight`, `row`, `col`,
and `val_block_id`. The loader also reads the precomputed `weight` field.
The full configuration uses online fuzzy loss weights.

```sh
NFR_MST_FULL_FUZZY=1 torchrun --nproc_per_node=2 train_mamba_swin.py
```

This two-GPU configuration enables feature gating and online sample weighting
with mean squared residual error and 150 epochs. The run writes `config.json`,
`history.csv`, epoch checkpoints, and `best/best.pt` under
`outputs/run_full_fuzzy/`. Adjust preload settings in the script for the
available host memory.

## Model Evaluation

```sh
NFR_MST_FULL_FUZZY=1 python evaluate_test_mamba_swin.py
```

The evaluator reads `test_patches.h5` and
`outputs/run_full_fuzzy/best/best.pt`. Set `CHECKPOINT_PATH` in the evaluator
to select a different checkpoint from a trusted source. Evaluation writes
`test_metrics.json` and `test_block_metrics.csv` under `outputs/test_eval/`.

This entry point performs **observation-conditioned evaluation**. The model
receives the test cells' confidence, observation count, and residual variability
in addition to the GEBCO patches. Residual variability is derived from the
retained ATL24 reference observations within each test cell.

## Backbone Ablation

Set the same `NFR_MST_BACKBONE` value for both commands. The implemented
variants are `cnn_only`, `mamba_only`, `swin_only`, and `hybrid`.

```sh
NFR_MST_BACKBONE=swin_only torchrun --nproc_per_node=2 train_backbone_ablation.py
NFR_MST_BACKBONE=swin_only python evaluate_backbone_ablation.py
```

Each run writes to `outputs/backbone_ablation/<variant>_v1/`. The evaluator
loads `best/best.pt` from the corresponding run and places its outputs in
that run's `test_eval/` directory.

## Baseline Methods

The baseline scripts train and evaluate nonlinear regression, Random Forest,
Extra Trees, and LightGBM using the patch datasets. Install the optional
baseline dependencies, then run the desired entry points.

```sh
python -m pip install scikit-learn joblib lightgbm
python train_nonlinear_regression_baseline.py
python train_rf_baseline.py
python train_ert_baseline.py
python train_lightgbm_baseline.py
```

Baseline artifacts and numeric reports are written to the run directories
specified in each script under `outputs/`.

## External Validation

The supplemental regions are Gulf of Maine, Offshore Oregon, Hawaii, and
Bass Strait. Place the reference GeoTIFFs under `data/external_1arcsec/` and
check the source filename and region mapping in
`scripts/crop_1arcsec_validation_blocks.py`. Verify the horizontal and vertical
reference of each source before comparing elevations.

```sh
python scripts/export_1arcsec_validation_blocks_shp.py
python scripts/crop_1arcsec_validation_blocks.py
python scripts/crop_gebco_15arcsec_validation_blocks.py
python scripts/aggregate_1arcsec_to_gebco_15arcsec.py
```

These commands generate the region polygons, crop the source grids, and
average the reference elevations onto the cropped GEBCO geometry. The prepared
reference grids are written to `outputs/validation_blocks_1arcsec/reference_15arcsec/`.
The repository provides preparation scripts for these regions. External scoring
of corrected rasters requires a separate evaluation step.

## Large-Scale Coastal DEM Correction

Supply `data/GEBCO_2026.tif` and the full-model checkpoint at
`outputs/run_full_fuzzy/best/best.pt`. The first command writes
`outputs/GEBCO_2026_shallow_minus50_to_0m.tif`, which the second command uses
as its inference support for elevations in [-50, 0) m.

```sh
python extract_gebco_2026new_shallow_minus50_0.py
python correct_global_coastal_mamba_swin.py
```

Tiled inference reads terrain context from the full source grid. The directory
`outputs/global_coastal_correction/` contains
`GEBCO_2026_shallow_minus50_to_0m_corrected.tif`,
`GEBCO_2026_shallow_minus50_to_0m_predicted_residual.tif`, and
`correction_summary.json`. The global entry point supplies fixed
fuzzy inputs of 0.90 for confidence, 100 observations, and 0.20 m residual
standard deviation by default. These values can be set through
`DEFAULT_CONFIDENCE`, `DEFAULT_N_POINTS`, and `DEFAULT_RESIDUAL_STD`.

## Acknowledgements

This implementation uses source code from
[Mamba](https://github.com/state-spaces/mamba) and
[Swin Transformer](https://github.com/microsoft/Swin-Transformer). The upstream
copyright notices and licenses are retained in
[`mamba-main/LICENSE`](mamba-main/LICENSE) and
[`Swin-Transformer-main/LICENSE`](Swin-Transformer-main/LICENSE).

## Contact

Corresponding author: Bo Zhang ([zhangbo2022@nwpu.edu.cn](mailto:zhangbo2022@nwpu.edu.cn)).
