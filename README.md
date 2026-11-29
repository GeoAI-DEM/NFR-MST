# NFR-MST

Neuro-fuzzy reliability-guided Mamba-Swin Transformer for coastal GEBCO DEM
correction using ICESat-2 ATL24. The model estimates the center-cell residual
`GEBCO - ATL24` from six-channel terrain patches. Subtract the predicted residual
from the original GEBCO elevation to obtain the corrected elevation.

## Data availability

The processed datasets used in this study will be made publicly available upon publication of the associated paper.

## Setup

The model was developed with Python 3.10, PyTorch 2.5.1, CUDA 12.1 and timm 0.9.16.
A compatible NVIDIA GPU and CUDA toolkit (`nvcc`) are needed to build and run the
selective-scan extension. From the repository root:

```sh
python -m pip install setuptools wheel packaging ninja
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
MAMBA_FORCE_BUILD=TRUE python -m pip install ./mamba-main --no-build-isolation --no-deps
```

The local model imports Mamba v1 directly. The full upstream Mamba package also
declares dependencies for newer backbones that this project does not use.

## Data preparation and dataset construction

The preprocessing entry point expects an ATL24 point-observation HDF5 file
(`ATL24.h5` at the repository root) with `lat`, `lon`, `value`, and
`confidence` arrays. Supply the 15 arc-second GEBCO 2025 grid as
`data/GEBCO_2025.tif`. The cell labels and feature stack used for training were
derived from GEBCO 2025. Install GDAL with Python bindings in the active
environment before running the geospatial preparation scripts.

```sh
python scripts/filter_atl24_by_gebco_error.py
python scripts/build_cell_level_labels.py
python scripts/assign_train_val_split.py
python scripts/build_feature_stack.py
python scripts/build_patch_dataset.py
```

The first two steps apply a -20 to +20 m residual filter and aggregate
confidence-weighted labels for cells with at least three observations. The
split reserves nine spatial test blocks. Evaluators report the eight included
regions and omit Red Sea (source block ID 3). The patch builder writes
`train_patches.h5`, `val_patches.h5`, and `test_patches.h5`. On memory-constrained
machines, disable the preload options in the corresponding scripts.

## Training and evaluation

Provide your own `train_patches.h5`, `val_patches.h5`, and `test_patches.h5`.
The HDF5 field `x` contains `[N, 6, 33, 33]` patches in elevation, slope,
curvature, roughness, latitude, and longitude channel order. Each record also has
`y` (target residual), `conf`, `n_points`, `residual_std`, `row`, `col`,
and `val_block_id`. The training loader additionally expects `weight`.
Input paths and training settings are grouped near the top of each entry point.

```sh
torchrun --nproc_per_node=2 train_mamba_swin.py
python evaluate_test_mamba_swin.py
```

The default run is gate-only. Use the following commands for the full
neuro-fuzzy configuration with feature gating, online reliability weighting,
MSE, and 150 epochs:

```sh
NFR_MST_FULL_FUZZY=1 torchrun --nproc_per_node=2 train_mamba_swin.py
NFR_MST_FULL_FUZZY=1 python evaluate_test_mamba_swin.py
```

The evaluator writes overall and regional metrics in JSON and CSV. Adjust
`CHECKPOINT_PATH` when reproducing results from a specific historical epoch.

For backbone ablations, use `train_backbone_ablation.py` and
`evaluate_backbone_ablation.py` with the same `NFR_MST_BACKBONE` value from
`cnn_only`, `mamba_only`, `swin_only`, or `hybrid`. The four
`train_*_baseline.py` scripts run training and test evaluation for nonlinear
regression, Random Forest, Extra Trees, and LightGBM. Install `scikit-learn`,
`joblib`, and `lightgbm` for these baselines.

## Raster inference and supplementary reference preparation

For full-region inference, install `rasterio`, place the input raster at
`data/GEBCO_2026NEW.tif`, and run `extract_gebco_2026new_shallow_minus50_0.py`
followed by `correct_global_coastal_mamba_swin.py`. The current inference
entry point uses fixed fuzzy quality inputs where ATL24 metadata are unavailable
and a full-fuzzy checkpoint. The shallow-band defaults are -50 to 0 m.

The supplementary reference preparation scripts are
`export_1arcsec_validation_blocks_shp.py`, `crop_1arcsec_validation_blocks.py`,
`crop_gebco_15arcsec_validation_blocks.py`, and
`aggregate_1arcsec_to_gebco_15arcsec.py` under `scripts/`. Place the
reference rasters in `data/external_1arcsec/` and GEBCO 2026 at
`data/GEBCO_2026.tif`, or set the paths in the scripts. This sequence prepares
aligned reference grids for external comparison.

The vendored Mamba and Swin Transformer sources retain their upstream notices
and licenses in their respective directories.
