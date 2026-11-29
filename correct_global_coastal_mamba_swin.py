#!/usr/bin/env python3
"""
Correct the global shallow-water GEBCO 2026NEW raster with a trained
Mamba-Swin checkpoint.

Outputs:
    - corrected shallow-water GeoTIFF
    - predicted residual/error GeoTIFF
    - processing summary JSON

Notes:
    The checkpoint used here was trained with the fuzzy module enabled.
    The global shallow-water raster does not contain ATL24 quality variables,
    so inference uses fixed neutral/high-quality fuzzy inputs. This keeps the
    feature gate active while making the correction independent of unavailable
    ATL24 point metadata.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window
import torch
from tqdm import tqdm



PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models import MambaSwinRegressor, MambaSwinRegressorConfig


# =========================
# CONFIG
# =========================

RAW_GEBCO_TIF = Path(__file__).resolve().parent / "data/GEBCO_2026NEW.tif"
SHALLOW_MASK_TIF = Path(__file__).resolve().parent / "outputs/GEBCO_2026NEW_shallow_minus50_to_0m.tif"
CHECKPOINT_PATH = Path(__file__).resolve().parent / "outputs/run_full_fuzzy/best/best.pt"

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs/global_coastal_correction"
PRED_RESIDUAL_TIF = OUTPUT_DIR / "GEBCO_2026NEW_shallow_minus50_to_0m_predicted_residual.tif"
CORRECTED_TIF = OUTPUT_DIR / "GEBCO_2026NEW_shallow_minus50_to_0m_corrected.tif"
SUMMARY_JSON = OUTPUT_DIR / "correction_summary.json"

PATCH_SIZE = 33
RADIUS = PATCH_SIZE // 2
FEATURE_HALO = RADIUS + 1

TILE_SIZE = int(os.environ.get("TILE_SIZE", "512"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "4096"))
DEVICE = os.environ.get("DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu")
USE_AMP = os.environ.get("USE_AMP", "1") != "0"
AMP_DTYPE = os.environ.get("AMP_DTYPE", "bf16")
OVERWRITE = os.environ.get("OVERWRITE", "1") != "0"

# Optional debug limit. Set LIMIT_VALID_PIXELS=10000 to test the pipeline.
LIMIT_VALID_PIXELS = int(os.environ.get("LIMIT_VALID_PIXELS", "0"))

NODATA = -9999.0

# Fixed fuzzy inputs for global inference, because ATL24 quality variables are
# unavailable away from ATL24-supported cells.
DEFAULT_CONFIDENCE = float(os.environ.get("DEFAULT_CONFIDENCE", "0.90"))
DEFAULT_N_POINTS = float(os.environ.get("DEFAULT_N_POINTS", "100"))
DEFAULT_RESIDUAL_STD = float(os.environ.get("DEFAULT_RESIDUAL_STD", "0.20"))



def meters_per_degree_lat() -> float:
    return 111320.0


def meters_per_degree_lon(lat_deg: np.ndarray) -> np.ndarray:
    return 111320.0 * np.cos(np.deg2rad(lat_deg))


def read_with_edge_padding(src: rasterio.io.DatasetReader, row0: int, row1: int, col0: int, col1: int) -> np.ndarray:
    """Read a window that may cross raster edges and pad by edge values."""
    height, width = src.height, src.width
    rr0 = max(row0, 0)
    rr1 = min(row1, height)
    cc0 = max(col0, 0)
    cc1 = min(col1, width)
    arr = src.read(1, window=Window(cc0, rr0, cc1 - cc0, rr1 - rr0)).astype(np.float32)

    pad_top = rr0 - row0
    pad_bottom = row1 - rr1
    pad_left = cc0 - col0
    pad_right = col1 - cc1
    if pad_top or pad_bottom or pad_left or pad_right:
        arr = np.pad(
            arr,
            ((pad_top, pad_bottom), (pad_left, pad_right)),
            mode="edge",
        )
    return arr


def compute_feature_stack_from_raw(
    raw_with_halo: np.ndarray,
    raw_transform: rasterio.Affine,
    feature_row0: int,
    feature_col0: int,
    feature_h: int,
    feature_w: int,
    raster_height: int,
    raster_width: int,
) -> np.ndarray:
    """
    Convert a raw DEM tile with a 1-cell feature halo into the model feature
    stack for the feature area.
    """
    z = raw_with_halo.astype(np.float32, copy=False)
    center = z[1:-1, 1:-1]
    n = z[:-2, 1:-1]
    s = z[2:, 1:-1]
    w = z[1:-1, :-2]
    e = z[1:-1, 2:]
    nw = z[:-2, :-2]
    ne = z[:-2, 2:]
    sw = z[2:, :-2]
    se = z[2:, 2:]

    feature_rows = np.clip(
        np.arange(feature_row0, feature_row0 + feature_h, dtype=np.int64),
        0,
        raster_height - 1,
    )
    feature_cols = np.clip(
        np.arange(feature_col0, feature_col0 + feature_w, dtype=np.int64),
        0,
        raster_width - 1,
    )
    lat_rows = raw_transform.f + (feature_rows.astype(np.float64) + 0.5) * raw_transform.e
    lon_cols = raw_transform.c + (feature_cols.astype(np.float64) + 0.5) * raw_transform.a

    dx = np.abs(raw_transform.a) * meters_per_degree_lon(lat_rows).astype(np.float32)
    dy = np.abs(raw_transform.e) * np.float32(meters_per_degree_lat())
    dx = np.maximum(dx, 1.0e-6)
    dx2d = dx[:, None]

    dzdx = ((ne + 2.0 * e + se) - (nw + 2.0 * w + sw)) / (8.0 * dx2d)
    dzdy = ((sw + 2.0 * s + se) - (nw + 2.0 * n + ne)) / (8.0 * dy)
    slope = np.sqrt(dzdx * dzdx + dzdy * dzdy, dtype=np.float32)

    res_mean = (dx2d + dy) * 0.5
    curvature = (n + s + e + w - 4.0 * center) / np.maximum(res_mean * res_mean, 1.0e-6)

    stacked = np.stack([nw, n, ne, w, center, e, sw, s, se], axis=0)
    roughness = np.max(stacked, axis=0) - np.min(stacked, axis=0)

    lat_patch = np.repeat(lat_rows.astype(np.float32)[:, None], feature_w, axis=1)
    lon_patch = np.repeat(lon_cols.astype(np.float32)[None, :], feature_h, axis=0)

    return np.stack(
        [
            center.astype(np.float32, copy=False),
            slope.astype(np.float32, copy=False),
            curvature.astype(np.float32, copy=False),
            roughness.astype(np.float32, copy=False),
            lat_patch,
            lon_patch,
        ],
        axis=0,
    )


def build_model(device: torch.device) -> tuple[torch.nn.Module, dict, MambaSwinRegressorConfig]:
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
    cfg = MambaSwinRegressorConfig(**checkpoint["model_cfg"])
    model = MambaSwinRegressor(cfg).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    return model, checkpoint, cfg


def autocast_context(device: torch.device):
    if not USE_AMP or device.type != "cuda":
        return torch.autocast(device_type=device.type, enabled=False)
    dtype = torch.bfloat16 if AMP_DTYPE.lower() == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def make_output_profile(src: rasterio.io.DatasetReader) -> dict:
    profile = src.profile.copy()
    profile.update(
        driver="GTiff",
        dtype="float32",
        count=1,
        nodata=NODATA,
        compress="LZW",
        predictor=3,
        tiled=True,
        blockxsize=256,
        blockysize=256,
        BIGTIFF="YES",
    )
    return profile


def init_outputs(mask_src: rasterio.io.DatasetReader) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if OVERWRITE:
        for path in (PRED_RESIDUAL_TIF, CORRECTED_TIF):
            if path.exists():
                path.unlink()
    profile = make_output_profile(mask_src)
    for path in (PRED_RESIDUAL_TIF, CORRECTED_TIF):
        if not path.exists():
            with rasterio.open(path, "w", **profile) as dst:
                pass


def infer_global_shallow() -> dict:
    device = torch.device(DEVICE)
    model, checkpoint, cfg = build_model(device)
    if cfg.patch_size != PATCH_SIZE:
        raise RuntimeError(f"Expected patch_size={PATCH_SIZE}, got {cfg.patch_size}.")

    stats = {
        "checkpoint": str(CHECKPOINT_PATH),
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "checkpoint_best_val_rmse": float(checkpoint.get("best_val_rmse", float("nan"))),
        "raw_gebco_tif": str(RAW_GEBCO_TIF),
        "shallow_mask_tif": str(SHALLOW_MASK_TIF),
        "predicted_residual_tif": str(PRED_RESIDUAL_TIF),
        "corrected_tif": str(CORRECTED_TIF),
        "patch_size": PATCH_SIZE,
        "tile_size": TILE_SIZE,
        "batch_size": BATCH_SIZE,
        "device": str(device),
        "use_amp": bool(USE_AMP),
        "amp_dtype": AMP_DTYPE,
        "default_confidence": DEFAULT_CONFIDENCE,
        "default_n_points": DEFAULT_N_POINTS,
        "default_residual_std": DEFAULT_RESIDUAL_STD,
        "limit_valid_pixels": LIMIT_VALID_PIXELS,
        "processed_pixels": 0,
        "residual_sum": 0.0,
        "residual_abs_sum": 0.0,
        "residual_sq_sum": 0.0,
        "residual_min": float("inf"),
        "residual_max": float("-inf"),
    }

    with rasterio.open(RAW_GEBCO_TIF) as raw_src, rasterio.open(SHALLOW_MASK_TIF) as mask_src:
        if raw_src.width != mask_src.width or raw_src.height != mask_src.height:
            raise RuntimeError("RAW_GEBCO_TIF and SHALLOW_MASK_TIF have different raster sizes.")
        if raw_src.transform != mask_src.transform:
            raise RuntimeError("RAW_GEBCO_TIF and SHALLOW_MASK_TIF have different transforms.")

        init_outputs(mask_src)
        total_tiles = math.ceil(mask_src.height / TILE_SIZE) * math.ceil(mask_src.width / TILE_SIZE)

        with rasterio.open(PRED_RESIDUAL_TIF, "r+") as residual_dst, rasterio.open(CORRECTED_TIF, "r+") as corrected_dst:
            with tqdm(total=total_tiles, desc="Correcting global shallow GEBCO", unit="tile") as pbar:
                stop = False
                for row0 in range(0, mask_src.height, TILE_SIZE):
                    if stop:
                        break
                    row1 = min(row0 + TILE_SIZE, mask_src.height)
                    for col0 in range(0, mask_src.width, TILE_SIZE):
                        if stop:
                            break
                        col1 = min(col0 + TILE_SIZE, mask_src.width)
                        core_h = row1 - row0
                        core_w = col1 - col0
                        core_window = Window(col0, row0, core_w, core_h)

                        shallow = mask_src.read(1, window=core_window)
                        valid_mask = shallow != mask_src.nodata
                        if not np.any(valid_mask):
                            empty_tile = np.full((core_h, core_w), NODATA, dtype=np.float32)
                            residual_dst.write(empty_tile, 1, window=core_window)
                            corrected_dst.write(empty_tile, 1, window=core_window)
                            pbar.update(1)
                            continue

                        feature_row0 = row0 - RADIUS
                        feature_row1 = row1 + RADIUS
                        feature_col0 = col0 - RADIUS
                        feature_col1 = col1 + RADIUS
                        feature_h = feature_row1 - feature_row0
                        feature_w = feature_col1 - feature_col0

                        raw_with_feature_halo = read_with_edge_padding(
                            raw_src,
                            feature_row0 - 1,
                            feature_row1 + 1,
                            feature_col0 - 1,
                            feature_col1 + 1,
                        )
                        features = compute_feature_stack_from_raw(
                            raw_with_feature_halo,
                            raw_src.transform,
                            feature_row0,
                            feature_col0,
                            feature_h,
                            feature_w,
                            raw_src.height,
                            raw_src.width,
                        )

                        patch_view = np.lib.stride_tricks.sliding_window_view(
                            features,
                            window_shape=(PATCH_SIZE, PATCH_SIZE),
                            axis=(1, 2),
                        )
                        valid_rr, valid_cc = np.where(valid_mask)

                        residual_tile = np.full((core_h, core_w), NODATA, dtype=np.float32)
                        corrected_tile = np.full((core_h, core_w), NODATA, dtype=np.float32)
                        raw_core = raw_src.read(1, window=core_window).astype(np.float32)

                        if LIMIT_VALID_PIXELS > 0:
                            remaining = LIMIT_VALID_PIXELS - int(stats["processed_pixels"])
                            if remaining <= 0:
                                stop = True
                                break
                            if valid_rr.size > remaining:
                                valid_rr = valid_rr[:remaining]
                                valid_cc = valid_cc[:remaining]
                                stop = True

                        with torch.inference_mode():
                            for start in range(0, valid_rr.size, BATCH_SIZE):
                                end = min(start + BATCH_SIZE, valid_rr.size)
                                rr = valid_rr[start:end]
                                cc = valid_cc[start:end]
                                patches = np.ascontiguousarray(patch_view[:, rr, cc, :, :].transpose(1, 0, 2, 3))
                                x = torch.from_numpy(patches).to(device=device, dtype=torch.float32, non_blocking=True)

                                if cfg.fuzzy_enabled:
                                    batch_n = x.shape[0]
                                    conf = torch.full((batch_n,), DEFAULT_CONFIDENCE, device=device, dtype=torch.float32)
                                    n_points = torch.full((batch_n,), DEFAULT_N_POINTS, device=device, dtype=torch.float32)
                                    residual_std = torch.full((batch_n,), DEFAULT_RESIDUAL_STD, device=device, dtype=torch.float32)
                                    with autocast_context(device):
                                        pred = model(
                                            x,
                                            conf=conf,
                                            n_points=n_points,
                                            residual_std=residual_std,
                                            return_aux=False,
                                        )
                                else:
                                    with autocast_context(device):
                                        pred = model(x)

                                pred_np = pred.detach().float().cpu().numpy().astype(np.float32)
                                residual_tile[rr, cc] = pred_np
                                corrected_tile[rr, cc] = raw_core[rr, cc] - pred_np

                                finite = np.isfinite(pred_np)
                                if np.any(finite):
                                    vals = pred_np[finite]
                                    stats["processed_pixels"] += int(vals.size)
                                    stats["residual_sum"] += float(vals.sum(dtype=np.float64))
                                    stats["residual_abs_sum"] += float(np.abs(vals).sum(dtype=np.float64))
                                    stats["residual_sq_sum"] += float(np.square(vals.astype(np.float64)).sum())
                                    stats["residual_min"] = min(float(stats["residual_min"]), float(vals.min()))
                                    stats["residual_max"] = max(float(stats["residual_max"]), float(vals.max()))

                        residual_dst.write(residual_tile, 1, window=core_window)
                        corrected_dst.write(corrected_tile, 1, window=core_window)
                        pbar.set_postfix(valid=stats["processed_pixels"])
                        pbar.update(1)

    n = max(int(stats["processed_pixels"]), 1)
    stats["residual_mean"] = float(stats["residual_sum"] / n)
    stats["residual_mae_like_mean_abs"] = float(stats["residual_abs_sum"] / n)
    stats["residual_rms"] = float(math.sqrt(stats["residual_sq_sum"] / n))
    SUMMARY_JSON.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    stats = infer_global_shallow()
    print("Finished global coastal correction.")
    print(f"Processed pixels: {stats['processed_pixels']}")
    print(f"Corrected tif: {CORRECTED_TIF}")
    print(f"Predicted residual/error tif: {PRED_RESIDUAL_TIF}")
    print(f"Summary JSON: {SUMMARY_JSON}")


if __name__ == "__main__":
    main()
