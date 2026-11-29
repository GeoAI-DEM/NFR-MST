#!/usr/bin/env python3
"""
Train and evaluate a non-deep-learning LightGBM baseline for DEM correction.

Data source:
    - train_patches.h5
    - val_patches.h5
    - test_patches.h5

Feature design:
    - center-pixel values for 6 channels
    - patch summary stats for the first 4 terrain channels
      (elevation, slope, curvature, roughness)

Outputs:
    - model.txt
    - metrics.json
    - test_block_metrics.csv
    - feature_importance.csv
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import h5py
import numpy as np
from tqdm import tqdm

try:
    import lightgbm as lgb
except ImportError as exc:  # pragma: no cover
    raise RuntimeError(
        "lightgbm is not installed in the current environment. "
        "Please install it first, then rerun this script."
    ) from exc


# =========================
# CONFIG
# =========================

TRAIN_PATCH_H5 = Path(__file__).resolve().parent / "train_patches.h5"
VAL_PATCH_H5 = Path(__file__).resolve().parent / "val_patches.h5"
TEST_PATCH_H5 = Path(__file__).resolve().parent / "test_patches.h5"

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs/lightgbm_baseline_v1"
MODEL_PATH = OUTPUT_DIR / "lightgbm_model.txt"
METRICS_JSON = OUTPUT_DIR / "metrics.json"
BLOCK_METRICS_CSV = OUTPUT_DIR / "test_block_metrics.csv"
FEATURE_IMPORTANCE_CSV = OUTPUT_DIR / "feature_importance.csv"

CHUNK_SIZE = 32768
PATCH_SIZE = 33
CENTER = PATCH_SIZE // 2
SEED = 20260401

LGB_PARAMS = {
    "objective": "regression",
    "metric": "rmse",
    "boosting_type": "gbdt",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "max_depth": -1,
    "min_data_in_leaf": 50,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbosity": -1,
    "n_estimators": 3000,
    "random_state": SEED,
    "n_jobs": -1,
}
EARLY_STOPPING_ROUNDS = 200

BLOCK_NAMES = {
    0: "asia_beibu_gulf_east",
    1: "asia_zhoushan_south",
    2: "europe_mediterranean_greece",
    4: "africa_zanzibar",
    5: "north_america_florida_keys",
    6: "south_america_brazil_ne",
    7: "oceania_torres_strait",
    8: "caribbean_bahamas",
}

# Existing H5 files keep the original source block ids. Results are reported
# with compact display ids 1-8 after excluding the former block_id=3.
DISPLAY_BLOCK_IDS = {
    0: 1,
    1: 2,
    2: 3,
    4: 4,
    5: 5,
    6: 6,
    7: 7,
    8: 8,
}


def get_feature_names() -> list[str]:
    center_names = [
        "center_elevation",
        "center_slope",
        "center_curvature",
        "center_roughness",
        "center_lat",
        "center_lon",
    ]
    terrain_channels = ["elevation", "slope", "curvature", "roughness"]
    stat_names = []
    for name in terrain_channels:
        stat_names.extend(
            [
                f"{name}_mean",
                f"{name}_std",
                f"{name}_min",
                f"{name}_max",
                f"{name}_center_minus_mean",
            ]
        )
    return center_names + stat_names


def extract_features_from_chunk(x: np.ndarray) -> np.ndarray:
    """
    x: [B, 6, 33, 33]
    returns: [B, F]
    """
    x = x.astype(np.float32, copy=False)

    center = x[:, :, CENTER, CENTER]  # [B, 6]
    terrain = x[:, :4, :, :]  # [B, 4, H, W]
    terrain_flat = terrain.reshape(terrain.shape[0], terrain.shape[1], -1)

    mean = terrain_flat.mean(axis=2)
    std = terrain_flat.std(axis=2)
    minv = terrain_flat.min(axis=2)
    maxv = terrain_flat.max(axis=2)
    center_minus_mean = center[:, :4] - mean

    features = np.concatenate(
        [
            center,
            mean,
            std,
            minv,
            maxv,
            center_minus_mean,
        ],
        axis=1,
    )
    return features.astype(np.float32, copy=False)


def load_patch_split(h5_path: Path, split_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with h5py.File(h5_path, "r") as f:
        n = int(f["x"].shape[0])
        y = f["y"][:].astype(np.float32, copy=False)
        block_id = f["val_block_id"][:].astype(np.int16, copy=False)

        feature_list = []
        for start in tqdm(
            range(0, n, CHUNK_SIZE),
            desc=f"Extracting {split_name} features",
            total=(n + CHUNK_SIZE - 1) // CHUNK_SIZE,
            leave=True,
        ):
            end = min(start + CHUNK_SIZE, n)
            x_chunk = f["x"][start:end]
            feature_list.append(extract_features_from_chunk(x_chunk))

    X = np.concatenate(feature_list, axis=0)
    return X, y, block_id


def init_metric_state() -> dict[str, float]:
    return {
        "sum_abs": 0.0,
        "sum_sq": 0.0,
        "sum_bias": 0.0,
        "count": 0,
    }


def update_metric_state(state: dict[str, float], err: np.ndarray) -> None:
    state["sum_abs"] += float(np.abs(err).sum())
    state["sum_sq"] += float(np.square(err).sum())
    state["sum_bias"] += float(err.sum())
    state["count"] += int(err.size)


def finalize_metric_state(state: dict[str, float]) -> dict[str, float]:
    count = max(int(state["count"]), 1)
    return {
        "count": int(state["count"]),
        "mae": state["sum_abs"] / count,
        "rmse": math.sqrt(state["sum_sq"] / count),
        "bias": state["sum_bias"] / count,
    }


def evaluate_predictions(y_true: np.ndarray, pred_residual: np.ndarray, block_id: np.ndarray):
    eval_mask = np.isin(block_id, list(BLOCK_NAMES))
    y_true = y_true[eval_mask]
    pred_residual = pred_residual[eval_mask]
    block_id = block_id[eval_mask]

    raw_err = y_true
    corrected_err = y_true - pred_residual

    overall_raw = init_metric_state()
    overall_corrected = init_metric_state()
    block_states_raw = {bid: init_metric_state() for bid in BLOCK_NAMES}
    block_states_corrected = {bid: init_metric_state() for bid in BLOCK_NAMES}

    update_metric_state(overall_raw, raw_err)
    update_metric_state(overall_corrected, corrected_err)

    for bid in BLOCK_NAMES:
        mask = block_id == bid
        if np.any(mask):
            update_metric_state(block_states_raw[bid], raw_err[mask])
            update_metric_state(block_states_corrected[bid], corrected_err[mask])

    overall_raw_metrics = finalize_metric_state(overall_raw)
    overall_corrected_metrics = finalize_metric_state(overall_corrected)

    block_metrics = []
    for bid, name in BLOCK_NAMES.items():
        raw_metrics = finalize_metric_state(block_states_raw[bid])
        corrected_metrics = finalize_metric_state(block_states_corrected[bid])
        mae_improve_pct = (
            100.0 * (raw_metrics["mae"] - corrected_metrics["mae"]) / raw_metrics["mae"]
            if raw_metrics["mae"] > 0
            else float("nan")
        )
        rmse_improve_pct = (
            100.0 * (raw_metrics["rmse"] - corrected_metrics["rmse"]) / raw_metrics["rmse"]
            if raw_metrics["rmse"] > 0
            else float("nan")
        )
        block_metrics.append(
            {
                "block_id": DISPLAY_BLOCK_IDS[bid],
                "block_name": name,
                "count": corrected_metrics["count"],
                "raw_mae": raw_metrics["mae"],
                "raw_rmse": raw_metrics["rmse"],
                "raw_bias": raw_metrics["bias"],
                "corrected_mae": corrected_metrics["mae"],
                "corrected_rmse": corrected_metrics["rmse"],
                "corrected_bias": corrected_metrics["bias"],
                "mae_improve_pct": mae_improve_pct,
                "rmse_improve_pct": rmse_improve_pct,
            }
        )

    return overall_raw_metrics, overall_corrected_metrics, block_metrics


def compute_macro_average(block_metrics: list[dict[str, float]], prefix: str) -> dict[str, float]:
    valid = [row for row in block_metrics if row["count"] > 0]
    if not valid:
        return {"mae": float("nan"), "rmse": float("nan"), "bias": float("nan")}
    return {
        "mae": float(np.mean([row[f"{prefix}_mae"] for row in valid])),
        "rmse": float(np.mean([row[f"{prefix}_rmse"] for row in valid])),
        "bias": float(np.mean([row[f"{prefix}_bias"] for row in valid])),
    }


def write_block_metrics_csv(path: Path, block_metrics: list[dict[str, float]]) -> None:
    fieldnames = [
        "block_id",
        "block_name",
        "count",
        "raw_mae",
        "raw_rmse",
        "raw_bias",
        "corrected_mae",
        "corrected_rmse",
        "corrected_bias",
        "mae_improve_pct",
        "rmse_improve_pct",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in block_metrics:
            writer.writerow(row)


def write_feature_importance_csv(path: Path, model: lgb.LGBMRegressor, feature_names: list[str]) -> None:
    importance_gain = model.booster_.feature_importance(importance_type="gain")
    importance_split = model.booster_.feature_importance(importance_type="split")
    rows = []
    for name, gain, split in zip(feature_names, importance_gain, importance_split):
        rows.append(
            {
                "feature": name,
                "gain_importance": float(gain),
                "split_importance": int(split),
            }
        )
    rows.sort(key=lambda x: x["gain_importance"], reverse=True)

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["feature", "gain_importance", "split_importance"])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    feature_names = get_feature_names()

    print("Loading train split...")
    X_train, y_train, _ = load_patch_split(TRAIN_PATCH_H5, "train")
    print("Loading val split...")
    X_val, y_val, _ = load_patch_split(VAL_PATCH_H5, "val")
    print("Loading test split...")
    X_test, y_test, test_block_id = load_patch_split(TEST_PATCH_H5, "test")

    print(f"Train: X={X_train.shape}, y={y_train.shape}")
    print(f"Val:   X={X_val.shape}, y={y_val.shape}")
    print(f"Test:  X={X_test.shape}, y={y_test.shape}")

    model = lgb.LGBMRegressor(**LGB_PARAMS)
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="rmse",
        callbacks=[
            lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=True),
            lgb.log_evaluation(period=50),
        ],
    )

    pred_test = model.predict(X_test, num_iteration=model.best_iteration_)

    overall_raw, overall_corrected, block_metrics = evaluate_predictions(
        y_true=y_test,
        pred_residual=pred_test.astype(np.float32, copy=False),
        block_id=test_block_id,
    )

    macro_raw = compute_macro_average(block_metrics, prefix="raw")
    macro_corrected = compute_macro_average(block_metrics, prefix="corrected")
    overall_mae_improve_pct = (
        100.0 * (overall_raw["mae"] - overall_corrected["mae"]) / overall_raw["mae"]
        if overall_raw["mae"] > 0
        else float("nan")
    )
    overall_rmse_improve_pct = (
        100.0 * (overall_raw["rmse"] - overall_corrected["rmse"]) / overall_raw["rmse"]
        if overall_raw["rmse"] > 0
        else float("nan")
    )
    macro_mae_improve_pct = (
        100.0 * (macro_raw["mae"] - macro_corrected["mae"]) / macro_raw["mae"]
        if macro_raw["mae"] > 0
        else float("nan")
    )
    macro_rmse_improve_pct = (
        100.0 * (macro_raw["rmse"] - macro_corrected["rmse"]) / macro_raw["rmse"]
        if macro_raw["rmse"] > 0
        else float("nan")
    )

    model.booster_.save_model(str(MODEL_PATH))
    write_block_metrics_csv(BLOCK_METRICS_CSV, block_metrics)
    write_feature_importance_csv(FEATURE_IMPORTANCE_CSV, model, feature_names)

    result = {
        "train_patch_h5": str(TRAIN_PATCH_H5),
        "val_patch_h5": str(VAL_PATCH_H5),
        "test_patch_h5": str(TEST_PATCH_H5),
        "model_path": str(MODEL_PATH),
        "feature_names": feature_names,
        "params": LGB_PARAMS,
        "best_iteration": int(model.best_iteration_),
        "overall_raw_gebco": overall_raw,
        "overall_corrected": overall_corrected,
        "overall_improvement_pct": {
            "mae": overall_mae_improve_pct,
            "rmse": overall_rmse_improve_pct,
        },
        "macro_avg_over_8_blocks_raw": macro_raw,
        "macro_avg_over_8_blocks_corrected": macro_corrected,
        "macro_avg_improvement_pct": {
            "mae": macro_mae_improve_pct,
            "rmse": macro_rmse_improve_pct,
        },
        "blocks": block_metrics,
    }
    METRICS_JSON.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print("Finished LightGBM baseline.")
    print(f"Model: {MODEL_PATH}")
    print(f"Metrics JSON: {METRICS_JSON}")
    print(f"Block CSV: {BLOCK_METRICS_CSV}")
    print(f"Feature importance CSV: {FEATURE_IMPORTANCE_CSV}")
    print("")
    print(
        f"Overall Raw GEBCO: "
        f"MAE={overall_raw['mae']:.6f} "
        f"RMSE={overall_raw['rmse']:.6f} "
        f"Bias={overall_raw['bias']:.6f}"
    )
    print(
        f"Overall LightGBM Corrected: "
        f"MAE={overall_corrected['mae']:.6f} "
        f"RMSE={overall_corrected['rmse']:.6f} "
        f"Bias={overall_corrected['bias']:.6f}"
    )
    print(
        f"Overall Improvement: "
        f"MAE={overall_mae_improve_pct:.2f}% "
        f"RMSE={overall_rmse_improve_pct:.2f}%"
    )
    print("")
    print("Per-block RMSE:")
    for row in block_metrics:
        print(
            f"  {row['block_id']}: {row['block_name']} | "
            f"raw={row['raw_rmse']:.6f} "
            f"corrected={row['corrected_rmse']:.6f} "
            f"improve={row['rmse_improve_pct']:.2f}%"
        )


if __name__ == "__main__":
    main()
