#!/usr/bin/env python3
"""
Train and evaluate a nonlinear regression baseline for DEM correction.

This baseline follows the same patch-to-tabular feature pipeline as the
existing RF/LightGBM baselines, but uses a polynomial regression model:
    StandardScaler -> PolynomialFeatures -> Ridge

Data source:
    - train_patches.h5
    - val_patches.h5
    - test_patches.h5

Outputs:
    - nonlinear_regression_model.joblib
    - metrics.json
    - test_block_metrics.csv
    - feature_coefficients.csv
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
    import joblib
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler
except ImportError as exc:  # pragma: no cover
    raise RuntimeError(
        "scikit-learn and joblib are required for this script. "
        "Please install them first, then rerun."
    ) from exc


# =========================
# CONFIG
# =========================

TRAIN_PATCH_H5 = Path(__file__).resolve().parent / "train_patches.h5"
VAL_PATCH_H5 = Path(__file__).resolve().parent / "val_patches.h5"
TEST_PATCH_H5 = Path(__file__).resolve().parent / "test_patches.h5"

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs/nonlinear_regression_baseline_v1"
MODEL_PATH = OUTPUT_DIR / "nonlinear_regression_model.joblib"
METRICS_JSON = OUTPUT_DIR / "metrics.json"
BLOCK_METRICS_CSV = OUTPUT_DIR / "test_block_metrics.csv"
COEFFICIENTS_CSV = OUTPUT_DIR / "feature_coefficients.csv"
BLOCK_OUTPUT_DIR = OUTPUT_DIR / "test_blocks"

CHUNK_SIZE = 32768
PATCH_SIZE = 33
CENTER = PATCH_SIZE // 2
SEED = 20260401

TRAIN_SUBSAMPLE_MAX = 300000
POLY_DEGREE = 2
RIDGE_ALPHA = 1.0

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
    x = x.astype(np.float32, copy=False)

    center = x[:, :, CENTER, CENTER]
    terrain = x[:, :4, :, :]
    terrain_flat = terrain.reshape(terrain.shape[0], terrain.shape[1], -1)

    mean = terrain_flat.mean(axis=2)
    std = terrain_flat.std(axis=2)
    minv = terrain_flat.min(axis=2)
    maxv = terrain_flat.max(axis=2)
    center_minus_mean = center[:, :4] - mean

    features = np.concatenate(
        [center, mean, std, minv, maxv, center_minus_mean],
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


def subsample_train(
    X: np.ndarray,
    y: np.ndarray,
    max_samples: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if X.shape[0] <= max_samples:
        return X, y
    rng = np.random.default_rng(seed)
    idx = rng.choice(X.shape[0], size=max_samples, replace=False)
    return X[idx], y[idx]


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


def write_block_metrics_jsons(path: Path, block_metrics: list[dict[str, float]]) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for row in block_metrics:
        block_id = int(row["block_id"])
        block_name = row["block_name"]
        out_path = path / f"{block_id:02d}_{block_name}.json"
        out_path.write_text(json.dumps(row, indent=2), encoding="utf-8")


def write_coefficients_csv(
    path: Path,
    model: Pipeline,
    raw_feature_names: list[str],
) -> None:
    poly: PolynomialFeatures = model.named_steps["poly"]
    ridge: Ridge = model.named_steps["ridge"]
    feature_names = poly.get_feature_names_out(raw_feature_names)
    coef = ridge.coef_.reshape(-1)
    rows = [{"feature": name, "coefficient": float(value)} for name, value in zip(feature_names, coef)]
    rows.sort(key=lambda x: abs(x["coefficient"]), reverse=True)

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["feature", "coefficient"])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    BLOCK_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    feature_names = get_feature_names()

    print("Loading train split...")
    X_train, y_train, _ = load_patch_split(TRAIN_PATCH_H5, "train")
    print("Loading val split...")
    X_val, y_val, _ = load_patch_split(VAL_PATCH_H5, "val")
    print("Loading test split...")
    X_test, y_test, test_block_id = load_patch_split(TEST_PATCH_H5, "test")

    print(f"Original train: X={X_train.shape}, y={y_train.shape}")
    X_train, y_train = subsample_train(X_train, y_train, TRAIN_SUBSAMPLE_MAX, SEED)
    print(f"Subsampled train: X={X_train.shape}, y={y_train.shape}")
    print(f"Val: X={X_val.shape}, y={y_val.shape}")
    print(f"Test: X={X_test.shape}, y={y_test.shape}")

    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("poly", PolynomialFeatures(degree=POLY_DEGREE, include_bias=False)),
            ("ridge", Ridge(alpha=RIDGE_ALPHA, random_state=SEED)),
        ]
    )

    print("Training Nonlinear Regression (Polynomial + Ridge)...")
    model.fit(X_train, y_train)

    val_pred = model.predict(X_val).astype(np.float32, copy=False)
    val_rmse = float(np.sqrt(np.mean((val_pred - y_val) ** 2)))
    val_mae = float(np.mean(np.abs(val_pred - y_val)))

    test_pred = model.predict(X_test).astype(np.float32, copy=False)
    overall_raw, overall_corrected, block_metrics = evaluate_predictions(
        y_true=y_test,
        pred_residual=test_pred,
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

    result = {
        "method": "nonlinear_regression",
        "model": "PolynomialFeatures(degree=2) + Ridge",
        "train_patch_h5": str(TRAIN_PATCH_H5),
        "val_patch_h5": str(VAL_PATCH_H5),
        "test_patch_h5": str(TEST_PATCH_H5),
        "feature_count": len(feature_names),
        "train_samples_used": int(X_train.shape[0]),
        "val_samples": int(X_val.shape[0]),
        "test_samples": int(X_test.shape[0]),
        "poly_degree": POLY_DEGREE,
        "ridge_alpha": RIDGE_ALPHA,
        "val_rmse": val_rmse,
        "val_mae": val_mae,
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
    write_block_metrics_csv(BLOCK_METRICS_CSV, block_metrics)
    write_block_metrics_jsons(BLOCK_OUTPUT_DIR, block_metrics)
    write_coefficients_csv(COEFFICIENTS_CSV, model, feature_names)
    joblib.dump(model, MODEL_PATH)

    print("Finished nonlinear regression baseline.")
    print(f"Model path: {MODEL_PATH}")
    print(f"Metrics JSON: {METRICS_JSON}")
    print(f"Block CSV: {BLOCK_METRICS_CSV}")
    print(f"Per-block JSON dir: {BLOCK_OUTPUT_DIR}")
    print(f"Coefficients CSV: {COEFFICIENTS_CSV}")
    print("")
    print(f"Validation: MAE={val_mae:.6f} RMSE={val_rmse:.6f}")
    print(
        f"Overall Improvement: "
        f"MAE={overall_mae_improve_pct:.2f}% RMSE={overall_rmse_improve_pct:.2f}%"
    )
    print(
        f"Macro Avg Improvement: "
        f"MAE={macro_mae_improve_pct:.2f}% RMSE={macro_rmse_improve_pct:.2f}%"
    )
    print("")
    print("Per-block test metrics:")
    for row in block_metrics:
        print(
            f"  {row['block_id']}: {row['block_name']} | "
            f"count={row['count']} "
            f"raw_RMSE={row['raw_rmse']:.6f} "
            f"corrected_RMSE={row['corrected_rmse']:.6f} "
            f"RMSE_improve={row['rmse_improve_pct']:.2f}% "
            f"raw_MAE={row['raw_mae']:.6f} "
            f"corrected_MAE={row['corrected_mae']:.6f}"
        )


if __name__ == "__main__":
    main()
