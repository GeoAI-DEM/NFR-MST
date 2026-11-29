#!/usr/bin/env python3
"""
Pre-cut train/val patch datasets for GEBCO DEM correction.

Input:
    - GEBCO feature stack HDF5
    - Cell-level split label HDF5

Output:
    - train_patches.h5
    - val_patches.h5

Stored fields:
    x              : [N, C, H, W] float16
    y              : [N] float32
    conf           : [N] float32
    weight         : [N] float32
    n_points       : [N] int32
    residual_std   : [N] float32
    row            : [N] int32
    col            : [N] int32
    val_block_id   : [N] int16
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
from tqdm import tqdm


# =========================
# CONFIG
# =========================

FEATURE_H5 = Path(__file__).resolve().parents[1] / "Data/GEBCO_feature_stack.h5"
LABEL_H5 = Path(__file__).resolve().parents[1] / "Data/ATL24_cell_labels_split.h5"

TRAIN_OUTPUT_H5 = Path(__file__).resolve().parents[1] / "train_patches.h5"
VAL_OUTPUT_H5 = Path(__file__).resolve().parents[1] / "val_patches.h5"
TEST_OUTPUT_H5 = Path(__file__).resolve().parents[1] / "test_patches.h5"

PATCH_SIZE = 33
LABEL_FIELD = "residual_wmean"
CONFIDENCE_FIELD = "conf_mean"
MIN_POINTS = 3
MAX_RESIDUAL_STD = None
INCLUDE_LATLON_CHANNELS = True
LOAD_FEATURES_TO_MEMORY = True
BATCH_SIZE = 2048
BUILD_TEST_SPLIT = True

X_DTYPE = np.float16
Y_DTYPE = np.float32
COMPRESSION = "gzip"
CHUNK_SAMPLES = 256


def fuzzy_confidence_weight(conf: np.ndarray) -> np.ndarray:
    c = conf.astype(np.float32)

    mu_low = np.where(
        c <= 0.68,
        1.0,
        np.where(c < 0.77, (0.77 - c) / (0.77 - 0.68), 0.0),
    )
    mu_med = np.where(
        (c >= 0.68) & (c < 0.77),
        (c - 0.68) / (0.77 - 0.68),
        np.where((c >= 0.77) & (c < 0.85), (0.85 - c) / (0.85 - 0.77), 0.0),
    )
    mu_high = np.where(
        c <= 0.85,
        0.0,
        np.where(c < 0.91, (c - 0.85) / (0.91 - 0.85), 1.0),
    )

    num = 0.25 * mu_low + 0.60 * mu_med + 1.00 * mu_high
    den = mu_low + mu_med + mu_high + 1.0e-6
    return (num / den).astype(np.float32)


def load_valid_indices(label_h5: Path, feature_h5: Path, split_name: str) -> dict[str, np.ndarray]:
    radius = PATCH_SIZE // 2

    with h5py.File(label_h5, "r") as lf, h5py.File(feature_h5, "r") as ff:
        split = lf["split_name"][:].astype("U")
        row = lf["row"][:].astype(np.int64)
        col = lf["col"][:].astype(np.int64)
        y = lf[LABEL_FIELD][:].astype(np.float32)
        conf = lf[CONFIDENCE_FIELD][:].astype(np.float32)
        n_points = lf["n_points"][:].astype(np.int32)
        residual_std = lf["residual_std"][:].astype(np.float32)
        val_block_id = lf["val_block_id"][:].astype(np.int16)

        height, width = ff["elevation"].shape

    mask = split == split_name
    mask &= n_points >= MIN_POINTS
    if MAX_RESIDUAL_STD is not None:
        mask &= residual_std <= MAX_RESIDUAL_STD
    mask &= row >= radius
    mask &= row < (height - radius)
    mask &= col >= radius
    mask &= col < (width - radius)
    mask &= np.isfinite(y)
    mask &= np.isfinite(conf)

    return {
        "row": row[mask],
        "col": col[mask],
        "y": y[mask],
        "conf": conf[mask],
        "weight": fuzzy_confidence_weight(conf[mask]),
        "n_points": n_points[mask],
        "residual_std": residual_std[mask],
        "val_block_id": val_block_id[mask],
    }


def create_output_h5(path: Path, n_samples: int, n_channels: int) -> h5py.File:
    f = h5py.File(path, "w")
    chunk_n = min(CHUNK_SAMPLES, max(1, n_samples))

    f.create_dataset(
        "x",
        shape=(n_samples, n_channels, PATCH_SIZE, PATCH_SIZE),
        dtype=X_DTYPE,
        chunks=(chunk_n, n_channels, PATCH_SIZE, PATCH_SIZE),
        compression=COMPRESSION,
        shuffle=True,
    )
    for name, dtype in (
        ("y", Y_DTYPE),
        ("conf", np.float32),
        ("weight", np.float32),
        ("n_points", np.int32),
        ("residual_std", np.float32),
        ("row", np.int32),
        ("col", np.int32),
        ("val_block_id", np.int16),
    ):
        f.create_dataset(
            name,
            shape=(n_samples,),
            dtype=dtype,
            chunks=(chunk_n,),
            compression=COMPRESSION,
            shuffle=True,
        )

    f.attrs["feature_h5"] = str(FEATURE_H5)
    f.attrs["label_h5"] = str(LABEL_H5)
    f.attrs["patch_size"] = PATCH_SIZE
    f.attrs["label_field"] = LABEL_FIELD
    f.attrs["confidence_field"] = CONFIDENCE_FIELD
    f.attrs["include_latlon_channels"] = INCLUDE_LATLON_CHANNELS
    return f


def load_feature_arrays(feature_h5: Path) -> dict[str, np.ndarray | h5py.File]:
    if LOAD_FEATURES_TO_MEMORY:
        with h5py.File(feature_h5, "r") as ff:
            return {
                "elevation": ff["elevation"][:],
                "slope": ff["slope"][:],
                "curvature": ff["curvature"][:],
                "roughness": ff["roughness"][:],
                "lat_vector": ff["lat_vector"][:],
                "lon_vector": ff["lon_vector"][:],
            }
    return {"file": h5py.File(feature_h5, "r")}


def close_feature_arrays(feature_data: dict[str, np.ndarray | h5py.File]) -> None:
    ff = feature_data.get("file")
    if isinstance(ff, h5py.File):
        ff.close()


def extract_patch_batch_from_arrays(
    feature_data: dict[str, np.ndarray | h5py.File],
    rows: np.ndarray,
    cols: np.ndarray,
) -> np.ndarray:
    radius = PATCH_SIZE // 2
    offsets = np.arange(-radius, radius + 1, dtype=np.int64)
    row_idx = rows[:, None, None] + offsets[None, :, None]
    col_idx = cols[:, None, None] + offsets[None, None, :]

    if "file" in feature_data:
        ff = feature_data["file"]
        assert isinstance(ff, h5py.File)
        patches = []
        for row, col in zip(rows.tolist(), cols.tolist()):
            r0 = row - radius
            r1 = row + radius + 1
            c0 = col - radius
            c1 = col + radius + 1
            channels = [
                ff["elevation"][r0:r1, c0:c1].astype(np.float32),
                ff["slope"][r0:r1, c0:c1].astype(np.float32),
                ff["curvature"][r0:r1, c0:c1].astype(np.float32),
                ff["roughness"][r0:r1, c0:c1].astype(np.float32),
            ]
            if INCLUDE_LATLON_CHANNELS:
                lat_vec = ff["lat_vector"][r0:r1].astype(np.float32)
                lon_vec = ff["lon_vector"][c0:c1].astype(np.float32)
                channels.append(np.repeat(lat_vec[:, None], PATCH_SIZE, axis=1))
                channels.append(np.repeat(lon_vec[None, :], PATCH_SIZE, axis=0))
            patches.append(np.stack(channels, axis=0))
        return np.stack(patches, axis=0).astype(X_DTYPE)

    elevation = np.asarray(feature_data["elevation"])[row_idx, col_idx].astype(np.float32)
    slope = np.asarray(feature_data["slope"])[row_idx, col_idx].astype(np.float32)
    curvature = np.asarray(feature_data["curvature"])[row_idx, col_idx].astype(np.float32)
    roughness = np.asarray(feature_data["roughness"])[row_idx, col_idx].astype(np.float32)
    channels = [elevation, slope, curvature, roughness]

    if INCLUDE_LATLON_CHANNELS:
        lat_vec = np.asarray(feature_data["lat_vector"])[rows[:, None] + offsets[None, :]].astype(np.float32)
        lon_vec = np.asarray(feature_data["lon_vector"])[cols[:, None] + offsets[None, :]].astype(np.float32)
        lat_patch = np.repeat(lat_vec[:, :, None], PATCH_SIZE, axis=2)
        lon_patch = np.repeat(lon_vec[:, None, :], PATCH_SIZE, axis=1)
        channels.extend([lat_patch, lon_patch])

    x = np.stack(channels, axis=1)
    return x.astype(X_DTYPE)


def write_split_dataset(split_name: str, output_h5: Path) -> None:
    meta = load_valid_indices(LABEL_H5, FEATURE_H5, split_name)
    n_samples = meta["row"].shape[0]
    n_channels = 6 if INCLUDE_LATLON_CHANNELS else 4

    feature_data = load_feature_arrays(FEATURE_H5)
    try:
        with create_output_h5(output_h5, n_samples, n_channels) as out:
            for start in tqdm(range(0, n_samples, BATCH_SIZE), desc=f"Writing {split_name} patches", unit="batch"):
                end = min(start + BATCH_SIZE, n_samples)
                rows = meta["row"][start:end]
                cols = meta["col"][start:end]
                out["x"][start:end] = extract_patch_batch_from_arrays(feature_data, rows, cols)
                out["y"][start:end] = meta["y"][start:end]
                out["conf"][start:end] = meta["conf"][start:end]
                out["weight"][start:end] = meta["weight"][start:end]
                out["n_points"][start:end] = meta["n_points"][start:end]
                out["residual_std"][start:end] = meta["residual_std"][start:end]
                out["row"][start:end] = rows
                out["col"][start:end] = cols
                out["val_block_id"][start:end] = meta["val_block_id"][start:end]

            out.attrs["split_name"] = split_name
            out.attrs["n_samples"] = n_samples
            out.attrs["load_features_to_memory"] = int(LOAD_FEATURES_TO_MEMORY)
            out.attrs["batch_size"] = BATCH_SIZE
    finally:
        close_feature_arrays(feature_data)

    print(f"{split_name} patches written to: {output_h5}")
    print(f"{split_name} sample count: {n_samples}")


def main() -> None:
    if LOAD_FEATURES_TO_MEMORY:
        print("Patch extraction mode: preload feature channels into memory")
    else:
        print("Patch extraction mode: direct HDF5 reads (slower)")
    write_split_dataset("train", TRAIN_OUTPUT_H5)
    write_split_dataset("val", VAL_OUTPUT_H5)
    if BUILD_TEST_SPLIT:
        write_split_dataset("test", TEST_OUTPUT_H5)
    print("Finished.")
    print(f"Train patch file: {TRAIN_OUTPUT_H5}")
    print(f"Val patch file: {VAL_OUTPUT_H5}")
    if BUILD_TEST_SPLIT:
        print(f"Test patch file: {TEST_OUTPUT_H5}")


if __name__ == "__main__":
    main()
