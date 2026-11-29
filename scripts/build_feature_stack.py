#!/usr/bin/env python3
"""
Build a GEBCO feature stack for patch-based DEM correction.

This script creates a compact HDF5 feature file containing:
    - elevation
    - slope
    - curvature
    - roughness
    - 1D latitude vector
    - 1D longitude vector

How to use:
    1. Edit the CONFIG section below.
    2. Run:
           python scripts/build_feature_stack.py

Notes:
    - This script processes GEBCO tile-by-tile with a 1-cell halo.
    - Latitude/longitude are stored as 1D vectors to save space.
    - Slope/curvature/roughness are derived from local 3x3 neighborhoods.
"""

from __future__ import annotations

import math
from pathlib import Path

import h5py
import numpy as np
from osgeo import gdal
from tqdm import tqdm


# =========================
# CONFIG
# =========================

GEBCO_PATH = Path(__file__).resolve().parents[1] / "data/GEBCO_2025.tif"
OUTPUT_H5 = Path(__file__).resolve().parents[1] / "Data/GEBCO_feature_stack.h5"

TILE_SIZE = 1024
OUTPUT_DTYPE = np.float16
COMPRESSION = "gzip"


def open_gebco(path: Path) -> tuple[gdal.Dataset, tuple]:
    ds = gdal.Open(str(path), gdal.GA_ReadOnly)
    if ds is None:
        raise RuntimeError(f"Failed to open GEBCO raster: {path}")

    gt = ds.GetGeoTransform()
    if gt is None:
        raise RuntimeError("GEBCO raster has no geotransform.")
    if gt[2] != 0.0 or gt[4] != 0.0:
        raise RuntimeError("This script only supports north-up rasters without rotation.")

    return ds, gt


def create_output_file(path: Path, height: int, width: int, gt: tuple) -> h5py.File:
    f = h5py.File(path, "w")
    chunk_shape = (min(TILE_SIZE, height), min(TILE_SIZE, width))

    for name in ("elevation", "slope", "curvature", "roughness"):
        f.create_dataset(
            name,
            shape=(height, width),
            dtype=OUTPUT_DTYPE,
            chunks=chunk_shape,
            compression=COMPRESSION,
            shuffle=True,
        )

    lat_vec = gt[3] + (np.arange(height, dtype=np.float64) + 0.5) * gt[5]
    lon_vec = gt[0] + (np.arange(width, dtype=np.float64) + 0.5) * gt[1]
    f.create_dataset("lat_vector", data=lat_vec.astype(np.float32), compression=COMPRESSION)
    f.create_dataset("lon_vector", data=lon_vec.astype(np.float32), compression=COMPRESSION)

    f.attrs["gebco_path"] = str(GEBCO_PATH)
    f.attrs["height"] = height
    f.attrs["width"] = width
    f.attrs["geotransform"] = gt
    f.attrs["feature_order"] = "elevation,slope,curvature,roughness,+lat/lon on the fly"
    f.attrs["dtype"] = str(np.dtype(OUTPUT_DTYPE))
    return f


def meters_per_degree_lat() -> float:
    return 111320.0


def meters_per_degree_lon(lat_deg: np.ndarray) -> np.ndarray:
    return 111320.0 * np.cos(np.deg2rad(lat_deg))


def compute_features(tile: np.ndarray, gt: tuple, global_row_start: int) -> tuple[np.ndarray, ...]:
    """
    tile shape: (tile_h + 2, tile_w + 2), with 1-cell halo on all sides.
    Returns features for center area only: (tile_h, tile_w).
    """
    z = tile.astype(np.float32)

    center = z[1:-1, 1:-1]
    n = z[:-2, 1:-1]
    s = z[2:, 1:-1]
    w = z[1:-1, :-2]
    e = z[1:-1, 2:]
    nw = z[:-2, :-2]
    ne = z[:-2, 2:]
    sw = z[2:, :-2]
    se = z[2:, 2:]

    tile_h, tile_w = center.shape
    lat_rows = gt[3] + (np.arange(global_row_start, global_row_start + tile_h, dtype=np.float64) + 0.5) * gt[5]
    dx = np.abs(gt[1]) * meters_per_degree_lon(lat_rows).astype(np.float32)
    dy = np.abs(gt[5]) * np.float32(meters_per_degree_lat())

    dx = np.maximum(dx, 1.0e-6)
    dx2d = dx[:, None]

    dzdx = ((ne + 2.0 * e + se) - (nw + 2.0 * w + sw)) / (8.0 * dx2d)
    dzdy = ((sw + 2.0 * s + se) - (nw + 2.0 * n + ne)) / (8.0 * dy)
    slope = np.sqrt(dzdx * dzdx + dzdy * dzdy, dtype=np.float32)

    res_mean = (dx2d + dy) * 0.5
    curvature = (n + s + e + w - 4.0 * center) / np.maximum(res_mean * res_mean, 1.0e-6)

    stacked = np.stack([nw, n, ne, w, center, e, sw, s, se], axis=0)
    roughness = np.max(stacked, axis=0) - np.min(stacked, axis=0)

    return center, slope.astype(np.float32), curvature.astype(np.float32), roughness.astype(np.float32)


def main() -> None:
    OUTPUT_H5.parent.mkdir(parents=True, exist_ok=True)
    ds, gt = open_gebco(GEBCO_PATH)
    band = ds.GetRasterBand(1)
    if band is None:
        raise RuntimeError("GEBCO raster has no band 1.")

    height = ds.RasterYSize
    width = ds.RasterXSize

    with create_output_file(OUTPUT_H5, height, width, gt) as out:
        n_tile_rows = math.ceil(height / TILE_SIZE)
        n_tile_cols = math.ceil(width / TILE_SIZE)
        total_tiles = n_tile_rows * n_tile_cols

        with tqdm(total=total_tiles, desc="Building feature stack", unit="tile") as pbar:
            for row0 in range(0, height, TILE_SIZE):
                for col0 in range(0, width, TILE_SIZE):
                    row1 = min(row0 + TILE_SIZE, height)
                    col1 = min(col0 + TILE_SIZE, width)

                    read_row0 = max(row0 - 1, 0)
                    read_row1 = min(row1 + 1, height)
                    read_col0 = max(col0 - 1, 0)
                    read_col1 = min(col1 + 1, width)

                    arr = band.ReadAsArray(
                        int(read_col0),
                        int(read_row0),
                        int(read_col1 - read_col0),
                        int(read_row1 - read_row0),
                    )
                    if arr is None:
                        raise RuntimeError(f"Failed to read GEBCO tile at row={row0}, col={col0}.")

                    # Pad edges so every core tile has a 1-cell halo.
                    pad_top = row0 - read_row0
                    pad_bottom = read_row1 - row1
                    pad_left = col0 - read_col0
                    pad_right = read_col1 - col1
                    tile = np.pad(
                        arr,
                        (
                            (1 - pad_top, 1 - pad_bottom),
                            (1 - pad_left, 1 - pad_right),
                        ),
                        mode="edge",
                    )

                    elevation, slope, curvature, roughness = compute_features(tile, gt, row0)

                    out["elevation"][row0:row1, col0:col1] = elevation.astype(OUTPUT_DTYPE)
                    out["slope"][row0:row1, col0:col1] = slope.astype(OUTPUT_DTYPE)
                    out["curvature"][row0:row1, col0:col1] = curvature.astype(OUTPUT_DTYPE)
                    out["roughness"][row0:row1, col0:col1] = roughness.astype(OUTPUT_DTYPE)

                    pbar.update(1)

    print("Finished.")
    print(f"GEBCO raster: {GEBCO_PATH}")
    print(f"Output feature stack: {OUTPUT_H5}")
    print(f"Stored channels: elevation, slope, curvature, roughness")
    print("Latitude/longitude are stored as 1D vectors and can be expanded on the fly.")


if __name__ == "__main__":
    main()
