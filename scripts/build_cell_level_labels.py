#!/usr/bin/env python3
"""
Build GEBCO cell-level training labels from a filtered ATL24 HDF5 file.

Input HDF5 is expected to contain at least:
    lat, lon, value, confidence, gebco, error

Error definition:
    error = GEBCO_elevation - ATL24_value

How to use:
    1. Edit the CONFIG section below.
    2. Run:
           python scripts/build_cell_level_labels.py

Output HDF5 contains one row per GEBCO cell with:
    cell_id
    row
    col
    lon_center
    lat_center
    lon_mean
    lat_mean
    gebco_mean
    residual_mean
    residual_wmean
    residual_std
    conf_mean
    n_points

The script uses a chunked aggregation pipeline:
    1. Aggregate each chunk by cell.
    2. Merge chunk-level aggregates into a SQLite database.
    3. Export final cell-level labels to HDF5.
"""

from __future__ import annotations

import math
import sqlite3
from pathlib import Path

import h5py
import numpy as np
from osgeo import gdal
from tqdm import tqdm


# =========================
# CONFIG
# =========================

INPUT_H5 = Path(__file__).resolve().parents[1] / "ATL24_error_-20_20.h5"
GEBCO_PATH = Path(__file__).resolve().parents[1] / "data/GEBCO_2026.tif"
OUTPUT_H5 = Path(__file__).resolve().parents[1] / "Data/ATL24_cell_labels.h5"
SQLITE_PATH = Path(__file__).resolve().parents[1] / "Data/ATL24_cell_labels.sqlite"

CHUNK_SIZE = 2_000_000
MIN_POINTS_PER_CELL = 3


def get_gebco_meta(raster_path: Path) -> dict:
    dataset = gdal.Open(str(raster_path), gdal.GA_ReadOnly)
    if dataset is None:
        raise RuntimeError(f"Failed to open GEBCO raster: {raster_path}")

    gt = dataset.GetGeoTransform()
    if gt is None:
        raise RuntimeError("GEBCO raster has no geotransform.")
    if gt[2] != 0.0 or gt[4] != 0.0:
        raise RuntimeError("This script only supports north-up rasters without rotation.")

    return {
        "width": dataset.RasterXSize,
        "height": dataset.RasterYSize,
        "gt": gt,
    }


def latlon_to_rowcol(lat: np.ndarray, lon: np.ndarray, gt: tuple) -> tuple[np.ndarray, np.ndarray]:
    col = np.floor((lon - gt[0]) / gt[1]).astype(np.int64)
    row = np.floor((lat - gt[3]) / gt[5]).astype(np.int64)
    return row, col


def create_database(db_path: Path) -> sqlite3.Connection:
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=OFF;")
    conn.execute("PRAGMA temp_store=MEMORY;")
    conn.execute("PRAGMA cache_size=-200000;")

    conn.execute(
        """
        CREATE TABLE cell_agg (
            cell_id INTEGER PRIMARY KEY,
            row INTEGER NOT NULL,
            col INTEGER NOT NULL,
            n_points INTEGER NOT NULL,
            sum_error REAL NOT NULL,
            sum_error2 REAL NOT NULL,
            sum_conf REAL NOT NULL,
            sum_weight REAL NOT NULL,
            sum_werror REAL NOT NULL,
            sum_gebco REAL NOT NULL,
            sum_lat REAL NOT NULL,
            sum_lon REAL NOT NULL
        )
        """
    )
    return conn


def aggregate_chunk(
    lat: np.ndarray,
    lon: np.ndarray,
    confidence: np.ndarray,
    gebco: np.ndarray,
    error: np.ndarray,
    row: np.ndarray,
    col: np.ndarray,
    width: int,
) -> tuple[np.ndarray, ...]:
    cell_id = row * width + col
    unique_ids, inverse = np.unique(cell_id, return_inverse=True)

    counts = np.bincount(inverse).astype(np.int64)
    sum_error = np.bincount(inverse, weights=error).astype(np.float64)
    sum_error2 = np.bincount(inverse, weights=error * error).astype(np.float64)
    sum_conf = np.bincount(inverse, weights=confidence).astype(np.float64)
    sum_weight = np.bincount(inverse, weights=confidence).astype(np.float64)
    sum_werror = np.bincount(inverse, weights=confidence * error).astype(np.float64)
    sum_gebco = np.bincount(inverse, weights=gebco).astype(np.float64)
    sum_lat = np.bincount(inverse, weights=lat).astype(np.float64)
    sum_lon = np.bincount(inverse, weights=lon).astype(np.float64)

    _, first_index = np.unique(inverse, return_index=True)
    row_u = row[first_index]
    col_u = col[first_index]

    return (
        unique_ids,
        row_u,
        col_u,
        counts,
        sum_error,
        sum_error2,
        sum_conf,
        sum_weight,
        sum_werror,
        sum_gebco,
        sum_lat,
        sum_lon,
    )


def merge_chunk_into_db(conn: sqlite3.Connection, aggregated: tuple[np.ndarray, ...]) -> None:
    (
        cell_id,
        row,
        col,
        counts,
        sum_error,
        sum_error2,
        sum_conf,
        sum_weight,
        sum_werror,
        sum_gebco,
        sum_lat,
        sum_lon,
    ) = aggregated

    rows = list(
        zip(
            cell_id.tolist(),
            row.tolist(),
            col.tolist(),
            counts.tolist(),
            sum_error.tolist(),
            sum_error2.tolist(),
            sum_conf.tolist(),
            sum_weight.tolist(),
            sum_werror.tolist(),
            sum_gebco.tolist(),
            sum_lat.tolist(),
            sum_lon.tolist(),
        )
    )

    conn.executemany(
        """
        INSERT INTO cell_agg (
            cell_id, row, col, n_points, sum_error, sum_error2,
            sum_conf, sum_weight, sum_werror, sum_gebco, sum_lat, sum_lon
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(cell_id) DO UPDATE SET
            n_points   = n_points   + excluded.n_points,
            sum_error  = sum_error  + excluded.sum_error,
            sum_error2 = sum_error2 + excluded.sum_error2,
            sum_conf   = sum_conf   + excluded.sum_conf,
            sum_weight = sum_weight + excluded.sum_weight,
            sum_werror = sum_werror + excluded.sum_werror,
            sum_gebco  = sum_gebco  + excluded.sum_gebco,
            sum_lat    = sum_lat    + excluded.sum_lat,
            sum_lon    = sum_lon    + excluded.sum_lon
        """
        ,
        rows,
    )
    conn.commit()


def count_output_rows(conn: sqlite3.Connection, min_points: int) -> int:
    cur = conn.execute(
        "SELECT COUNT(*) FROM cell_agg WHERE n_points >= ?",
        (min_points,),
    )
    return int(cur.fetchone()[0])


def export_to_h5(conn: sqlite3.Connection, output_path: Path, gt: tuple, min_points: int) -> int:
    total_rows = count_output_rows(conn, min_points)

    with h5py.File(output_path, "w") as f:
        datasets = {}
        for name, dtype in (
            ("cell_id", "i8"),
            ("row", "i4"),
            ("col", "i4"),
            ("lon_center", "f8"),
            ("lat_center", "f8"),
            ("lon_mean", "f8"),
            ("lat_mean", "f8"),
            ("gebco_mean", "f8"),
            ("residual_mean", "f8"),
            ("residual_wmean", "f8"),
            ("residual_std", "f8"),
            ("conf_mean", "f8"),
            ("n_points", "i8"),
        ):
            datasets[name] = f.create_dataset(
                name,
                shape=(total_rows,),
                dtype=dtype,
                compression="gzip",
                chunks=True,
            )

        cursor = conn.execute(
            """
            SELECT cell_id, row, col, n_points, sum_error, sum_error2,
                   sum_conf, sum_weight, sum_werror, sum_gebco, sum_lat, sum_lon
            FROM cell_agg
            WHERE n_points >= ?
            ORDER BY cell_id
            """,
            (min_points,),
        )

        write_pos = 0
        for record in tqdm(cursor, total=total_rows, desc="Exporting labels", unit="cell"):
            (
                cell_id,
                row,
                col,
                n_points,
                sum_error,
                sum_error2,
                sum_conf,
                sum_weight,
                sum_werror,
                sum_gebco,
                sum_lat,
                sum_lon,
            ) = record

            residual_mean = sum_error / n_points
            residual_std = math.sqrt(max(sum_error2 / n_points - residual_mean * residual_mean, 0.0))
            conf_mean = sum_conf / n_points
            residual_wmean = residual_mean if sum_weight <= 0 else sum_werror / sum_weight
            gebco_mean = sum_gebco / n_points
            lat_mean = sum_lat / n_points
            lon_mean = sum_lon / n_points
            lon_center = gt[0] + (col + 0.5) * gt[1]
            lat_center = gt[3] + (row + 0.5) * gt[5]

            datasets["cell_id"][write_pos] = cell_id
            datasets["row"][write_pos] = row
            datasets["col"][write_pos] = col
            datasets["lon_center"][write_pos] = lon_center
            datasets["lat_center"][write_pos] = lat_center
            datasets["lon_mean"][write_pos] = lon_mean
            datasets["lat_mean"][write_pos] = lat_mean
            datasets["gebco_mean"][write_pos] = gebco_mean
            datasets["residual_mean"][write_pos] = residual_mean
            datasets["residual_wmean"][write_pos] = residual_wmean
            datasets["residual_std"][write_pos] = residual_std
            datasets["conf_mean"][write_pos] = conf_mean
            datasets["n_points"][write_pos] = n_points
            write_pos += 1

        f.attrs["input_h5"] = str(INPUT_H5)
        f.attrs["gebco_path"] = str(GEBCO_PATH)
        f.attrs["min_points_per_cell"] = MIN_POINTS_PER_CELL
        f.attrs["label_definition"] = "residual = GEBCO_elevation - ATL24_value"
        f.attrs["recommended_label_field"] = "residual_wmean"
        f.attrs["recommended_confidence_field"] = "conf_mean"

    return total_rows


def main() -> None:
    OUTPUT_H5.parent.mkdir(parents=True, exist_ok=True)
    SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)
    meta = get_gebco_meta(GEBCO_PATH)
    conn = create_database(SQLITE_PATH)

    with h5py.File(INPUT_H5, "r") as src:
        n_total = len(src["lat"])
        n_chunks = math.ceil(n_total / CHUNK_SIZE)

        for start in tqdm(range(0, n_total, CHUNK_SIZE), total=n_chunks, desc="Aggregating", unit="chunk"):
            end = min(start + CHUNK_SIZE, n_total)

            lat = src["lat"][start:end].astype(np.float64)
            lon = src["lon"][start:end].astype(np.float64)
            confidence = src["confidence"][start:end].astype(np.float64)
            gebco = src["gebco"][start:end].astype(np.float64)
            error = src["error"][start:end].astype(np.float64)

            mask = (
                np.isfinite(lat)
                & np.isfinite(lon)
                & np.isfinite(confidence)
                & np.isfinite(gebco)
                & np.isfinite(error)
            )
            if not np.any(mask):
                continue

            lat = lat[mask]
            lon = lon[mask]
            confidence = confidence[mask]
            gebco = gebco[mask]
            error = error[mask]

            row, col = latlon_to_rowcol(lat, lon, meta["gt"])
            inside = (
                (row >= 0)
                & (row < meta["height"])
                & (col >= 0)
                & (col < meta["width"])
            )
            if not np.any(inside):
                continue

            aggregated = aggregate_chunk(
                lat=lat[inside],
                lon=lon[inside],
                confidence=confidence[inside],
                gebco=gebco[inside],
                error=error[inside],
                row=row[inside],
                col=col[inside],
                width=meta["width"],
            )
            merge_chunk_into_db(conn, aggregated)

    total_cells = export_to_h5(conn, OUTPUT_H5, meta["gt"], MIN_POINTS_PER_CELL)
    conn.close()

    print("Finished.")
    print(f"Input point H5: {INPUT_H5}")
    print(f"Output cell-label H5: {OUTPUT_H5}")
    print(f"SQLite aggregation cache: {SQLITE_PATH}")
    print(f"Minimum points per cell: {MIN_POINTS_PER_CELL}")
    print(f"Total exported cells: {total_cells}")
    print("Recommended training label field: residual_wmean")
    print("Recommended fuzzy-confidence field: conf_mean")


if __name__ == "__main__":
    main()
