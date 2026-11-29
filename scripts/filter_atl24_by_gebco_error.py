#!/usr/bin/env python3
"""
Filter ATL24 points by GEBCO - ATL24 error range and save a new HDF5 file.

Error definition:
    error = GEBCO_elevation - ATL24_value

How to use:
    1. Edit the CONFIG section below.
    2. Run:
           python scripts/filter_atl24_by_gebco_error.py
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

ATL24_PATH = Path(__file__).resolve().parents[1] / "ATL24.h5"
GEBCO_PATH = Path(__file__).resolve().parents[1] / "data/GEBCO_2026.tif"
OUTPUT_PATH = Path(__file__).resolve().parents[1] / "ATL24_error_-20_20.h5"

CHUNK_SIZE = 2_000_000
LOAD_GEBCO_TO_MEMORY = True

ERROR_MIN = -20.0
ERROR_MAX = 20.0

# Optional extra confidence filter. Set to None to disable.
CONFIDENCE_MIN = None


class GebcoSampler:
    def __init__(self, raster_path: Path) -> None:
        dataset = gdal.Open(str(raster_path), gdal.GA_ReadOnly)
        if dataset is None:
            raise RuntimeError(f"Failed to open GEBCO raster: {raster_path}")

        geotransform = dataset.GetGeoTransform()
        if geotransform is None:
            raise RuntimeError("GEBCO raster has no geotransform.")
        if geotransform[2] != 0.0 or geotransform[4] != 0.0:
            raise RuntimeError("This script only supports north-up rasters without rotation.")

        band = dataset.GetRasterBand(1)
        if band is None:
            raise RuntimeError("GEBCO raster has no band 1.")

        self.band = band
        self.gt = geotransform
        self.nodata = band.GetNoDataValue()
        self.width = dataset.RasterXSize
        self.height = dataset.RasterYSize
        self.array = None

        if LOAD_GEBCO_TO_MEMORY:
            arr = band.ReadAsArray()
            if arr is not None:
                self.array = arr

    def sample(self, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        col = np.floor((lon - self.gt[0]) / self.gt[1]).astype(np.int64)
        row = np.floor((lat - self.gt[3]) / self.gt[5]).astype(np.int64)

        values = np.full(lon.shape, np.nan, dtype=np.float64)
        inside = (
            np.isfinite(lon)
            & np.isfinite(lat)
            & (col >= 0)
            & (col < self.width)
            & (row >= 0)
            & (row < self.height)
        )
        if not np.any(inside):
            return values

        if self.array is not None:
            values[inside] = self.array[row[inside], col[inside]].astype(np.float64)
            return values

        valid_idx = np.nonzero(inside)[0]
        cols = col[inside]
        rows = row[inside]
        values[inside] = self.band.ReadAsArray()[rows, cols].astype(np.float64)
        return values


def build_base_mask(
    lat: np.ndarray,
    lon: np.ndarray,
    value: np.ndarray,
    confidence: np.ndarray,
    gebco: np.ndarray,
    nodata: float | None,
    confidence_min: float | None,
) -> np.ndarray:
    mask = np.isfinite(lat) & np.isfinite(lon) & np.isfinite(value) & np.isfinite(confidence)
    mask &= np.isfinite(gebco)
    if nodata is not None and np.isfinite(nodata):
        mask &= gebco != nodata
    if confidence_min is not None:
        mask &= confidence >= confidence_min
    return mask


def create_output_datasets(dst: h5py.File, initial_size: int = 1024) -> dict[str, h5py.Dataset]:
    datasets = {}
    for name in ("lat", "lon", "value", "confidence", "gebco", "error"):
        datasets[name] = dst.create_dataset(
            name,
            shape=(initial_size,),
            maxshape=(None,),
            dtype="f8",
            chunks=True,
            compression="gzip",
        )
    return datasets


def ensure_capacity(datasets: dict[str, h5py.Dataset], required_size: int) -> None:
    current_size = next(iter(datasets.values())).shape[0]
    if required_size <= current_size:
        return
    new_size = current_size
    while new_size < required_size:
        new_size *= 2
    for ds in datasets.values():
        ds.resize((new_size,))


def finalize_size(datasets: dict[str, h5py.Dataset], final_size: int) -> None:
    for ds in datasets.values():
        ds.resize((final_size,))


def main() -> None:
    sampler = GebcoSampler(GEBCO_PATH)

    with h5py.File(ATL24_PATH, "r") as src, h5py.File(OUTPUT_PATH, "w") as dst:
        n_total = len(src["lat"])
        n_chunks = math.ceil(n_total / CHUNK_SIZE)
        datasets = create_output_datasets(dst)

        write_pos = 0
        valid_base_points = 0
        kept_points = 0

        for start in tqdm(range(0, n_total, CHUNK_SIZE), total=n_chunks, desc="Filtering", unit="chunk"):
            end = min(start + CHUNK_SIZE, n_total)

            lat = src["lat"][start:end].astype(np.float64)
            lon = src["lon"][start:end].astype(np.float64)
            value = src["value"][start:end].astype(np.float64)
            confidence = src["confidence"][start:end].astype(np.float64)

            gebco = sampler.sample(lon, lat)
            base_mask = build_base_mask(
                lat=lat,
                lon=lon,
                value=value,
                confidence=confidence,
                gebco=gebco,
                nodata=sampler.nodata,
                confidence_min=CONFIDENCE_MIN,
            )
            if not np.any(base_mask):
                continue

            valid_base_points += int(np.sum(base_mask))
            error = gebco[base_mask] - value[base_mask]
            keep_mask = (error >= ERROR_MIN) & (error <= ERROR_MAX)
            if not np.any(keep_mask):
                continue

            lat_keep = lat[base_mask][keep_mask]
            lon_keep = lon[base_mask][keep_mask]
            value_keep = value[base_mask][keep_mask]
            confidence_keep = confidence[base_mask][keep_mask]
            gebco_keep = gebco[base_mask][keep_mask]
            error_keep = error[keep_mask]

            n_keep = error_keep.size
            ensure_capacity(datasets, write_pos + n_keep)

            datasets["lat"][write_pos:write_pos + n_keep] = lat_keep
            datasets["lon"][write_pos:write_pos + n_keep] = lon_keep
            datasets["value"][write_pos:write_pos + n_keep] = value_keep
            datasets["confidence"][write_pos:write_pos + n_keep] = confidence_keep
            datasets["gebco"][write_pos:write_pos + n_keep] = gebco_keep
            datasets["error"][write_pos:write_pos + n_keep] = error_keep

            write_pos += n_keep
            kept_points += n_keep

        finalize_size(datasets, write_pos)

        dst.attrs["atl24_path"] = str(ATL24_PATH)
        dst.attrs["gebco_path"] = str(GEBCO_PATH)
        dst.attrs["error_definition"] = "GEBCO_elevation - ATL24_value"
        dst.attrs["error_min"] = ERROR_MIN
        dst.attrs["error_max"] = ERROR_MAX
        dst.attrs["confidence_min"] = -9999.0 if CONFIDENCE_MIN is None else CONFIDENCE_MIN
        dst.attrs["total_input_points"] = n_total
        dst.attrs["total_valid_base_points"] = valid_base_points
        dst.attrs["total_kept_points"] = kept_points
        dst.attrs["kept_ratio_over_valid_base"] = 0.0 if valid_base_points == 0 else kept_points / valid_base_points

    print("Finished.")
    print(f"Output file: {OUTPUT_PATH}")
    print(f"Error range kept: [{ERROR_MIN}, {ERROR_MAX}]")
    print(f"Total input points: {n_total}")
    print(f"Total valid base points: {valid_base_points}")
    print(f"Total kept points: {kept_points}")
    if valid_base_points > 0:
        print(f"Kept ratio over valid base points: {kept_points / valid_base_points:.4%}")


if __name__ == "__main__":
    main()
