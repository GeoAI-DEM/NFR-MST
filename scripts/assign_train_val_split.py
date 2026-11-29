#!/usr/bin/env python3
"""
Assign train/val/test split to cell-level labels.

How to use:
    1. Edit CONFIG if needed.
    2. Run:
           python scripts/assign_train_val_split.py

Output HDF5 will contain the original label fields plus:
    split_id
    split_name
    val_block_id

Logic used in this script:
    - 8 selected geographic regions are assigned to test
    - all remaining samples are randomly split into:
        * 90% train
        * 10% val
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np


# =========================
# CONFIG
# =========================

INPUT_H5 = Path(__file__).resolve().parents[1] / "Data/ATL24_cell_labels.h5"
OUTPUT_H5 = Path(__file__).resolve().parents[1] / "Data/ATL24_cell_labels_split.h5"

# split_id:
#   0 = train
#   1 = val
#   2 = test
VAL_RATIO = 0.10
RANDOM_SEED = 20260401

# Reserve all nine original blocks. Evaluators omit the Red Sea (ID 3).
EXCLUDED_TEST_BLOCK_IDS: set[int] = set()

TEST_BLOCKS = [
    {
        "name": "asia_beibu_gulf_east",
        "lon_min": 108.5,
        "lon_max": 109.5,
        "lat_min": 20.0,
        "lat_max": 21.0,
    },
    {
        "name": "asia_zhoushan_south",
        "lon_min": 121.5,
        "lon_max": 122.5,
        "lat_min": 28.5,
        "lat_max": 29.5,
    },
    {
        "name": "europe_mediterranean_greece",
        "lon_min": 23.0,
        "lon_max": 24.0,
        "lat_min": 37.0,
        "lat_max": 38.0,
    },
    {
        "name": "africa_red_sea",
        "lon_min": 36.5,
        "lon_max": 37.5,
        "lat_min": 22.0,
        "lat_max": 23.0,
    },
    {
        "name": "africa_zanzibar",
        "lon_min": 39.0,
        "lon_max": 40.0,
        "lat_min": -5.8,
        "lat_max": -4.8,
    },
    {
        "name": "north_america_florida_keys",
        "lon_min": -81.3,
        "lon_max": -79.8,
        "lat_min": 24.0,
        "lat_max": 25.5,
    },
    {
        "name": "south_america_brazil_ne",
        "lon_min": -39.5,
        "lon_max": -37.5,
        "lat_min": -13.5,
        "lat_max": -11.5,
    },
    {
        "name": "oceania_torres_strait",
        "lon_min": 142.0,
        "lon_max": 143.0,
        "lat_min": -10.5,
        "lat_max": -9.5,
    },
    {
        "name": "caribbean_bahamas",
        "lon_min": -77.5,
        "lon_max": -76.5,
        "lat_min": 24.0,
        "lat_max": 25.0,
    },
]


def make_split_arrays(lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    split_id = np.full(lon.shape[0], fill_value=-1, dtype=np.int8)
    val_block_id = np.full(lon.shape[0], fill_value=-1, dtype=np.int16)

    for block_idx, block in enumerate(TEST_BLOCKS):
        if block_idx in EXCLUDED_TEST_BLOCK_IDS:
            continue
        in_block = (
            (lon >= block["lon_min"])
            & (lon <= block["lon_max"])
            & (lat >= block["lat_min"])
            & (lat <= block["lat_max"])
        )
        split_id[in_block] = 2
        val_block_id[in_block] = block_idx

    remaining_idx = np.flatnonzero(split_id == -1)
    rng = np.random.default_rng(RANDOM_SEED)
    shuffled = rng.permutation(remaining_idx)
    n_val = int(round(shuffled.size * VAL_RATIO))
    val_idx = shuffled[:n_val]
    train_idx = shuffled[n_val:]

    split_id[train_idx] = 0
    split_id[val_idx] = 1

    return split_id, val_block_id


def main() -> None:
    with h5py.File(INPUT_H5, "r") as src, h5py.File(OUTPUT_H5, "w") as dst:
        lon = src["lon_center"][:]
        lat = src["lat_center"][:]
        split_id, val_block_id = make_split_arrays(lon, lat)

        for name in src.keys():
            data = src[name][:]
            dst.create_dataset(
                name,
                data=data,
                compression="gzip",
                chunks=True,
            )

        dst.create_dataset("split_id", data=split_id, compression="gzip", chunks=True)
        dst.create_dataset(
            "split_name",
            data=np.where(
                split_id == 0,
                b"train",
                np.where(split_id == 1, b"val", b"test"),
            ),
            compression="gzip",
            chunks=True,
        )
        dst.create_dataset("val_block_id", data=val_block_id, compression="gzip", chunks=True)

        dst.attrs["input_h5"] = str(INPUT_H5)
        dst.attrs["split_definition"] = "0=train, 1=val, 2=test"
        dst.attrs["val_ratio"] = VAL_RATIO
        dst.attrs["random_seed"] = RANDOM_SEED
        active_test_blocks = [(idx, block) for idx, block in enumerate(TEST_BLOCKS) if idx not in EXCLUDED_TEST_BLOCK_IDS]
        dst.attrs["n_test_blocks"] = len(active_test_blocks)
        dst.attrs["excluded_test_block_ids"] = sorted(EXCLUDED_TEST_BLOCK_IDS)
        for display_idx, (source_idx, block) in enumerate(active_test_blocks, start=1):
            dst.attrs[f"test_block_{display_idx}"] = (
                f"{block['name']}: source_block_id={source_idx}, "
                f"lon[{block['lon_min']},{block['lon_max']}], "
                f"lat[{block['lat_min']},{block['lat_max']}]"
            )

        n_total = split_id.size
        n_val = int(np.sum(split_id == 1))
        n_train = int(np.sum(split_id == 0))
        n_test = int(np.sum(split_id == 2))

    print("Finished.")
    print(f"Input file: {INPUT_H5}")
    print(f"Output file: {OUTPUT_H5}")
    print(f"Total cells: {n_total}")
    print(f"Train cells: {n_train} ({n_train / n_total:.4%})")
    print(f"Val cells: {n_val} ({n_val / n_total:.4%})")
    print(f"Test cells: {n_test} ({n_test / n_total:.4%})")
    print("")
    print("Test block counts:")
    with h5py.File(OUTPUT_H5, "r") as f:
        block_ids = f["val_block_id"][:]
        active_test_blocks = [(idx, block) for idx, block in enumerate(TEST_BLOCKS) if idx not in EXCLUDED_TEST_BLOCK_IDS]
        for display_idx, (source_idx, block) in enumerate(active_test_blocks, start=1):
            count = int(np.sum(block_ids == source_idx))
            print(f"  {display_idx}: {block['name']} -> {count}")


if __name__ == "__main__":
    main()
