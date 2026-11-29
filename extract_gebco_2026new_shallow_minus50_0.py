from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    tqdm = None


INPUT_TIF = Path(__file__).resolve().parent / "data/GEBCO_2026NEW.tif"
OUTPUT_TIF = Path(__file__).resolve().parent / "outputs/GEBCO_2026NEW_shallow_minus50_to_0m.tif"

SHALLOW_MIN = -50
SHALLOW_MAX = 0
NODATA = -9999


def main() -> None:
    OUTPUT_TIF.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(INPUT_TIF) as src:
        profile = src.profile.copy()
        profile.update(
            driver="GTiff",
            dtype="int16",
            nodata=NODATA,
            tiled=True,
            blockxsize=256,
            blockysize=256,
            compress="lzw",
            BIGTIFF="YES",
        )

        windows = list(src.block_windows(1))
        iterator = windows
        if tqdm is not None:
            iterator = tqdm(windows, desc="Extract -50 to 0 m shallow cells", unit="block")

        kept_pixels = 0
        total_valid_pixels = 0
        with rasterio.open(OUTPUT_TIF, "w", **profile) as dst:
            for _, window in iterator:
                data = src.read(1, window=window, masked=True)
                valid = ~np.ma.getmaskarray(data)
                values = np.asarray(data.filled(NODATA), dtype=np.int16)
                shallow = valid & (values >= SHALLOW_MIN) & (values < SHALLOW_MAX)

                out = np.full(values.shape, NODATA, dtype=np.int16)
                out[shallow] = values[shallow]
                dst.write(out, 1, window=window)

                kept_pixels += int(shallow.sum())
                total_valid_pixels += int(valid.sum())

        fraction = kept_pixels / total_valid_pixels if total_valid_pixels else 0.0

    print(f"Input:  {INPUT_TIF}")
    print(f"Output: {OUTPUT_TIF}")
    print(f"Range:  [{SHALLOW_MIN}, {SHALLOW_MAX}) m")
    print(f"Kept shallow pixels: {kept_pixels}")
    print(f"Fraction of valid pixels: {fraction:.6%}")


if __name__ == "__main__":
    main()
