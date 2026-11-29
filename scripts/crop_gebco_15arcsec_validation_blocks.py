#!/usr/bin/env python3
"""
Crop GEBCO 2026 15-arcsecond DEM by the four external validation-block shapefiles.

Outputs:
    outputs/validation_blocks_1arcsec/cropped_gebco_15arcsec/
"""

from __future__ import annotations

from pathlib import Path

from osgeo import gdal
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_TIF = Path(__file__).resolve().parents[1] / "data/GEBCO_2026.tif"
SHP_DIR = PROJECT_ROOT / "outputs/validation_blocks_1arcsec/individual"
OUTPUT_DIR = PROJECT_ROOT / "outputs/validation_blocks_1arcsec/cropped_gebco_15arcsec"

BLOCKS = [
    {
        "name": "us_atlantic_north_gulf_of_maine",
        "shp": "00_us_atlantic_north_gulf_of_maine.shp",
    },
    {
        "name": "us_pacific_north_offshore_oregon",
        "shp": "01_us_pacific_north_offshore_oregon.shp",
    },
    {
        "name": "hawaii_oahu_molokai_offshore",
        "shp": "02_hawaii_oahu_molokai_offshore.shp",
    },
    {
        "name": "bass_strait_east",
        "shp": "03_bass_strait_east.shp",
    },
]


def get_nodata(src_path: Path) -> float | None:
    ds = gdal.Open(str(src_path), gdal.GA_ReadOnly)
    if ds is None:
        raise RuntimeError(f"Failed to open source raster: {src_path}")
    nodata = ds.GetRasterBand(1).GetNoDataValue()
    ds = None
    return nodata


def crop_block(block: dict[str, str]) -> Path:
    shp_path = SHP_DIR / block["shp"]
    out_path = OUTPUT_DIR / f"{block['name']}_gebco_15arcsec.tif"

    if not SOURCE_TIF.exists():
        raise FileNotFoundError(f"GEBCO source TIF not found: {SOURCE_TIF}")
    if not shp_path.exists():
        raise FileNotFoundError(f"Shapefile not found: {shp_path}")

    nodata = get_nodata(SOURCE_TIF)
    warp_options = gdal.WarpOptions(
        format="GTiff",
        cutlineDSName=str(shp_path),
        cropToCutline=True,
        dstNodata=nodata,
        multithread=True,
        creationOptions=[
            "TILED=YES",
            "COMPRESS=DEFLATE",
            "BIGTIFF=IF_SAFER",
        ],
    )

    result = gdal.Warp(str(out_path), str(SOURCE_TIF), options=warp_options)
    if result is None:
        raise RuntimeError(f"GDAL crop failed: {SOURCE_TIF} -> {out_path}")
    result.FlushCache()
    result = None
    return out_path


def main() -> None:
    gdal.UseExceptions()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    outputs = []
    for block in tqdm(BLOCKS, desc="Cropping GEBCO 15arcsec validation DEMs"):
        outputs.append(crop_block(block))

    print("Finished cropping GEBCO 15-arcsecond validation DEMs.")
    for path in outputs:
        print(path)


if __name__ == "__main__":
    main()
