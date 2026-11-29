#!/usr/bin/env python3
"""
Crop the four external 1-arcsecond validation DEMs by their corresponding
validation-block shapefiles.

Outputs:
    outputs/validation_blocks_1arcsec/cropped_1arcsec/
"""

from __future__ import annotations

from pathlib import Path

from osgeo import gdal
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = Path(__file__).resolve().parents[1] / "data/external_1arcsec"
SHP_DIR = PROJECT_ROOT / "outputs/validation_blocks_1arcsec/individual"
OUTPUT_DIR = PROJECT_ROOT / "outputs/validation_blocks_1arcsec/cropped_1arcsec"

BLOCKS = [
    {
        "name": "us_atlantic_north_gulf_of_maine",
        "source_tif": "American_1.tif",
        "shp": "00_us_atlantic_north_gulf_of_maine.shp",
    },
    {
        "name": "us_pacific_north_offshore_oregon",
        "source_tif": "American_7.tif",
        "shp": "01_us_pacific_north_offshore_oregon.shp",
    },
    {
        "name": "hawaii_oahu_molokai_offshore",
        "source_tif": "American_10.tif",
        "shp": "02_hawaii_oahu_molokai_offshore.shp",
    },
    {
        "name": "bass_strait_east",
        "source_tif": "Bass_Strait_Bathymetry_2022_30m_Unknown_cog.tif",
        "shp": "03_bass_strait_east.shp",
    },
]


def get_nodata(src_path: Path) -> float | None:
    ds = gdal.Open(str(src_path), gdal.GA_ReadOnly)
    if ds is None:
        raise RuntimeError(f"Failed to open source raster: {src_path}")
    band = ds.GetRasterBand(1)
    nodata = band.GetNoDataValue()
    ds = None
    return nodata


def crop_block(block: dict[str, str]) -> Path:
    src_path = SOURCE_DIR / block["source_tif"]
    shp_path = SHP_DIR / block["shp"]
    out_path = OUTPUT_DIR / f"{block['name']}_1arcsec.tif"

    if not src_path.exists():
        raise FileNotFoundError(f"Source TIF not found: {src_path}")
    if not shp_path.exists():
        raise FileNotFoundError(f"Shapefile not found: {shp_path}")

    nodata = get_nodata(src_path)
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

    result = gdal.Warp(str(out_path), str(src_path), options=warp_options)
    if result is None:
        raise RuntimeError(f"GDAL crop failed: {src_path} -> {out_path}")
    result.FlushCache()
    result = None
    return out_path


def main() -> None:
    gdal.UseExceptions()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    outputs = []
    for block in tqdm(BLOCKS, desc="Cropping 1arcsec validation DEMs"):
        outputs.append(crop_block(block))

    print("Finished cropping 1-arcsecond validation DEMs.")
    for path in outputs:
        print(path)


if __name__ == "__main__":
    main()
