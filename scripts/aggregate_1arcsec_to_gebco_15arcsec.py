#!/usr/bin/env python3
"""
Aggregate cropped 1-arcsecond external validation DEMs to the corresponding
GEBCO 15-arcsecond grids for scale-consistent comparison.

The output rasters use the same extent, resolution, and dimensions as the
cropped GEBCO 15-arcsecond rasters.

Outputs:
    outputs/validation_blocks_1arcsec/reference_15arcsec/
"""

from __future__ import annotations

from pathlib import Path

from osgeo import gdal
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_1ARCSEC_DIR = PROJECT_ROOT / "outputs/validation_blocks_1arcsec/cropped_1arcsec"
REF_15ARCSEC_DIR = PROJECT_ROOT / "outputs/validation_blocks_1arcsec/cropped_gebco_15arcsec"
OUTPUT_DIR = PROJECT_ROOT / "outputs/validation_blocks_1arcsec/reference_15arcsec"

BLOCKS = [
    "us_atlantic_north_gulf_of_maine",
    "us_pacific_north_offshore_oregon",
    "hawaii_oahu_molokai_offshore",
    "bass_strait_east",
]


def raster_bounds(ds: gdal.Dataset) -> tuple[float, float, float, float]:
    gt = ds.GetGeoTransform()
    x_min = gt[0]
    y_max = gt[3]
    x_max = gt[0] + ds.RasterXSize * gt[1]
    y_min = gt[3] + ds.RasterYSize * gt[5]
    return x_min, y_min, x_max, y_max


def aggregate_block(name: str) -> Path:
    src_path = SRC_1ARCSEC_DIR / f"{name}_1arcsec.tif"
    ref_path = REF_15ARCSEC_DIR / f"{name}_gebco_15arcsec.tif"
    out_path = OUTPUT_DIR / f"{name}_reference_15arcsec_mean.tif"

    if not src_path.exists():
        raise FileNotFoundError(f"1-arcsecond source not found: {src_path}")
    if not ref_path.exists():
        raise FileNotFoundError(f"GEBCO reference grid not found: {ref_path}")

    ref_ds = gdal.Open(str(ref_path), gdal.GA_ReadOnly)
    if ref_ds is None:
        raise RuntimeError(f"Failed to open GEBCO reference grid: {ref_path}")

    gt = ref_ds.GetGeoTransform()
    x_res = gt[1]
    y_res = abs(gt[5])
    bounds = raster_bounds(ref_ds)
    x_size = ref_ds.RasterXSize
    y_size = ref_ds.RasterYSize
    projection = ref_ds.GetProjection()
    ref_nodata = ref_ds.GetRasterBand(1).GetNoDataValue()
    ref_ds = None

    warp_options = gdal.WarpOptions(
        format="GTiff",
        outputBounds=bounds,
        xRes=x_res,
        yRes=y_res,
        width=x_size,
        height=y_size,
        dstSRS=projection,
        resampleAlg=gdal.GRA_Average,
        srcNodata=None,
        dstNodata=ref_nodata,
        multithread=True,
        creationOptions=[
            "TILED=YES",
            "COMPRESS=DEFLATE",
            "BIGTIFF=IF_SAFER",
        ],
    )

    result = gdal.Warp(str(out_path), str(src_path), options=warp_options)
    if result is None:
        raise RuntimeError(f"GDAL aggregation failed: {src_path} -> {out_path}")
    result.FlushCache()
    result = None
    return out_path


def main() -> None:
    gdal.UseExceptions()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    outputs = []
    for name in tqdm(BLOCKS, desc="Aggregating 1arcsec to GEBCO 15arcsec"):
        outputs.append(aggregate_block(name))

    print("Finished aggregating 1-arcsecond DEMs to 15-arcsecond grids.")
    for path in outputs:
        print(path)


if __name__ == "__main__":
    main()
