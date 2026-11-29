#!/usr/bin/env python3
"""
Export four 1°x1° validation blocks selected from external 1-arcsecond datasets.

The selected blocks are:
    1. U.S. Atlantic side (as far north as practical within available coverage)
    2. U.S. Pacific side (as far north as practical within available coverage)
    3. Hawaii side
    4. Bass Strait

Outputs:
    - One individual shapefile per selected block

How to use:
    python scripts/export_1arcsec_validation_blocks_shp.py
"""

from __future__ import annotations

from pathlib import Path

from osgeo import ogr, osr


OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs/validation_blocks_1arcsec/individual"
EPSG = 4326

VALIDATION_BLOCKS = [
    {
        "name": "us_atlantic_north_gulf_of_maine",
        "source_tif": "American_1.tif",
        "lon_min": -69.0,
        "lon_max": -68.0,
        "lat_min": 44.0,
        "lat_max": 45.0,
        "note": "Chosen to represent the northern U.S. Atlantic side as far north as practical within available coverage.",
    },
    {
        "name": "us_pacific_north_offshore_oregon",
        "source_tif": "American_7.tif",
        "lon_min": -125.25,
        "lon_max": -124.25,
        "lat_min": 42.5,
        "lat_max": 43.5,
        "note": "Re-selected to reduce land fraction while retaining northern U.S. Pacific coastal context.",
    },
    {
        "name": "hawaii_oahu_molokai_offshore",
        "source_tif": "American_10.tif",
        "lon_min": -158.0,
        "lon_max": -157.0,
        "lat_min": 20.25,
        "lat_max": 21.25,
        "note": "Re-selected near the Hawaii island chain to avoid excessive land coverage in the 1°x1° window.",
    },
    {
        "name": "bass_strait_east",
        "source_tif": "Bass_Strait_Bathymetry_2022_30m_Unknown_cog.tif",
        "lon_min": 147.5,
        "lon_max": 148.5,
        "lat_min": -40.75,
        "lat_max": -39.75,
        "note": "Best shallow-water 1°x1° candidate in the Bass Strait dataset.",
    },
]


def delete_existing_shapefile(path: Path) -> None:
    driver = ogr.GetDriverByName("ESRI Shapefile")
    if driver is None:
        raise RuntimeError("ESRI Shapefile driver is not available.")
    if path.exists():
        driver.DeleteDataSource(str(path))


def clear_existing_outputs(output_dir: Path) -> None:
    for ext in (".shp", ".shx", ".dbf", ".prj", ".cpg"):
        for path in output_dir.glob(f"*{ext}"):
            path.unlink()


def create_spatial_ref() -> osr.SpatialReference:
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(EPSG)
    return srs


def create_polygon_geom(lon_min: float, lon_max: float, lat_min: float, lat_max: float) -> ogr.Geometry:
    ring = ogr.Geometry(ogr.wkbLinearRing)
    ring.AddPoint(lon_min, lat_min)
    ring.AddPoint(lon_max, lat_min)
    ring.AddPoint(lon_max, lat_max)
    ring.AddPoint(lon_min, lat_max)
    ring.AddPoint(lon_min, lat_min)
    poly = ogr.Geometry(ogr.wkbPolygon)
    poly.AddGeometry(ring)
    return poly


def create_layer(ds: ogr.DataSource, layer_name: str, srs: osr.SpatialReference) -> ogr.Layer:
    layer = ds.CreateLayer(layer_name, srs=srs, geom_type=ogr.wkbPolygon)
    if layer is None:
        raise RuntimeError(f"Failed to create layer: {layer_name}")

    fields = [
        ("block_id", ogr.OFTInteger),
        ("name", ogr.OFTString),
        ("src_tif", ogr.OFTString),
        ("lon_min", ogr.OFTReal),
        ("lon_max", ogr.OFTReal),
        ("lat_min", ogr.OFTReal),
        ("lat_max", ogr.OFTReal),
        ("note", ogr.OFTString),
    ]
    for field_name, field_type in fields:
        field_defn = ogr.FieldDefn(field_name, field_type)
        if field_name in {"name", "src_tif"}:
            field_defn.SetWidth(96)
        if field_name == "note":
            field_defn.SetWidth(254)
        if layer.CreateField(field_defn) != 0:
            raise RuntimeError(f"Failed to create field: {field_name}")
    return layer


def write_feature(layer: ogr.Layer, block_id: int, block: dict) -> None:
    feature_defn = layer.GetLayerDefn()
    feature = ogr.Feature(feature_defn)
    feature.SetField("block_id", int(block_id))
    feature.SetField("name", str(block["name"]))
    feature.SetField("src_tif", str(block["source_tif"]))
    feature.SetField("lon_min", float(block["lon_min"]))
    feature.SetField("lon_max", float(block["lon_max"]))
    feature.SetField("lat_min", float(block["lat_min"]))
    feature.SetField("lat_max", float(block["lat_max"]))
    feature.SetField("note", str(block["note"]))
    feature.SetGeometry(
        create_polygon_geom(
            float(block["lon_min"]),
            float(block["lon_max"]),
            float(block["lat_min"]),
            float(block["lat_max"]),
        )
    )
    if layer.CreateFeature(feature) != 0:
        raise RuntimeError(f"Failed to create feature for block: {block['name']}")
    feature = None


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    clear_existing_outputs(OUTPUT_DIR)
    srs = create_spatial_ref()
    driver = ogr.GetDriverByName("ESRI Shapefile")
    if driver is None:
        raise RuntimeError("ESRI Shapefile driver is not available.")

    for block_id, block in enumerate(VALIDATION_BLOCKS):
        shp_path = OUTPUT_DIR / f"{block_id:02d}_{block['name']}.shp"
        delete_existing_shapefile(shp_path)
        ds = driver.CreateDataSource(str(shp_path))
        if ds is None:
            raise RuntimeError(f"Failed to create shapefile: {shp_path}")
        layer = create_layer(ds, block["name"], srs)
        write_feature(layer, block_id, block)
        ds = None

    print("Finished.")
    print(f"Output dir: {OUTPUT_DIR}")
    print("Blocks:")
    for block_id, block in enumerate(VALIDATION_BLOCKS):
        print(
            f"  {block_id}: {block['name']} | "
            f"lon[{block['lon_min']}, {block['lon_max']}], "
            f"lat[{block['lat_min']}, {block['lat_max']}] | "
            f"src={block['source_tif']}"
        )


if __name__ == "__main__":
    main()
