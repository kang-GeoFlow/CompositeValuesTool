"""Open-source GIS processing for the Green-Ampt web application."""
from contextlib import closing
from pathlib import Path
import math
import sqlite3
import time
import zipfile

import geopandas as gpd
import pandas as pd
from rasterio.features import rasterize
from rasterio.io import MemoryFile
from rasterio.shutil import copy as copy_raster
from rasterio.transform import from_origin
from rasterstats import zonal_stats


STAT_MAP = {"MIN": "min", "MAX": "max", "MEAN": "mean"}


def get_processing_crs(landuse_crs, subbasins_crs):
    """Choose the projected CRS used for raster cells and zonal statistics."""
    if landuse_crs is None:
        raise ValueError("The land-use layer has no readable CRS. Include its .prj file.")
    if subbasins_crs is None:
        raise ValueError("The subbasin layer has no readable CRS. Include its .prj file.")
    if landuse_crs.is_projected:
        return landuse_crs
    if subbasins_crs.is_projected:
        return subbasins_crs
    raise ValueError("At least one input layer must have a projected CRS for raster cell size.")


def _validate(lu, zones, id_field, value_fields, cell_size):
    if lu.empty or zones.empty:
        raise ValueError("Input layers cannot be empty.")
    if id_field not in zones.columns:
        raise ValueError(f"Subbasin ID field not found: {id_field}")
    for field in value_fields:
        if field not in lu.columns:
            raise ValueError(f"Land-use value field not found: {field}")
        if not pd.api.types.is_numeric_dtype(lu[field]):
            raise ValueError(f"Selected field is not numeric: {field}")
    if not math.isfinite(cell_size) or cell_size <= 0:
        raise ValueError("Cell size must be a positive number.")


def _create_raster(lu, field, cell_size, tif_path, nodata):
    data = lu.loc[
        lu.geometry.notna() & ~lu.geometry.is_empty, [field, lu.geometry.name]
    ].copy()
    values = pd.to_numeric(data[field], errors="coerce")
    valid = values.notna()
    data = data.loc[valid]
    values = values.loc[valid]
    if data.empty:
        raise ValueError(f"No numeric values for field {field}.")

    minx, miny, maxx, maxy = data.total_bounds
    width = max(1, math.ceil((maxx - minx) / cell_size))
    height = max(1, math.ceil((maxy - miny) / cell_size))
    transform = from_origin(minx, maxy, cell_size, cell_size)
    shapes = [(geom, float(value)) for geom, value in zip(data.geometry, values)]
    array = rasterize(
        shapes,
        out_shape=(height, width),
        transform=transform,
        fill=nodata,
        all_touched=False,
        dtype="float32",
    )
    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": 1,
        "dtype": "float32",
        "crs": lu.crs,
        "transform": transform,
        "nodata": nodata,
    }
    with MemoryFile() as memory:
        with memory.open(**profile) as source:
            source.write(array, 1)
        with memory.open() as source:
            copy_raster(
                source,
                tif_path,
                driver="COG",
                COMPRESS="DEFLATE",
                BLOCKSIZE=512,
                RESAMPLING="NEAREST",
                BIGTIFF="IF_SAFER",
            )


def run_zonal_workflow(
    lu_path,
    zones_path,
    id_field,
    value_fields,
    statistic,
    cell_size,
    nodata=-9999.0,
    output_dir=None,
    progress_callback=None,
):
    """Run polygon rasterization and subbasin zonal statistics."""
    started = time.time()
    statistic = statistic.upper()
    if statistic not in STAT_MAP:
        raise ValueError("Statistic must be MIN, MAX, or MEAN.")
    if not value_fields:
        raise ValueError("Select at least one numeric land-use field.")

    output_dir = Path(output_dir or "GA_TIFF")
    output_dir.mkdir(parents=True, exist_ok=True)

    def report(percent, message):
        if progress_callback:
            progress_callback(percent, message)

    report(5, "Reading input polygons...")
    lu = gpd.read_file(lu_path)
    zones = gpd.read_file(zones_path)
    _validate(lu, zones, id_field, value_fields, cell_size)
    processing_crs = get_processing_crs(lu.crs, zones.crs)
    if lu.crs != processing_crs:
        report(8, "Reprojecting land-use polygons to the processing CRS...")
        lu = lu.to_crs(processing_crs)
    if zones.crs != processing_crs:
        report(8, "Reprojecting subbasin polygons to the processing CRS...")
        zones = zones.to_crs(processing_crs)

    zones = zones.loc[zones.geometry.notna() & ~zones.geometry.is_empty].copy()
    if zones.empty:
        raise ValueError("No valid subbasin geometries remain after filtering.")

    master = zones[[id_field]].drop_duplicates().copy()
    db_path = output_dir / "zonal_statistics.sqlite"
    if db_path.exists():
        db_path.unlink()

    with closing(sqlite3.connect(db_path)) as connection, connection:
        for index, field in enumerate(value_fields):
            percent = 10 + int(70 * index / max(1, len(value_fields)))
            report(percent, f"Creating raster and calculating zonal statistics: {field}")
            tif_path = output_dir / f"{field}.tif"
            _create_raster(lu, field, cell_size, tif_path, nodata)
            stats = zonal_stats(
                zones,
                str(tif_path),
                stats=["min", "max", "mean"],
                nodata=nodata,
                all_touched=False,
            )
            result = pd.DataFrame(stats)
            result.insert(0, id_field, zones[id_field].values)
            result.to_sql(f"ZonalStats_{field}", connection, if_exists="replace", index=False)
            selected = result[[id_field, STAT_MAP[statistic]]].rename(
                columns={STAT_MAP[statistic]: field}
            )
            master = master.merge(selected, on=id_field, how="left")

    report(85, "Creating Excel and CSV files...")
    xlsx_path = output_dir / "GA_Zonal_Statistics.xlsx"
    csv_path = output_dir / "GA_Zonal_Statistics.csv"
    master.to_excel(xlsx_path, index=False)
    master.to_csv(csv_path, index=False, encoding="utf-8-sig")

    zip_path = output_dir / "GreenAmpt_Results.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(output_dir.iterdir()):
            if path.is_file() and path != zip_path:
                archive.write(path, arcname=path.name)

    report(95, "Preparing downloads...")
    xlsx_bytes = xlsx_path.read_bytes()
    csv_bytes = csv_path.read_bytes()
    zip_bytes = zip_path.read_bytes()

    return {
        "table": master,
        "xlsx_bytes": xlsx_bytes,
        "csv_bytes": csv_bytes,
        "zip_bytes": zip_bytes,
        "elapsed_seconds": time.time() - started,
    }
