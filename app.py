#!/usr/bin/env python
"""Interactive Streamlit interface for the open-source Green-Ampt zonal workflow."""
from pathlib import Path
import json
import os
import sys
import tempfile
import zipfile

# Configure common Conda GDAL/PROJ data locations before importing GIS libraries.
_conda_prefix = Path(sys.prefix)
_gdal_data = _conda_prefix / "Library" / "share" / "gdal"
_proj_data = _conda_prefix / "Library" / "share" / "proj"
if _gdal_data.exists():
    os.environ.setdefault("GDAL_DATA", str(_gdal_data))
if _proj_data.exists():
    os.environ.setdefault("PROJ_LIB", str(_proj_data))
    os.environ.setdefault("PROJ_DATA", str(_proj_data))

import geopandas as gpd
import pandas as pd
import pydeck as pdk
import streamlit as st

from processing import get_processing_crs, run_zonal_workflow

st.set_page_config(page_title="Green Ampt GIS Processing", page_icon="🌧️", layout="wide")

st.markdown("""
<style>
[data-testid="stMainBlockContainer"] {padding: 2.5rem 2rem 2rem; max-width: 1600px;}
[data-testid="stSidebar"] {background: #eef4fa;}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {color: #19344e;}
h1 {color: #18344e; letter-spacing: -.04em;}
@media (prefers-color-scheme: dark) {
    [data-testid="stSidebar"] {background: #172b3b;}
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"], h1 {color: #e0eff8;}
}
</style>
""", unsafe_allow_html=True)


def read_uploaded_zip(uploaded_file, target_dir, label):
    """Extract a shapefile ZIP safely and return the first .shp path."""
    if uploaded_file is None:
        return None
    destination = Path(target_dir) / label
    destination.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(uploaded_file) as archive:
            for member in archive.infolist():
                member_path = Path(member.filename)
                if member_path.is_absolute() or ".." in member_path.parts:
                    raise ValueError("ZIP contains an unsafe file path.")
            archive.extractall(destination)
    except zipfile.BadZipFile as exc:
        raise ValueError(f"{label}: uploaded file is not a valid ZIP.") from exc

    shp_files = sorted(
        p for p in destination.rglob("*") if p.is_file() and p.suffix.lower() == ".shp"
    )
    if not shp_files:
        raise ValueError(
            f"{label}: no .shp file found. ZIP the complete Shapefile set, "
            "including .shp, .shx, .dbf, and .prj."
        )
    if len(shp_files) > 1:
        st.warning(f"{label}: found multiple .shp files; using {shp_files[0].name}.")
    return shp_files[0]

def get_layer_preview(shp_path, label):
    try:
        layer = gpd.read_file(shp_path)
        if layer.empty:
            raise ValueError("The layer contains no features.")
        return layer
    except Exception as exc:
        raise RuntimeError(f"Could not read {label}: {exc}") from exc

def load_upload(upload, folder, label):
    if upload is None:
        return None, None
    try:
        path = read_uploaded_zip(upload, folder, label)
        layer = get_layer_preview(path, label)
        st.caption(f"{len(layer):,} features · {layer.crs.to_string() if layer.crs else 'CRS missing'}")
        return path, layer
    except (ValueError, RuntimeError, OSError) as exc:
        st.error(str(exc))
        return None, None


def map_layer(frame, label, fill, stroke, id_field=None):
    if frame is None or frame.crs is None:
        return None, None
    features = frame.loc[frame.geometry.notna() & ~frame.geometry.is_empty].to_crs(4326)
    if features.empty:
        return None, None
    labels = features[id_field].fillna("").astype(str) if id_field else features.index.astype(str)
    data = features[[features.geometry.name]].assign(label=labels)
    return pdk.Layer(
        "GeoJsonLayer",
        json.loads(data.to_json(drop_id=True)),
        id=label,
        pickable=True,
        auto_highlight=True,
        filled=True,
        stroked=True,
        get_fill_color=fill,
        get_line_color=stroke,
        line_width_min_pixels=1,
    ), features.total_bounds


def render_map(landuse, zones, show_landuse, show_zones, id_field):
    layers = []
    bounds = []
    for visible, frame, label, fill, stroke, field in [
        (show_landuse, landuse, "Land use", [37, 121, 214, 72], [40, 99, 163, 195], None),
        (show_zones, zones, "Subbasins", [246, 164, 58, 35], [164, 86, 14, 255], id_field),
    ]:
        if visible:
            try:
                layer, extent = map_layer(frame, label, fill, stroke, field)
            except (ValueError, RuntimeError) as exc:
                st.warning(f"{label} could not be drawn on the map. {exc}")
                continue
            if layer is not None:
                layers.append(layer)
                bounds.append(extent)

    if bounds:
        west, south, east, north = zip(*bounds)
        view = pdk.data_utils.compute_view(
            [[min(west), min(south)], [max(east), max(north)]], view_proportion=0.8
        )
        view.zoom = min(view.zoom, 17)
    else:
        view = pdk.ViewState(latitude=36.15, longitude=-115.15, zoom=9)

    st.pydeck_chart(
        pdk.Deck(
            layers=layers,
            initial_view_state=view,
            map_style="light",
            tooltip={"text": "{label}"},
        ),
        height=590,
    )


st.title("Green Ampt GIS Processing")

with tempfile.TemporaryDirectory(prefix="greenampt_") as work_dir:
    work_path = Path(work_dir)
    settings = None
    with st.sidebar:
        st.header("Layers")
        lu_upload = st.file_uploader("Land use and soil", type=["zip"], key="lu_zip")
        lu_path, lu = load_upload(lu_upload, work_path, "Land use and soil")
        zones_upload = st.file_uploader("Subbasins", type=["zip"], key="zones_zip")
        zones_path, zones = load_upload(zones_upload, work_path, "Subbasins")
        with st.expander("Shapefile requirements"):
            st.write("Upload one ZIP per layer with its .shp, .shx, .dbf and .prj files.")
            st.write("At least one layer needs a projected CRS. The app aligns the layers during processing.")

        st.header("Zonal statistics")
        if lu is not None and zones is not None:
            try:
                processing_crs = get_processing_crs(lu.crs, zones.crs)
            except ValueError as exc:
                st.error(str(exc))
            else:
                id_fields = list(zones.drop(columns=zones.geometry.name).columns)
                numeric_fields = list(
                    lu.drop(columns=lu.geometry.name).select_dtypes(include="number").columns
                )
                if id_fields and numeric_fields:
                    id_field = st.selectbox(
                        "Subbasin ID", id_fields,
                        index=id_fields.index("BasinID") if "BasinID" in id_fields else 0,
                    )
                    defaults = [field for field in ["XKSAT", "PSIF", "XKSAT_N", "XKSAT_D"]
                                if field in numeric_fields]
                    value_fields = st.multiselect(
                        "Land-use value fields", numeric_fields, default=defaults or numeric_fields[:1]
                    )
                    statistic = st.selectbox("Statistic", ["MIN", "MAX", "MEAN"], index=2)
                    units = processing_crs.axis_info[0].unit_name if processing_crs.axis_info else "map units"
                    cell_size = st.number_input(
                        f"Cell size ({units})", min_value=0.000001, value=30.0, format="%.6f"
                    )
                    with st.expander("Raster options"):
                        nodata = st.number_input("NoData value", value=-9999.0)
                        st.caption(processing_crs.name)
                    settings = {
                        "id_field": id_field, "value_fields": value_fields, "statistic": statistic,
                        "cell_size": cell_size, "nodata": nodata,
                    }
                else:
                    st.error("The subbasin layer needs an ID field and the land-use layer needs a numeric field.")
        else:
            st.caption("Upload both layers to set up the analysis.")
        run_clicked = st.button(
            "Run analysis", type="primary", width="stretch",
            disabled=not settings or not settings["value_fields"],
        )

    map_tab, attributes_tab, results_tab = st.tabs(["Map", "Attributes", "Results"])
    with map_tab:
        show_landuse = False
        show_zones = False
        if lu is not None or zones is not None:
            left, right = st.columns(2)
            if lu is not None:
                show_landuse = left.checkbox("Land use and soil · blue", value=True)
            if zones is not None:
                show_zones = right.checkbox("Subbasins · amber", value=True)
        else:
            st.caption("Upload a layer to locate and inspect it on the map.")
        render_map(lu, zones, show_landuse, show_zones, settings["id_field"] if settings else None)

    with attributes_tab:
        if lu is None and zones is None:
            st.info("Upload a layer to view its attributes.")
        for title, frame in [("Land use and soil", lu), ("Subbasins", zones)]:
            if frame is not None:
                st.subheader(title)
                st.dataframe(frame.drop(columns=frame.geometry.name), hide_index=True)

    with results_tab:
        # UploadedFile IDs distinguish different uploads with the same name.
        upload_ids = tuple(getattr(upload, "file_id", id(upload)) for upload in (lu_upload, zones_upload))
        signature = (upload_ids, settings)
        if st.session_state.get("result_signature") != signature or run_clicked:
            st.session_state.pop("analysis_result", None)
        if run_clicked:
            progress = st.sidebar.progress(0, text="Preparing input layers…")
            try:
                st.session_state.analysis_result = run_zonal_workflow(
                    lu_path=lu_path,
                    zones_path=zones_path,
                    output_dir=work_path / "results",
                    progress_callback=lambda pct, msg: progress.progress(pct, text=msg),
                    **settings,
                )
                st.session_state.result_signature = signature
                progress.progress(100, text="Analysis complete. Open Results to download.")
            except Exception as exc:
                progress.empty()
                st.sidebar.error(f"Processing failed. {exc}")
        result = st.session_state.get("analysis_result")
        if result is None:
            st.info("Run the analysis to see subbasin statistics and download outputs.")
        else:
            st.subheader("Subbasin statistics")
            st.dataframe(result["table"], hide_index=True)
            download_columns = st.columns(3)
            for column, label, data, filename, mime in [
                (download_columns[0], "Excel", "xlsx_bytes", "GA_Zonal_Statistics.xlsx",
                 "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
                (download_columns[1], "CSV", "csv_bytes", "GA_Zonal_Statistics.csv", "text/csv"),
                (download_columns[2], "Complete ZIP with COGs", "zip_bytes", "GreenAmpt_Results.zip", "application/zip"),
            ]:
                column.download_button(label, result[data], filename, mime, on_click="ignore")
