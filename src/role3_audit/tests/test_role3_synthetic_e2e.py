"""Synthetic 07→08→09 workflow test; no Bucharest data or findings."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

ROOT = Path(__file__).resolve().parents[1]


def load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    module = importlib.util.module_from_spec(spec); sys.modules[name] = module; spec.loader.exec_module(module)
    return module


controls = load("e2e_controls", "07_build_stratified_controls.py")
scoring = load("e2e_scoring", "08_score_crowns_and_controls.py")
figures = load("e2e_figures", "09_generate_paper_figures.py")


def test_synthetic_controls_scoring_to_figure(tmp_path):
    crs = "EPSG:32635"
    buildings = tmp_path / "buildings.geojson"; vegetation = tmp_path / "veg.geojson"
    coverage = tmp_path / "coverage.geojson"; output_vectors = tmp_path / "vectors"
    gpd.GeoDataFrame({"bid": ["near", "far"]},
        geometry=[box(16, 0, 17, 1), box(30, 0, 31, 1)], crs=crs).to_file(buildings, driver="GeoJSON")
    gpd.GeoDataFrame({}, geometry=[box(0, 0, 1, 1)], crs=crs).to_file(vegetation, driver="GeoJSON")
    gpd.GeoDataFrame({}, geometry=[box(-100, -100, 100, 100)], crs=crs).to_file(coverage, driver="GeoJSON")
    assert controls.main(["--buildings", f"osm={buildings}", "--vegetation", str(vegetation),
        "--vegetation-coverage", str(coverage), "--coverage-complete", "--id-field", "bid",
        "--output-dir", str(output_vectors)]) == 0
    layers = [gpd.read_file(output_vectors / "zone1_pure_builtup.geojson"),
              gpd.read_file(output_vectors / "zone2_canopy_spillover.geojson")]
    feature_layer = gpd.GeoDataFrame(__import__("pandas").concat(layers, ignore_index=True), crs=crs)
    controls_path = tmp_path / "controls.geojson"
    feature_layer.to_file(controls_path, driver="GeoJSON")

    prediction = tmp_path / "synthetic_chmv2.tif"
    values = np.arange(1600, dtype=np.float32).reshape(40, 40) / 10
    transform = from_origin(0, 40, 1, 1)
    with rasterio.open(prediction, "w", driver="GTiff", width=40, height=40, count=1,
            dtype="float32", crs=crs, transform=transform, nodata=-9999) as dst:
        dst.write(values, 1); dst.set_band_description(1, "canopy_height_m"); dst.update_tags(units="metres")
    table_dir = tmp_path / "tables"
    assert scoring.main(["--controls", str(output_vectors / "zone1_pure_builtup.geojson"),
                         str(output_vectors / "zone2_canopy_spillover.geojson"),
                         "--predictions", str(prediction), "--output-dir", str(table_dir)]) == 0
    import pandas as pd
    frame = pd.read_csv(table_dir / "all_feature_statistics.csv")
    frame["exclusion_reason"] = frame["exclusion_reason"].astype("string").fillna("")
    table = frame.to_dict("records")
    assert len(list(table_dir.glob("controls_*.csv"))) == 2
    summary = scoring.control_threshold_summary(table, [1.0, 2.0])
    assert {row["zone"] for row in summary} == {"zone1", "zone2"}
    index = figures.generate(table_dir, tmp_path / "figures")
    assert len(index) == 1 and index[0]["sample_count"] == 2
    assert (tmp_path / "figures" / index[0]["filename"]).is_file()
