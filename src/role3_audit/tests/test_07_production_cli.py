"""Synthetic end-to-end CLI test for control construction, not study evidence."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import geopandas as gpd
from shapely.geometry import box

SCRIPT = Path(__file__).resolve().parents[1] / "07_build_stratified_controls.py"
spec = importlib.util.spec_from_file_location("controls_cli", SCRIPT)
controls = importlib.util.module_from_spec(spec); sys.modules[spec.name] = controls; spec.loader.exec_module(controls)


def test_cli_writes_zones_and_keeps_roads_empty_without_surface_input(tmp_path):
    buildings = tmp_path / "buildings.geojson"
    veg = tmp_path / "vegetation.geojson"
    coverage = tmp_path / "coverage.geojson"
    crs = "EPSG:32635"
    gpd.GeoDataFrame({"bid": ["edge", "far"], "height": [3, 5]},
        geometry=[box(16, 0, 17, 1), box(20, 0, 21, 1)], crs=crs).to_file(buildings, driver="GeoJSON")
    gpd.GeoDataFrame({}, geometry=[box(0, 0, 1, 1)], crs=crs).to_file(veg, driver="GeoJSON")
    gpd.GeoDataFrame({}, geometry=[box(-100, -100, 100, 100)], crs=crs).to_file(coverage, driver="GeoJSON")
    out = tmp_path / "outputs"
    assert controls.main(["--buildings", f"osm={buildings}", "--vegetation", str(veg),
        "--vegetation-coverage", str(coverage), "--coverage-complete", "--id-field", "bid",
        "--output-dir", str(out)]) == 0
    osm_buildings = gpd.read_file(out / "osm_buildings_east.geojson")
    zone1 = gpd.read_file(out / "zone1_pure_builtup.geojson")
    zone2 = gpd.read_file(out / "zone2_canopy_spillover.geojson")
    assert len(zone1) == 1 and zone1.iloc[0]["source_id"] == controls.feature_identity("osm", "building", buildings, "far", 1)
    assert len(zone2) == 1 and zone2.iloc[0]["distance_m"] == 15.0
    assert set(osm_buildings["source"]) == {"osm"}
    assert set(osm_buildings["source_labels"]) == {"osm"}
    assert zone1.crs.to_epsg() == zone2.crs.to_epsg() == 32635
    assert not (out / "osm_roads_east.geojson").exists()
    assert (out / "unknown_controls.geojson").is_file()
    assert (out / "unknown_and_excluded_controls.csv").is_file()


def test_empty_vegetation_reference_cannot_verify_absence_or_make_zone1(tmp_path):
    buildings = tmp_path / "buildings.geojson"
    vegetation = tmp_path / "empty_vegetation.geojson"
    coverage = tmp_path / "coverage.geojson"
    crs = "EPSG:32635"
    gpd.GeoDataFrame({"bid": ["far"]}, geometry=[box(100, 0, 101, 1)], crs=crs).to_file(buildings, driver="GeoJSON")
    gpd.GeoDataFrame({}, geometry=[], crs=crs).to_file(vegetation, driver="GeoJSON")
    gpd.GeoDataFrame({}, geometry=[box(-100, -100, 1000, 1000)], crs=crs).to_file(coverage, driver="GeoJSON")
    out = tmp_path / "outputs"
    assert controls.main(["--buildings", f"osm={buildings}", "--vegetation", str(vegetation),
        "--vegetation-coverage", str(coverage), "--coverage-complete", "--id-field", "bid",
        "--output-dir", str(out)]) == 0
    unknown = gpd.read_file(out / "unknown_controls.geojson")
    assert len(unknown) == 1
    assert unknown.iloc[0].zone == "unknown"
    assert unknown.iloc[0].coverage_status == "unverified"
    assert gpd.read_file(out / "zone1_pure_builtup.geojson").empty
