"""Regression tests for source-specific Script 07 exports."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import box

SCRIPT = Path(__file__).resolve().parents[1] / "07_build_stratified_controls.py"
spec = importlib.util.spec_from_file_location("source_export_controls", SCRIPT)
controls = importlib.util.module_from_spec(spec)
assert spec is not None and spec.loader is not None
sys.modules[spec.name] = controls
spec.loader.exec_module(controls)
CRS = "EPSG:32635"


def write_vectors(tmp_path, name, rows, geometries):
    path = tmp_path / name
    gpd.GeoDataFrame(rows, geometry=geometries, crs=CRS).to_file(path, driver="GeoJSON")
    return path


def setup_reference(tmp_path):
    vegetation = write_vectors(tmp_path, "vegetation.geojson", {}, [box(0, 0, 1, 1)])
    coverage = write_vectors(tmp_path, "coverage.geojson", {}, [box(-100, -100, 100, 100)])
    return vegetation, coverage


def run(tmp_path, buildings, *, roads=()):
    vegetation, coverage = setup_reference(tmp_path)
    args = []
    for source, path in buildings:
        args += ["--buildings", f"{source}={path}"]
    for source, path in roads:
        args += ["--roads", f"{source}={path}"]
    return controls.main(args + ["--vegetation", str(vegetation), "--vegetation-coverage", str(coverage),
        "--coverage-complete", "--id-field", "sid", "--output-dir", str(tmp_path / "out")])


def as_json_property(value):
    return json.loads(value) if isinstance(value, str) else value


def test_osm_only_uses_source_specific_filename_and_attributes(tmp_path):
    path = write_vectors(tmp_path, "osm.geojson", {"sid": ["o-1"], "osm_name": ["market"]},
                         [box(16, 0, 17, 1)])
    assert run(tmp_path, [("osm", path)]) == 0
    frame = gpd.read_file(tmp_path / "out/osm_buildings_east.geojson")
    assert len(frame) == 1
    assert frame.iloc[0]["source"] == "osm"
    assert frame.iloc[0]["source_labels"] == "osm"
    assert frame.iloc[0]["source_id"] == controls.feature_identity("osm", "building", path, "o-1", 0)
    assert frame.iloc[0]["osm_name"] == "market"
    assert not (tmp_path / "out/gba_buildings_east.geojson").exists()


def test_gba_only_uses_gba_filename_and_does_not_default_to_osm(tmp_path):
    path = write_vectors(tmp_path, "gba.geojson", {"sid": ["g-1"], "gba_ref": ["block-7"]},
                         [box(30, 0, 31, 1)])
    assert run(tmp_path, [("gba", path)]) == 0
    frame = gpd.read_file(tmp_path / "out/gba_buildings_east.geojson")
    assert len(frame) == 1
    assert frame.iloc[0]["source"] == "gba"
    assert frame.iloc[0]["source_id"] == controls.feature_identity("gba", "building", path, "g-1", 0)
    assert frame.iloc[0]["gba_ref"] == "block-7"
    assert not (tmp_path / "out/osm_buildings_east.geojson").exists()


def test_osm_and_gba_are_exported_separately_and_zones_keep_attributes(tmp_path):
    osm = write_vectors(tmp_path, "osm.geojson", {"sid": ["o-near"], "osm_tag": ["a"]},
                        [box(16, 0, 17, 1)])
    gba = write_vectors(tmp_path, "gba.geojson", {"sid": ["g-far"], "gba_tag": ["b"]},
                        [box(30, 0, 31, 1)])
    assert run(tmp_path, [("osm", osm), ("gba", gba)]) == 0
    osm_frame = gpd.read_file(tmp_path / "out/osm_buildings_east.geojson")
    gba_frame = gpd.read_file(tmp_path / "out/gba_buildings_east.geojson")
    assert set(osm_frame.source) == {"osm"}
    assert set(gba_frame.source) == {"gba"}
    assert not osm_frame.source_id.str.startswith("gba:").any()
    assert set(osm_frame.source_id) == {controls.feature_identity("osm", "building", osm, "o-near", 0)}
    assert set(gba_frame.source_id) == {controls.feature_identity("gba", "building", gba, "g-far", 0)}

    zone1 = gpd.read_file(tmp_path / "out/zone1_pure_builtup.geojson")
    zone2 = gpd.read_file(tmp_path / "out/zone2_canopy_spillover.geojson")
    assert zone1.iloc[0]["source"] == "gba" and zone1.iloc[0]["gba_tag"] == "b"
    assert zone2.iloc[0]["source"] == "osm" and zone2.iloc[0]["osm_tag"] == "a"
    assert zone1.iloc[0]["distance_m"] > 15
    assert zone2.iloc[0]["distance_m"] == 15


def test_exact_cross_source_duplicate_keeps_each_source_export_and_combined_provenance(tmp_path):
    osm = write_vectors(tmp_path, "osm.geojson", {"sid": ["o-1"], "osm_attr": ["left"]},
                        [box(16, 0, 17, 1)])
    gba = write_vectors(tmp_path, "gba.geojson", {"sid": ["g-1"], "gba_attr": ["right"]},
                        [box(16, 0, 17, 1)])
    assert run(tmp_path, [("osm", osm), ("gba", gba)]) == 0
    for label, attr, value in (("osm", "osm_attr", "left"), ("gba", "gba_attr", "right")):
        frame = gpd.read_file(tmp_path / f"out/{label}_buildings_east.geojson")
        assert len(frame) == 1 and frame.iloc[0].source == label
        assert frame.iloc[0].source_labels == label
        assert frame.iloc[0][attr] == value
    zone2 = gpd.read_file(tmp_path / "out/zone2_canopy_spillover.geojson")
    assert len(zone2) == 1
    row = zone2.iloc[0]
    assert row.source == "multiple"
    assert row.source_labels == "gba,osm"
    provenance = as_json_property(row.duplicate_source_provenance)
    assert {item["source_id"] for item in provenance} == {controls.feature_identity("osm", "building", osm, "o-1", 0), controls.feature_identity("gba", "building", gba, "g-1", 0)}
    assert {item["attributes"].get("osm_attr") for item in provenance} == {"left", None}
    assert {item["attributes"].get("gba_attr") for item in provenance} == {"right", None}


def test_same_source_files_combine_in_stable_path_order(tmp_path):
    first = write_vectors(tmp_path, "a.geojson", {"sid": ["a"], "tag": ["A"]},
                          [box(16, 0, 17, 1)])
    second = write_vectors(tmp_path, "b.geojson", {"sid": ["b"], "tag": ["B"]},
                           [box(30, 0, 31, 1)])
    assert run(tmp_path, [("osm", second), ("osm", first)]) == 0
    frame = gpd.read_file(tmp_path / "out/osm_buildings_east.geojson")
    assert list(frame.source_id) == [controls.feature_identity("osm", "building", first, "a", 0), controls.feature_identity("osm", "building", second, "b", 0)]
    assert list(frame.tag) == ["A", "B"]


def test_same_source_duplicate_surfaces_are_deduplicated_with_all_ids(tmp_path):
    first = write_vectors(tmp_path, "a.geojson", {"sid": ["a"], "tag": ["A"]},
                          [box(16, 0, 17, 1)])
    second = write_vectors(tmp_path, "b.geojson", {"sid": ["b"], "tag": ["B"]},
                           [box(16, 0, 17, 1)])
    assert run(tmp_path, [("osm", first), ("osm", second)]) == 0
    frame = gpd.read_file(tmp_path / "out/osm_buildings_east.geojson")
    assert len(frame) == 1
    assert frame.iloc[0].source == "osm"
    assert frame.iloc[0].source_id == "|".join([controls.feature_identity("osm", "building", first, "a", 0), controls.feature_identity("osm", "building", second, "b", 0)])
    provenance = as_json_property(frame.iloc[0].duplicate_source_provenance)
    assert {item["source_id"] for item in provenance} == {controls.feature_identity("osm", "building", first, "a", 0), controls.feature_identity("osm", "building", second, "b", 0)}


def test_source_labels_reject_path_traversal_case_aliases_and_missing_label(tmp_path):
    path = write_vectors(tmp_path, "roads.geojson", {"sid": ["r1"]}, [box(16, 0, 17, 1)])
    vegetation, coverage = setup_reference(tmp_path)
    common = ["--vegetation", str(vegetation), "--vegetation-coverage", str(coverage),
              "--coverage-complete", "--id-field", "sid", "--output-dir", str(tmp_path / "out")]
    for source_spec in (f"../escape={path}", f"OSM={path}", f"={path}", f"{'a' * 49}={path}"):
        with pytest.raises(SystemExit):
            controls.main(["--buildings", source_spec, *common])
    assert not (tmp_path / "escape_buildings_east.geojson").exists()


def test_existing_source_filename_collision_requires_explicit_overwrite(tmp_path):
    path = write_vectors(tmp_path, "osm.geojson", {"sid": ["o-1"]}, [box(16, 0, 17, 1)])
    output = tmp_path / "out"
    output.mkdir()
    (output / "osm_buildings_east.geojson").write_text("preserve me", encoding="utf-8")
    vegetation, coverage = setup_reference(tmp_path)
    with pytest.raises(FileExistsError, match="pass --overwrite"):
        controls.main(["--buildings", f"osm={path}", "--vegetation", str(vegetation),
            "--vegetation-coverage", str(coverage), "--coverage-complete", "--id-field", "sid",
            "--output-dir", str(output)])
    assert (output / "osm_buildings_east.geojson").read_text(encoding="utf-8") == "preserve me"


def test_road_exports_use_the_actual_source_label(tmp_path):
    building = write_vectors(tmp_path, "buildings.geojson", {"sid": ["b1"]}, [box(16, 0, 17, 1)])
    road = write_vectors(tmp_path, "roads.geojson", {"sid": ["r1"], "road_type": ["primary"]},
                         [box(30, 0, 31, 1)])
    assert run(tmp_path, [("osm", building)], roads=[("other_roads", road)]) == 0
    roads = gpd.read_file(tmp_path / "out/other_roads_roads_east.geojson")
    assert len(roads) == 1
    assert roads.iloc[0].source == "other_roads"
    assert roads.iloc[0].source_id == controls.feature_identity("other_roads", "road", road, "r1", 0)
    assert roads.iloc[0].road_type == "primary"
    assert not (tmp_path / "out/osm_roads_east.geojson").exists()
