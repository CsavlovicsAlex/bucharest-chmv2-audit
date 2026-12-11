"""Synthetic OSM geometry conversion checks, never Bucharest observations."""
import importlib.util
from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import box

spec = importlib.util.spec_from_file_location("rq3_osm_acquisition", Path(__file__).parents[1] / "acquire_rq3_osm.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def coords(points):
    return [{"lon": x, "lat": y} for x, y in points]


def test_way_rejects_open_ring_and_retains_closed_polygon():
    points = [(0, 0), (2, 0), (2, 2), (0, 2)]
    assert module.element_polygon({"type": "way", "geometry": coords(points)}) is None
    geometry = module.element_polygon({"type": "way", "geometry": coords(points + [points[0]])})
    assert geometry.area == 4
    assert geometry.is_valid


def test_relation_joins_outer_segments_and_keeps_courtyard_hole():
    members = [
        {"type": "way", "role": "outer", "geometry": coords([(0, 0), (4, 0), (4, 4)])},
        {"type": "way", "role": "outer", "geometry": coords([(4, 4), (0, 4), (0, 0)])},
        {"type": "way", "role": "inner", "geometry": coords([(1, 1), (3, 1), (3, 3), (1, 3), (1, 1)])},
    ]
    geometry = module.element_polygon({"type": "relation", "members": members})
    assert geometry.area == 12
    assert len(geometry.interiors) == 1


def test_convert_retains_identity_and_clips_to_aoi():
    aoi = gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1)], crs=4326)
    document = {"elements": [{"type": "way", "id": 123, "tags": {"building": "yes"},
        "geometry": coords([(0, 0), (2, 0), (2, 2), (0, 2), (0, 0)])}]}
    frame, excluded = module.convert_elements(document, aoi, "EPSG:32635")
    assert frame.crs.to_epsg() == 32635
    assert frame.iloc[0].source_id == "osm:way:123"
    assert frame.geometry.is_valid.all()
    assert not excluded
    projected_aoi = aoi.to_crs(32635).iloc[0].geometry
    assert 0 < frame.iloc[0].geometry.area <= projected_aoi.area
    assert frame.iloc[0].geometry.difference(projected_aoi).area == pytest.approx(0)


def test_empty_document_keeps_projected_schema():
    frame, excluded = module.convert_elements({"elements": []},
        gpd.GeoDataFrame(geometry=[box(26, 44, 26.1, 44.1)], crs=4326), "EPSG:32635")
    assert frame.empty
    assert frame.crs.to_epsg() == 32635
    assert list(frame.columns) == ["source_id", "source", "type", "geometry"]
    assert excluded == []


def test_invalid_way_explicit_repair_and_incomplete_relation_rejection():
    geometry = module.element_polygon({"type": "way", "geometry": coords(
        [(0, 0), (2, 2), (0, 2), (2, 0), (0, 0)])})
    assert geometry.is_valid
    assert geometry.area == 2
    assert module.element_polygon({"type": "relation", "members": [
        {"type": "way", "role": "outer", "geometry": []}]}) is None
