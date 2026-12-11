"""Synthetic unique-pixel/common-support tests; no study observations."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

SPEC = importlib.util.spec_from_file_location("rq3_pixel_metrics", Path(__file__).resolve().parents[1] / "rq3_pixel_metrics.py")
metrics = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(metrics)


def write_raster(path, values, *, transform=None, description="canopy_height_m", units="metres", dtype="float32", nodata=-9999):
    with rasterio.open(path, "w", driver="GTiff", width=values.shape[1], height=values.shape[0], count=1,
                       crs="EPSG:32635", transform=transform or from_origin(0, 2, 1, 1), dtype=dtype, nodata=nodata) as dst:
        dst.write(values.astype(dtype), 1)
        dst.set_band_description(1, description)
        dst.update_tags(units=units)


def test_unique_union_common_nodata_cloud_negative_and_exact_threshold(tmp_path):
    a = tmp_path / "a.tif"; b = tmp_path / "b.tif"; cloud = tmp_path / "cloud.tif"
    write_raster(a, np.array([[-2, 1, 2], [3, 4, -9999]]))
    write_raster(b, np.array([[0, 1, -9999], [6, 8, 10]]))
    write_raster(cloud, np.array([[0, 0, 0], [1, 0, 0]]), dtype="uint8", nodata=None)
    polygon = box(0, 0, 3, 2)
    got = metrics.summarize_zones({"zone1": [polygon, polygon]}, {"a": a, "b": b},
        thresholds=[1, 2], expected_crs="EPSG:32635", cloud_mask_path=cloud, tile_size=1)
    assert [r["valid_pixel_count"] for r in got] == [3, 3]
    assert got[0]["unique_in_raster_control_pixels"] == 6
    assert got[0]["valid_area_m2"] == 3
    assert got[0]["mean_m"] == pytest.approx(1)
    assert got[0]["p95_m"] == pytest.approx(np.percentile([-2, 1, 4], 95))
    assert got[0]["count_above_1m"] == 1
    assert got[0]["fraction_above_1m"] == pytest.approx(1/3)
    assert got[1]["mean_m"] == 3
    assert not list(tmp_path.glob("tmp*"))


def test_cross_zone_conflicts_excluded_and_empty_zones_retained(tmp_path):
    path = tmp_path / "p.tif"; write_raster(path, np.ones((2, 3)))
    got = metrics.summarize_zones({"zone1": [box(0, 0, 2, 2)], "zone2": [box(1, 0, 3, 2)], "empty": []},
        {"p": path}, thresholds=[1], expected_crs="EPSG:32635", tile_size=2)
    assert [row["valid_pixel_count"] for row in got] == [2, 2, 0]
    assert all(row["excluded_cross_zone_conflict_pixels"] == 2 for row in got)
    assert got[2]["mean_m"] is None and got[2]["p95_m"] is None
    assert got[0]["count_above_1m"] == 0


def test_all_nodata_and_nonoverlap_produce_explicit_zero_denominators(tmp_path):
    path = tmp_path / "p.tif"; write_raster(path, np.full((2, 2), -9999))
    got = metrics.summarize_zones({"zone1": [box(0, 0, 2, 2)], "outside": [box(20, 20, 21, 21)]},
        {"p": path}, thresholds=[1], expected_crs="EPSG:32635")
    assert got[0]["valid_pixel_count"] == 0 and got[0]["valid_pixel_fraction"] == 0
    assert got[1]["valid_pixel_fraction"] is None
    assert all(row["fraction_above_1m"] is None for row in got)


@pytest.mark.parametrize("issue", ["grid", "crs", "units", "description", "dtype", "nonfinite", "invalid_geometry"])
def test_invalid_contracts_fail(tmp_path, issue):
    a = tmp_path / "a.tif"; b = tmp_path / "b.tif"
    write_raster(a, np.ones((2, 2)))
    kwargs = {"transform": from_origin(1, 2, 1, 1)} if issue == "grid" else {}
    if issue == "units": kwargs["units"] = "feet"
    if issue == "description": kwargs["description"] = "unknown"
    if issue == "dtype": kwargs["dtype"] = "float64"
    data = np.array([[np.nan, 1], [1, 1]]) if issue == "nonfinite" else np.ones((2, 2))
    write_raster(b, data, **kwargs)
    zone = box(0, 0, 0, 0) if issue == "invalid_geometry" else box(0, 0, 2, 2)
    with pytest.raises(ValueError):
        metrics.summarize_zones({"zone1": [zone]}, {"a": a, "b": b}, thresholds=[1],
            expected_crs="EPSG:4326" if issue == "crs" else "EPSG:32635")


def test_cloud_grid_values_and_pixel_area(tmp_path):
    path = tmp_path / "p.tif"; mask = tmp_path / "mask.tif"
    transform = from_origin(0, 4, 2, 2)
    write_raster(path, np.ones((2, 2)), transform=transform)
    got = metrics.summarize_zones({"zone1": [box(0, 0, 4, 4)]}, {"p": path},
        thresholds=[1], expected_crs="EPSG:32635")
    assert got[0]["valid_area_m2"] == 16
    write_raster(mask, np.zeros((2, 2)), dtype="uint8", nodata=None)
    with pytest.raises(ValueError, match="Cloud mask grid"):
        metrics.summarize_zones({"zone1": [box(0, 0, 4, 4)]}, {"p": path},
            thresholds=[1], expected_crs="EPSG:32635", cloud_mask_path=mask)
    write_raster(mask, np.full((2, 2), 2), transform=transform, dtype="uint8", nodata=None)
    with pytest.raises(ValueError, match="Cloud mask must contain"):
        metrics.summarize_zones({"zone1": [box(0, 0, 4, 4)]}, {"p": path},
            thresholds=[1], expected_crs="EPSG:32635", cloud_mask_path=mask)
