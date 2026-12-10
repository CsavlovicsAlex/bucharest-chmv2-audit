"""Synthetic tests for raster/vector scoring; these are not study results."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

SCRIPT = Path(__file__).resolve().parents[1] / "08_score_crowns_and_controls.py"
spec = importlib.util.spec_from_file_location("score_role3", SCRIPT)
score = importlib.util.module_from_spec(spec); sys.modules[spec.name] = score; spec.loader.exec_module(score)


def raster(path: Path, data: np.ndarray, *, transform=None, nodata=-9999):
    transform = transform or from_origin(500000, 4920000, 1, 1)
    with rasterio.open(path, "w", driver="GTiff", width=data.shape[1], height=data.shape[0],
            count=1, dtype="float32", crs="EPSG:32635", transform=transform,
            nodata=nodata) as dst:
        dst.write(data.astype("float32"), 1); dst.set_band_description(1, "canopy_height_m")
        dst.update_tags(units="metres")


def test_summary_keeps_valid_zero_and_omits_nodata(tmp_path):
    p = tmp_path / "p.tif"; raster(p, np.array([[0, -9999], [2, 4]], dtype=float))
    with rasterio.open(p) as ds:
        got = score.summarize_geometry(ds, box(500000, 4919998, 500002, 4920000).__geo_interface__, nodata=-9999)
    assert got["total_pixel_count"] == 4 and got["valid_pixel_count"] == 3
    assert got["mean_m"] == 2 and got["valid_pixel_fraction"] == 0.75
    assert got["fraction_above_1m"] == pytest.approx(2 / 3)


def test_outside_and_cloud_excluded(tmp_path):
    p = tmp_path / "p.tif"; raster(p, np.ones((2, 2)))
    with rasterio.open(p) as ds:
        outside = score.summarize_geometry(ds, box(510000, 4910000, 510001, 4910001).__geo_interface__, nodata=-9999)
        cloud = np.zeros((2, 2), bool); cloud[0, 0] = True
        partial = score.summarize_geometry(ds, box(500000, 4919998, 500002, 4920000).__geo_interface__, nodata=-9999, cloud_mask=cloud)
    assert outside["valid_pixel_count"] == 0
    assert partial["valid_pixel_count"] == 3


def test_partial_raster_coverage_reduces_valid_fraction(tmp_path):
    p = tmp_path / "p.tif"; raster(p, np.ones((2, 2)))
    with rasterio.open(p) as ds:
        got = score.summarize_geometry(ds, box(499999, 4919998, 500001, 4920000).__geo_interface__, nodata=-9999)
    assert got["total_pixel_count"] == 4
    assert got["in_raster_pixel_count"] == 2
    assert got["valid_pixel_count"] == 2
    assert got["valid_pixel_fraction"] == 0.5


def test_score_layer_rejects_duplicate_crown_ids_and_mask_grid(tmp_path):
    p = tmp_path / "p.tif"; raster(p, np.ones((2, 2)))
    vector = tmp_path / "crowns.geojson"
    gpd.GeoDataFrame({"crown_id": [1, 1]}, geometry=[box(500000, 4919998, 500001, 4920000)] * 2,
                     crs="EPSG:32635").to_file(vector, driver="GeoJSON")
    with pytest.raises(ValueError, match="Duplicate"):
        score.score_layer(vector, p, id_field="crown_id", output_path=tmp_path / "out.csv")
    mask = tmp_path / "mask.tif"; raster(mask, np.zeros((2, 2)), transform=from_origin(500010, 4920000, 1, 1), nodata=None)
    gpd.GeoDataFrame({"crown_id": [1]}, geometry=[box(500000, 4919998, 500001, 4920000)],
                     crs="EPSG:32635").to_file(vector, driver="GeoJSON")
    with pytest.raises(ValueError, match="does not match"):
        score.score_layer(vector, p, id_field="crown_id", output_path=tmp_path / "out.csv", cloud_mask_path=mask)


def test_unknown_control_coverage_is_excluded(tmp_path):
    p = tmp_path / "p.tif"; raster(p, np.ones((2, 2)))
    vector = tmp_path / "controls.geojson"
    gpd.GeoDataFrame({"source_id": ["x"], "coverage_status": ["unverified"], "zone": ["unknown"]},
                     geometry=[box(500000, 4919998, 500001, 4920000)], crs="EPSG:32635").to_file(vector, driver="GeoJSON")
    rows = score.score_layer(vector, p, id_field="source_id", output_path=tmp_path / "out.csv", layer_kind="control")
    assert rows[0]["exclusion_reason"] == "vegetation_coverage_not_verified"
    assert rows[0]["valid_pixel_count"] == 0


def test_unknown_control_zone_is_excluded_even_when_run_coverage_is_verified(tmp_path):
    p = tmp_path / "p.tif"; raster(p, np.ones((2, 2)))
    vector = tmp_path / "unknown_controls.geojson"
    gpd.GeoDataFrame({"source_id": ["x"], "coverage_status": ["verified_present"], "zone": ["unknown"]},
                     geometry=[box(500000, 4919998, 500001, 4920000)], crs="EPSG:32635").to_file(vector, driver="GeoJSON")
    rows = score.score_layer(vector, p, id_field="source_id", output_path=tmp_path / "out.csv", layer_kind="control")
    assert rows[0]["exclusion_reason"] == "control_zone_unknown_or_unsupported"
    assert rows[0]["valid_pixel_count"] == 0


def test_control_threshold_summary_keeps_zones_separate():
    rows = [
        {"layer_kind": "control", "prediction_id": "p", "zone": "zone1", "exclusion_reason": None,
         "median_m": 0.0, "valid_pixel_count": 4, "fraction_above_1m": 0.5},
        {"layer_kind": "control", "prediction_id": "p", "zone": "zone2", "exclusion_reason": None,
         "median_m": 0.0, "valid_pixel_count": 2, "fraction_above_1m": 1.0},
    ]
    result = score.control_threshold_summary(rows, [1.0])
    assert [r["zone"] for r in result] == ["zone1", "zone2"]
    assert result[0]["fraction_valid_pixels_above_1m"] == 0.5
    assert result[1]["fraction_valid_pixels_above_1m"] == 1.0


def test_all_nodata_and_missing_height_units_fail(tmp_path):
    vector = tmp_path / "crowns.geojson"
    gpd.GeoDataFrame({"crown_id": [1]}, geometry=[box(500000, 4919998, 500001, 4920000)],
                     crs="EPSG:32635").to_file(vector, driver="GeoJSON")
    all_nodata = tmp_path / "all_nodata.tif"; raster(all_nodata, np.full((2, 2), -9999.0))
    with pytest.raises(ValueError, match="no valid height pixels"):
        score.score_layer(vector, all_nodata, id_field="crown_id", output_path=tmp_path / "out.csv")
    no_units = tmp_path / "no_units.tif"
    with rasterio.open(no_units, "w", driver="GTiff", width=2, height=2, count=1,
            dtype="float32", crs="EPSG:32635", transform=from_origin(500000, 4920000, 1, 1),
            nodata=-9999) as dst:
        dst.write(np.ones((2, 2), dtype=np.float32), 1); dst.set_band_description(1, "canopy_height_m")
    with pytest.raises(ValueError, match="units are absent"):
        score.score_layer(vector, no_units, id_field="crown_id", output_path=tmp_path / "out.csv")


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_prediction_rejected_not_silently_masked(tmp_path, bad):
    p = tmp_path / "p.tif"; raster(p, np.array([[0, bad], [1, 2]]))
    vector = tmp_path / "c.geojson"
    gpd.GeoDataFrame({"crown_id": [1]}, geometry=[box(500000, 4919998, 500002, 4920000)], crs=32635).to_file(vector)
    with pytest.raises(ValueError, match="nonfinite"):
        score.score_layer(vector, p, id_field="crown_id", output_path=tmp_path / "out.csv")


def test_scoring_output_requires_overwrite(tmp_path):
    out = tmp_path / "out"; out.mkdir(); (out / "existing.csv").write_text("preserve")
    with pytest.raises(FileExistsError):
        score.main(["--predictions", str(tmp_path / "p.tif"), "--output-dir", str(out)])
    assert (out / "existing.csv").read_text() == "preserve"
