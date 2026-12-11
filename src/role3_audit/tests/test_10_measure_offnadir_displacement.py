"""Synthetic tests for the reviewed-tie-point displacement audit."""
from __future__ import annotations

import csv
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from pyproj import Transformer

SCRIPT = Path(__file__).resolve().parents[1] / "10_measure_offnadir_displacement.py"
spec = importlib.util.spec_from_file_location("role3_displacement", SCRIPT)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
assert spec.loader is not None
spec.loader.exec_module(mod)


FIELDS = ["point_id", "object_id", "feature_class", "reference_col", "reference_row",
          "comparison_col", "comparison_row", "quality_status", "reviewer", "notes"]


def _metadata(path: Path, scene: str, angle: float = 14.2) -> Path:
    value = {"acquisition_id": scene, "sensor": "synthetic", "acquired_date": "2020-01-01",
             "off_nadir_deg": angle, "viewing_azimuth_deg": 180,
             "azimuth_convention": "clockwise from true north, look direction",
             "azimuth_source": "synthetic test fixture", "metadata_source": "test fixture"}
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def _raster(path: Path, transform, crs="EPSG:32635", shape=(20, 20), nodata=None):
    with rasterio.open(path, "w", driver="GTiff", width=shape[1], height=shape[0], count=2,
                       dtype="uint8", crs=crs, transform=transform, nodata=nodata) as dst:
        dst.write(np.ones((2, *shape), dtype=np.uint8), indexes=[1, 2])


def _csv(path: Path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader(); writer.writerows(rows)


def _base(tmp_path: Path):
    ref, cmp = tmp_path / "ref.tif", tmp_path / "cmp.tif"
    # Different pixel size and affine grid. Tested points have known map coords.
    _raster(ref, from_origin(100, 200, 2, 2))
    _raster(cmp, from_origin(100, 200, 1, 1))
    rows = []
    for i in range(3):
        rows.append({"point_id": f"g{i}", "object_id": "road", "feature_class": "ground",
                     "reference_col": 2, "reference_row": 2, "comparison_col": 7.5,
                     "comparison_row": 6.5, "quality_status": "accepted", "reviewer": "R1", "notes": ""})
    rows.append({"point_id": "tree1", "object_id": "crown1", "feature_class": "elevated",
                 "reference_col": 2, "reference_row": 2, "comparison_col": 11.5,
                 "comparison_row": 1.5, "quality_status": "accepted", "reviewer": "R1", "notes": ""})
    csv_path = tmp_path / "points.csv"; _csv(csv_path, rows)
    ref_meta = _metadata(tmp_path / "ref.json", "A", 14.21)
    cmp_meta = _metadata(tmp_path / "cmp.json", "B", 24.53)
    return ref, cmp, csv_path, ref_meta, cmp_meta


def _run(tmp_path, **override):
    ref, cmp, points, ref_meta, cmp_meta = _base(tmp_path)
    args = dict(reference_image=ref, comparison_image=cmp, observations_csv=points,
                reference_band=1, comparison_band=2, reference_metadata_path=ref_meta,
                comparison_metadata_path=cmp_meta, analysis_crs="EPSG:32635",
                output_dir=tmp_path / "out", min_ground_points=3)
    args.update(override)
    return mod.run_audit(**args)


def test_different_grids_ground_correction_and_outputs(tmp_path):
    result = _run(tmp_path)
    assert result["ground_translation_dx_m"] == pytest.approx(3)
    assert result["ground_translation_dy_m"] == pytest.approx(-2)
    assert result["elevated_ground_corrected_relative_displacement"]["median_dx_m"] == pytest.approx(4)
    assert result["elevated_ground_corrected_relative_displacement"]["median_dy_m"] == pytest.approx(5)
    assert result["elevated_ground_corrected_relative_displacement"]["median_magnitude_m"] == pytest.approx(math.sqrt(41))
    assert result["off_nadir_difference_comparison_minus_reference_deg"] == pytest.approx(10.32)
    out = tmp_path / "out"
    assert (out / "paired_observation_displacements.csv").is_file()
    assert (out / "ground_registration_summary.json").is_file()
    assert (out / "elevated_displacement_summary.json").is_file()
    assert (out / "methods_and_provenance.json").is_file()
    assert (out / "displacement_vectors.geojson").is_file()
    provenance = json.loads((out / "methods_and_provenance.json").read_text())
    assert provenance["inputs"]["reference_band"] == 1
    assert provenance["inputs"]["comparison_band"] == 2
    assert provenance["acquisitions"]["reference"]["acquisition_id"] == "A"
    with (out / "paired_observation_displacements.csv").open() as f:
        saved = list(csv.DictReader(f))
    elevated = next(row for row in saved if row["point_id"] == "tree1")
    assert float(elevated["raw_dx_m"]) == pytest.approx(7)
    assert float(elevated["raw_dy_m"]) == pytest.approx(3)
    assert float(elevated["raw_bearing_deg"]) == pytest.approx(math.degrees(math.atan2(7, 3)))
    geo = json.loads((out / "displacement_vectors.geojson").read_text())
    assert len(geo["features"]) == 4


def test_unknown_rejected_unreviewed_and_bad_coordinates_are_audited(tmp_path):
    ref, cmp, points, ref_meta, cmp_meta = _base(tmp_path)
    with points.open(newline="") as f:
        rows = list(csv.DictReader(f))
    rows.extend([
        {**rows[0], "point_id": "unknown", "feature_class": "unknown"},
        {**rows[0], "point_id": "rejected", "quality_status": "rejected"},
        {**rows[0], "point_id": "unreviewed", "quality_status": "unreviewed"},
        {**rows[0], "point_id": "outside", "reference_col": 20},
        {**rows[0], "point_id": "missing_coordinate", "comparison_col": ""},
    ])
    _csv(points, rows)
    result = mod.run_audit(reference_image=ref, comparison_image=cmp, observations_csv=points,
        reference_band=1, comparison_band=2, reference_metadata_path=ref_meta,
        comparison_metadata_path=cmp_meta, analysis_crs="EPSG:32635", output_dir=tmp_path / "out")
    assert result["accepted_count"] == 4
    assert result["exclusion_counts"] == {"unknown_or_unsupported_feature_class": 1,
        "quality_status_rejected": 1, "quality_status_unreviewed": 1, "pixel_coordinate_out_of_bounds": 1,
        "missing_or_non_numeric_pixel_coordinate": 1}
    with (tmp_path / "out" / "paired_observation_displacements.csv").open() as f:
        saved = list(csv.DictReader(f))
    assert next(row for row in saved if row["point_id"] == "outside")["exclusion_reason"] == "pixel_coordinate_out_of_bounds"


def test_insufficient_ground_keeps_raw_but_not_corrected(tmp_path):
    ref, cmp, points, ref_meta, cmp_meta = _base(tmp_path)
    with points.open(newline="") as f:
        rows = list(csv.DictReader(f))
    _csv(points, [r for r in rows if r["feature_class"] == "elevated"])
    result = mod.run_audit(reference_image=ref, comparison_image=cmp, observations_csv=points,
        reference_band=1, comparison_band=1, reference_metadata_path=ref_meta,
        comparison_metadata_path=cmp_meta, analysis_crs="EPSG:32635", output_dir=tmp_path / "out")
    assert result["ground_correction_status"] == "no_ground_tie_points_raw_only"
    assert result["elevated_raw_apparent_displacement"]["n"] == 1
    assert result["elevated_ground_corrected_relative_displacement"] is None


def test_too_few_ground_points_does_not_apply_partial_correction(tmp_path):
    ref, cmp, points, ref_meta, cmp_meta = _base(tmp_path)
    with points.open(newline="") as f:
        rows = list(csv.DictReader(f))
    _csv(points, [r for r in rows if r["point_id"] in {"g0", "g1", "tree1"}])
    result = mod.run_audit(reference_image=ref, comparison_image=cmp, observations_csv=points,
        reference_band=1, comparison_band=1, reference_metadata_path=ref_meta,
        comparison_metadata_path=cmp_meta, analysis_crs="EPSG:32635", output_dir=tmp_path / "out",
        min_ground_points=3)
    assert result["ground_correction_status"] == "insufficient_ground_points:2<3"
    assert result["ground_translation_dx_m"] is None
    assert result["elevated_ground_corrected_relative_displacement"] is None


def test_different_image_crs_are_transformed_to_common_metric_crs(tmp_path):
    ref, cmp = tmp_path / "ref.tif", tmp_path / "cmp_geo.tif"
    _raster(ref, from_origin(100, 200, 2, 2), crs="EPSG:32635")
    lon, lat = Transformer.from_crs("EPSG:32635", "EPSG:4326", always_xy=True).transform(105, 195)
    _raster(cmp, from_origin(lon - .00005, lat + .00005, .00001, .00001), crs="EPSG:4326")
    points = tmp_path / "points.csv"
    row = {"point_id": "same", "object_id": "road", "feature_class": "ground",
           "reference_col": 2, "reference_row": 2, "comparison_col": 4.5,
           "comparison_row": 4.5, "quality_status": "accepted", "reviewer": "R1", "notes": ""}
    _csv(points, [row])
    ref_meta = _metadata(tmp_path / "ref.json", "A")
    cmp_meta = _metadata(tmp_path / "cmp.json", "B")
    result = mod.run_audit(reference_image=ref, comparison_image=cmp, observations_csv=points,
        reference_band=1, comparison_band=1, reference_metadata_path=ref_meta,
        comparison_metadata_path=cmp_meta, analysis_crs="EPSG:32635", output_dir=tmp_path / "out")
    assert abs(result["ground_raw_displacement"]["median_dx_m"]) < .1
    assert abs(result["ground_raw_displacement"]["median_dy_m"]) < .1


@pytest.mark.parametrize("crs", ["EPSG:4326", "not-a-crs"])
def test_analysis_crs_must_be_metric_projected(tmp_path, crs):
    with pytest.raises(ValueError):
        mod._metric_crs(crs)


def test_duplicate_ids_missing_columns_and_metadata_fail_closed(tmp_path):
    ref, cmp, points, ref_meta, cmp_meta = _base(tmp_path)
    with points.open(newline="") as f:
        rows = list(csv.DictReader(f))
    _csv(points, [rows[0], rows[0]])
    with pytest.raises(ValueError, match="Duplicate point_id"):
        mod._load_observations(points)
    points.write_text("point_id,feature_class\na,ground\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required columns"):
        mod._load_observations(points)
    bad_meta = tmp_path / "bad.json"; bad_meta.write_text('{"sensor":"x"}', encoding="utf-8")
    with pytest.raises(ValueError, match="acquisition_id"):
        mod._read_metadata(bad_meta)
    bad_meta.write_text(json.dumps({"acquisition_id": "A", "sensor": "x", "metadata_source": "test",
                                    "off_nadir_deg": 91}), encoding="utf-8")
    with pytest.raises(ValueError, match="off_nadir_deg"):
        mod._read_metadata(bad_meta)


def test_no_accepted_observations_produces_diagnostic_not_figures(tmp_path):
    ref, cmp, points, ref_meta, cmp_meta = _base(tmp_path)
    _csv(points, [])
    result = mod.run_audit(reference_image=ref, comparison_image=cmp, observations_csv=points,
        reference_band=1, comparison_band=1, reference_metadata_path=ref_meta,
        comparison_metadata_path=cmp_meta, analysis_crs="EPSG:32635", output_dir=tmp_path / "out")
    assert result["accepted_count"] == 0
    assert (tmp_path / "out" / "diagnostic.md").is_file()
    assert not (tmp_path / "out" / "displacement_vectors.png").exists()


@pytest.mark.parametrize("col,expected", [(-0.5, ""), (-0.51, "pixel_coordinate_out_of_bounds"),
    (9.49, ""), (9.5, "observation_on_nodata_or_invalid_image_pixel"),
    (9.7, "observation_on_nodata_or_invalid_image_pixel"), (19.49, ""),
    (19.5, "pixel_coordinate_out_of_bounds")])
def test_pixel_centre_bounds_and_nodata(tmp_path, col, expected):
    ref, cmp, points, ref_meta, cmp_meta = _base(tmp_path)
    _raster(ref, from_origin(100, 200, 2, 2), nodata=0)
    with rasterio.open(ref, "r+") as ds:
        values = ds.read(1); values[5, 10] = 0; ds.write(values, 1)
    _csv(points, [{"point_id": "edge", "feature_class": "ground", "reference_col": col,
        "reference_row": 5, "comparison_col": 5, "comparison_row": 5,
        "quality_status": "accepted"}])
    mod.run_audit(reference_image=ref, comparison_image=cmp, observations_csv=points,
        reference_band=1, comparison_band=1, reference_metadata_path=ref_meta,
        comparison_metadata_path=cmp_meta, analysis_crs="EPSG:32635", output_dir=tmp_path / "out")
    with (tmp_path / "out/paired_observation_displacements.csv").open() as stream:
        assert next(csv.DictReader(stream))["exclusion_reason"] == expected


def test_rerun_guard_and_overwrite_remove_stale_figures(tmp_path):
    _run(tmp_path)
    out = tmp_path / "out"
    assert (out / "elevated_displacement_comparison.png").exists()
    with pytest.raises(FileExistsError, match="--overwrite"):
        _run(tmp_path)
    ref, cmp, points, ref_meta, cmp_meta = _base(tmp_path)
    _csv(points, [])
    unrelated = out / "review_notes.txt"; unrelated.write_text("keep")
    result = mod.run_audit(reference_image=ref, comparison_image=cmp, observations_csv=points,
        reference_band=1, comparison_band=1, reference_metadata_path=ref_meta,
        comparison_metadata_path=cmp_meta, analysis_crs="EPSG:32635", output_dir=out, overwrite=True)
    assert result["accepted_count"] == 0
    assert not (out / "elevated_displacement_comparison.png").exists()
    assert not (out / "displacement_vectors.png").exists()
    assert not (out / "ground_displacement_distribution.png").exists()
    assert unrelated.read_text() == "keep"
