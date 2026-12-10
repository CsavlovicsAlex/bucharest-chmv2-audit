"""Synthetic PR regressions; not Bucharest findings."""
import importlib.util
import json
import sys
from pathlib import Path
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box, Polygon, LineString
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[1]


def load(number, filename):
    spec = importlib.util.spec_from_file_location(f"repairs_{number}", ROOT / filename)
    module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module; spec.loader.exec_module(module)
    return module


controls = load(7, "07_build_stratified_controls.py")
score = load(8, "08_score_crowns_and_controls.py")
figures = load(9, "09_generate_paper_figures.py")
physics = load(10, "10_audit_offnadir_effects.py")
resolution = load(11, "11_analyze_resolution_sensitivity.py")


def write(path, geometries, **attrs):
    gpd.GeoDataFrame(attrs, geometry=geometries, crs=32635).to_file(path, driver="GeoJSON")
    return path


@pytest.mark.parametrize("id_field", [None, "sid"])
def test_multifile_ids_mapping_and_reproducibility(tmp_path, id_field):
    a = write(tmp_path / "a.geojson", [box(20, 0, 21, 1), Polygon([(30, 0), (32, 2), (30, 2), (32, 0), (30, 0)])], sid=["same", "same"], marker=["valid", "repaired"])
    b = write(tmp_path / "b.geojson", [box(40, 0, 41, 1)], sid=["same"], marker=["second"])
    road = write(tmp_path / "r.geojson", [box(50, 0, 51, 1)], sid=["same"], marker=["road"])
    veg = write(tmp_path / "v.geojson", [box(0, 0, 1, 1)])
    cov = write(tmp_path / "c.geojson", [box(-100, -100, 200, 200)])
    argv = ["--buildings", f"osm={a}", "--buildings", f"osm={b}", "--roads", f"osm={road}",
            "--vegetation", str(veg), "--vegetation-coverage", str(cov), "--coverage-complete"]
    if id_field: argv += ["--id-field", id_field]
    frames = []
    for name in ("out1", "out2"):
        controls.main(argv + ["--output-dir", str(tmp_path / name)])
        frames.append(gpd.read_file(tmp_path / name / "zone1_pure_builtup.geojson"))
    first, second = frames
    assert len(first) == 4 and first.source_id.is_unique
    assert list(first.source_id) == list(second.source_id)
    assert set(first.source_file) == {str(p.resolve()) for p in (a, b, road)}
    repaired = first[first.marker == "repaired"].iloc[0]
    assert repaired.geometry.is_valid and repaired.geometry.bounds == (30, 0, 32, 2)
    assert "repaired" in repaired.geometry_repair
    assert repaired.source_row == 1


@pytest.mark.parametrize("layer,bad", [("vegetation", None), ("vegetation", LineString([(60, 0), (61, 1)])),
                                      ("coverage", None), ("coverage", LineString([(0, 0), (1, 1)]))])
def test_geometry_loss_fails_closed(tmp_path, layer, bad):
    built = write(tmp_path / "b.geojson", [box(50, 0, 51, 1)])
    veg = write(tmp_path / "v.geojson", [box(0, 0, 1, 1)] + ([bad] if layer == "vegetation" else []))
    cov = write(tmp_path / "c.geojson", [box(-100, -100, 200, 200)] + ([bad] if layer == "coverage" else []))
    out = tmp_path / "out"
    controls.main(["--buildings", f"osm={built}", "--vegetation", str(veg), "--vegetation-coverage", str(cov),
                   "--coverage-complete", "--output-dir", str(out)])
    assert gpd.read_file(out / "zone1_pure_builtup.geojson").empty
    assert set(gpd.read_file(out / "unknown_controls.geojson").coverage_status) == {"unverified"}
    assert json.loads((out / "geometry_diagnostics.json").read_text())[layer]["geometry_loss"]


def test_invalid_coverage_repaired_and_reported(tmp_path):
    built = write(tmp_path / "b.geojson", [box(50, 0, 51, 1)])
    veg = write(tmp_path / "v.geojson", [box(0, 0, 1, 1)])
    cov = write(tmp_path / "c.geojson", [Polygon([(0, 0), (100, 100), (0, 100), (100, 0), (0, 0)])])
    out = tmp_path / "out"
    controls.main(["--buildings", f"osm={built}", "--vegetation", str(veg), "--vegetation-coverage", str(cov), "--coverage-complete", "--output-dir", str(out)])
    report = json.loads((out / "geometry_diagnostics.json").read_text())
    assert report["coverage"]["repaired_count"] == 1
    # Feature neighbourhood crosses the repaired coverage boundary, so it cannot be verified.
    assert gpd.read_file(out / "zone1_pure_builtup.geojson").empty


def test_vectors_config_default_and_env_cli_precedence(tmp_path, monkeypatch):
    config_dir = tmp_path / "configured"; config_dir.mkdir()
    veg = write(config_dir / "v.geojson", [box(0, 0, 1, 1)])
    write(config_dir / "b.geojson", [box(30, 0, 31, 1)])
    config = tmp_path / "config.yaml"
    config.write_text(f"crs: EPSG:32635\ncontrols:\n  vegetation_buffer_m: 15\npaths:\n  vectors: {config_dir}\n")
    monkeypatch.delenv("ROLE3_VECTORS_DIR", raising=False)
    args = ["--config", str(config), "--buildings", "osm=b.geojson", "--vegetation", "v.geojson"]
    assert controls.main(args + ["--output-dir", str(tmp_path / "o1")]) == 0
    monkeypatch.setenv("ROLE3_VECTORS_DIR", str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError): controls.main(args + ["--output-dir", str(tmp_path / "o2")])
    assert controls.main(args + ["--vectors-dir", str(config_dir), "--output-dir", str(tmp_path / "o3")]) == 0


@pytest.mark.parametrize("content", ["", "median_m,layer_kind,prediction_id\n"])
def test_empty_statistics_no_figures(tmp_path, content):
    (tmp_path / "all_feature_statistics.csv").write_text(content)
    assert figures.generate(tmp_path, tmp_path / "out") == []
    score._write_csv(tmp_path / "empty.csv", [])
    assert "prediction_id" in pd.read_csv(tmp_path / "empty.csv").columns


def test_figure_groups_and_counts(tmp_path, monkeypatch):
    rows = [{"feature_id": 1, "prediction_id": pred, "zone": zone, "layer_kind": "control",
             "coverage_status": "verified_present", "median_m": value}
            for pred in ("a", "b") for zone in ("zone1", "zone2") for value in (1, 2)]
    pd.DataFrame(rows).to_csv(tmp_path / "all_feature_statistics.csv", index=False)
    captured = {}
    from matplotlib.axes import Axes
    original = Axes.boxplot
    def capture(self, vals, **kwargs):
        captured.update(values=vals, labels=kwargs["tick_labels"])
        return original(self, vals, **kwargs)
    monkeypatch.setattr(Axes, "boxplot", capture)
    result = figures.generate(tmp_path, tmp_path / "out")
    assert len(captured["values"]) == 4
    assert captured["labels"] == [f"{p} / {z} (n=2)" for p in ("a", "b") for z in ("zone1", "zone2")]
    assert result[0]["sample_count"] == 8


def test_index_matches_union_and_boundary():
    veg = [box(0, 0, 1, 1), box(100, 0, 102, 2)]
    built = [controls.SourceGeometry(i, "building", g) for i, g in enumerate([box(16, 0, 17, 1), box(16.001, 0, 17, 1), box(100, 1, 101, 2)])]
    distances = controls.distances_to_vegetation(built, veg, "EPSG:32635", "EPSG:32635")
    assert distances == pytest.approx([g.geometry.distance(unary_union(veg)) for g in built])
    assert [controls.classify_distance(d, 15).value for d in distances] == ["zone2", "zone1", "zone2"]


def test_incidence_physics_values():
    a = physics.displacement(dict(scene_id="a", off_nadir_deg=14.21, incidence_deg=15.44, sat_azimuth_deg=193.54), 20)
    b = physics.displacement(dict(scene_id="b", off_nadir_deg=24.53, incidence_deg=26.74, sat_azimuth_deg=261.63), 20)
    assert a["radial_m"] == pytest.approx(5.52, abs=.01)
    assert b["radial_m"] == pytest.approx(10.08, abs=.01)
    assert b["radial_m"] - a["radial_m"] == pytest.approx(4.55, abs=.01)
    assert b["east_m"] - a["east_m"] == pytest.approx(8.68, abs=.01)
    assert b["north_m"] - a["north_m"] == pytest.approx(-3.90, abs=.01)
    with pytest.raises(KeyError): physics.displacement(dict(scene_id="x", off_nadir_deg=15, sat_azimuth_deg=190), 20)


def test_controlled_resolution_definition_and_failure_reporting():
    assert resolution.PRIMARY["native_gsd_m"] == .3 and resolution.PRIMARY["coarse_gsd_m"] == .6
    native = dict(resolution=[.3, .3], tags={k: resolution.PRIMARY[k] for k in ("sensor", "scene_id", "date")}, bands=[{"valid_pixels": 10}] * 3)
    import copy
    coarse = copy.deepcopy(native); coarse["resolution"] = [.6, .6]
    assert resolution.validate_pair(native, coarse) == []
    coarse["tags"]["date"] = "2021-08-20"
    assert resolution.validate_pair(native, coarse)


def test_resolution_preflight_reports_missing_raw_and_predictions(tmp_path):
    import rasterio
    from rasterio.transform import from_origin
    images = []
    for gsd, name in ((.3, "native"), (.6, "coarse")):
        path = tmp_path / f"{name}.tif"; images.append(path)
        with rasterio.open(path, "w", driver="GTiff", width=10, height=10, count=3,
                           dtype="uint8", crs=32635, transform=from_origin(0, 3, gsd, gsd), nodata=0) as ds:
            ds.write(np.full((3, 10, 10), 255, dtype=np.uint8))
            ds.update_tags(sensor="pleiades", scene_id="pleiades_groz_20230802", date="2023-08-02")
    crowns = write(tmp_path / "crowns.geojson", [box(.6, .6, 1.2, 1.2)], crown_id=[1])
    out = tmp_path / "out"
    resolution.main(["--native", str(images[0]), "--coarse", str(images[1]), "--crowns", str(crowns), "--output-dir", str(out)])
    report = json.loads((out / "resolution_preflight.json").read_text())
    assert report["prediction_status"].startswith("blocked")
    assert any("raw Pléiades" in f for f in report["preflight_warnings"])
    assert report["products"][0]["bands"][0]["percent_at_255"] == 100
    assert not (out / "paired_resolution_disagreement.csv").exists()
    with pytest.raises(FileExistsError):
        resolution.main(["--native", str(images[0]), "--coarse", str(images[1]), "--crowns", str(crowns), "--output-dir", str(out)])
