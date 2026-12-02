"""Tests for 06_fetch_static_wri_chmv2.py

Run from the repo root:
    pytest src/role2_modeling/tests -v

All tests are offline: a small fake CHMv2 tile (EPSG:3857, uint8) and a fake
image-footprint GeoJSON are written into a temporary cache, and the script is
run with --offline. The tile-maths tests need only the standard library; the
rest need rasterio (skipped if it is not installed).
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "06_fetch_static_wri_chmv2.py"
_spec = importlib.util.spec_from_file_location("wri_chmv2", SCRIPT)
m = importlib.util.module_from_spec(_spec)
sys.modules["wri_chmv2"] = m
_spec.loader.exec_module(m)

GROZAVESTI = (26.05, 44.44, 26.07, 44.45)   # small lon/lat box around Parcul Grozavesti
GROZ_QK = "1203221030"


def lonlat_to_3857(lon, lat):
    r = 6378137.0
    return r * math.radians(lon), r * math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))


# ------------------------------------------------------------------ tile maths
def test_quadkey_known_value():
    # same box and answer as an independent implementation (verdance)
    assert m.quadkeys_for_bounds(0.10, 52.18, 0.15, 52.22) == ["1202020002"]


def test_bucharest_needs_two_tiles_and_grozavesti_one():
    assert m.quadkeys_for_bounds(*m.BUCHAREST_BBOX) == ["1203221021", GROZ_QK]
    assert m.quadkeys_for_bounds(*GROZAVESTI) == [GROZ_QK]


@pytest.mark.parametrize("lon,lat", [(26.1, 44.43), (0.12, 52.2), (-70.6, -33.4), (151.2, -33.9)])
def test_quadkey_bounds_contain_the_point(lon, lat):
    qk = m.quadkey(*m.tile_xy(lon, lat))
    left, bottom, right, top = m.quadkey_bounds_3857(qk)
    x, y = lonlat_to_3857(lon, lat)
    assert left <= x < right and bottom < y <= top
    assert math.isclose(right - left, 2 * m.WEB_MERCATOR_HALF / 2 ** 10)


def test_geojson_bounds_wgs84(tmp_path):
    p = tmp_path / "aoi.geojson"
    p.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {},
         "geometry": {"type": "Polygon", "coordinates": [[[26.05, 44.44], [26.07, 44.44], [26.07, 44.45],
                                                           [26.05, 44.45], [26.05, 44.44]]]}}]}))
    assert m.geojson_bounds_wgs84(p) == GROZAVESTI


# --------------------------------------------------------------- fake tile I/O
def _fake_cache(tmp_path, value=20, with_footprints=True):
    """A 512 x 512 uint8 tile covering the real Grozavesti quadkey, constant `value`,
    plus a footprint that covers only the WEST half of the Grozavesti box."""
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_bounds

    cache = tmp_path / "cache"
    cache.mkdir()
    l, b, r, t = m.quadkey_bounds_3857(GROZ_QK)
    with rasterio.open(cache / f"{GROZ_QK}.tif", "w", driver="GTiff", width=512, height=512, count=1,
                       dtype="uint8", crs="EPSG:3857", transform=from_bounds(l, b, r, t, 512, 512)) as dst:
        dst.write(np.full((1, 512, 512), value, np.uint8))
    if with_footprints:
        west = [[[25.9, 44.3], [26.06, 44.3], [26.06, 44.6], [25.9, 44.6], [25.9, 44.3]]]
        (cache / f"{GROZ_QK}.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": {"acq_date": "2019-07-01"},
             "geometry": {"type": "Polygon", "coordinates": west}}]}))
    return cache


def _run(tmp_path, cache, *extra):
    return m.main(["--offline", "--cache-dir", str(cache), "--output-dir", str(tmp_path / "pred"),
                   "--config", str(tmp_path / "no_config.yaml"), *extra])


def test_native_output_grid_values_and_footprint_mask(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    cache = _fake_cache(tmp_path)
    assert _run(tmp_path, cache, "--bbox", *map(str, GROZAVESTI), "--name", "groz", "--res", "10") == 0

    out = tmp_path / "pred" / "static_wri_chmv2_groz.tif"
    with rasterio.open(out) as ds:
        assert ds.crs.to_string() == "EPSG:32635"
        assert ds.res == (10.0, 10.0)
        assert ds.transform.c % 10 == 0 and ds.transform.f % 10 == 0     # snapped grid
        assert ds.dtypes[0] == "float32" and ds.nodata == m.NODATA_OUT
        h = ds.read(1, masked=True)
        tags = ds.tags()
        # longitude of every column centre, to know which side of 26.06 E it is on
        from rasterio.warp import transform
        cols = np.arange(ds.width)
        xs, ys = ds.xy(np.full(ds.width, ds.height // 2), cols)
        lons, _ = transform(ds.crs, "EPSG:4326", xs, ys)
    lons = np.array(lons)
    west, east = lons < 26.0595, lons > 26.0605
    assert not h.mask[:, west].any()                   # inside the footprint: valid
    np.testing.assert_allclose(h.data[:, west], 20.0, atol=1e-4)
    assert h.mask[:, east].all()                       # outside the footprint: nodata
    assert json.loads(tags["acq_date_range"]) == ["2019-07-01", "2019-07-01"]
    assert json.loads(tags["source_tiles"]) == [GROZ_QK]


def test_without_footprints_everything_is_valid(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    cache = _fake_cache(tmp_path, value=7, with_footprints=False)
    assert _run(tmp_path, cache, "--bbox", *map(str, GROZAVESTI), "--name", "groz", "--res", "25") == 0
    with rasterio.open(tmp_path / "pred" / "static_wri_chmv2_groz.tif") as ds:
        h = ds.read(1, masked=True)
    assert not h.mask.any()
    np.testing.assert_allclose(h.data, 7.0, atol=1e-4)


def test_matched_grid_is_identical_to_target(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin
    from rasterio.warp import transform

    cache = _fake_cache(tmp_path)
    x, y = transform("EPSG:4326", "EPSG:32635", [26.052], [44.448])
    target = tmp_path / "cutout_0p60m.tif"
    t_transform = from_origin(x[0], y[0], 0.6, 0.6)            # a 0.60 m 'Role 1 cutout'
    with rasterio.open(target, "w", driver="GTiff", width=300, height=200, count=3, dtype="uint8",
                       crs="EPSG:32635", transform=t_transform) as dst:
        dst.write(np.zeros((3, 200, 300), np.uint8))

    assert _run(tmp_path, cache, "--match-grid", str(target), "--no-native") == 0
    with rasterio.open(tmp_path / "pred" / "static_wri_chmv2_on_cutout_0p60m.tif") as ds:
        assert ds.crs.to_string() == "EPSG:32635"
        assert ds.transform == t_transform
        assert (ds.width, ds.height) == (300, 200)
        h = ds.read(1, masked=True)
        assert ds.tags()["grid"] == "matched"
    assert not h.mask.all()                            # west part lies in the footprint
    np.testing.assert_allclose(h.compressed(), 20.0, atol=1e-4)
    assert not (tmp_path / "pred" / "static_wri_chmv2_bucharest.tif").exists()


def test_offline_without_cache_fails_cleanly(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError):
        _run(tmp_path, empty, "--bbox", *map(str, GROZAVESTI))
