"""Tests for 04_picf_radiometric_match.py

Run from the repo root:
    pytest src/role2_modeling/tests -v

* Core tests need only numpy (synthetic data, no real imagery).
* GeoTIFF / GeoJSON round-trip tests need rasterio + geopandas (skipped if missing).
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "04_picf_radiometric_match.py"
_spec = importlib.util.spec_from_file_location("picf_match", SCRIPT)
m = importlib.util.module_from_spec(_spec)
sys.modules["picf_match"] = m
_spec.loader.exec_module(m)

GAINS = np.array([1.25, 0.8, 1.1])      # target = reference * gain + offset
OFFSETS = np.array([-60.0, 150.0, 35.0])


def synthetic_roof_pixels(n_roofs=12, px_per_roof=400, seed=0):
    """(ref_px (3,N), tgt_px (3,N), labels (N,)) with an exact linear relation."""
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(1, n_roofs + 1), px_per_roof)
    roof_level = rng.uniform(300, 3000, size=n_roofs)          # bright and dark roofs
    ref = roof_level[labels - 1][None, :] * np.array([1.0, 0.9, 0.8])[:, None]
    ref = ref + rng.normal(0, 40, size=ref.shape)
    tgt = ref * GAINS[:, None] + OFFSETS[:, None]
    return ref, tgt, labels


# ------------------------------------------------------------------ fitting
@pytest.mark.parametrize("method", ["moment", "histogram"])
def test_fit_recovers_known_linear_correction(method):
    ref, tgt, _ = synthetic_roof_pixels()
    corr = m.fit_corrections(tgt, ref, method)
    out = m.apply_corrections(tgt, corr)
    np.testing.assert_allclose(out, ref, rtol=1e-5, atol=1e-2)
    if method == "moment":
        np.testing.assert_allclose([c.gain for c in corr], 1 / GAINS, rtol=1e-9)
        np.testing.assert_allclose([c.offset for c in corr], -OFFSETS / GAINS, rtol=1e-9, atol=1e-9)


def test_histogram_extrapolates_linearly_outside_quantile_range():
    ref, tgt, _ = synthetic_roof_pixels()
    corr = m.fit_corrections(tgt, ref, "histogram")
    for b, c in enumerate(corr):
        far = np.array([tgt[b].min() - 500, tgt[b].max() + 2000])     # outside 1..99 %
        expected = (far - OFFSETS[b]) / GAINS[b]
        np.testing.assert_allclose(c(far), expected, rtol=1e-6)


def test_histogram_handles_integer_ties():
    rng = np.random.default_rng(1)
    ref = rng.integers(100, 140, size=5000).astype(np.uint16)    # few distinct values -> tied quantiles
    tgt = (ref * 2 + 10).astype(np.uint16)
    c = m.fit_histogram(tgt, ref)
    assert np.all(np.diff(c.x) > 0)
    np.testing.assert_allclose(c(tgt.astype(float)), ref, atol=1e-6)


def test_uint16_rounding_still_recovers_correction():
    ref, tgt, _ = synthetic_roof_pixels(seed=2)
    ref16 = np.round(ref).astype(np.uint16)
    tgt16 = np.round(tgt).astype(np.uint16)
    corr = m.fit_corrections(tgt16.astype(float), ref16.astype(float), "moment")
    np.testing.assert_allclose([c.gain for c in corr], 1 / GAINS, rtol=2e-3)


def test_fit_rejects_bad_input():
    with pytest.raises(ValueError):
        m.fit_corrections(np.ones((3, 10)), np.ones((3, 10)), "moment")      # zero variance
    with pytest.raises(ValueError):
        m.fit_corrections(np.ones((3, 10)), np.ones((3, 9)), "moment")
    with pytest.raises(ValueError):
        m.fit_corrections(np.random.rand(3, 10), np.random.rand(3, 10), "magic")


# -------------------------------------------------------------------- roofs
def test_roof_mask_ignores_outside_nodata_and_clouds():
    labels = np.zeros((6, 6), np.int32)
    labels[1:5, 1:5] = 1
    valid_ref = np.ones((6, 6), bool)
    valid_tgt = np.ones((6, 6), bool)
    valid_ref[1, 1] = False          # nodata in reference
    valid_tgt[2, 2] = False          # nodata in target
    cloud_ref = np.zeros((6, 6), np.uint8)
    cloud_tgt = np.zeros((6, 6), np.uint8)
    cloud_ref[3, 3] = 1
    cloud_tgt[4, 4] = 1
    mk = m.roof_pixel_mask(labels, valid_ref, valid_tgt, cloud_ref, cloud_tgt)
    assert mk.sum() == 16 - 4
    assert not mk[0].any() and not mk[:, 5].any()                       # outside the roof
    assert not mk[1, 1] and not mk[2, 2] and not mk[3, 3] and not mk[4, 4]


def test_valid_mask_uses_nodata_zero():
    bands = np.ones((3, 2, 2), np.uint16)
    bands[:, 0, 0] = 0
    bands[1, 1, 1] = 0
    np.testing.assert_array_equal(m.valid_mask(bands), [[False, True], [True, False]])


def test_small_roofs_are_skipped_and_too_few_raise():
    labels_px = np.concatenate([np.full(300, 1), np.full(250, 2), np.full(50, 3), np.full(199, 4)])
    kept, skipped = m.select_roofs(labels_px, min_px=200, min_roofs=2)
    assert kept == {1: 300, 2: 250}
    assert skipped == {3: 50, 4: 199}
    with pytest.raises(ValueError, match="only 2"):
        m.select_roofs(labels_px, min_px=200, min_roofs=3)


def test_pixels_outside_roofs_do_not_affect_fit():
    """Garbage in non-roof / cloud pixels must not change the fitted correction."""
    rng = np.random.default_rng(3)
    H = W = 60
    ref = rng.uniform(500, 2500, size=(3, H, W))
    tgt = ref * GAINS[:, None, None] + OFFSETS[:, None, None]
    labels = np.zeros((H, W), np.int32)
    labels[5:25, 5:25] = 1
    labels[35:55, 35:55] = 2
    cloud = np.zeros((H, W), bool)
    cloud[10:15, 10:15] = True
    tgt_bad = tgt.copy()
    tgt_bad[:, labels == 0] = 9999          # outside roofs
    tgt_bad[:, cloud] = 9999                # cloud on a roof
    ok = np.ones((H, W), bool)
    mk = m.roof_pixel_mask(labels, ok, ok, None, cloud)
    corr = m.fit_corrections(tgt_bad[:, mk], ref[:, mk], "moment")
    np.testing.assert_allclose([c.gain for c in corr], 1 / GAINS, rtol=1e-9)


# ------------------------------------------------------------------ quality
def test_roof_quality_before_after():
    ref, tgt, _ = synthetic_roof_pixels()
    corr = m.fit_corrections(tgt, ref, "moment")
    q = m.roof_quality(ref, tgt, m.apply_corrections(tgt, corr))
    assert [r["band"] for r in q] == ["R", "G", "B"]
    for r in q:
        assert r["rmse_before"] > 10 and r["rmse_after"] < 0.05
        assert abs(r["tgt_mean_after"] - r["ref_mean"]) < 0.05
        assert abs(r["tgt_std_after"] - r["ref_std"]) < 0.05


@pytest.mark.parametrize("method", ["moment", "histogram"])
def test_leave_one_roof_out_perfect_and_perturbed(method):
    ref, tgt, labels = synthetic_roof_pixels()
    loo = m.leave_one_roof_out(ref, tgt, labels, method)
    assert loo["n_roofs"] == 12 and len(loo["per_roof"]) == 12
    for b in loo["per_band"]:
        assert b["mae_roof_mean_after"] < 0.05                # ~0 on a perfect case
        assert b["mae_roof_mean_before"] > 10                 # uncorrected is clearly off

    tgt2 = tgt.copy()
    tgt2[:, labels == 5] += 200.0                             # roof 5 changed between dates
    loo2 = m.leave_one_roof_out(ref, tgt2, labels, method)
    for b in loo2["per_band"]:
        assert b["mae_roof_mean_after"] > 1.0
    roof5 = next(r for r in loo2["per_roof"] if r["roof"] == 5)
    assert all(abs(bb["mean_err_after"]) > 50 for bb in roof5["bands"])   # the changed roof stands out


def test_leave_one_roof_out_needs_two_roofs():
    ref, tgt, labels = synthetic_roof_pixels(n_roofs=1)
    with pytest.raises(ValueError):
        m.leave_one_roof_out(ref, tgt, labels)


# ------------------------------------------------------------------ stretch
def test_shared_stretch():
    rng = np.random.default_rng(4)
    ref = rng.uniform(200, 4000, size=(3, 40, 40))
    valid = np.ones((40, 40), bool)
    valid[:5] = False
    ref[:, :5] = 0
    cloud = np.zeros((40, 40), bool)
    cloud[20:30, 20:30] = True
    ref[:, 20:30, 20:30] = 60000                              # bright cloud must not move lo/hi
    lo, hi = m.stretch_params(ref, valid & ~cloud, (2, 98))
    ok = valid & ~cloud
    for b in range(3):
        np.testing.assert_allclose([lo[b], hi[b]], np.percentile(ref[b][ok], [2, 98]))

    tgt = ref * 1.3 + 50
    ref8 = m.stretch_to_uint8(ref, valid, lo, hi)
    tgt8 = m.stretch_to_uint8(tgt, valid, lo, hi)              # SAME lo/hi for the other scene
    for out in (ref8, tgt8):
        assert out.dtype == np.uint8
        assert (out[:, ~valid] == 0).all()                     # nodata stays 0
        assert out[:, valid].min() >= 1 and out[:, valid].max() <= 255
    assert ref8[:, valid].min() == 1 and ref8[:, valid].max() == 255
    # same DN -> same uint8 in both scenes (one stretch, not two)
    a = m.stretch_to_uint8(np.full((3, 1, 1), 1500.0), np.ones((1, 1), bool), lo, hi)
    np.testing.assert_array_equal(a[:, 0, 0], np.round(1 + (1500 - lo) / (hi - lo) * 254))


def test_identity_leaves_reference_unchanged():
    ref = np.random.default_rng(5).uniform(1, 1000, size=(3, 8, 8))
    np.testing.assert_array_equal(m.apply_corrections(ref, [m.identity_correction()] * 3),
                                  ref.astype(np.float32))


# ------------------------------------------------------------------ GeoTIFF
ORIGIN = (425000.0, 4925000.0)
RES = 0.6


def _write_tif(path, data, nodata=0, crs="EPSG:32635", origin=ORIGIN):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    transform = from_origin(origin[0], origin[1], RES, RES)
    with rasterio.open(path, "w", driver="GTiff", width=data.shape[2], height=data.shape[1],
                       count=data.shape[0], dtype=data.dtype, crs=crs, transform=transform,
                       nodata=nodata) as dst:
        dst.write(data)
    return transform


def _roof_boxes(n=12, size=24, H=200, W=260):
    """Non-overlapping square roofs as pixel boxes (row0, col0)."""
    boxes = []
    r, c = 5, 5
    for _ in range(n):
        boxes.append((r, c))
        c += size + 8
        if c + size > W - 5:
            c, r = 5, r + size + 8
    assert r + size <= H
    return boxes, size


def _write_roofs(path, boxes, size, small=()):
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import box

    geoms, ids = [], []
    for i, (r, c) in enumerate(boxes):
        s = 4 if i in small else size
        x0, y1 = ORIGIN[0] + c * RES, ORIGIN[1] - r * RES
        geoms.append(box(x0, y1 - s * RES, x0 + s * RES, y1))
        ids.append(100 + i)
    gdf = gpd.GeoDataFrame({"roof_id": ids, "material": ["concrete"] * len(ids)},
                           geometry=geoms, crs="EPSG:32635")
    gdf.to_file(path, driver="GeoJSON")


@pytest.fixture
def scene_pair(tmp_path):
    pytest.importorskip("rasterio")
    pytest.importorskip("geopandas")
    rng = np.random.default_rng(6)
    H, W = 200, 260
    ref = rng.uniform(300, 3500, size=(4, H, W))               # 4 bands incl. NIR, like the cutouts
    tgt = ref.copy()
    tgt[:3] = ref[:3] * GAINS[:, None, None] + OFFSETS[:, None, None]
    ref, tgt = np.round(ref).astype(np.uint16), np.round(tgt).astype(np.uint16)
    ref[:, :, :6] = 0                                          # nodata strip
    tgt[:, -4:, :] = 0
    paths = {"ref": tmp_path / "kompsat_east_20210729_0p60m.tif",
             "tgt": tmp_path / "kompsat_east_20220719_0p60m.tif",
             "roofs": tmp_path / "picf_roofs.geojson"}
    transform = _write_tif(paths["ref"], ref)
    _write_tif(paths["tgt"], tgt)
    cloud = np.zeros((1, H, W), np.uint8)
    cloud[0, 100:140, 100:140] = 1
    _write_tif(tmp_path / "kompsat_east_20220719_0p60m_cloudmask.tif", cloud, nodata=None)
    boxes, size = _roof_boxes()
    _write_roofs(paths["roofs"], boxes, size, small=(3,))
    return paths, transform, (ref, tgt, cloud[0])


def _run(paths, out, *extra):
    return m.main(["--reference", str(paths["ref"]), "--target", str(paths["tgt"]),
                   "--roofs", str(paths["roofs"]), "--output-dir", str(out), *extra])


@pytest.mark.parametrize("method", ["moment", "histogram"])
def test_geotiff_roundtrip(tmp_path, scene_pair, method):
    rasterio = pytest.importorskip("rasterio")
    paths, transform, (ref, tgt, cloud) = scene_pair
    out = tmp_path / "out"
    assert _run(paths, out, "--method", method) == 0

    files = {k: out / f"{paths[s].stem}_{suf}.tif"
             for k, s, suf in [("rp", "ref", "picf"), ("tp", "tgt", "picf"),
                               ("rr", "ref", "raw8"), ("tr", "tgt", "raw8")]}
    data = {}
    for k, f in files.items():
        with rasterio.open(f) as ds:
            assert ds.crs.to_string() == "EPSG:32635"
            assert ds.transform == transform
            assert (ds.width, ds.height, ds.count) == (260, 200, 3)
            assert all(d == "uint8" for d in ds.dtypes) and ds.nodata == 0
            data[k], tags = ds.read(), ds.tags()
        for t in ("picf_method", "picf_roof_count", "picf_roof_pixel_count", "stretch_lo", "stretch_hi",
                  "picf_quality", "picf_loo", "picf_roofs_skipped", "reference_file", "target_file"):
            assert t in tags, t
        assert tags["picf_method"] == method
        assert json.loads(tags["picf_roofs_skipped"]) .keys() == {"103"}    # the 4x4 px roof
        assert json.loads(tags["picf_roof_count"]) == 11
        if method == "moment":
            np.testing.assert_allclose(json.loads(tags["picf_gains"]), 1 / GAINS, rtol=2e-3)

    valid_ref = np.all(ref[:3] != 0, axis=0)
    valid_tgt = np.all(tgt[:3] != 0, axis=0)
    np.testing.assert_array_equal(data["rp"], data["rr"])                 # reference unchanged
    assert (data["tp"][:, ~valid_tgt] == 0).all() and (data["tp"][:, valid_tgt] >= 1).all()
    assert (data["rp"][:, ~valid_ref] == 0).all()
    both = valid_ref & valid_tgt
    # corrected target matches the reference (within uint8 rounding); raw target does not
    assert np.abs(data["tp"][:, both].astype(int) - data["rp"][:, both]).max() <= 1
    assert np.abs(data["tr"][:, both].astype(int) - data["rp"][:, both]).mean() > 5
    with rasterio.open(files["tp"]) as ds:
        loo = json.loads(ds.tags()["picf_loo"])
    assert loo["n_roofs"] == 11
    assert all(b["mae_roof_mean_after"] < 1.0 < b["mae_roof_mean_before"] for b in loo["per_band"])


def test_mismatched_grids_are_rejected(tmp_path, scene_pair):
    paths, _, (ref, tgt, _) = scene_pair
    shifted = tmp_path / "shifted.tif"
    _write_tif(shifted, tgt, origin=(ORIGIN[0] + RES, ORIGIN[1]))
    paths = {**paths, "tgt": shifted}
    assert _run(paths, tmp_path / "out", "--no-cloudmask") == 1
    assert not (tmp_path / "out").exists()


def test_too_few_roofs_fails(tmp_path, scene_pair):
    paths, _, _ = scene_pair
    assert _run(paths, tmp_path / "out", "--min-roofs", "12") == 1    # only 11 usable


def test_existing_outputs_need_overwrite(tmp_path, scene_pair):
    paths, _, _ = scene_pair
    out = tmp_path / "out"
    assert _run(paths, out) == 0
    f = out / f"{paths['tgt'].stem}_picf.tif"
    mtime = f.stat().st_mtime_ns
    assert _run(paths, out) == 0 and f.stat().st_mtime_ns == mtime
    assert _run(paths, out, "--overwrite") == 0 and f.stat().st_mtime_ns != mtime
