"""Tests for 02_cloud_mask_and_coregister.py

Run from the repo root:
    pytest src/role1_geospatial/tests -v
"""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "02_cloud_mask_and_coregister.py"
_spec = importlib.util.spec_from_file_location("role1_s02", SCRIPT)
s02 = importlib.util.module_from_spec(_spec)
sys.modules["role1_s02"] = s02
_spec.loader.exec_module(s02)


def _fourier_shift_2d(img: np.ndarray, dr: float, dc: float) -> np.ndarray:
    """Exact periodic sub-pixel shift so `out[r + dr, c + dc] == img[r, c]`."""
    nr, nc = img.shape
    fr = np.fft.fftfreq(nr)[:, None]
    fc = np.fft.fftfreq(nc)[None, :]
    phase = np.exp(-2j * np.pi * (dr * fr + dc * fc))
    shifted = np.fft.ifft2(np.fft.fft2(img.astype(np.float64)) * phase).real
    return shifted


def _radiance_to_kompsat_dn(rad_rgbn: np.ndarray) -> np.ndarray:
    cal = s02.DEFAULT_KOMPSAT_RADIANCE
    out = np.zeros_like(rad_rgbn, dtype=np.uint16)
    for i, name in enumerate(("Red", "Green", "Blue", "NIR")):
        dn = (rad_rgbn[i] - cal[name]["offset"]) / cal[name]["gain"]
        out[i] = np.clip(np.round(dn), 1, 16383).astype(np.uint16)
    return out


def test_radiance_and_ndvi_distinguish_trees_from_asphalt():
    # Asphalt: moderate flat visible/NIR radiance; Trees: low Red, high NIR radiance
    rad = np.zeros((4, 10, 10), dtype=np.float32)
    rad[:, :5, :] = np.array([25.0, 26.0, 28.0, 27.0])[:, None, None]  # asphalt
    rad[:, 5:, :] = np.array([12.0, 22.0, 15.0, 65.0])[:, None, None]  # canopy
    dn = _radiance_to_kompsat_dn(rad)

    rec_rad = s02.dn_to_radiance(dn)
    ndvi = s02.compute_radiance_ndvi(rec_rad[0], rec_rad[3])
    assert float(np.max(np.abs(ndvi[:5, :]))) < 0.08
    assert float(np.min(ndvi[5:, :])) > 0.60


def test_cloud_mask_catches_cloud_and_shadow_but_spares_invariant_bright_roof():
    gsd = 2.0  # 2 m/px -> 240 x 240 px = 480 x 480 m scene
    h, w = 240, 240
    rng = np.random.default_rng(42)

    # Background urban asphalt/soil radiance
    ref_rad = np.empty((4, h, w), dtype=np.float32)
    for i, base in enumerate((28.0, 30.0, 32.0, 34.0)):
        ref_rad[i] = base + rng.normal(0.0, 1.5, size=(h, w))

    # Permanent bright white concrete warehouse roof in BOTH 2021 and 2022 (rows 30..65, cols 30..65)
    ref_rad[:, 30:65, 30:65] = np.array([115.0, 118.0, 120.0, 110.0])[:, None, None]

    tgt_rad = ref_rad.copy() + rng.normal(0.0, 0.8, size=ref_rad.shape).astype(np.float32)

    # Add a cloud in 2022 ONLY at rows 150..180, cols 70..100
    tgt_rad[:, 150:180, 70:100] = np.array([145.0, 148.0, 152.0, 130.0])[:, None, None]

    # Sun in SW (sun_az = 225 deg, sun_el = 63.2 deg) -> shadow projects NE (az = 45 deg: -row, +col)
    # For cloud height ~450 m: d = 450 / tan(63.2) ~ 227 m -> ~114 px along 45 deg -> dr ~ -80, dc ~ +80
    sh_r0, sh_r1 = 150 - 80, 180 - 80  # rows 70..100
    sh_c0, sh_c1 = 70 + 80, 100 + 80   # cols 150..180
    tgt_rad[:, sh_r0:sh_r1, sh_c0:sh_c1] *= 0.35

    ref_dn = _radiance_to_kompsat_dn(ref_rad)
    tgt_dn = _radiance_to_kompsat_dn(tgt_rad)

    mask, stats = s02.detect_cloud_and_shadow_mask(
        tgt_dn,
        gsd_m=gsd,
        sun_elevation_deg=63.2,
        sun_azimuth_deg=225.0,
        ref_rgbn_dn=ref_dn,
        buffer_m=12.0,
        min_area_m2=25.0,
        cloud_height_range_m=(300.0, 1200.0),
    )

    # 1. Cloud core and shadow core are completely masked
    assert float(np.mean(mask[155:175, 75:95])) == 1.0
    assert float(np.mean(mask[sh_r0 + 5 : sh_r1 - 5, sh_c0 + 5 : sh_c1 - 5])) == 1.0
    # 2. Permanent bright white concrete roof is 100% SPARED (0 masked pixels!)
    assert int(np.sum(mask[35:60, 35:60])) == 0
    assert stats["cloud_core_px"] > 400
    assert stats["shadow_core_px"] > 400


def test_aligning_before_cloud_mask_prevents_24m_offset_roof_false_positives():
    """Regression test for PR Review #2: a 20x20 m bright PICF roof shifted by ~24 m L1G error
    is falsely flagged if masked before alignment, and 100% spared once aligned."""
    gsd = 2.0
    h, w = 240, 240
    rng = np.random.default_rng(101)

    ref_rad = np.empty((4, h, w), dtype=np.float32)
    for i, base in enumerate((28.0, 30.0, 32.0, 34.0)):
        ref_rad[i] = base + rng.normal(0.0, 1.2, size=(h, w))

    # 20 x 20 m (10 x 10 px) bright flat PICF roof at rows 40..50, cols 40..50
    ref_rad[:, 40:50, 40:50] = np.array([125.0, 128.0, 130.0, 118.0])[:, None, None]

    # Raw unaligned 2022 stack has a +22 m East (+11 col), -12 m North (+6 row) L1G offset (~25 m > 12 m)
    dr_l1g, dc_l1g = 6, 11
    tgt_unaligned = np.roll(np.roll(ref_rad, dr_l1g, axis=1), dc_l1g, axis=2)
    # Real cloud in 2022 only
    tgt_unaligned[:, 150:178, 80:108] = np.array([150.0, 152.0, 156.0, 135.0])[:, None, None]

    ref_dn = _radiance_to_kompsat_dn(ref_rad)
    tgt_unaligned_dn = _radiance_to_kompsat_dn(tgt_unaligned)

    # Unaligned detection falsely flags the shifted 20x20 m roof because 25 m > 12 m parallax tolerance
    mask_unaligned, _ = s02.detect_cloud_and_shadow_mask(
        tgt_unaligned_dn,
        gsd_m=gsd,
        ref_rgbn_dn=ref_dn,
        buffer_m=10.0,
        min_area_m2=25.0,
    )
    assert int(np.sum(mask_unaligned[40 + dr_l1g : 50 + dr_l1g, 40 + dc_l1g : 50 + dc_l1g])) > 0

    # Once aligned back onto the 2021 reference frame (as Stage 3 of Script 02 now does):
    tgt_aligned_dn = np.roll(np.roll(tgt_unaligned_dn, -dr_l1g, axis=1), -dc_l1g, axis=2)
    mask_aligned, _ = s02.detect_cloud_and_shadow_mask(
        tgt_aligned_dn,
        gsd_m=gsd,
        ref_rgbn_dn=ref_dn,
        buffer_m=10.0,
        min_area_m2=25.0,
    )
    # Bright PICF roof is 100% spared, while real 2022 cloud is still 100% masked!
    assert int(np.sum(mask_aligned[40:50, 40:50])) == 0
    assert float(np.mean(mask_aligned[154 - dr_l1g : 174 - dr_l1g, 84 - dc_l1g : 104 - dc_l1g])) == 1.0


def test_saturated_14bit_kompsat_cloud_core_has_no_unmasked_interior_hole():
    """At 14-bit sensor saturation (DN=16383 in R,G,B,NIR), KARI Blue radiance (571) exceeds
    Red radiance (362) by 1.58x; solar-irradiance normalization must keep the core 100% masked."""
    gsd = 2.0
    h, w = 120, 120
    ref_rad = np.broadcast_to(np.array([28.0, 30.0, 32.0, 34.0], dtype=np.float32)[:, None, None], (4, h, w)).copy()
    ref_dn = _radiance_to_kompsat_dn(ref_rad)
    tgt_dn = ref_dn.copy()
    # Full 14-bit saturation across a 30x30 px thick cumulus core
    tgt_dn[:, 45:75, 45:75] = 16383

    mask, stats = s02.detect_cloud_and_shadow_mask(tgt_dn, gsd_m=gsd, ref_rgbn_dn=ref_dn, buffer_m=10.0, min_area_m2=25.0)
    assert float(np.mean(mask[45:75, 45:75])) == 1.0
    assert stats["cloud_core_px"] >= 900


def test_subpixel_ground_coregistration_ignores_parallax_shifted_trees():
    gsd = 0.55
    h, w = 320, 320
    rng = np.random.default_rng(7)

    # Crisp flat road grid + intersections + textured asphalt
    yy, xx = np.mgrid[:h, :w]
    ground_pattern = (
        25.0
        + 18.0 * ((np.abs((yy % 64) - 32) < 4) | (np.abs((xx % 64) - 32) < 4)).astype(np.float64)
        + 8.0 * np.sin(xx / 5.0) * np.cos(yy / 6.0)
        + rng.normal(0.0, 1.2, size=(h, w))
    )

    true_dr = -2.35  # +Northing shift
    true_dc = +3.65  # +Easting shift
    shifted_ground = _fourier_shift_2d(ground_pattern, true_dr, true_dc)

    ref_rad = np.stack([ground_pattern, ground_pattern * 1.04, ground_pattern * 1.08, ground_pattern * 1.02]).astype(np.float32)
    tgt_rad = np.stack([shifted_ground, shifted_ground * 1.04, shifted_ground * 1.08, shifted_ground * 1.02]).astype(np.float32)

    # Inject tall tree stands (high NIR, low Red) that shift by a HUGE +11 px parallax offset in 2022!
    tree_ref = (yy > 110) & (yy < 155) & (xx > 110) & (xx < 165)
    tree_tgt = (yy > 110 - 9) & (yy < 155 - 9) & (xx > 110 + 11) & (xx < 165 + 11)
    ref_rad[:, tree_ref] = np.array([11.0, 22.0, 14.0, 72.0])[:, None]
    tgt_rad[:, tree_tgt] = np.array([11.0, 22.0, 14.0, 72.0])[:, None]

    ref_dn = _radiance_to_kompsat_dn(ref_rad)
    tgt_dn = _radiance_to_kompsat_dn(tgt_rad)

    fit, ties = s02.coregister_arrays(
        ref_dn,
        tgt_dn,
        gsd_m=gsd,
        patch_size_px=128,
        patch_stride_px=64,
        upsample_factor=20,
        min_valid_fraction=0.35,
        veg_buffer_m=10.0,
    )

    est_dr = fit["shift_tgt_minus_ref_px"]["dr_px"]
    est_dc = fit["shift_tgt_minus_ref_px"]["dc_px"]
    assert abs(est_dr - true_dr) < 0.08
    assert abs(est_dc - true_dc) < 0.08

    # Verify sign of src_transform_correction_m:
    # dE = +dc * gsd > 0, dN = -dr * gsd > 0 -> correction translates by (-dE, -dN)
    assert math.isclose(
        fit["src_transform_correction_m"]["translate_E_m"],
        -true_dc * gsd,
        abs_tol=0.05,
    )
    assert math.isclose(
        fit["src_transform_correction_m"]["translate_N_m"],
        true_dr * gsd,
        abs_tol=0.05,
    )
    assert len(ties) >= 6


def test_ransac_rejects_large_outlier_patches_and_reports_holdout_and_affine():
    rng = np.random.default_rng(99)
    ties = []
    # 12 clean ground patches spread over a 3 x 4 km grid around dE = +1.80 m, dN = -0.95 m
    for i in range(12):
        e_m = 435_000.0 + (i % 4) * 1000.0
        n_m = 4_918_000.0 + (i // 4) * 1000.0
        dE = 1.80 + float(rng.normal(0.0, 0.04))
        dN = -0.95 + float(rng.normal(0.0, 0.04))
        ties.append(s02.TiePointShift(e_m, n_m, dE, dN, -dN / 0.55, dE / 0.55, snr=14.0, valid_fraction=0.8))
    # 4 severe roof/parallax outliers shifted by +7 m!
    for i in range(4):
        ties.append(
            s02.TiePointShift(439_000.0 + i * 500, 4_920_000.0, 8.5, 5.2, -5.2 / 0.55, 8.5 / 0.55, snr=10.0, valid_fraction=0.6)
        )

    fit = s02.fit_robust_ground_shift(ties, inlier_threshold_m=0.50)
    assert fit["n_inliers"] == 12
    assert abs(fit["shift_tgt_minus_ref_m"]["dE_m"] - 1.80) < 0.05
    assert abs(fit["shift_tgt_minus_ref_m"]["dN_m"] - (-0.95)) < 0.05
    assert "ground_rmse_before_m" not in fit and "ground_rmse_after_m" not in fit
    assert math.isclose(fit["initial_offset_m"], math.hypot(1.80, -0.95), abs_tol=0.08)
    assert fit["inlier_scatter_m"] < 0.08
    assert fit["holdout_rmse_m"] is not None and fit["holdout_rmse_m"] < 0.10
    assert fit["holdout_n_accepted"] == 12
    assert fit["holdout_n_tested"] == 16
    assert fit["affine_trend"] is not None
    assert fit["affine_trend"]["max_shift_variation_across_extent_m"] < 0.15


def test_affine_trend_check_detects_spatial_drift():
    # Synthetic linear drift of +0.40 m/km in dE across 10 km -> 4.0 m variation!
    es = np.linspace(430_000.0, 440_000.0, 10)
    ns = np.array([4_918_000.0 + (i % 3) * 1500.0 for i in range(10)])
    x_km = (es - np.mean(es)) / 1000.0
    shifts = np.column_stack([20.0 + 0.40 * x_km, np.full(10, -11.5)])
    trend = s02.affine_trend_check(es, ns, shifts)
    assert trend is not None
    assert math.isclose(trend["dE_slope_m_per_km"]["vs_easting"], 0.40, abs_tol=0.01)
    assert trend["scatter_affine_m"] < 0.01
    assert trend["scatter_translation_m"] > 1.0


def test_validate_registration_on_cutouts_excludes_fit_windows(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    gsd = 0.60
    h, w = 320, 320
    rng = np.random.default_rng(55)
    yy, xx = np.mgrid[:h, :w]
    tex = (
        27.0
        + 10.0 * ((np.abs((yy % 52) - 26) < 3) | (np.abs((xx % 56) - 28) < 3)).astype(np.float64)
        + 4.0 * np.sin(xx / 7.0) * np.cos(yy / 9.0)
        + rng.normal(0.0, 0.5, size=(h, w))
    )
    # Inject a known residual misalignment of +0.24 m East (+0.40 px), -0.18 m North (+0.30 row)
    tgt_tex = _fourier_shift_2d(tex, dr=0.30, dc=0.40)
    ref_dn = _radiance_to_kompsat_dn(np.stack([tex, tex * 1.03, tex * 1.06, tex * 1.01]).astype(np.float32))
    tgt_dn = _radiance_to_kompsat_dn(np.stack([tgt_tex, tgt_tex * 1.03, tgt_tex * 1.06, tgt_tex * 1.01]).astype(np.float32))

    e0, n0 = 435_000.0, 4_920_000.0
    tf = from_origin(e0, n0, gsd, gsd)
    ref_p = tmp_path / "ref.tif"
    tgt_p = tmp_path / "tgt.tif"
    for p, arr in ((ref_p, ref_dn), (tgt_p, tgt_dn)):
        with rasterio.open(p, "w", driver="GTiff", dtype="uint16", count=4, width=w, height=h, crs="EPSG:32635", transform=tf, nodata=0) as dst:
            dst.write(arr)

    # Exclude top-left quadrant as "used in fit"; remaining quadrants should still be measured
    res = s02.validate_registration_on_cutouts(
        ref_p,
        tgt_p,
        exclude_centers_en=[(e0 + 40 * gsd, n0 - 40 * gsd)],
        exclude_half_size_m=24.0,
        patch_px=80,
        grid_spacing_m=48.0,
        veg_buffer_m=5.0,
    )
    summ = res["summary"]
    assert summ["n_skipped_overlap_with_fit"] >= 1
    assert summ["n_measured"] >= 6
    assert abs(summ["median_dE_m"] - 0.24) < 0.05
    assert abs(summ["median_dN_m"] - (-0.18)) < 0.05
    assert abs(summ["rmse_robust_m"] - math.hypot(0.24, -0.18)) < 0.06
