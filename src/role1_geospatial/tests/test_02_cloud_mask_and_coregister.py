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


def test_ransac_rejects_large_outlier_patches():
    rng = np.random.default_rng(99)
    ties = []
    # 12 clean ground patches around dE = +1.80 m, dN = -0.95 m
    for i in range(12):
        dE = 1.80 + float(rng.normal(0.0, 0.04))
        dN = -0.95 + float(rng.normal(0.0, 0.04))
        ties.append(s02.TiePointShift(1000.0 + i * 100, 2000.0, dE, dN, -dN / 0.55, dE / 0.55, snr=14.0, valid_fraction=0.8))
    # 4 severe roof/parallax outliers shifted by +7 m!
    for i in range(4):
        ties.append(s02.TiePointShift(3000.0 + i * 100, 2000.0, 8.5, 5.2, -5.2 / 0.55, 8.5 / 0.55, snr=10.0, valid_fraction=0.6))

    fit = s02.fit_robust_ground_shift(ties, inlier_threshold_m=0.50)
    assert fit["n_inliers"] == 12
    assert abs(fit["shift_tgt_minus_ref_m"]["dE_m"] - 1.80) < 0.05
    assert abs(fit["shift_tgt_minus_ref_m"]["dN_m"] - (-0.95)) < 0.05
    assert fit["ground_rmse_after_m"] < 0.08
