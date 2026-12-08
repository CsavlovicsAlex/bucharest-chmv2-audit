#!/usr/bin/env python3
"""
02_cloud_mask_and_coregister.py  (Role 1 — Geospatial Data & Optical Physics Lead)

Generate a morphological cloud + solar-projected cloud-shadow exclusion mask for
the 2022-07-19 East KOMPSAT-3A scene (Cloud Grade C), and co-register the 2022
East tile (24.5 deg) to the 2021 East tile (14.2 deg) using sub-pixel phase
correlation restricted strictly to flat ground features (road intersections and
paved plazas, excluding clouds, shadows, and vegetation buffered by 15 m).

Memory & Single-Interpolation Design
------------------------------------
1. Stage 1 coarse ground registration (2.20 m) runs FIRST using a spectral-only
   preliminary cloud exclusion (or unmasked robust RANSAC) to remove the bulk
   ~24 m KARI L1G geolocation offset before any temporal 2022-vs-2021 brightness
   comparison is performed. Stage 2 full-resolution (0.55 m) 256 x 256 px phase
   correlation on flat, low-NDVI ground windows (Guizar-Sicairos matrix-DFT,
   upsample_factor=20 -> ~2.75 cm) then refines the exact ground translation
   (dE_m, dN_m).
2. With the solved ground shift applied, the 2022 coarse stack is warped onto
   the 2021 reference grid (2.20 m, < 200 MB RAM) and Cloud Grade C cloud +
   solar-projected shadow detection runs on the ALIGNED pair using calibrated
   TOA radiance (L = Gain * DN + Offset from _Aux.xml). Because the ~24 m L1G
   offset is already removed, permanent bright flat roofs (PICFs for Script 04
   and Zone 1 controls for Role 3) line up with their 2021 counterparts and are
   protected from false cloud/shadow flagging.
3. The solved metric ground shift is written to `data/processed/coregistration_east.json`
   and the aligned coarse mask is written in the `aligned_to_reference_2021`
   coordinate frame to `data/processed/kompsat_east_20220719_raw_cloudmask.tif`
   (explicitly tagged in both GeoTIFF tags and JSON), so Script 03 warps the
   2022 image with `(translate_E_m, translate_N_m)` once and resamples the
   already-aligned cloud mask onto `0p55m` and `0p60m` without double-shifting.

Usage
-----
  python src/role1_geospatial/02_cloud_mask_and_coregister.py
  python src/role1_geospatial/02_cloud_mask_and_coregister.py --no-osm --overwrite
"""
from __future__ import annotations

import argparse
import json
import logging
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

LOG = logging.getLogger("role1_coregister")

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "config" / "paths_and_constants.yaml"
TARGET_CRS = "EPSG:32635"

DEFAULT_KOMPSAT_RADIANCE = {
    "Blue": {"gain": 0.0362, "offset": -22.1416},
    "Green": {"gain": 0.0249, "offset": -14.0210},
    "Red": {"gain": 0.0229, "offset": -13.0457},
    "NIR": {"gain": 0.0130, "offset": -10.2834},
}


# ---------------------------------------------------------------------------
# Pure NumPy / SciPy image & morphology primitives (no rasterio required)
# ---------------------------------------------------------------------------
def dn_to_radiance(
    rgbn_dn: np.ndarray,
    calibration: dict[str, dict[str, float]] | None = None,
) -> np.ndarray:
    """Convert (4, H, W) [R, G, B, NIR] digital numbers to non-negative TOA radiance."""
    cal = calibration or DEFAULT_KOMPSAT_RADIANCE
    order = ("Red", "Green", "Blue", "NIR")
    out = np.empty(rgbn_dn.shape, dtype=np.float32)
    for i, name in enumerate(order):
        c = cal.get(name, DEFAULT_KOMPSAT_RADIANCE[name])
        rad = float(c["gain"]) * rgbn_dn[i].astype(np.float32) + float(c["offset"])
        out[i] = np.maximum(rad, 0.0)
    return out


def compute_radiance_ndvi(red_rad: np.ndarray, nir_rad: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    """Compute NDVI from TOA radiance (Data Guide §10.3), returning 0 outside valid pixels."""
    denom = nir_rad.astype(np.float32) + red_rad.astype(np.float32)
    ok = denom > 1e-4
    if valid is not None:
        ok &= valid
    ndvi = np.zeros(red_rad.shape, dtype=np.float32)
    ndvi[ok] = (nir_rad[ok] - red_rad[ok]) / denom[ok]
    return np.clip(ndvi, -1.0, 1.0)


def _box_smooth_2d(arr: np.ndarray, radius_px: int) -> np.ndarray:
    """Fast separable 2D mean filter using cumulative sums (pure NumPy)."""
    if radius_px <= 0:
        return arr.astype(np.float32, copy=True)
    k = 2 * int(radius_px) + 1
    pad = np.pad(arr.astype(np.float64), radius_px, mode="edge")
    # Horizontal
    cs_h = np.pad(np.cumsum(pad, axis=1), ((0, 0), (1, 0)))
    h_mean = (cs_h[:, k:] - cs_h[:, :-k]) / k
    # Vertical
    cs_v = np.pad(np.cumsum(h_mean, axis=0), ((1, 0), (0, 0)))
    v_mean = (cs_v[k:, :] - cs_v[:-k, :]) / k
    return v_mean.astype(np.float32)


def _disk_kernel(radius_px: int) -> np.ndarray:
    if radius_px <= 0:
        return np.ones((1, 1), dtype=bool)
    y, x = np.ogrid[-radius_px : radius_px + 1, -radius_px : radius_px + 1]
    return (x * x + y * y) <= radius_px * radius_px


def _max_filter_2d(arr: np.ndarray, radius_px: int) -> np.ndarray:
    """2D maximum filter over a `(2*radius_px + 1)` square window (SciPy or pure NumPy)."""
    if radius_px <= 0:
        return arr.copy()
    size = 2 * int(radius_px) + 1
    try:
        from scipy.ndimage import maximum_filter

        return maximum_filter(arr, size=size, mode="nearest")
    except ImportError:
        pad = np.pad(arr, radius_px, mode="edge")
        h, w = arr.shape
        h_max = np.maximum.reduce([pad[:, i : i + w] for i in range(size)])
        return np.maximum.reduce([h_max[j : j + h, :] for j in range(size)])


def binary_dilate_disk(mask: np.ndarray, radius_px: int) -> np.ndarray:
    """Binary dilation with a Euclidean disk of `radius_px` (SciPy EDT or FFT fallback)."""
    m = np.asarray(mask, dtype=bool)
    if radius_px <= 0 or not np.any(m):
        return m.copy()
    try:
        from scipy.ndimage import distance_transform_edt

        dist = distance_transform_edt(~m)
        return dist <= float(radius_px)
    except ImportError:
        ker = _disk_kernel(radius_px).astype(np.float64)
        fh = m.shape[0] + ker.shape[0] - 1
        fw = m.shape[1] + ker.shape[1] - 1
        conv = np.fft.irfft2(np.fft.rfft2(m.astype(np.float64), (fh, fw)) * np.fft.rfft2(ker, (fh, fw)), (fh, fw))
        r0 = radius_px
        cropped = conv[r0 : r0 + m.shape[0], r0 : r0 + m.shape[1]]
        return cropped > 0.25


def binary_erode_disk(mask: np.ndarray, radius_px: int) -> np.ndarray:
    m = np.asarray(mask, dtype=bool)
    if radius_px <= 0 or np.all(m):
        return m.copy()
    # Pad exterior with True so image borders are not artificially eroded unless False
    padded = np.pad(m, radius_px, mode="edge")
    eroded_pad = ~binary_dilate_disk(~padded, radius_px)
    return eroded_pad[radius_px:-radius_px, radius_px:-radius_px]


def remove_small_blobs(mask: np.ndarray, min_pixels: int) -> np.ndarray:
    """Remove 4-connected foreground components smaller than `min_pixels`."""
    m = np.asarray(mask, dtype=bool)
    if min_pixels <= 1 or not np.any(m):
        return m.copy()
    try:
        from scipy.ndimage import label

        lbl, n_comp = label(m)
        if n_comp == 0:
            return m.copy()
        counts = np.bincount(lbl.ravel())
        keep = counts >= int(min_pixels)
        keep[0] = False
        return keep[lbl]
    except ImportError:
        # Pure-Python BFS fallback for moderate masks in minimal test envs
        h, w = m.shape
        visited = np.zeros_like(m, dtype=bool)
        out = np.zeros_like(m, dtype=bool)
        ys, xs = np.nonzero(m)
        for y0, x0 in zip(ys.tolist(), xs.tolist()):
            if visited[y0, x0]:
                continue
            stack = [(y0, x0)]
            visited[y0, x0] = True
            comp = []
            while stack:
                cy, cx = stack.pop()
                comp.append((cy, cx))
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < h and 0 <= nx < w and m[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        stack.append((ny, nx))
            if len(comp) >= int(min_pixels):
                for cy, cx in comp:
                    out[cy, cx] = True
        return out


# ---------------------------------------------------------------------------
# Part A: Cloud & Solar-Projected Cloud-Shadow Detection
# ---------------------------------------------------------------------------
def project_shadow_search_zone(
    cloud_core: np.ndarray,
    gsd_m: float,
    sun_elevation_deg: float,
    sun_azimuth_deg: float,
    cloud_height_range_m: tuple[float, float] = (300.0, 4000.0),
    lateral_tolerance_m: float = 35.0,
) -> np.ndarray:
    """Project `cloud_core` along the anti-solar ray across plausible cloud heights.

    In north-up UTM rasters: +col = East (+sin az), +row = South (-cos az).
    Shadow ray azimuth = (sun_azimuth_deg + 180) % 360.
    """
    if not np.any(cloud_core):
        return np.zeros_like(cloud_core, dtype=bool)

    tan_el = math.tan(math.radians(max(float(sun_elevation_deg), 10.0)))
    d_min = max(0.0, float(cloud_height_range_m[0]) / tan_el)
    d_max = max(d_min + gsd_m, float(cloud_height_range_m[1]) / tan_el)

    shadow_az_rad = math.radians((float(sun_azimuth_deg) + 180.0) % 360.0)
    unit_col = math.sin(shadow_az_rad)
    unit_row = -math.cos(shadow_az_rad)

    step_m = max(gsd_m * 4.0, 25.0)
    distances = np.arange(d_min, d_max + 0.5 * step_m, step_m)
    h, w = cloud_core.shape
    corridor = np.zeros((h, w), dtype=bool)
    ys, xs = np.nonzero(cloud_core)

    for d_m in distances:
        dr = int(round((d_m / gsd_m) * unit_row))
        dc = int(round((d_m / gsd_m) * unit_col))
        ny = ys + dr
        nx = xs + dc
        inside = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
        corridor[ny[inside], nx[inside]] = True

    tol_px = max(1, int(round(lateral_tolerance_m / gsd_m)))
    return binary_dilate_disk(corridor, tol_px)


def detect_cloud_and_shadow_mask(
    tgt_rgbn_dn: np.ndarray,
    gsd_m: float,
    sun_elevation_deg: float = 63.2,
    sun_azimuth_deg: float = 220.0,
    ref_rgbn_dn: np.ndarray | None = None,
    calibration: dict[str, dict[str, float]] | None = None,
    buffer_m: float = 20.0,
    min_area_m2: float = 250.0,
    cloud_height_range_m: tuple[float, float] = (300.0, 4000.0),
    parallax_tolerance_m: float = 12.0,
) -> tuple[np.ndarray, dict[str, object]]:
    """Return (mask uint8 [1=exclude, 0=clear], stats dict) for a 4-band RGBN scene.

    When `ref_rgbn_dn` (cloud-free 2021 pass on the same coarse grid) is given,
    bright permanent roofs (whose brightness barely changed from 2021 to 2022)
    are protected from false cloud flagging.
    """
    if tgt_rgbn_dn.ndim != 3 or tgt_rgbn_dn.shape[0] < 4:
        raise ValueError(f"expected (4, H, W) [R, G, B, NIR] array, got {tgt_rgbn_dn.shape}")

    valid_tgt = np.all(tgt_rgbn_dn[:4] > 0, axis=0)
    if not np.any(valid_tgt):
        return np.zeros(tgt_rgbn_dn.shape[1:], dtype=np.uint8), {"cloud_fraction": 0.0}

    tgt_rad = dn_to_radiance(tgt_rgbn_dn[:4], calibration)
    r_t, g_t, b_t, n_t = tgt_rad[0], tgt_rad[1], tgt_rad[2], tgt_rad[3]

    vis_t = (r_t + g_t + b_t) / 3.0
    c_max = np.maximum(np.maximum(r_t, g_t), b_t)
    c_min = np.minimum(np.minimum(r_t, g_t), b_t)
    whiteness_rad = 1.0 - (c_max - c_min) / np.maximum(c_max, 1.0)
    # Normalize by KOMPSAT-3A solar band irradiance E_sun (Red ~1.55, Green ~1.84, Blue ~1.95 kW m^-2 um^-1)
    # so 14-bit saturated cumulus cores (DN=16383 -> Blue_rad=571 vs Red_rad=362) are never left with unmasked holes
    r_esun, g_esun, b_esun = r_t / 1.55, g_t / 1.84, b_t / 1.95
    e_max = np.maximum(np.maximum(r_esun, g_esun), b_esun)
    e_min = np.minimum(np.minimum(r_esun, g_esun), b_esun)
    whiteness = np.maximum(whiteness_rad, 1.0 - (e_max - e_min) / np.maximum(e_max, 1.0))
    ndvi_t = compute_radiance_ndvi(r_t, n_t, valid=valid_tgt)

    smooth_px = max(1, int(round(4.5 / gsd_m)))
    vis_t_sm = _box_smooth_2d(vis_t, smooth_px)
    b_t_sm = _box_smooth_2d(b_t, smooth_px)
    vnir_t_sm = _box_smooth_2d(0.5 * r_t + 0.5 * n_t, smooth_px)

    # Adaptive high-brightness threshold bounded by physical TOA radiance floors
    v_vals = vis_t_sm[valid_tgt]
    b_vals = b_t_sm[valid_tgt]
    vis_med = float(np.median(v_vals))
    vis_mad = float(np.median(np.abs(v_vals - vis_med))) + 1e-3
    bright_thresh = max(vis_med + 3.5 * (1.4826 * vis_mad), float(np.percentile(v_vals, 90.0)), 45.0)
    blue_thresh = max(float(np.median(b_vals)) + 3.0 * 1.4826 * float(np.median(np.abs(b_vals - np.median(b_vals)))), 50.0)

    spectral_cloud = (
        valid_tgt
        & (vis_t_sm >= bright_thresh)
        & (b_t_sm >= blue_thresh)
        & ((whiteness >= 0.68) | (c_min >= 220.0))
        & (ndvi_t < 0.25)
    )

    min_px = max(4, int(round(min_area_m2 / (gsd_m * gsd_m))))

    if ref_rgbn_dn is not None:
        valid_both = valid_tgt & np.all(ref_rgbn_dn[:4] > 0, axis=0)
        ref_rad = dn_to_radiance(ref_rgbn_dn[:4], calibration)
        vis_r_sm = _box_smooth_2d((ref_rad[0] + ref_rad[1] + ref_rad[2]) / 3.0, smooth_px)
        vnir_r_sm = _box_smooth_2d(0.5 * ref_rad[0] + 0.5 * ref_rad[3], smooth_px)

        # Compare 2022 brightness against 2021 local maximum within `parallax_tolerance_m`
        # so bright roofs shifted by L1G offset or off-nadir building parallax are never flagged as clouds!
        tol_px = max(1, int(round(parallax_tolerance_m / gsd_m)))
        vis_r_max_nbr = _max_filter_2d(vis_r_sm, tol_px)

        diff_vis = vis_t_sm - vis_r_sm
        base_shift = float(np.median(diff_vis[valid_both])) if np.any(valid_both) else 0.0
        mad_diff = float(np.median(np.abs(diff_vis[valid_both] - base_shift))) if np.any(valid_both) else 5.0
        jump_thresh = max(base_shift + 3.5 * 1.4826 * mad_diff, 18.0)

        diff_vs_nbr = vis_t_sm - vis_r_max_nbr
        temporal_bright_jump = (diff_vs_nbr >= jump_thresh) & (
            (vis_t_sm + 5.0) / np.maximum(vis_r_max_nbr + 5.0, 5.0) >= 1.25
        )
        cloud_core = (spectral_cloud & valid_both & temporal_bright_jump) | (spectral_cloud & ~valid_both)
        cloud_core = remove_small_blobs(cloud_core, min_px)

        # Solar-projected shadow search
        corridor = project_shadow_search_zone(
            cloud_core,
            gsd_m=gsd_m,
            sun_elevation_deg=sun_elevation_deg,
            sun_azimuth_deg=sun_azimuth_deg,
            cloud_height_range_m=cloud_height_range_m,
        )
        ratio_vnir = (vnir_t_sm + 2.0) / np.maximum(vnir_r_sm + 2.0, 2.0)
        diff_vnir = vnir_t_sm - vnir_r_sm
        base_vnir = float(np.median(diff_vnir[valid_both])) if np.any(valid_both) else 0.0
        shadow_core = (
            corridor
            & valid_both
            & ~cloud_core
            & (ratio_vnir <= 0.72)
            & ((diff_vnir - base_vnir) <= -8.0)
        )
        shadow_core = remove_small_blobs(shadow_core, min_px)
    else:
        cloud_core = remove_small_blobs(spectral_cloud, min_px)
        corridor = project_shadow_search_zone(
            cloud_core,
            gsd_m=gsd_m,
            sun_elevation_deg=sun_elevation_deg,
            sun_azimuth_deg=sun_azimuth_deg,
            cloud_height_range_m=cloud_height_range_m,
        )
        dark_thresh = float(np.percentile(vnir_t_sm[valid_tgt], 12.0))
        shadow_core = remove_small_blobs(corridor & valid_tgt & ~cloud_core & (vnir_t_sm <= dark_thresh), min_px)

    combined = cloud_core | shadow_core
    buf_px = max(1, int(round(buffer_m / gsd_m)))
    buffered = binary_dilate_disk(combined, buf_px) & valid_tgt

    n_valid = int(np.count_nonzero(valid_tgt))
    stats = {
        "n_valid_px": n_valid,
        "cloud_core_px": int(np.count_nonzero(cloud_core)),
        "shadow_core_px": int(np.count_nonzero(shadow_core)),
        "masked_buffered_px": int(np.count_nonzero(buffered)),
        "masked_fraction": round(float(np.count_nonzero(buffered)) / max(n_valid, 1), 5),
        "buffer_m": float(buffer_m),
        "work_gsd_m": float(gsd_m),
    }
    return buffered.astype(np.uint8), stats


# ---------------------------------------------------------------------------
# Part B: Ground-Only Sub-Pixel Phase Cross-Correlation & RANSAC Fit
# ---------------------------------------------------------------------------
def _highpass_edges(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Zero-mean normalized Sobel gradient magnitude restricted to `mask`, Hann-apodized."""
    arr = img.astype(np.float64)
    # Pad edges to compute central differences cleanly
    p = np.pad(arr, 1, mode="edge")
    gx = (p[1:-1, 2:] - p[1:-1, :-2]) * 0.5
    gy = (p[2:, 1:-1] - p[:-2, 1:-1]) * 0.5
    mag = np.hypot(gx, gy)

    # Erode mask by 2 px so mask boundaries themselves do not create artificial step edges
    inner = binary_erode_disk(mask, 2)
    if np.count_nonzero(inner) < 64:
        inner = mask
    vals = mag[inner]
    mean_v = float(np.mean(vals)) if vals.size else 0.0
    std_v = float(np.std(vals)) if vals.size else 1.0
    if std_v < 1e-6:
        return np.zeros_like(mag, dtype=np.float64)

    normed = np.zeros_like(mag, dtype=np.float64)
    normed[inner] = (mag[inner] - mean_v) / std_v

    wy = np.hanning(arr.shape[0])
    wx = np.hanning(arr.shape[1])
    return normed * np.outer(wy, wx)


def _dft_upsample(cross_power: np.ndarray, upsample_factor: int, row_center: float, col_center: float, roi_size: int = 31) -> tuple[float, float]:
    """Guizar-Sicairos (2008) matrix-DFT sub-pixel peak refinement around `(row_center, col_center)`."""
    nr, nc = cross_power.shape
    half = roi_size // 2
    roff = np.arange(-half, half + 1, dtype=np.float64) / upsample_factor + row_center
    coff = np.arange(-half, half + 1, dtype=np.float64) / upsample_factor + col_center

    freq_r = np.fft.fftfreq(nr) * nr
    freq_c = np.fft.fftfreq(nc) * nc

    ker_r = np.exp(2j * np.pi * np.outer(roff, freq_r) / nr)
    ker_c = np.exp(2j * np.pi * np.outer(freq_c, coff) / nc)
    upsampled = np.abs(ker_r @ cross_power @ ker_c)
    idx_r, idx_c = np.unravel_index(int(np.argmax(upsampled)), upsampled.shape)
    return float(roff[idx_r]), float(coff[idx_c])


def subpixel_patch_shift_tgt_minus_ref(
    ref_patch: np.ndarray,
    tgt_patch: np.ndarray,
    valid_ground_mask: np.ndarray | None = None,
    upsample_factor: int = 20,
    max_shift_px: float = 55.0,
) -> tuple[float, float, float]:
    """Estimate `(dr, dc, snr)` where a ground feature at `(r, c)` in `ref` sits at `(r + dr, c + dc)` in `tgt`."""
    if ref_patch.shape != tgt_patch.shape:
        raise ValueError(f"patch shapes differ: {ref_patch.shape} vs {tgt_patch.shape}")
    h, w = ref_patch.shape
    mask = np.ones((h, w), dtype=bool) if valid_ground_mask is None else np.asarray(valid_ground_mask, dtype=bool)

    f_ref = _highpass_edges(ref_patch, mask)
    f_tgt = _highpass_edges(tgt_patch, mask)
    if np.all(f_ref == 0) or np.all(f_tgt == 0):
        return 0.0, 0.0, 0.0

    F_ref = np.fft.fft2(f_ref)
    F_tgt = np.fft.fft2(f_tgt)
    # Cross-power F_tgt * conj(F_ref) peaks directly at +(dr, dc) when tgt[r + dr, c + dc] == ref[r, c]
    prod = F_tgt * np.conj(F_ref)
    denom = np.maximum(np.abs(prod), 1e-12)
    cross_power = prod / denom

    cc = np.abs(np.fft.ifft2(cross_power))
    cc_shift = np.fft.fftshift(cc)
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    within = ((yy - cy) ** 2 + (xx - cx) ** 2) <= (max_shift_px ** 2)
    if not np.any(within):
        within[:] = True

    masked_cc = np.where(within, cc_shift, -1.0)
    pk_y, pk_x = np.unravel_index(int(np.argmax(masked_cc)), masked_cc.shape)
    peak_val = float(cc_shift[pk_y, pk_x])

    # SNR against background outside a 5x5 neighbourhood around the peak
    bg_mask = within & ((np.abs(yy - pk_y) > 2) | (np.abs(xx - pk_x) > 2))
    bg_vals = cc_shift[bg_mask]
    bg_std = float(np.std(bg_vals)) if bg_vals.size else 1e-6
    bg_mean = float(np.mean(bg_vals)) if bg_vals.size else 0.0
    snr = (peak_val - bg_mean) / max(bg_std, 1e-6)

    int_dr = float(pk_y - cy)
    int_dc = float(pk_x - cx)
    if upsample_factor > 1:
        dr, dc = _dft_upsample(cross_power, upsample_factor=upsample_factor, row_center=int_dr, col_center=int_dc)
    else:
        dr, dc = int_dr, int_dc
    return dr, dc, snr


def build_ground_mask(
    ref_rgbn_dn: np.ndarray,
    tgt_rgbn_dn: np.ndarray,
    gsd_m: float,
    cloud_mask: np.ndarray | None = None,
    calibration: dict[str, dict[str, float]] | None = None,
    ndvi_veg_threshold: float = 0.20,
    veg_buffer_m: float = 15.0,
    suppress_buildings: bool = False,
    sun_azimuth_deg: float = 215.0,
) -> np.ndarray:
    """Return bool `(H, W)` True only on flat, non-vegetated, cloud-free valid pixels.

    When `suppress_buildings=True`, bright roofs and cast building shadows (plus the
    building footprint immediately sunward of each shadow) are also excluded so
    tall urban roofs cannot bias ground-plane phase correlation.
    """
    valid = np.all(ref_rgbn_dn[:4] > 0, axis=0) & np.all(tgt_rgbn_dn[:4] > 0, axis=0)
    if cloud_mask is not None:
        valid &= ~cloud_mask.astype(bool)

    ref_rad = dn_to_radiance(ref_rgbn_dn[:4], calibration)
    tgt_rad = dn_to_radiance(tgt_rgbn_dn[:4], calibration)
    ndvi_ref = compute_radiance_ndvi(ref_rad[0], ref_rad[3], valid=valid)
    ndvi_tgt = compute_radiance_ndvi(tgt_rad[0], tgt_rad[3], valid=valid)

    veg = (ndvi_ref > ndvi_veg_threshold) | (ndvi_tgt > ndvi_veg_threshold)
    veg_buf_px = max(1, int(round(veg_buffer_m / gsd_m)))
    excluded = binary_dilate_disk(veg, veg_buf_px)

    if suppress_buildings and np.any(valid & ~excluded):
        vis_ref = (ref_rad[0] + ref_rad[1] + ref_rad[2]) / 3.0
        vis_tgt = (tgt_rad[0] + tgt_rad[1] + tgt_rad[2]) / 3.0
        vnir_ref = 0.5 * ref_rad[0] + 0.5 * ref_rad[3]
        vnir_tgt = 0.5 * tgt_rad[0] + 0.5 * tgt_rad[3]

        non_veg_vals = vis_ref[valid & ~excluded]
        bright_roof_thr = max(float(np.percentile(non_veg_vals, 88.0)), 52.0)
        bright_roof = (vis_ref > bright_roof_thr) | (vis_tgt > bright_roof_thr + 8.0)

        shadow_thr = min(float(np.percentile(vnir_ref[valid], 10.0)), 16.5)
        bldg_shadow = valid & ((vnir_ref < shadow_thr) | (vnir_tgt < shadow_thr))

        # Shift shadow mask sunward (toward the building casting it, ~4..22 m) + dilate bright roofs
        sun_rad = math.radians(float(sun_azimuth_deg) % 360.0)
        u_col = math.sin(sun_rad)
        u_row = -math.cos(sun_rad)
        h_s, w_s = valid.shape
        ys, xs = np.nonzero(bldg_shadow)
        caster = bldg_shadow.copy()
        for d_m in (6.0, 12.0, 18.0):
            dr = int(round((d_m / gsd_m) * u_row))
            dc = int(round((d_m / gsd_m) * u_col))
            ny, nx = ys + dr, xs + dc
            ok = (ny >= 0) & (ny < h_s) & (nx >= 0) & (nx < w_s)
            caster[ny[ok], nx[ok]] = True

        roof_buf_px = max(1, int(round(6.0 / gsd_m)))
        excluded |= binary_dilate_disk(bright_roof | caster, roof_buf_px)

    return valid & ~excluded


@dataclass
class TiePointShift:
    easting_m: float
    northing_m: float
    dE_tgt_minus_ref_m: float
    dN_tgt_minus_ref_m: float
    dr_px: float
    dc_px: float
    snr: float
    valid_fraction: float


def _consensus_translation(
    pts: np.ndarray,
    weights: np.ndarray,
    inlier_threshold_m: float,
) -> tuple[float, float, np.ndarray]:
    """Deterministic 1-point consensus (exhaustive 2D RANSAC) + one weighted-mean refinement.

    Returns `(dE, dN, inlier_mask)` for an `(n, 2)` array of measured `(dE, dN)` shifts.
    """
    dists_matrix = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    inliers_matrix = dists_matrix <= float(inlier_threshold_m)
    scores = inliers_matrix @ weights
    best_idx = int(np.argmax(scores))
    inlier_mask = inliers_matrix[best_idx]

    if int(np.count_nonzero(inlier_mask)) < 3:
        # Fallback to coordinate-wise median + tight inlier radius around median
        med = np.median(pts, axis=0)
        d_med = np.linalg.norm(pts - med, axis=1)
        inlier_mask = d_med <= float(inlier_threshold_m)
        if not np.any(inlier_mask):
            best_one = int(np.argmax(weights))
            inlier_mask = np.zeros(len(pts), dtype=bool)
            inlier_mask[best_one] = True

    inlier_pts = pts[inlier_mask]
    inlier_w = weights[inlier_mask]
    dE_fit = float(np.average(inlier_pts[:, 0], weights=inlier_w))
    dN_fit = float(np.average(inlier_pts[:, 1], weights=inlier_w))

    # Refine inliers once around weighted mean
    res_all = np.linalg.norm(pts - np.array([dE_fit, dN_fit]), axis=1)
    refined = res_all <= float(inlier_threshold_m)
    if int(np.count_nonzero(refined)) >= 3:
        inlier_mask = refined
        inlier_pts = pts[inlier_mask]
        inlier_w = weights[inlier_mask]
        dE_fit = float(np.average(inlier_pts[:, 0], weights=inlier_w))
        dN_fit = float(np.average(inlier_pts[:, 1], weights=inlier_w))
    return dE_fit, dN_fit, inlier_mask


def affine_trend_check(
    eastings_m: np.ndarray,
    northings_m: np.ndarray,
    shifts_m: np.ndarray,
    weights: np.ndarray | None = None,
) -> dict[str, object] | None:
    """Fit `shift = a + b*(E - E0) + c*(N - N0)` per axis and compare with a pure translation.

    A pure translation is adequate when the slopes are tiny (cm per km) and the affine model
    barely reduces the residual scatter. Large slopes or a large reduction mean the L1G
    misregistration varies across the AOI (rotation / scale / terrain-dependent error).
    """
    n = len(shifts_m)
    if n < 6:
        return None
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=np.float64)
    e0, n0 = float(np.mean(eastings_m)), float(np.mean(northings_m))
    x_km = (np.asarray(eastings_m) - e0) / 1000.0
    y_km = (np.asarray(northings_m) - n0) / 1000.0
    design = np.column_stack([np.ones(n), x_km, y_km])
    sw = np.sqrt(w)[:, None]
    coefs = []
    affine_res = np.zeros_like(shifts_m)
    for axis in range(2):
        c, *_ = np.linalg.lstsq(design * sw, shifts_m[:, axis] * sw[:, 0], rcond=None)
        coefs.append(c)
        affine_res[:, axis] = shifts_m[:, axis] - design @ c
    trans_res = shifts_m - np.average(shifts_m, axis=0, weights=w)
    rms_trans = float(np.sqrt(np.mean(np.sum(trans_res ** 2, axis=1))))
    rms_aff = float(np.sqrt(np.mean(np.sum(affine_res ** 2, axis=1))))
    extent_km = float(max(np.ptp(x_km), np.ptp(y_km)))
    max_slope = float(max(abs(coefs[0][1]), abs(coefs[0][2]), abs(coefs[1][1]), abs(coefs[1][2])))
    return {
        "n_points": int(n),
        "dE_slope_m_per_km": {"vs_easting": round(float(coefs[0][1]), 4), "vs_northing": round(float(coefs[0][2]), 4)},
        "dN_slope_m_per_km": {"vs_easting": round(float(coefs[1][1]), 4), "vs_northing": round(float(coefs[1][2]), 4)},
        "scatter_translation_m": round(rms_trans, 4),
        "scatter_affine_m": round(rms_aff, 4),
        "point_extent_km": round(extent_km, 3),
        "max_shift_variation_across_extent_m": round(max_slope * extent_km, 4),
    }


def fit_robust_ground_shift(
    tie_points: Sequence[TiePointShift],
    inlier_threshold_m: float = 1.80,
    min_snr: float = 8.0,
) -> dict[str, object]:
    """Fit a RANSAC / trimmed-median ground translation `(dE_m, dN_m)` across candidate patches.

    Reported diagnostics (none of these is an independent accuracy measure on its own):
    * `initial_offset_m`   — RMS magnitude of the measured inlier shifts = size of the raw L1G misregistration.
    * `inlier_scatter_m`   — RMS of inliers around their own weighted mean (precision / internal agreement;
                             small by construction because inliers are selected within `inlier_threshold_m`).
    * `holdout_*`          — leave-one-out: each usable tie point is predicted by a consensus fit on all the
                             OTHER tie points; `holdout_rmse_m` is the RMS of those predictions for points
                             accepted by their own hold-out fit, `holdout_median_abs_m` covers all usable points.
    * `affine_trend`       — whether residuals vary with easting / northing (pure translation adequacy).
    The real registration accuracy is measured independently on the exported cutouts by Script 03
    (`registration_validation_east.json`).
    """
    usable = [tp for tp in tie_points if tp.snr >= min_snr and math.isfinite(tp.dE_tgt_minus_ref_m)]
    if not usable:
        raise ValueError(
            f"0 of {len(tie_points)} ground patches met SNR >= {min_snr}; cannot co-register scenes"
        )

    pts = np.array([[tp.dE_tgt_minus_ref_m, tp.dN_tgt_minus_ref_m] for tp in usable], dtype=np.float64)
    weights = np.array([tp.snr for tp in usable], dtype=np.float64)
    eastings = np.array([tp.easting_m for tp in usable], dtype=np.float64)
    northings = np.array([tp.northing_m for tp in usable], dtype=np.float64)

    dE_fit, dN_fit, inlier_mask = _consensus_translation(pts, weights, inlier_threshold_m)
    inlier_pts = pts[inlier_mask]

    initial_offset_m = float(np.sqrt(np.mean(np.sum(inlier_pts ** 2, axis=1))))
    post_residuals = inlier_pts - np.array([dE_fit, dN_fit])
    inlier_scatter_m = float(np.sqrt(np.mean(np.sum(post_residuals ** 2, axis=1))))

    # Leave-one-out hold-out residuals (each point predicted WITHOUT itself)
    holdout_res: list[float] = []
    holdout_accepted: list[float] = []
    if len(usable) >= 4:
        for i in range(len(usable)):
            keep = np.ones(len(usable), dtype=bool)
            keep[i] = False
            dE_i, dN_i, _ = _consensus_translation(pts[keep], weights[keep], inlier_threshold_m)
            r = float(math.hypot(pts[i, 0] - dE_i, pts[i, 1] - dN_i))
            holdout_res.append(r)
            if r <= float(inlier_threshold_m):
                holdout_accepted.append(r)

    affine = affine_trend_check(
        eastings[inlier_mask], northings[inlier_mask], inlier_pts, weights[inlier_mask]
    )

    n_inl = int(np.count_nonzero(inlier_mask))
    return {
        "n_candidates_total": len(tie_points),
        "n_usable_snr": len(usable),
        "n_inliers": n_inl,
        "shift_tgt_minus_ref_m": {
            "dE_m": round(dE_fit, 4),
            "dN_m": round(dN_fit, 4),
            "magnitude_m": round(math.hypot(dE_fit, dN_fit), 4),
        },
        # Apply this translation to raw 2022 src_transform so 2022 ground aligns with 2021 ground:
        "src_transform_correction_m": {
            "translate_E_m": round(-dE_fit, 4),
            "translate_N_m": round(-dN_fit, 4),
        },
        "initial_offset_m": round(initial_offset_m, 4),
        "inlier_scatter_m": round(inlier_scatter_m, 4),
        "holdout_rmse_m": (
            round(float(np.sqrt(np.mean(np.square(holdout_accepted)))), 4) if holdout_accepted else None
        ),
        "holdout_median_abs_m": round(float(np.median(holdout_res)), 4) if holdout_res else None,
        "holdout_n_accepted": len(holdout_accepted),
        "holdout_n_tested": len(holdout_res),
        "affine_trend": affine,
        "inlier_threshold_m": float(inlier_threshold_m),
        "model": "uniform_translation",
    }


def coregister_arrays(
    ref_rgbn_dn: np.ndarray,
    tgt_rgbn_dn: np.ndarray,
    gsd_m: float,
    origin_easting_m: float = 0.0,
    origin_northing_m: float = 0.0,
    cloud_mask: np.ndarray | None = None,
    calibration: dict[str, dict[str, float]] | None = None,
    patch_size_px: int = 256,
    patch_stride_px: int = 256,
    upsample_factor: int = 20,
    min_valid_fraction: float = 0.35,
    ndvi_veg_threshold: float = 0.20,
    veg_buffer_m: float = 15.0,
    max_shift_m: float = 30.0,
    ransac_residual_m: float = 1.50,
    candidate_centers_rc: Sequence[tuple[int, int]] | None = None,
) -> tuple[dict[str, object], list[TiePointShift]]:
    """Run full ground-only sub-pixel co-registration on two aligned RGBN arrays (unit-testable)."""
    ground_mask = build_ground_mask(
        ref_rgbn_dn,
        tgt_rgbn_dn,
        gsd_m=gsd_m,
        cloud_mask=cloud_mask,
        calibration=calibration,
        ndvi_veg_threshold=ndvi_veg_threshold,
        veg_buffer_m=veg_buffer_m,
    )
    _, h, w = ref_rgbn_dn.shape
    half = patch_size_px // 2

    if candidate_centers_rc is None:
        rs = list(range(half, h - half + 1, patch_stride_px))
        cs = list(range(half, w - half + 1, patch_stride_px))
        if not rs and h >= patch_size_px:
            rs = [h // 2]
        if not cs and w >= patch_size_px:
            cs = [w // 2]
        centers = [(r, c) for r in rs for c in cs]
    else:
        centers = [
            (int(r), int(c))
            for r, c in candidate_centers_rc
            if half <= int(r) <= h - half and half <= int(c) <= w - half
        ]

    # Luminance from Red + Green bands
    lum_ref = 0.5 * ref_rgbn_dn[0].astype(np.float32) + 0.5 * ref_rgbn_dn[1].astype(np.float32)
    lum_tgt = 0.5 * tgt_rgbn_dn[0].astype(np.float32) + 0.5 * tgt_rgbn_dn[1].astype(np.float32)

    max_shift_px = max(4.0, float(max_shift_m) / float(gsd_m))
    ties: list[TiePointShift] = []

    for r_c, c_c in centers:
        r0, r1 = r_c - half, r_c - half + patch_size_px
        c0, c1 = c_c - half, c_c - half + patch_size_px
        g_sub = ground_mask[r0:r1, c0:c1]
        v_frac = float(np.mean(g_sub))
        if v_frac < min_valid_fraction:
            continue
        dr, dc, snr = subpixel_patch_shift_tgt_minus_ref(
            lum_ref[r0:r1, c0:c1],
            lum_tgt[r0:r1, c0:c1],
            valid_ground_mask=g_sub,
            upsample_factor=upsample_factor,
            max_shift_px=max_shift_px,
        )
        dE = dc * gsd_m
        dN = -dr * gsd_m  # north-up: +row is South (-Northing)
        ties.append(
            TiePointShift(
                easting_m=origin_easting_m + c_c * gsd_m,
                northing_m=origin_northing_m - r_c * gsd_m,
                dE_tgt_minus_ref_m=dE,
                dN_tgt_minus_ref_m=dN,
                dr_px=dr,
                dc_px=dc,
                snr=snr,
                valid_fraction=v_frac,
            )
        )

    fit = fit_robust_ground_shift(ties, inlier_threshold_m=ransac_residual_m)
    fit["native_gsd_m"] = float(gsd_m)
    fit["shift_tgt_minus_ref_px"] = {
        "dr_px": round(-fit["shift_tgt_minus_ref_m"]["dN_m"] / gsd_m, 4),
        "dc_px": round(fit["shift_tgt_minus_ref_m"]["dE_m"] / gsd_m, 4),
    }
    return fit, ties


def summarize_residual_shifts(
    residuals_m: np.ndarray,
    eastings_m: np.ndarray,
    northings_m: np.ndarray,
    gsd_m: float,
    outlier_floor_m: float = 1.0,
) -> dict[str, object]:
    """Summarize remaining `(dE, dN)` shifts measured on already co-registered imagery.

    Points farther than `max(outlier_floor_m, 3 * 1.4826 * MAD)` from the median are reported as
    outliers (e.g. residual building parallax, construction, or a mis-correlated patch) and excluded
    from `rmse_robust_m`; `rmse_all_m` keeps every measured patch.
    """
    res = np.asarray(residuals_m, dtype=np.float64).reshape(-1, 2)
    n = len(res)
    if n == 0:
        return {"n_measured": 0}
    mag = np.hypot(res[:, 0], res[:, 1])
    med = np.median(res, axis=0)
    dist_med = np.hypot(res[:, 0] - med[0], res[:, 1] - med[1])
    mad = float(np.median(np.abs(dist_med - np.median(dist_med))))
    cut = max(float(outlier_floor_m), 3.0 * 1.4826 * mad + float(np.median(dist_med)))
    keep = dist_med <= cut
    mag_k = mag[keep]
    out = {
        "n_measured": int(n),
        "n_outliers": int(n - np.count_nonzero(keep)),
        "outlier_cut_m": round(cut, 4),
        "median_dE_m": round(float(med[0]), 4),
        "median_dN_m": round(float(med[1]), 4),
        "median_magnitude_m": round(float(np.median(mag)), 4),
        "rmse_all_m": round(float(np.sqrt(np.mean(mag ** 2))), 4),
        "rmse_robust_m": round(float(np.sqrt(np.mean(mag_k ** 2))), 4) if mag_k.size else None,
        "p90_magnitude_m": round(float(np.percentile(mag, 90.0)), 4),
        "rmse_robust_px": round(float(np.sqrt(np.mean(mag_k ** 2))) / float(gsd_m), 4) if mag_k.size else None,
        "gsd_m": float(gsd_m),
    }
    out["affine_trend"] = affine_trend_check(
        np.asarray(eastings_m)[keep], np.asarray(northings_m)[keep], res[keep]
    )
    return out


def validate_registration_on_cutouts(
    ref_path: Path,
    tgt_path: Path,
    cloudmask_path: Path | None = None,
    exclude_centers_en: Sequence[tuple[float, float]] = (),
    exclude_half_size_m: float = 70.4,
    patch_px: int = 256,
    grid_spacing_m: float = 200.0,
    max_patches: int = 240,
    calibration: dict[str, dict[str, float]] | None = None,
    ndvi_veg_threshold: float = 0.20,
    veg_buffer_m: float = 6.0,
    sun_azimuth_deg: float = 215.0,
    min_valid_fraction: float = 0.10,
    min_snr: float = 8.0,
    max_shift_px: float = 10.0,
    upsample_factor: int = 20,
) -> dict[str, object]:
    """Independent registration accuracy check on the exported (already co-registered) cutouts.

    Flat-ground patches on a dense regular grid across the whole AOI are re-correlated between
    `ref_path` and `tgt_path` (identical grids). Patches overlapping any tie-point window used in
    the Script 02 fit (`exclude_centers_en` with half-size `exclude_half_size_m`) are skipped, so the
    residual shift is measured strictly on ground the fit never saw. A fast coarse overview pre-screen
    skips nodata corners and pure agricultural/forest cells before reading full-resolution windows.
    """
    import rasterio
    from rasterio.windows import Window

    excl = np.asarray(list(exclude_centers_en), dtype=np.float64).reshape(-1, 2)
    points: list[dict[str, float]] = []
    n_candidates = n_skipped_overlap = n_skipped_mask = n_low_snr = 0

    with rasterio.open(ref_path) as sr, rasterio.open(tgt_path) as st:
        if (sr.transform, sr.width, sr.height) != (st.transform, st.width, st.height):
            raise ValueError("reference and target cutouts must share an identical grid")
        gsd = float(sr.transform.a)
        half_val_m = 0.5 * patch_px * gsd
        step_px = max(patch_px // 2, int(round(grid_spacing_m / gsd)))
        scm = rasterio.open(cloudmask_path) if cloudmask_path and Path(cloudmask_path).exists() else None
        try:
            # Fast overview pre-screen on large rasters (> 2048 px) using the exact same two-date
            # `build_ground_mask(..., suppress_buildings=True)` so crop-rotation fields and bright roof
            # complexes are filtered out before ranking flat road/intersection windows!
            decim = 8 if min(sr.height, sr.width) >= 2048 else 1
            ov_valid = None
            ov_ground = None
            ov_grad = None
            if decim > 1:
                oh, ow = max(1, sr.height // decim), max(1, sr.width // decim)
                ov_ref = sr.read([1, 2, 3, 4], out_shape=(4, oh, ow))
                ov_tgt = st.read([1, 2, 3, 4], out_shape=(4, oh, ow))
                ov_cm = scm.read(1, out_shape=(oh, ow)) if scm is not None else None
                ov_valid = np.all(ov_ref > 0, axis=0) & np.all(ov_tgt > 0, axis=0)
                ov_ground = build_ground_mask(
                    ov_ref,
                    ov_tgt,
                    gsd_m=gsd * decim,
                    cloud_mask=ov_cm,
                    calibration=calibration,
                    ndvi_veg_threshold=ndvi_veg_threshold,
                    veg_buffer_m=veg_buffer_m,
                    suppress_buildings=True,
                    sun_azimuth_deg=sun_azimuth_deg,
                )
                ov_lum = 0.5 * ov_ref[0].astype(np.float32) + 0.5 * ov_ref[1].astype(np.float32)
                p_ov = np.pad(ov_lum, 1, mode="edge")
                ov_grad = np.hypot(0.5 * (p_ov[1:-1, 2:] - p_ov[1:-1, :-2]), 0.5 * (p_ov[2:, 1:-1] - p_ov[:-2, 1:-1]))
                ov_grad[~ov_ground] = 0.0

            shortlist: list[tuple[float, int, int, float, float]] = []
            for r0 in range(0, sr.height - patch_px + 1, step_px):
                for c0 in range(0, sr.width - patch_px + 1, step_px):
                    n_candidates += 1
                    e_c, n_c = sr.xy(r0 + patch_px // 2, c0 + patch_px // 2)
                    if excl.size:
                        cheb = np.maximum(np.abs(excl[:, 0] - e_c), np.abs(excl[:, 1] - n_c))
                        if np.any(cheb < (exclude_half_size_m + half_val_m)):
                            n_skipped_overlap += 1
                            continue
                    if decim > 1 and ov_valid is not None and ov_ground is not None and ov_grad is not None:
                        or0, or1 = r0 // decim, max(r0 // decim + 1, (r0 + patch_px) // decim)
                        oc0, oc1 = c0 // decim, max(c0 // decim + 1, (c0 + patch_px) // decim)
                        if float(np.mean(ov_valid[or0:or1, oc0:oc1])) < 0.90:
                            n_skipped_mask += 1
                            continue
                        if float(np.mean(ov_ground[or0:or1, oc0:oc1])) < 0.75 * min_valid_fraction:
                            n_skipped_mask += 1
                            continue
                        score = float(np.mean(ov_grad[or0:or1, oc0:oc1]))
                    else:
                        score = 1.0
                    shortlist.append((score, r0, c0, float(e_c), float(n_c)))

            # Spatially stratified selection across 4x4 AOI tiles so validation covers the entire AOI
            if len(shortlist) > max_patches and decim > 1:
                shortlist.sort(key=lambda x: -x[0])
                buckets: dict[tuple[int, int], list[tuple[float, int, int, float, float]]] = {}
                for item in shortlist:
                    br = min(3, int(4 * item[1] / max(sr.height, 1)))
                    bc = min(3, int(4 * item[2] / max(sr.width, 1)))
                    buckets.setdefault((br, bc), []).append(item)
                per_bucket = max(1, max_patches // max(len(buckets), 1))
                picked: list[tuple[float, int, int, float, float]] = []
                overflow: list[tuple[float, int, int, float, float]] = []
                for b_items in buckets.values():
                    picked.extend(b_items[:per_bucket])
                    overflow.extend(b_items[per_bucket:])
                overflow.sort(key=lambda x: -x[0])
                picked.extend(overflow[: max(0, max_patches - len(picked))])
                shortlist = picked

            for _, r0, c0, e_c, n_c in shortlist:
                win = Window(c0, r0, patch_px, patch_px)
                ref_win = sr.read([1, 2, 3, 4], window=win)
                if float(np.mean(np.all(ref_win > 0, axis=0))) < 0.9:
                    n_skipped_mask += 1
                    continue
                tgt_win = st.read([1, 2, 3, 4], window=win)
                cm_win = scm.read(1, window=win) if scm is not None else None
                g = build_ground_mask(
                    ref_win,
                    tgt_win,
                    gsd_m=gsd,
                    cloud_mask=cm_win,
                    calibration=calibration,
                    ndvi_veg_threshold=ndvi_veg_threshold,
                    veg_buffer_m=veg_buffer_m,
                    suppress_buildings=True,
                    sun_azimuth_deg=sun_azimuth_deg,
                )
                v_frac = float(np.mean(g))
                if v_frac < min_valid_fraction:
                    n_skipped_mask += 1
                    continue
                lum_r = 0.5 * ref_win[0].astype(np.float32) + 0.5 * ref_win[1].astype(np.float32)
                lum_t = 0.5 * tgt_win[0].astype(np.float32) + 0.5 * tgt_win[1].astype(np.float32)
                dr, dc, snr = subpixel_patch_shift_tgt_minus_ref(
                    lum_r, lum_t, valid_ground_mask=g, upsample_factor=upsample_factor, max_shift_px=max_shift_px
                )
                if snr < min_snr:
                    n_low_snr += 1
                    continue
                points.append(
                    {
                        "easting_m": e_c,
                        "northing_m": n_c,
                        "dE_residual_m": float(dc * gsd),
                        "dN_residual_m": float(-dr * gsd),
                        "snr": float(snr),
                        "valid_fraction": v_frac,
                    }
                )
        finally:
            if scm is not None:
                scm.close()

    res = np.array([[p["dE_residual_m"], p["dN_residual_m"]] for p in points], dtype=np.float64).reshape(-1, 2)
    es = np.array([p["easting_m"] for p in points], dtype=np.float64)
    ns = np.array([p["northing_m"] for p in points], dtype=np.float64)
    summary = summarize_residual_shifts(res, es, ns, gsd_m=gsd)
    summary.update(
        {
            "method": "independent_holdout_patches_on_exported_cutouts",
            "reference": Path(ref_path).name,
            "target": Path(tgt_path).name,
            "patch_px": int(patch_px),
            "grid_spacing_m": float(grid_spacing_m),
            "n_grid_candidates": n_candidates,
            "n_skipped_overlap_with_fit": n_skipped_overlap,
            "n_skipped_mask_or_nodata": n_skipped_mask,
            "n_low_snr": n_low_snr,
            "min_snr": float(min_snr),
        }
    )
    return {"summary": summary, "points": points}


# ---------------------------------------------------------------------------
# Geospatial Windowed I/O Pipeline (lazy rasterio / geopandas / osmnx)
# ---------------------------------------------------------------------------
def load_config(path: Path) -> dict:
    import yaml

    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _snapped_grid(bounds: tuple[float, float, float, float], res: float):
    from rasterio.transform import from_origin

    left, bottom, right, top = bounds
    left = math.floor(left / res) * res
    top = math.ceil(top / res) * res
    width = int(math.ceil((right - left) / res))
    height = int(math.ceil((top - bottom) / res))
    return from_origin(left, top, res, res), width, height


def _warp_kompsat_stack_to_grid(band_files: dict[str, str], dst_transform, dst_width: int, dst_height: int) -> np.ndarray:
    """Warp 4 single-band KOMPSAT-3A GeoTIFFs (R, G, B, NIR) onto a target UTM grid."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import reproject

    out = np.zeros((4, dst_height, dst_width), dtype=np.uint16)
    for idx, key in enumerate(("R", "G", "B", "NIR")):
        if key not in band_files:
            raise KeyError(f"missing band '{key}' in {band_files}")
        with rasterio.open(band_files[key]) as src:
            reproject(
                source=rasterio.band(src, 1),
                destination=out[idx],
                src_transform=src.transform,
                src_crs=src.crs or TARGET_CRS,
                src_nodata=0,
                dst_transform=dst_transform,
                dst_crs=TARGET_CRS,
                dst_nodata=0,
                resampling=Resampling.bilinear,
            )
    return out


def _query_road_intersections_utm35(aoi_poly, vectors_dir: Path, use_osm: bool = True) -> list[tuple[float, float]]:
    """Collect flat road intersection (E, N) points inside `aoi_poly` if available."""
    pts: list[tuple[float, float]] = []
    roads_geojson = vectors_dir / "osm_roads_east.geojson"
    if roads_geojson.exists():
        try:
            import geopandas as gpd

            gdf = gpd.read_file(roads_geojson).to_crs(TARGET_CRS)
            gdf = gdf[gdf.intersects(aoi_poly)]
            for geom in gdf.geometry:
                c = geom.representative_point()
                pts.append((float(c.x), float(c.y)))
            if pts:
                LOG.info("loaded %d candidate ground points from %s", len(pts), roads_geojson.name)
                return pts
        except Exception as exc:
            LOG.warning("could not read %s: %s", roads_geojson.name, exc)

    if not use_osm:
        return pts

    try:
        import geopandas as gpd
        import osmnx as ox

        aoi_wgs = gpd.GeoSeries([aoi_poly], crs=TARGET_CRS).to_crs("EPSG:4326").iloc[0]
        G = ox.graph_from_polygon(aoi_wgs, network_type="drive", simplify=True)
        nodes = ox.graph_to_gdfs(G, nodes=True, edges=False)
        # Keep true intersections (street_count >= 3)
        if "street_count" in nodes.columns:
            nodes = nodes[nodes["street_count"] >= 3]
        nodes_utm = nodes.to_crs(TARGET_CRS)
        nodes_utm = nodes_utm[nodes_utm.within(aoi_poly)]
        pts = [(float(geom.x), float(geom.y)) for geom in nodes_utm.geometry]
        LOG.info("queried %d OSM road intersections in East AOI", len(pts))
    except Exception as exc:
        LOG.info("OSM query unavailable (%s); using flat low-NDVI paved patch grid", exc)
    return pts


def _write_cloudmask_tif(path: Path, mask: np.ndarray, transform, crs: str, stats: dict) -> None:
    import rasterio

    profile = {
        "driver": "GTiff",
        "dtype": "uint8",
        "count": 1,
        "width": mask.shape[1],
        "height": mask.shape[0],
        "crs": crs,
        "transform": transform,
        "compress": "deflate",
    }
    if mask.shape[1] >= 256 and mask.shape[0] >= 256:
        profile.update(tiled=True, blockxsize=256, blockysize=256)
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(mask.astype(np.uint8), 1)
        dst.set_band_description(1, "cloud_shadow_mask_1_exclude_0_clear")
        dst.update_tags(**{k: json.dumps(v) if not isinstance(v, str) else v for k, v in stats.items()})


def _discover_east_pair(raw_dir: Path, proc_dir: Path, cfg: dict) -> tuple[dict, dict]:
    """Load East 2021 & 2022 band paths and angles from Script 01 summary (or direct discovery)."""
    summary_path = proc_dir / "scene_parallax_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        scenes = summary.get("scenes", {})
        if "kompsat_east_20210729" in scenes and "kompsat_east_20220719" in scenes:
            return scenes["kompsat_east_20210729"], scenes["kompsat_east_20220719"]

    # Fallback: import Script 01 discovery directly
    import importlib.util

    s01_path = Path(__file__).resolve().parent / "01_parse_metadata_and_overlap.py"
    spec = importlib.util.spec_from_file_location("_s01_helper", s01_path)
    s01 = importlib.util.module_from_spec(spec)
    import sys

    sys.modules["_s01_helper"] = s01
    spec.loader.exec_module(s01)
    records, _ = s01.discover_scenes(raw_dir, cfg)
    summary = s01.build_parallax_summary(records, cfg)
    scenes = summary.get("scenes", {})
    if "kompsat_east_20210729" not in scenes or "kompsat_east_20220719" not in scenes:
        raise FileNotFoundError(
            "Could not find both kompsat_east_20210729 and kompsat_east_20220719 in data/raw/."
        )
    return scenes["kompsat_east_20210729"], scenes["kompsat_east_20220719"]


def run(args: argparse.Namespace, cfg: dict) -> dict[str, Path]:
    import geopandas as gpd

    raw_dir = Path(args.raw_dir) if args.raw_dir else REPO_ROOT / cfg.get("paths", {}).get("raw", "data/raw")
    proc_dir = Path(args.processed_dir) if args.processed_dir else REPO_ROOT / cfg.get("paths", {}).get("processed", "data/processed")
    vec_dir = Path(args.vectors_dir) if args.vectors_dir else REPO_ROOT / cfg.get("paths", {}).get("vectors", "data/vectors")

    aoi_cfg = cfg.get("aoi") or {}
    east_aoi_path = (
        Path(args.east_aoi)
        if args.east_aoi
        else (REPO_ROOT / aoi_cfg["east_overlap"] if not args.vectors_dir and "east_overlap" in aoi_cfg else vec_dir / "east_overlap_aoi.geojson")
    )
    if not east_aoi_path.exists():
        raise FileNotFoundError(f"{east_aoi_path} not found — run 01_parse_metadata_and_overlap.py first.")

    report_path = proc_dir / "coregistration_east.json"
    raw_mask_path = proc_dir / "kompsat_east_20220719_raw_cloudmask.tif"
    if report_path.exists() and raw_mask_path.exists() and not args.overwrite:
        LOG.info("skip existing %s and %s (use --overwrite)", report_path.name, raw_mask_path.name)
        return {}

    ref_info, tgt_info = _discover_east_pair(raw_dir, proc_dir, cfg)
    aoi_gdf = gpd.read_file(east_aoi_path).to_crs(TARGET_CRS)
    aoi_poly = aoi_gdf.geometry.union_all() if hasattr(aoi_gdf.geometry, "union_all") else aoi_gdf.geometry.unary_union
    bounds = tuple(float(v) for v in aoi_poly.bounds)

    role1_cfg = cfg.get("role1") or {}
    cm_cfg = role1_cfg.get("cloud_mask") or {}
    cr_cfg = role1_cfg.get("coregistration") or {}

    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import Affine, from_origin
    from rasterio.warp import reproject

    coarse_gsd = float(args.cloud_gsd_m)
    c_transform, c_w, c_h = _snapped_grid(bounds, coarse_gsd)
    LOG.info("reading East 2021 & raw 2022 on %.2f m grid (%dx%d px) for Stage 1 coarse alignment", coarse_gsd, c_w, c_h)

    ref_coarse = _warp_kompsat_stack_to_grid(ref_info["band_files"], c_transform, c_w, c_h)
    tgt_coarse_raw = _warp_kompsat_stack_to_grid(tgt_info["band_files"], c_transform, c_w, c_h)

    sun_el_22 = float(tgt_info.get("sun_elevation_deg") or 63.2)
    sun_az_22 = float(tgt_info.get("sun_azimuth_deg") or 220.0)
    cal_22 = tgt_info.get("radiance_calibration") or DEFAULT_KOMPSAT_RADIANCE
    cm_buffer_m = float(cm_cfg.get("buffer_m", 20.0))
    cm_min_area_m2 = float(cm_cfg.get("min_area_m2", 250.0))
    cm_height_range = tuple(cm_cfg.get("cloud_height_range_m", [300.0, 4000.0]))

    native_gsd = 0.55
    patch_px = int(cr_cfg.get("patch_size_px", 256))
    stride_px = int(cr_cfg.get("patch_stride_px", 512))
    upsample = int(cr_cfg.get("upsample_factor", 20))
    min_vfrac = float(cr_cfg.get("min_valid_fraction", 0.35))
    ndvi_thr = float(cr_cfg.get("ndvi_veg_threshold", 0.20))
    veg_buf_m = float(cr_cfg.get("veg_buffer_m", 15.0))
    max_shift_m = float(cr_cfg.get("max_shift_m", 30.0))
    ransac_m = float(cr_cfg.get("ransac_residual_m", 1.50))

    # ------------------------------------------------------------------
    # 1. Stage 1 (Coarse 2.20 m): estimate bulk ~20-25 m L1G offset FIRST
    #    without any unaligned 2022-vs-2021 temporal cloud mask; thick cloud
    #    patches are naturally rejected by deterministic RANSAC across windows.
    # ------------------------------------------------------------------
    coarse_nonveg_raw = build_ground_mask(
        ref_coarse,
        tgt_coarse_raw,
        gsd_m=coarse_gsd,
        cloud_mask=None,
        calibration=cal_22,
        ndvi_veg_threshold=ndvi_thr,
        veg_buffer_m=10.0,
        suppress_buildings=False,
    )
    lum_c_ref = 0.5 * ref_coarse[0].astype(np.float32) + 0.5 * ref_coarse[1].astype(np.float32)
    lum_c_tgt_raw = 0.5 * tgt_coarse_raw[0].astype(np.float32) + 0.5 * tgt_coarse_raw[1].astype(np.float32)
    p_c = np.pad(lum_c_ref, 1, mode="edge")
    grad_c_raw = np.hypot(0.5 * (p_c[1:-1, 2:] - p_c[1:-1, :-2]), 0.5 * (p_c[2:, 1:-1] - p_c[:-2, 1:-1]))
    grad_c_raw[~coarse_nonveg_raw] = 0.0

    c_win = min(256, c_h, c_w)
    c_half = c_win // 2
    c_stride = max(32, c_win // 2)
    coarse_ties: list[TiePointShift] = []
    if c_win >= 32:
        rs_c = list(range(c_half, c_h - c_half + 1, c_stride)) or [c_h // 2]
        cs_c = list(range(c_half, c_w - c_half + 1, c_stride)) or [c_w // 2]
        scored_c = []
        for rc in rs_c:
            for cc in cs_c:
                sub_m = coarse_nonveg_raw[rc - c_half : rc - c_half + c_win, cc - c_half : cc - c_half + c_win]
                if float(np.mean(sub_m)) >= 0.30:
                    sc = float(np.mean(grad_c_raw[rc - c_half : rc - c_half + c_win, cc - c_half : cc - c_half + c_win]))
                    scored_c.append((sc, rc, cc))
        scored_c.sort(key=lambda x: -x[0])
        for _, rc, cc in scored_c[:60]:
            r0, r1 = rc - c_half, rc - c_half + c_win
            c0, c1 = cc - c_half, cc - c_half + c_win
            sub_m = coarse_nonveg_raw[r0:r1, c0:c1]
            dr_c, dc_c, snr_c = subpixel_patch_shift_tgt_minus_ref(
                lum_c_ref[r0:r1, c0:c1],
                lum_c_tgt_raw[r0:r1, c0:c1],
                valid_ground_mask=sub_m,
                upsample_factor=10,
                max_shift_px=max(8.0, max_shift_m / coarse_gsd),
            )
            coarse_ties.append(
                TiePointShift(
                    easting_m=c_transform.c + cc * coarse_gsd,
                    northing_m=c_transform.f - rc * coarse_gsd,
                    dE_tgt_minus_ref_m=dc_c * coarse_gsd,
                    dN_tgt_minus_ref_m=-dr_c * coarse_gsd,
                    dr_px=dr_c,
                    dc_px=dc_c,
                    snr=snr_c,
                    valid_fraction=float(np.mean(sub_m)),
                )
            )

    coarse_dE, coarse_dN = 0.0, 0.0
    stage1_ok = False
    if coarse_ties:
        try:
            c_fit = fit_robust_ground_shift(coarse_ties, inlier_threshold_m=5.0, min_snr=6.5)
            coarse_dE = float(c_fit["shift_tgt_minus_ref_m"]["dE_m"])
            coarse_dN = float(c_fit["shift_tgt_minus_ref_m"]["dN_m"])
            stage1_ok = True
            LOG.info(
                "stage 1 coarse L1G offset: dE=%+.2f m, dN=%+.2f m (%d/%d inliers)",
                coarse_dE,
                coarse_dN,
                c_fit["n_inliers"],
                len(coarse_ties),
            )
        except ValueError:
            LOG.warning("stage 1 coarse registration had low SNR; proceeding with (0, 0) prior")

    # Warp 2022 coarse stack onto the 2021 reference grid using Stage 1 coarse shift
    # so clouds & shadows are already aligned in 2021 coordinates when screening Stage 2 windows!
    tgt_coarse_stage1 = _warp_kompsat_stack_to_grid(
        tgt_info["band_files"],
        Affine.translation(coarse_dE, coarse_dN) @ c_transform,
        c_w,
        c_h,
    )
    cloud_mask_stage1, _ = detect_cloud_and_shadow_mask(
        tgt_coarse_stage1,
        gsd_m=coarse_gsd,
        sun_elevation_deg=sun_el_22,
        sun_azimuth_deg=sun_az_22,
        ref_rgbn_dn=ref_coarse,
        calibration=cal_22,
        buffer_m=cm_buffer_m,
        min_area_m2=cm_min_area_m2,
        cloud_height_range_m=cm_height_range,
    )
    coarse_nonveg_aligned = build_ground_mask(
        ref_coarse,
        tgt_coarse_stage1,
        gsd_m=coarse_gsd,
        cloud_mask=cloud_mask_stage1,
        calibration=cal_22,
        ndvi_veg_threshold=ndvi_thr,
        veg_buffer_m=10.0,
        suppress_buildings=False,
    )
    grad_c = np.hypot(0.5 * (p_c[1:-1, 2:] - p_c[1:-1, :-2]), 0.5 * (p_c[2:, 1:-1] - p_c[:-2, 1:-1]))
    grad_c[~coarse_nonveg_aligned] = 0.0

    # ------------------------------------------------------------------
    # 2. Stage 2 (Fine 0.55 m): sub-pixel ground-only phase correlation
    # ------------------------------------------------------------------
    candidate_en: list[tuple[float, float]] = _query_road_intersections_utm35(
        aoi_poly, vec_dir, use_osm=not args.no_osm
    )

    coarse_patch_px = max(16, int(round((patch_px * native_gsd) / coarse_gsd)))
    coarse_stride_px = max(12, int(round((0.5 * stride_px * native_gsd) / coarse_gsd)))
    half_cp = coarse_patch_px // 2
    scored_grid: list[tuple[float, float, float]] = []
    for r_c in range(half_cp, c_h - half_cp + 1, coarse_stride_px):
        for c_c in range(half_cp, c_w - half_cp + 1, coarse_stride_px):
            sub_g = coarse_nonveg_aligned[r_c - half_cp : r_c + half_cp, c_c - half_cp : c_c + half_cp]
            if float(np.mean(sub_g)) >= max(0.25, 0.7 * min_vfrac):
                tex_score = float(np.mean(grad_c[r_c - half_cp : r_c + half_cp, c_c - half_cp : c_c + half_cp]))
                e_pt = c_transform.c + (c_c + 0.5) * coarse_gsd
                n_pt = c_transform.f - (r_c + 0.5) * coarse_gsd
                scored_grid.append((tex_score, e_pt, n_pt))

    scored_grid.sort(key=lambda item: -item[0])
    candidate_en.extend((e_pt, n_pt) for _, e_pt, n_pt in scored_grid[:180])
    if not candidate_en and c_h > 0 and c_w > 0:
        candidate_en.append((0.5 * (bounds[0] + bounds[2]), 0.5 * (bounds[1] + bounds[3])))
    candidate_en = candidate_en[:180]

    LOG.info("stage 2 evaluating %d pre-aligned full-res (0.55 m) %dx%d ground windows", len(candidate_en), patch_px, patch_px)
    half_m = 0.5 * patch_px * native_gsd
    fine_search_m = 10.0 if stage1_ok else max_shift_m
    fine_max_shift_px = max(8.0, fine_search_m / native_gsd)
    ties: list[TiePointShift] = []

    for e_c, n_c in candidate_en:
        w_left = math.floor((e_c - half_m) / native_gsd) * native_gsd
        w_top = math.ceil((n_c + half_m) / native_gsd) * native_gsd
        w_transform_ref = from_origin(w_left, w_top, native_gsd, native_gsd)
        # Pre-align target read window by shifting target world origin by (+coarse_dE, +coarse_dN)
        w_transform_tgt = from_origin(w_left + coarse_dE, w_top + coarse_dN, native_gsd, native_gsd)

        ref_win = _warp_kompsat_stack_to_grid(ref_info["band_files"], w_transform_ref, patch_px, patch_px)
        tgt_win = _warp_kompsat_stack_to_grid(tgt_info["band_files"], w_transform_tgt, patch_px, patch_px)

        win_cloud = np.zeros((patch_px, patch_px), dtype=np.uint8)
        reproject(
            source=cloud_mask_stage1,
            destination=win_cloud,
            src_transform=c_transform,
            src_crs=TARGET_CRS,
            dst_transform=w_transform_ref,
            dst_crs=TARGET_CRS,
            resampling=Resampling.nearest,
        )

        g_win = build_ground_mask(
            ref_win,
            tgt_win,
            gsd_m=native_gsd,
            cloud_mask=win_cloud,
            calibration=cal_22,
            ndvi_veg_threshold=ndvi_thr,
            veg_buffer_m=veg_buf_m,
            suppress_buildings=True,
            sun_azimuth_deg=sun_az_22,
        )
        v_frac = float(np.mean(g_win))
        if v_frac < max(0.18, 0.6 * min_vfrac):
            continue

        lum_r = 0.5 * ref_win[0].astype(np.float32) + 0.5 * ref_win[1].astype(np.float32)
        lum_t = 0.5 * tgt_win[0].astype(np.float32) + 0.5 * tgt_win[1].astype(np.float32)
        dr_fine, dc_fine, snr = subpixel_patch_shift_tgt_minus_ref(
            lum_r,
            lum_t,
            valid_ground_mask=g_win,
            upsample_factor=upsample,
            max_shift_px=fine_max_shift_px,
        )
        total_dE = coarse_dE + dc_fine * native_gsd
        total_dN = coarse_dN - dr_fine * native_gsd
        ties.append(
            TiePointShift(
                easting_m=e_c,
                northing_m=n_c,
                dE_tgt_minus_ref_m=total_dE,
                dN_tgt_minus_ref_m=total_dN,
                dr_px=-total_dN / native_gsd,
                dc_px=total_dE / native_gsd,
                snr=snr,
                valid_fraction=v_frac,
            )
        )

    fit = fit_robust_ground_shift(ties, inlier_threshold_m=ransac_m, min_snr=7.5)
    fit["native_gsd_m"] = native_gsd
    fit["shift_tgt_minus_ref_px_at_0p55m"] = {
        "dr_px": round(-fit["shift_tgt_minus_ref_m"]["dN_m"] / native_gsd, 4),
        "dc_px": round(fit["shift_tgt_minus_ref_m"]["dE_m"] / native_gsd, 4),
    }
    final_dE = float(fit["shift_tgt_minus_ref_m"]["dE_m"])
    final_dN = float(fit["shift_tgt_minus_ref_m"]["dN_m"])

    # ------------------------------------------------------------------
    # 3. Final Cloud & Cloud-Shadow Mask on the ground-aligned pair
    #    Saved in the `aligned_to_reference_2021` coordinate frame (`c_transform`).
    # ------------------------------------------------------------------
    tgt_coarse_aligned = _warp_kompsat_stack_to_grid(
        tgt_info["band_files"],
        Affine.translation(final_dE, final_dN) @ c_transform,
        c_w,
        c_h,
    )
    cloud_mask_aligned, cm_stats = detect_cloud_and_shadow_mask(
        tgt_coarse_aligned,
        gsd_m=coarse_gsd,
        sun_elevation_deg=sun_el_22,
        sun_azimuth_deg=sun_az_22,
        ref_rgbn_dn=ref_coarse,
        calibration=cal_22,
        buffer_m=cm_buffer_m,
        min_area_m2=cm_min_area_m2,
        cloud_height_range_m=cm_height_range,
    )
    cm_stats["coordinate_frame"] = "aligned_to_reference_2021"
    cm_stats["aligned_shift_tgt_minus_ref_m"] = {
        "dE_m": round(final_dE, 4),
        "dN_m": round(final_dN, 4),
    }
    _write_cloudmask_tif(raw_mask_path, cloud_mask_aligned, c_transform, TARGET_CRS, cm_stats)
    LOG.info(
        "wrote aligned Cloud Grade C mask -> %s (%.2f%% masked, frame=%s)",
        raw_mask_path.name,
        100.0 * cm_stats["masked_fraction"],
        cm_stats["coordinate_frame"],
    )

    report = {
        "reference_scene": "kompsat_east_20210729",
        "target_scene": "kompsat_east_20220719",
        "crs": TARGET_CRS,
        "raw_cloudmask_path": str(raw_mask_path.relative_to(REPO_ROOT)).replace("\\", "/")
        if raw_mask_path.is_relative_to(REPO_ROOT)
        else str(raw_mask_path),
        "raw_cloudmask_coordinate_frame": "aligned_to_reference_2021",
        "cloud_mask_stats": cm_stats,
        "coregistration": fit,
        "tie_points": [asdict(tp) for tp in ties],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    LOG.info(
        "solved East ground shift (2022 - 2021): dE=%+.3f m, dN=%+.3f m (%d/%d inliers; initial offset %.2f m, inlier scatter %.3f m)",
        fit["shift_tgt_minus_ref_m"]["dE_m"],
        fit["shift_tgt_minus_ref_m"]["dN_m"],
        fit["n_inliers"],
        fit["n_candidates_total"],
        fit["initial_offset_m"],
        fit["inlier_scatter_m"],
    )
    return {"coregistration_report": report_path, "raw_cloudmask": raw_mask_path}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Path to paths_and_constants.yaml")
    p.add_argument("--raw-dir", type=Path, default=None, help="Override data/raw directory")
    p.add_argument("--processed-dir", type=Path, default=None, help="Override data/processed directory")
    p.add_argument("--vectors-dir", type=Path, default=None, help="Override data/vectors directory")
    p.add_argument("--east-aoi", type=Path, default=None, help="Override east_overlap_aoi.geojson path")
    p.add_argument("--cloud-gsd-m", type=float, default=2.20, help="Working GSD (m) for coarse cloud/shadow detection")
    p.add_argument("--no-osm", action="store_true", help="Do not query OSM online; use flat low-NDVI paved grid only")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing cloudmask and co-registration report")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config) if args.config and args.config.exists() else {}
    run(args, cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
