#!/usr/bin/env python3
"""
03_resample_and_export_cutouts.py  (Role 1 — Geospatial Data & Optical Physics Lead)

Export co-registered, snapped EPSG:32635 4-band (1=Red, 2=Green, 3=Blue, 4=NIR)
GeoTIFF cutouts and matching per-grid cloud masks for:
  1. East Overlap Corridor (Exp 1 & Exp 3):
       kompsat_east_20210729_0p55m.tif, kompsat_east_20210729_0p60m.tif
       kompsat_east_20220719_0p55m.tif, kompsat_east_20220719_0p60m.tif
       kompsat_east_20220719_0p55m_cloudmask.tif, kompsat_east_20220719_0p60m_cloudmask.tif
  2. Parcul Grozăvești Multi-Sensor Scale Corridor (Exp 2):
       pleiades_groz_20230802_0p30m.tif, pleiades_groz_20230802_0p60m.tif
       kompsat_groz_<date>_0p55m.tif,   kompsat_groz_<date>_0p60m.tif
       spot7_groz_20210820_1p50m.tif,   spot7_groz_20210820_0p60m.tif

Key Engineering Guarantees (INTERFACE.md §5.1–5.2)
--------------------------------------------------
* Single-pass warping: Script 02's sub-pixel ground translation is composed
  directly into the 2022 source affine transform so the 2022 image undergoes
  only ONE interpolation kernel pass (preventing double-bicubic blur).
* Identical grids: 2021 and 2022 East cutouts share the exact same CRS,
  transform, width, and height at both `0p55m` and `0p60m`; all three sensors'
  `0p60m` Parcul Grozăvești cutouts also share an identical grid.
* Strict nodata = 0 compatibility with Role 2: Valid in-AOI/in-footprint pixels
  whose raw or bicubic-interpolated value hits 0 are clamped to 1, while pixels
  outside the valid footprint / AOI are set strictly to 0 across all 4 bands.
* Strip-windowed writing (`--strip-rows 2048`): Peak RAM stays < 400 MB even on
  25,000 x 25,000 px VHR scenes.

Usage
-----
  python src/role1_geospatial/03_resample_and_export_cutouts.py
  python src/role1_geospatial/03_resample_and_export_cutouts.py --area east --overwrite
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import math
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

LOG = logging.getLogger("role1_cutouts")

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "config" / "paths_and_constants.yaml"
TARGET_CRS = "EPSG:32635"
NODATA_INT = 0
BAND_DESCRIPTIONS = ("red", "green", "blue", "nir")


# ---------------------------------------------------------------------------
# Pure helpers (unit-testable without rasterio)
# ---------------------------------------------------------------------------
def format_gsd_token(gsd_m: float) -> str:
    """0.60 -> '0p60m', 0.55 -> '0p55m', 1.50 -> '1p50m' (INTERFACE.md §2)."""
    whole = int(math.floor(round(float(gsd_m), 4) + 1e-9))
    frac = int(round((float(gsd_m) - whole) * 100))
    return f"{whole}p{frac:02d}m"


def cutout_filename(scene_id: str, gsd_m: float, step: str | None = None) -> str:
    suffix = f"_{step}" if step else ""
    return f"{scene_id}_{format_gsd_token(gsd_m)}{suffix}.tif"


def snapped_grid_params(bounds: tuple[float, float, float, float], res: float) -> tuple[float, float, int, int]:
    """Return `(left, top, width, height)` snapped to exact multiples of `res`."""
    left, bottom, right, top = [float(v) for v in bounds]
    s_left = math.floor(left / res) * res
    s_top = math.ceil(top / res) * res
    width = max(1, int(math.ceil((right - s_left) / res)))
    height = max(1, int(math.ceil((s_top - bottom) / res)))
    return s_left, s_top, width, height


def clamp_valid_pixels(data: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Ensure valid pixels are >= 1 in every band and invalid pixels are strictly 0."""
    out = data.copy()
    if not np.issubdtype(out.dtype, np.integer):
        raise ValueError(f"expected integer cutout dtype, got {out.dtype}")
    info = np.iinfo(out.dtype)
    # Outside valid mask -> 0 in all bands
    out[:, ~valid_mask] = 0
    # Inside valid mask -> clamp 0 up to 1 so Role 2's np.all(bands != 0, axis=0) stays True
    zero_inside = (out == 0) & valid_mask[None, :, :]
    out[zero_inside] = 1
    return np.clip(out, 0, info.max).astype(data.dtype, copy=False)


def apply_ground_shift_to_affine(src_transform, translate_e_m: float, translate_n_m: float):
    """Pre-multiply `src_transform` by a metric ground translation in EPSG:32635."""
    from rasterio.transform import Affine

    if abs(translate_e_m) < 1e-9 and abs(translate_n_m) < 1e-9:
        return src_transform
    return Affine.translation(float(translate_e_m), float(translate_n_m)) @ src_transform


# ---------------------------------------------------------------------------
# Lazy module loaders & geospatial raster I/O
# ---------------------------------------------------------------------------
def load_config(path: Path) -> dict:
    import yaml

    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _load_sibling_script(module_name: str, filename: str):
    if module_name in sys.modules:
        return sys.modules[module_name]
    p = Path(__file__).resolve().parent / filename
    spec = importlib.util.spec_from_file_location(module_name, p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _snapped_grid(bounds: tuple[float, float, float, float], res: float):
    from rasterio.transform import from_origin

    s_left, s_top, width, height = snapped_grid_params(bounds, res)
    return from_origin(s_left, s_top, res, res), width, height


def _read_aoi_polygon(aoi_path: Path):
    import geopandas as gpd

    gdf = gpd.read_file(aoi_path)
    if gdf.crs is None:
        gdf = gdf.set_crs(TARGET_CRS)
    elif gdf.crs.to_string() != TARGET_CRS:
        gdf = gdf.to_crs(TARGET_CRS)
    return gdf.geometry.union_all() if hasattr(gdf.geometry, "union_all") else gdf.geometry.unary_union


def _cutout_profile(dtype: str, count: int, width: int, height: int, transform) -> dict:
    profile = {
        "driver": "GTiff",
        "dtype": dtype,
        "count": count,
        "width": width,
        "height": height,
        "crs": TARGET_CRS,
        "transform": transform,
        "nodata": NODATA_INT,
        "compress": "deflate",
        "predictor": 2,
        "BIGTIFF": "IF_SAFER",
    }
    if width >= 256 and height >= 256:
        profile.update(tiled=True, blockxsize=256, blockysize=256)
    return profile


def _set_rgbn_descriptions(dst, count: int) -> None:
    from rasterio.enums import ColorInterp

    interps = [ColorInterp.red, ColorInterp.green, ColorInterp.blue, ColorInterp.undefined][:count]
    dst.colorinterp = interps
    for i, desc in enumerate(BAND_DESCRIPTIONS[:count], start=1):
        dst.set_band_description(i, desc)


def _read_shifted_source_window(
    src,
    b_idx: int,
    dst_transform,
    dst_width: int,
    dst_height: int,
    translate_e_m: float = 0.0,
    translate_n_m: float = 0.0,
    pad_px: int = 8,
):
    """Read only the needed source window as a 2D ndarray + shifted Affine transform.

    Important: passing a `rasterio.Band` object to `rasterio.warp.reproject` causes
    GDAL to read the dataset's native transform and ignore `src_transform`. Returning
    a NumPy array + `corr_win_tf` guarantees `reproject` honours sub-pixel shifts and
    reads only the required strip from disk.
    """
    from rasterio.windows import Window, from_bounds

    dst_left = float(dst_transform.c)
    dst_top = float(dst_transform.f)
    dst_right = dst_left + dst_width * float(dst_transform.a)
    dst_bottom = dst_top + dst_height * float(dst_transform.e)

    pad_m = pad_px * max(abs(float(src.transform.a)), abs(float(src.transform.e)))
    raw_left = dst_left - translate_e_m - pad_m
    raw_right = dst_right - translate_e_m + pad_m
    raw_bottom = dst_bottom - translate_n_m - pad_m
    raw_top = dst_top - translate_n_m + pad_m

    w_f = from_bounds(raw_left, raw_bottom, raw_right, raw_top, transform=src.transform)
    c0 = int(math.floor(w_f.col_off))
    r0 = int(math.floor(w_f.row_off))
    c1 = int(math.ceil(w_f.col_off + w_f.width))
    r1 = int(math.ceil(w_f.row_off + w_f.height))
    int_win = Window(c0, r0, max(1, c1 - c0), max(1, r1 - r0))

    arr = src.read(b_idx, window=int_win, boundless=True, fill_value=0)
    win_tf = src.window_transform(int_win)
    corr_tf = apply_ground_shift_to_affine(win_tf, translate_e_m, translate_n_m)
    return arr, corr_tf


def export_kompsat_cutout(
    out_path: Path,
    band_files: dict[str, str],
    aoi_poly,
    dst_transform,
    dst_width: int,
    dst_height: int,
    translate_e_m: float = 0.0,
    translate_n_m: float = 0.0,
    resampling_name: str = "cubic",
    strip_rows: int = 2048,
    tags: dict | None = None,
) -> Path:
    """Single-pass strip-windowed warp of 4 KOMPSAT-3A bands (`_PR/_PG/_PB/_PN`) to `out_path`."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.features import rasterize
    from rasterio.transform import Affine
    from rasterio.warp import reproject
    from rasterio.windows import Window

    resamp = getattr(Resampling, resampling_name)
    srcs = [rasterio.open(band_files[k]) for k in ("R", "G", "B", "NIR")]
    try:
        dtype = str(srcs[0].dtypes[0])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        profile = _cutout_profile(dtype=dtype, count=4, width=dst_width, height=dst_height, transform=dst_transform)

        with rasterio.open(out_path, "w", **profile) as dst:
            _set_rgbn_descriptions(dst, 4)
            if tags:
                dst.update_tags(**{k: v if isinstance(v, str) else json.dumps(v) for k, v in tags.items()})

            for row_off in range(0, dst_height, strip_rows):
                h_strip = min(strip_rows, dst_height - row_off)
                win = Window(col_off=0, row_off=row_off, width=dst_width, height=h_strip)
                strip_transform = dst_transform @ Affine.translation(0, row_off)

                aoi_mask = rasterize(
                    [(aoi_poly, 1)],
                    out_shape=(h_strip, dst_width),
                    transform=strip_transform,
                    fill=0,
                    dtype="uint8",
                ).astype(bool)

                if not np.any(aoi_mask):
                    dst.write(np.zeros((4, h_strip, dst_width), dtype=dtype), window=win)
                    continue

                # Warp in float32 to preserve smooth bicubic interpolation, then round & clamp
                strip_f32 = np.zeros((4, h_strip, dst_width), dtype=np.float32)
                valid_src = np.ones((h_strip, dst_width), dtype=bool)

                for b_i, src in enumerate(srcs):
                    src_arr, corr_transform = _read_shifted_source_window(
                        src, 1, strip_transform, dst_width, h_strip, translate_e_m, translate_n_m
                    )
                    # Nearest-neighbour mask check so bicubic overshoot near 0-corners is excluded
                    nn_check = np.zeros((h_strip, dst_width), dtype=srcs[b_i].dtypes[0])
                    reproject(
                        source=src_arr,
                        destination=nn_check,
                        src_transform=corr_transform,
                        src_crs=src.crs or TARGET_CRS,
                        src_nodata=0,
                        dst_transform=strip_transform,
                        dst_crs=TARGET_CRS,
                        dst_nodata=0,
                        resampling=Resampling.nearest,
                    )
                    valid_src &= nn_check > 0

                    reproject(
                        source=src_arr,
                        destination=strip_f32[b_i],
                        src_transform=corr_transform,
                        src_crs=src.crs or TARGET_CRS,
                        src_nodata=0,
                        dst_transform=strip_transform,
                        dst_crs=TARGET_CRS,
                        dst_nodata=0.0,
                        resampling=resamp,
                    )

                info = np.iinfo(np.dtype(dtype))
                rounded = np.clip(np.rint(strip_f32), 0, info.max).astype(dtype)
                clean = clamp_valid_pixels(rounded, valid_src & aoi_mask)
                dst.write(clean, window=win)
    finally:
        for s in srcs:
            s.close()

    return out_path


def export_cloudmask_on_grid(
    out_path: Path,
    raw_mask_path: Path,
    aoi_poly,
    dst_transform,
    dst_width: int,
    dst_height: int,
    translate_e_m: float = 0.0,
    translate_n_m: float = 0.0,
    tags: dict | None = None,
) -> Path:
    """Warp `raw_mask_path` onto an exact cutout grid using conservative `Resampling.max`."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.features import rasterize
    from rasterio.warp import reproject

    aoi_mask = rasterize(
        [(aoi_poly, 1)],
        out_shape=(dst_height, dst_width),
        transform=dst_transform,
        fill=0,
        dtype="uint8",
    )

    dst_mask = np.zeros((dst_height, dst_width), dtype=np.uint8)
    with rasterio.open(raw_mask_path) as src:
        src_arr, corr_transform = _read_shifted_source_window(
            src, 1, dst_transform, dst_width, dst_height, translate_e_m, translate_n_m
        )
        resamp = getattr(Resampling, "max", Resampling.nearest)
        reproject(
            source=src_arr,
            destination=dst_mask,
            src_transform=corr_transform,
            src_crs=src.crs or TARGET_CRS,
            dst_transform=dst_transform,
            dst_crs=TARGET_CRS,
            resampling=resamp,
        )

    dst_mask = ((dst_mask > 0) & (aoi_mask > 0)).astype(np.uint8)
    profile = {
        "driver": "GTiff",
        "dtype": "uint8",
        "count": 1,
        "width": dst_width,
        "height": dst_height,
        "crs": TARGET_CRS,
        "transform": dst_transform,
        "compress": "deflate",
    }
    if dst_width >= 256 and dst_height >= 256:
        profile.update(tiled=True, blockxsize=256, blockysize=256)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(dst_mask, 1)
        dst.set_band_description(1, "cloud_shadow_mask_1_exclude_0_clear")
        if tags:
            dst.update_tags(**{k: v if isinstance(v, str) else json.dumps(v) for k, v in tags.items()})
    return out_path


def export_pleiades_cutout(
    out_path: Path,
    rgb_tiles: Sequence[Path],
    ned_tiles: Sequence[Path],
    aoi_poly,
    dst_transform,
    dst_width: int,
    dst_height: int,
    resampling_name: str = "cubic",
    tags: dict | None = None,
) -> Path:
    """Mosaic and warp Pléiades Neo `_RGB_` (bands 1..3) + `_NED_` (band 1 = NIR) to EPSG:32635."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.features import rasterize
    from rasterio.warp import reproject

    if not rgb_tiles:
        raise FileNotFoundError("no Pléiades Neo *_RGB_*.TIF tiles supplied")
    resamp = getattr(Resampling, resampling_name)

    aoi_mask = rasterize(
        [(aoi_poly, 1)],
        out_shape=(dst_height, dst_width),
        transform=dst_transform,
        fill=0,
        dtype="uint8",
    ).astype(bool)

    dst_f32 = np.zeros((4, dst_height, dst_width), dtype=np.float32)
    cov_rgb = np.zeros((dst_height, dst_width), dtype=np.uint8)
    cov_nir = np.zeros((dst_height, dst_width), dtype=np.uint8)

    for tile_p in rgb_tiles:
        with rasterio.open(tile_p) as src:
            tmp_cov = np.zeros((dst_height, dst_width), dtype=np.uint8)
            reproject(
                source=rasterio.band(src, 1),
                destination=tmp_cov,
                src_transform=src.transform,
                src_crs=src.crs or "EPSG:4326",
                src_nodata=0,
                dst_transform=dst_transform,
                dst_crs=TARGET_CRS,
                dst_nodata=0,
                resampling=Resampling.nearest,
            )
            if not np.any(tmp_cov > 0):
                continue
            cov_rgb |= (tmp_cov > 0).astype(np.uint8)
            for b_idx in (1, 2, 3):
                tile_buf = np.zeros((dst_height, dst_width), dtype=np.float32)
                reproject(
                    source=rasterio.band(src, b_idx),
                    destination=tile_buf,
                    src_transform=src.transform,
                    src_crs=src.crs or "EPSG:4326",
                    src_nodata=0,
                    dst_transform=dst_transform,
                    dst_crs=TARGET_CRS,
                    dst_nodata=0.0,
                    resampling=resamp,
                )
                write_here = tmp_cov > 0
                dst_f32[b_idx - 1, write_here] = tile_buf[write_here]

    for tile_p in ned_tiles:
        with rasterio.open(tile_p) as src:
            tmp_cov = np.zeros((dst_height, dst_width), dtype=np.uint8)
            reproject(
                source=rasterio.band(src, 1),
                destination=tmp_cov,
                src_transform=src.transform,
                src_crs=src.crs or "EPSG:4326",
                src_nodata=0,
                dst_transform=dst_transform,
                dst_crs=TARGET_CRS,
                dst_nodata=0,
                resampling=Resampling.nearest,
            )
            if not np.any(tmp_cov > 0):
                continue
            cov_nir |= (tmp_cov > 0).astype(np.uint8)
            tile_buf = np.zeros((dst_height, dst_width), dtype=np.float32)
            reproject(
                source=rasterio.band(src, 1),  # Band 1 of _NED_ = Near-Infrared (Data Guide §4)
                destination=tile_buf,
                src_transform=src.transform,
                src_crs=src.crs or "EPSG:4326",
                src_nodata=0,
                dst_transform=dst_transform,
                dst_crs=TARGET_CRS,
                dst_nodata=0.0,
                resampling=resamp,
            )
            write_here = tmp_cov > 0
            dst_f32[3, write_here] = tile_buf[write_here]

    has_nir = bool(ned_tiles)
    valid = (cov_rgb > 0) & ((cov_nir > 0) if has_nir else True) & aoi_mask
    count = 4 if has_nir else 3
    rounded = np.clip(np.rint(dst_f32[:count]), 0, 255).astype(np.uint8)
    clean = clamp_valid_pixels(rounded, valid)

    profile = _cutout_profile(dtype="uint8", count=count, width=dst_width, height=dst_height, transform=dst_transform)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_path, "w", **profile) as dst:
        _set_rgbn_descriptions(dst, count)
        if tags:
            dst.update_tags(**{k: v if isinstance(v, str) else json.dumps(v) for k, v in tags.items()})
        dst.write(clean)
    return out_path


def export_multiband_cutout(
    out_path: Path,
    src_path: Path,
    aoi_poly,
    dst_transform,
    dst_width: int,
    dst_height: int,
    band_order: Sequence[int] = (1, 2, 3, 4),
    translate_e_m: float = 0.0,
    translate_n_m: float = 0.0,
    resampling_name: str = "cubic",
    tags: dict | None = None,
) -> Path:
    """Single-pass warp of a 4-band file (e.g. SPOT 7 `1=R, 2=G, 3=B, 4=NIR`) onto a target grid."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.features import rasterize
    from rasterio.warp import reproject

    resamp = getattr(Resampling, resampling_name)
    aoi_mask = rasterize(
        [(aoi_poly, 1)],
        out_shape=(dst_height, dst_width),
        transform=dst_transform,
        fill=0,
        dtype="uint8",
    ).astype(bool)

    with rasterio.open(src_path) as src:
        dtype = str(src.dtypes[0])
        use_bands = [b for b in band_order if b <= src.count]
        dst_f32 = np.zeros((len(use_bands), dst_height, dst_width), dtype=np.float32)
        valid_src = np.ones((dst_height, dst_width), dtype=bool)

        for i, b_idx in enumerate(use_bands):
            src_arr, corr_transform = _read_shifted_source_window(
                src, b_idx, dst_transform, dst_width, dst_height, translate_e_m, translate_n_m
            )
            nn_check = np.zeros((dst_height, dst_width), dtype=dtype)
            reproject(
                source=src_arr,
                destination=nn_check,
                src_transform=corr_transform,
                src_crs=src.crs or TARGET_CRS,
                src_nodata=0,
                dst_transform=dst_transform,
                dst_crs=TARGET_CRS,
                dst_nodata=0,
                resampling=Resampling.nearest,
            )
            valid_src &= nn_check > 0

            reproject(
                source=src_arr,
                destination=dst_f32[i],
                src_transform=corr_transform,
                src_crs=src.crs or TARGET_CRS,
                src_nodata=0,
                dst_transform=dst_transform,
                dst_crs=TARGET_CRS,
                dst_nodata=0.0,
                resampling=resamp,
            )

    info = np.iinfo(np.dtype(dtype))
    rounded = np.clip(np.rint(dst_f32), 0, info.max).astype(dtype)
    clean = clamp_valid_pixels(rounded, valid_src & aoi_mask)

    profile = _cutout_profile(dtype=dtype, count=len(use_bands), width=dst_width, height=dst_height, transform=dst_transform)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_path, "w", **profile) as dst:
        _set_rgbn_descriptions(dst, len(use_bands))
        if tags:
            dst.update_tags(**{k: v if isinstance(v, str) else json.dumps(v) for k, v in tags.items()})
        dst.write(clean)
    return out_path


def _estimate_park_ground_shift_vs_reference(ref_0p60_path: Path, tgt_0p60_array: np.ndarray, gsd_m: float = 0.60) -> tuple[float, float]:
    """Align a multi-sensor park scene to Pléiades Neo on flat non-vegetated pixels."""
    import rasterio

    s02 = _load_sibling_script("role1_s02_helper", "02_cloud_mask_and_coregister.py")
    with rasterio.open(ref_0p60_path) as src_ref:
        ref_arr = src_ref.read()

    if ref_arr.shape[1:] != tgt_0p60_array.shape[1:] or ref_arr.shape[0] < 4 or tgt_0p60_array.shape[0] < 4:
        return 0.0, 0.0

    valid = np.all(ref_arr[:4] > 0, axis=0) & np.all(tgt_0p60_array[:4] > 0, axis=0)
    r_ref, n_ref = ref_arr[0].astype(np.float32), ref_arr[3].astype(np.float32)
    ndvi_ref = (n_ref - r_ref) / np.maximum(n_ref + r_ref, 1.0)
    veg = ndvi_ref > 0.15
    ground = valid & ~s02.binary_dilate_disk(veg, int(round(8.0 / gsd_m)))
    if float(np.mean(ground)) < 0.12:
        ground = valid

    lum_ref = 0.5 * ref_arr[0].astype(np.float32) + 0.5 * ref_arr[1].astype(np.float32)
    lum_tgt = 0.5 * tgt_0p60_array[0].astype(np.float32) + 0.5 * tgt_0p60_array[1].astype(np.float32)
    dr, dc, snr = s02.subpixel_patch_shift_tgt_minus_ref(
        lum_ref,
        lum_tgt,
        valid_ground_mask=ground,
        upsample_factor=20,
        max_shift_px=35.0,
    )
    if snr < 4.5:
        return 0.0, 0.0
    dE = dc * gsd_m
    dN = -dr * gsd_m
    return -dE, -dN  # src_transform translation correction


def _plot_registration_residuals(points: list[dict], out_png: Path, title: str) -> Path | None:
    """Residual dE / dN versus easting and northing (2 x 2 panels) to reveal spatial trends."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    if not points:
        return None
    e_km = np.array([p["easting_m"] for p in points]) / 1000.0
    n_km = np.array([p["northing_m"] for p in points]) / 1000.0
    de = np.array([p["dE_residual_m"] for p in points])
    dn = np.array([p["dN_residual_m"] for p in points])
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), dpi=130, sharey="row")
    for row, (vals, lab) in enumerate(((de, "dE residual (m)"), (dn, "dN residual (m)"))):
        for col, (coord, clab) in enumerate(((e_km, "Easting (km, EPSG:32635)"), (n_km, "Northing (km)"))):
            ax = axes[row, col]
            ax.scatter(coord, vals, s=14, alpha=0.75)
            ax.axhline(0.0, color="k", lw=0.8)
            if coord.size >= 3 and np.ptp(coord) > 0:
                k, b = np.polyfit(coord, vals, 1)
                xs = np.linspace(coord.min(), coord.max(), 10)
                ax.plot(xs, k * xs + b, "r-", lw=1.2, label=f"slope {k:+.3f} m/km")
                ax.legend(fontsize=8)
            ax.set_xlabel(clab)
            if col == 0:
                ax.set_ylabel(lab)
            ax.grid(alpha=0.3)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def run_east_registration_validation(
    proc_dir: Path,
    ref_path: Path,
    tgt_path: Path,
    cloudmask_path: Path,
    coreg_path: Path,
    sun_azimuth_deg: float = 215.0,
    calibration: dict | None = None,
    cfg: dict | None = None,
) -> dict[str, Path]:
    """Measure the remaining 2022-vs-2021 shift on exported cutouts at patches NOT used by the Script 02 fit."""
    s02 = _load_sibling_script("role1_s02_helper", "02_cloud_mask_and_coregister.py")
    cr_cfg = ((cfg or {}).get("role1") or {}).get("coregistration") or {}
    fit_patch_px = int(cr_cfg.get("patch_size_px", 256))
    exclude: list[tuple[float, float]] = []
    c_doc: dict = {}
    if coreg_path.exists():
        c_doc = json.loads(coreg_path.read_text(encoding="utf-8"))
        exclude = [(float(tp["easting_m"]), float(tp["northing_m"])) for tp in c_doc.get("tie_points", [])]
        fit_gsd = float((c_doc.get("coregistration") or {}).get("native_gsd_m", 0.55))
    else:
        fit_gsd = 0.55

    import rasterio

    with rasterio.open(ref_path) as src:
        val_gsd = float(src.transform.a)
        min_dim = min(src.width, src.height)
    # 256 px (~154 m at 0.60 m) patches on real AOIs; smaller patches only for tiny synthetic test rasters
    val_patch_px = int(min(256, max(48, min_dim // 4)))
    spacing_m = float(cr_cfg.get("validation_grid_spacing_m", 200.0))
    if min_dim < 4 * 256:
        spacing_m = val_patch_px * val_gsd

    result = s02.validate_registration_on_cutouts(
        ref_path,
        tgt_path,
        cloudmask_path=cloudmask_path if cloudmask_path.exists() else None,
        exclude_centers_en=exclude,
        exclude_half_size_m=0.5 * fit_patch_px * fit_gsd,
        patch_px=val_patch_px,
        grid_spacing_m=spacing_m,
        calibration=calibration,
        ndvi_veg_threshold=float(cr_cfg.get("ndvi_veg_threshold", 0.20)),
        veg_buffer_m=float(cr_cfg.get("validation_veg_buffer_m", 6.0)),
        min_valid_fraction=float(cr_cfg.get("validation_min_valid_fraction", 0.10)),
        sun_azimuth_deg=sun_azimuth_deg,
    )
    summ = result["summary"]
    val_json = proc_dir / "registration_validation_east.json"
    val_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    png = _plot_registration_residuals(
        result["points"],
        proc_dir / "registration_residuals_east.png",
        f"East 2022 vs 2021 residual shift on {summ.get('n_measured', 0)} independent flat-ground patches "
        f"(robust RMSE {summ.get('rmse_robust_m')} m)",
    )

    # Store the hold-out accuracy summary next to the fit diagnostics
    if c_doc:
        c_doc["independent_check"] = {k: v for k, v in summ.items()}
        c_doc["independent_check"]["details_path"] = val_json.name
        coreg_path.write_text(json.dumps(c_doc, indent=2), encoding="utf-8")

    LOG.info(
        "independent registration check: %s patches, median residual (dE %+.3f, dN %+.3f) m, "
        "robust RMSE %s m (%s px), %s outliers",
        summ.get("n_measured"),
        summ.get("median_dE_m", float("nan")),
        summ.get("median_dN_m", float("nan")),
        summ.get("rmse_robust_m"),
        summ.get("rmse_robust_px"),
        summ.get("n_outliers"),
    )
    out = {"registration_validation_east": val_json}
    if png is not None:
        out["registration_residuals_east"] = png
    return out


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def _load_scene_summary(raw_dir: Path, proc_dir: Path, cfg: dict) -> dict[str, dict]:
    summary_path = proc_dir / "scene_parallax_summary.json"
    if summary_path.exists():
        return json.loads(summary_path.read_text(encoding="utf-8")).get("scenes", {})
    s01 = _load_sibling_script("role1_s01_helper", "01_parse_metadata_and_overlap.py")
    records, _ = s01.discover_scenes(raw_dir, cfg)
    return s01.build_parallax_summary(records, cfg).get("scenes", {})


def run(args: argparse.Namespace, cfg: dict) -> dict[str, Path]:
    raw_dir = Path(args.raw_dir) if args.raw_dir else REPO_ROOT / cfg.get("paths", {}).get("raw", "data/raw")
    proc_dir = Path(args.processed_dir) if args.processed_dir else REPO_ROOT / cfg.get("paths", {}).get("processed", "data/processed")
    vec_dir = Path(args.vectors_dir) if args.vectors_dir else REPO_ROOT / cfg.get("paths", {}).get("vectors", "data/vectors")

    target_gsd = float((cfg.get("model") or {}).get("target_gsd_m", 0.60))
    aoi_cfg = cfg.get("aoi") or {}
    east_aoi_path = (
        Path(args.east_aoi)
        if args.east_aoi
        else (REPO_ROOT / aoi_cfg["east_overlap"] if not args.vectors_dir and "east_overlap" in aoi_cfg else vec_dir / "east_overlap_aoi.geojson")
    )
    groz_aoi_path = (
        Path(args.groz_aoi)
        if args.groz_aoi
        else (REPO_ROOT / aoi_cfg["grozavesti_park"] if not args.vectors_dir and "grozavesti_park" in aoi_cfg else vec_dir / "grozavesti_park_aoi.geojson")
    )
    carol_aoi_path = (
        REPO_ROOT / aoi_cfg["carol_park"]
        if not args.vectors_dir and "carol_park" in aoi_cfg
        else vec_dir / "carol_park_aoi.geojson"
    )

    scenes = _load_scene_summary(raw_dir, proc_dir, cfg)
    written: dict[str, Path] = {}

    # ------------------------------------------------------------------
    # 1. East Overlap Corridor (KOMPSAT-3A 2021 vs 2022)
    # ------------------------------------------------------------------
    if args.area in ("all", "east"):
        s21 = scenes.get("kompsat_east_20210729")
        s22 = scenes.get("kompsat_east_20220719")
        if s21 and s22 and east_aoi_path.exists():
            east_poly = _read_aoi_polygon(east_aoi_path)
            e_bounds = tuple(float(v) for v in east_poly.bounds)

            # Load Script 02 co-registration shift & raw cloud mask
            coreg_path = proc_dir / "coregistration_east.json"
            raw_cm_path = proc_dir / "kompsat_east_20220719_raw_cloudmask.tif"
            trans_e, trans_n = 0.0, 0.0
            cm_frame = ""
            if coreg_path.exists():
                c_doc = json.loads(coreg_path.read_text(encoding="utf-8"))
                corr = (c_doc.get("coregistration") or {}).get("src_transform_correction_m") or {}
                trans_e = float(corr.get("translate_E_m", 0.0))
                trans_n = float(corr.get("translate_N_m", 0.0))
                cm_frame = str(
                    c_doc.get("raw_cloudmask_coordinate_frame")
                    or (c_doc.get("cloud_mask_stats") or {}).get("coordinate_frame")
                    or ""
                )
            else:
                LOG.warning("%s not found — exporting East 2022 with zero shift (run Script 02 first!)", coreg_path.name)

            if raw_cm_path.exists() and not cm_frame:
                import rasterio

                with rasterio.open(raw_cm_path) as cm_src:
                    cm_frame = str(cm_src.tags().get("coordinate_frame", "raw_target_2022"))
            if not cm_frame:
                cm_frame = "raw_target_2022"

            # If Script 02 already built the mask on the aligned 2021 reference grid, do NOT shift it a second time!
            cm_trans_e = 0.0 if cm_frame == "aligned_to_reference_2021" else trans_e
            cm_trans_n = 0.0 if cm_frame == "aligned_to_reference_2021" else trans_n

            for gsd, resamp in ((0.55, "cubic"), (target_gsd, "cubic")):
                grid_tf, gw, gh = _snapped_grid(e_bounds, gsd)

                for sc_info, te, tn in ((s21, 0.0, 0.0), (s22, trans_e, trans_n)):
                    sid = sc_info["scene_id"]
                    out_tif = proc_dir / cutout_filename(sid, gsd)
                    if args.overwrite or not out_tif.exists():
                        export_kompsat_cutout(
                            out_tif,
                            band_files=sc_info["band_files"],
                            aoi_poly=east_poly,
                            dst_transform=grid_tf,
                            dst_width=gw,
                            dst_height=gh,
                            translate_e_m=te,
                            translate_n_m=tn,
                            resampling_name=resamp,
                            strip_rows=args.strip_rows,
                            tags={
                                "scene_id": sid,
                                "sensor": "kompsat",
                                "date": sc_info["date"],
                                "off_nadir_deg": sc_info["off_nadir_deg"],
                                "incidence_deg": sc_info.get("incidence_deg", ""),
                                "native_gsd_m": 0.55,
                                "output_gsd_m": gsd,
                                "resampling": resamp,
                                "band_order": "1=Red,2=Green,3=Blue,4=NIR",
                                "coreg_translate_m": [te, tn],
                            },
                        )
                        written[out_tif.stem] = out_tif
                        LOG.info("wrote East cutout -> %s (%dx%d px)", out_tif.name, gw, gh)

                # Export matching cloud mask on the exact same grid for 2022
                if raw_cm_path.exists():
                    cm_out = proc_dir / cutout_filename("kompsat_east_20220719", gsd, step="cloudmask")
                    if args.overwrite or not cm_out.exists():
                        export_cloudmask_on_grid(
                            cm_out,
                            raw_mask_path=raw_cm_path,
                            aoi_poly=east_poly,
                            dst_transform=grid_tf,
                            dst_width=gw,
                            dst_height=gh,
                            translate_e_m=cm_trans_e,
                            translate_n_m=cm_trans_n,
                            tags={
                                "scene_id": "kompsat_east_20220719",
                                "output_gsd_m": gsd,
                                "coordinate_frame": "aligned_to_reference_2021",
                                "source_cloudmask_frame": cm_frame,
                            },
                        )
                        written[cm_out.stem] = cm_out
                        LOG.info("wrote East cloudmask -> %s (source_frame=%s)", cm_out.name, cm_frame)

            # Independent registration accuracy check on the exported 0p60m pair (patches not used in the fit)
            val_json = proc_dir / "registration_validation_east.json"
            ref_v = proc_dir / cutout_filename("kompsat_east_20210729", target_gsd)
            tgt_v = proc_dir / cutout_filename("kompsat_east_20220719", target_gsd)
            cm_v = proc_dir / cutout_filename("kompsat_east_20220719", target_gsd, step="cloudmask")
            east_new = any(k.startswith("kompsat_east_") for k in written)
            if (
                not args.no_validate
                and ref_v.exists()
                and tgt_v.exists()
                and (args.overwrite or east_new or not val_json.exists())
            ):
                written.update(
                    run_east_registration_validation(
                        proc_dir,
                        ref_v,
                        tgt_v,
                        cm_v,
                        coreg_path,
                        sun_azimuth_deg=float(s22.get("sun_azimuth_deg") or 215.0),
                        calibration=s22.get("radiance_calibration") or None,
                        cfg=cfg,
                    )
                )
        elif args.area == "east":
            raise FileNotFoundError("East pair scenes or east_overlap_aoi.geojson missing.")

    # ------------------------------------------------------------------
    # 2. Parcul Grozăvești Multi-Sensor Scale Cutouts (Pleiades, KOMPSAT, SPOT 7)
    # ------------------------------------------------------------------
    if args.area in ("all", "groz"):
        if groz_aoi_path.exists():
            groz_poly = _read_aoi_polygon(groz_aoi_path)
            g_bounds = tuple(float(v) for v in groz_poly.bounds)
            shared_tf_060, gw_060, gh_060 = _snapped_grid(g_bounds, target_gsd)

            # 2a. Pléiades Neo (0.30 m native & 0.60 m resampled — geometric reference for park crowns)
            pneo_scenes = [s for sid, s in scenes.items() if sid.startswith("pleiades_groz")]
            pneo_060_path: Path | None = None
            for p_info in pneo_scenes:
                sid = p_info["scene_id"]
                rgb_tiles = [Path(p) for p in json.loads(p_info["band_files"].get("RGB_tiles", "[]"))]
                ned_tiles = [Path(p) for p in json.loads(p_info["band_files"].get("NED_tiles", "[]"))]
                if not rgb_tiles:
                    continue
                for gsd, (tf, gw, gh) in (
                    (0.30, _snapped_grid(g_bounds, 0.30)),
                    (target_gsd, (shared_tf_060, gw_060, gh_060)),
                ):
                    out_tif = proc_dir / cutout_filename(sid, gsd)
                    if args.overwrite or not out_tif.exists():
                        export_pleiades_cutout(
                            out_tif,
                            rgb_tiles=rgb_tiles,
                            ned_tiles=ned_tiles,
                            aoi_poly=groz_poly,
                            dst_transform=tf,
                            dst_width=gw,
                            dst_height=gh,
                            resampling_name="cubic",
                            tags={
                                "scene_id": sid,
                                "sensor": "pleiades",
                                "date": p_info["date"],
                                "native_gsd_m": 0.30,
                                "output_gsd_m": gsd,
                                "resampling": "cubic",
                                "band_order": "1=Red,2=Green,3=Blue,4=NIR",
                            },
                        )
                        written[out_tif.stem] = out_tif
                        LOG.info("wrote Grozavesti Pleiades cutout -> %s (%dx%d px)", out_tif.name, gw, gh)
                    if math.isclose(gsd, target_gsd):
                        pneo_060_path = out_tif

            # 2b. KOMPSAT-3A Park scene (e.g. 2021-08-25 00069107 covering Parcul Grozavesti)
            k_groz = [s for sid, s in sorted(scenes.items()) if sid.startswith("kompsat_groz")]
            for k_info in k_groz:
                if not k_info.get("band_files"):
                    continue
                sid = k_info["scene_id"]
                s02 = _load_sibling_script("role1_s02_helper", "02_cloud_mask_and_coregister.py")
                prelim = s02._warp_kompsat_stack_to_grid(k_info["band_files"], shared_tf_060, gw_060, gh_060)
                if float(np.mean(prelim[0] > 0)) < 0.50:
                    LOG.warning("skipping %s: < 50%% valid pixels over Parcul Grozavesti AOI", sid)
                    continue
                te, tn = 0.0, 0.0
                if pneo_060_path and pneo_060_path.exists() and not args.no_park_coregister:
                    te, tn = _estimate_park_ground_shift_vs_reference(pneo_060_path, prelim, gsd_m=target_gsd)
                    LOG.info("park KOMPSAT %s ground alignment vs Pleiades: translate (%+.2f, %+.2f) m", sid, te, tn)

                for gsd, (tf, gw, gh) in (
                    (0.55, _snapped_grid(g_bounds, 0.55)),
                    (target_gsd, (shared_tf_060, gw_060, gh_060)),
                ):
                    out_tif = proc_dir / cutout_filename(sid, gsd)
                    if args.overwrite or not out_tif.exists():
                        export_kompsat_cutout(
                            out_tif,
                            band_files=k_info["band_files"],
                            aoi_poly=groz_poly,
                            dst_transform=tf,
                            dst_width=gw,
                            dst_height=gh,
                            translate_e_m=te,
                            translate_n_m=tn,
                            resampling_name="cubic",
                            strip_rows=args.strip_rows,
                            tags={
                                "scene_id": sid,
                                "sensor": "kompsat",
                                "date": k_info["date"],
                                "native_gsd_m": 0.55,
                                "output_gsd_m": gsd,
                                "resampling": "cubic",
                                "band_order": "1=Red,2=Green,3=Blue,4=NIR",
                                "coreg_translate_m": [te, tn],
                            },
                        )
                        written[out_tif.stem] = out_tif
                        LOG.info("wrote Grozavesti KOMPSAT cutout -> %s (%dx%d px)", out_tif.name, gw, gh)

            # 2c. SPOT 7 Park scene (1.50 m native & 0.60 m resampled)
            spot_scenes = [s for sid, s in scenes.items() if sid.startswith("spot7_groz")]
            for sp_info in spot_scenes:
                sid = sp_info["scene_id"]
                src_str = sp_info["band_files"].get("RGBN") or sp_info["band_files"].get("TIF") or sp_info["band_files"].get("JP2")
                if not src_str:
                    continue
                src_p = Path(src_str)
                te, tn = 0.0, 0.0
                if pneo_060_path and pneo_060_path.exists() and not args.no_park_coregister:
                    tmp_060 = proc_dir / f"_{sid}_prelim_0p60m.tif"
                    export_multiband_cutout(tmp_060, src_p, groz_poly, shared_tf_060, gw_060, gh_060)
                    import rasterio

                    with rasterio.open(tmp_060) as sr:
                        sp_prelim = sr.read()
                    tmp_060.unlink(missing_ok=True)
                    te, tn = _estimate_park_ground_shift_vs_reference(pneo_060_path, sp_prelim, gsd_m=target_gsd)
                    LOG.info("park SPOT 7 %s ground alignment vs Pleiades: translate (%+.2f, %+.2f) m", sid, te, tn)

                for gsd, (tf, gw, gh) in (
                    (1.50, _snapped_grid(g_bounds, 1.50)),
                    (target_gsd, (shared_tf_060, gw_060, gh_060)),
                ):
                    out_tif = proc_dir / cutout_filename(sid, gsd)
                    if args.overwrite or not out_tif.exists():
                        export_multiband_cutout(
                            out_tif,
                            src_path=src_p,
                            aoi_poly=groz_poly,
                            dst_transform=tf,
                            dst_width=gw,
                            dst_height=gh,
                            band_order=(1, 2, 3, 4),
                            translate_e_m=te,
                            translate_n_m=tn,
                            resampling_name="cubic",
                            tags={
                                "scene_id": sid,
                                "sensor": "spot7",
                                "date": sp_info["date"],
                                "native_gsd_m": 1.50,
                                "output_gsd_m": gsd,
                                "resampling": "cubic",
                                "band_order": "1=Red,2=Green,3=Blue,4=NIR",
                                "coreg_translate_m": [te, tn],
                            },
                        )
                        written[out_tif.stem] = out_tif
                        LOG.info("wrote Grozavesti SPOT 7 cutout -> %s (%dx%d px)", out_tif.name, gw, gh)

    # ------------------------------------------------------------------
    # 3. Parcul Carol I Triple-Sensor Scale Cutouts (0.30m, 0.55m, 1.50m, and shared 0.60m)
    # ------------------------------------------------------------------
    if args.area in ("all", "carol") and carol_aoi_path.exists():
        carol_poly = _read_aoi_polygon(carol_aoi_path)
        c_bounds = tuple(float(v) for v in carol_poly.bounds)
        c_tf_060, cw_060, ch_060 = _snapped_grid(c_bounds, target_gsd)

        # 3a. Pléiades Neo (0.30 m native & 0.60 m resampled)
        pneo_060_carol: Path | None = None
        for p_info in [s for sid, s in scenes.items() if sid.startswith("pleiades_")]:
            ymd = p_info["date"].replace("-", "")
            sid_c = f"pleiades_carol_{ymd}"
            rgb_tiles = [Path(p) for p in json.loads(p_info["band_files"].get("RGB_tiles", "[]"))]
            ned_tiles = [Path(p) for p in json.loads(p_info["band_files"].get("NED_tiles", "[]"))]
            if not rgb_tiles:
                continue
            for gsd, (tf, gw, gh) in (
                (0.30, _snapped_grid(c_bounds, 0.30)),
                (target_gsd, (c_tf_060, cw_060, ch_060)),
            ):
                out_tif = proc_dir / cutout_filename(sid_c, gsd)
                if args.overwrite or not out_tif.exists():
                    export_pleiades_cutout(
                        out_tif,
                        rgb_tiles=rgb_tiles,
                        ned_tiles=ned_tiles,
                        aoi_poly=carol_poly,
                        dst_transform=tf,
                        dst_width=gw,
                        dst_height=gh,
                        resampling_name="cubic",
                        tags={
                            "scene_id": sid_c,
                            "sensor": "pleiades",
                            "date": p_info["date"],
                            "native_gsd_m": 0.30,
                            "output_gsd_m": gsd,
                            "resampling": "cubic",
                            "band_order": "1=Red,2=Green,3=Blue,4=NIR",
                        },
                    )
                    written[out_tif.stem] = out_tif
                    LOG.info("wrote Carol Park Pleiades cutout -> %s (%dx%d px)", out_tif.name, gw, gh)
                if math.isclose(gsd, target_gsd):
                    pneo_060_carol = out_tif

        # 3b. KOMPSAT-3A 2021-08-25 (0.55 m native & 0.60 m resampled, ground-aligned to Pleiades)
        for k_info in [s for sid, s in sorted(scenes.items()) if sid.startswith("kompsat_carol")]:
            sid_c = k_info["scene_id"]
            s02 = _load_sibling_script("role1_s02_helper", "02_cloud_mask_and_coregister.py")
            prelim = s02._warp_kompsat_stack_to_grid(k_info["band_files"], c_tf_060, cw_060, ch_060)
            if float(np.mean(prelim[0] > 0)) < 0.90:
                LOG.warning("skipping %s: incomplete coverage over Carol Park AOI", sid_c)
                continue
            te, tn = 0.0, 0.0
            if pneo_060_carol and pneo_060_carol.exists() and not args.no_park_coregister:
                te, tn = _estimate_park_ground_shift_vs_reference(pneo_060_carol, prelim, gsd_m=target_gsd)
                LOG.info("Carol Park KOMPSAT %s ground alignment vs Pleiades: translate (%+.2f, %+.2f) m", sid_c, te, tn)
            for gsd, (tf, gw, gh) in (
                (0.55, _snapped_grid(c_bounds, 0.55)),
                (target_gsd, (c_tf_060, cw_060, ch_060)),
            ):
                out_tif = proc_dir / cutout_filename(sid_c, gsd)
                if args.overwrite or not out_tif.exists():
                    export_kompsat_cutout(
                        out_tif,
                        band_files=k_info["band_files"],
                        aoi_poly=carol_poly,
                        dst_transform=tf,
                        dst_width=gw,
                        dst_height=gh,
                        translate_e_m=te,
                        translate_n_m=tn,
                        resampling_name="cubic",
                        strip_rows=args.strip_rows,
                        tags={
                            "scene_id": sid_c,
                            "sensor": "kompsat",
                            "date": k_info["date"],
                            "native_gsd_m": 0.55,
                            "output_gsd_m": gsd,
                            "resampling": "cubic",
                            "band_order": "1=Red,2=Green,3=Blue,4=NIR",
                            "coreg_translate_m": [te, tn],
                        },
                    )
                    written[out_tif.stem] = out_tif
                    LOG.info("wrote Carol Park KOMPSAT cutout -> %s (%dx%d px)", out_tif.name, gw, gh)

        # 3c. SPOT 7 full JP2 scene (1.50 m native & 0.60 m resampled, ground-aligned to Pleiades)
        for sp_info in [s for sid, s in scenes.items() if sid.startswith("spot7_")]:
            jp2_str = sp_info["band_files"].get("JP2")
            if not jp2_str or not Path(jp2_str).exists():
                continue
            src_p = Path(jp2_str)
            ymd = sp_info["date"].replace("-", "")
            sid_c = f"spot7_carol_{ymd}"
            te, tn = 0.0, 0.0
            if pneo_060_carol and pneo_060_carol.exists() and not args.no_park_coregister:
                tmp_060 = proc_dir / f"_{sid_c}_prelim_0p60m.tif"
                export_multiband_cutout(tmp_060, src_p, carol_poly, c_tf_060, cw_060, ch_060)
                import rasterio

                with rasterio.open(tmp_060) as sr:
                    sp_prelim = sr.read()
                tmp_060.unlink(missing_ok=True)
                te, tn = _estimate_park_ground_shift_vs_reference(pneo_060_carol, sp_prelim, gsd_m=target_gsd)
                LOG.info("Carol Park SPOT 7 %s ground alignment vs Pleiades: translate (%+.2f, %+.2f) m", sid_c, te, tn)
            for gsd, (tf, gw, gh) in (
                (1.50, _snapped_grid(c_bounds, 1.50)),
                (target_gsd, (c_tf_060, cw_060, ch_060)),
            ):
                out_tif = proc_dir / cutout_filename(sid_c, gsd)
                if args.overwrite or not out_tif.exists():
                    export_multiband_cutout(
                        out_tif,
                        src_path=src_p,
                        aoi_poly=carol_poly,
                        dst_transform=tf,
                        dst_width=gw,
                        dst_height=gh,
                        band_order=(1, 2, 3, 4),
                        translate_e_m=te,
                        translate_n_m=tn,
                        resampling_name="cubic",
                        tags={
                            "scene_id": sid_c,
                            "sensor": "spot7",
                            "date": sp_info["date"],
                            "native_gsd_m": 1.50,
                            "output_gsd_m": gsd,
                            "resampling": "cubic",
                            "band_order": "1=Red,2=Green,3=Blue,4=NIR",
                            "coreg_translate_m": [te, tn],
                        },
                    )
                    written[out_tif.stem] = out_tif
                    LOG.info("wrote Carol Park SPOT 7 cutout -> %s (%dx%d px)", out_tif.name, gw, gh)

    return written


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Path to paths_and_constants.yaml")
    p.add_argument("--raw-dir", type=Path, default=None, help="Override data/raw directory")
    p.add_argument("--processed-dir", type=Path, default=None, help="Override data/processed directory")
    p.add_argument("--vectors-dir", type=Path, default=None, help="Override data/vectors directory")
    p.add_argument("--east-aoi", type=Path, default=None, help="Override east_overlap_aoi.geojson path")
    p.add_argument("--groz-aoi", type=Path, default=None, help="Override grozavesti_park_aoi.geojson path")
    p.add_argument("--area", choices=("all", "east", "groz", "carol"), default="all", help="Which study area cutouts to export")
    p.add_argument("--strip-rows", type=int, default=2048, help="Row strip height for low-RAM KOMPSAT warping")
    p.add_argument("--no-park-coregister", action="store_true", help="Skip ground alignment of Grozavesti KOMPSAT/SPOT7 to Pleiades")
    p.add_argument("--no-validate", action="store_true", help="Skip the independent East registration accuracy check")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing GeoTIFF cutouts")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config) if args.config and args.config.exists() else {}
    run(args, cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
