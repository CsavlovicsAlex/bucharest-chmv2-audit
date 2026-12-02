#!/usr/bin/env python3
"""
04_picf_radiometric_match.py  (Role 2 — Foundation Model & ML Lead)

Radiometric normalisation of the East KOMPSAT-3A pair on Pseudo-Invariant
Calibration Features (PICF roofs, INTERFACE.md §8.1) before CHMv2 inference,
so that RQ1 height differences between the 2021 (14.2 deg) and 2022 (24.5 deg)
scenes come from the viewing angle, not from colour / haze differences.

How it works
------------
1. Read the reference scene (2021) and the target scene (2022), bands R,G,B,
   plus their *_cloudmask.tif files if they exist (1 = exclude). Both scenes
   must be on an identical grid (CRS, transform, width, height).
2. Rasterize data/vectors/picf_roofs.geojson on that grid (pixel centre inside
   the polygon). A roof pixel is used only if it is valid (not nodata 0) in
   both scenes and not cloud-masked in either. Roofs with fewer than
   --min-roof-px usable pixels are skipped; fewer than --min-roofs left = error.
3. Per band, fit a correction target -> reference on the pooled roof pixels,
   in float on the original data (usually uint16, never on stretched data):
     moment    (default)  gain = std_ref / std_tgt,
                          offset = mean_ref - gain * mean_tgt
     histogram            quantile mapping (np.interp over the 1..99th
                          percentiles of the roof pixels), linearly
                          extrapolated outside that range
4. Apply the correction to the whole target scene.
5. Convert to uint8 with ONE shared stretch: per band lo/hi = 2nd/98th
   percentile of the valid, non-cloud pixels of the REFERENCE scene, applied
   to the reference, the corrected target and the uncorrected target.
   Valid pixels -> 1..255, nodata stays 0.
6. Write to data/processed/ (INTERFACE.md §6), same grid, 3 bands R,G,B,
   uint8, nodata 0:
     <name>_picf.tif   both scenes (reference: gain 1 / offset 0) -> Script 05
     <name>_raw8.tif   both scenes, same stretch, no matching   -> ablation
7. Quality report (log + GeoTIFF tags): per band roof mean/std of reference vs
   target before/after, roof-pixel RMSE before/after, and a leave-one-roof-out
   (LOO) check: fit on all roofs but one, measure the error on the left-out
   roof, average over roofs. The LOO "roof-mean error" is the number for the
   paper: how far, on average, an unseen invariant roof's mean brightness is
   from the reference after correction (in sensor DN and in uint8 levels of
   the shared stretch).

Usage
-----
  # defaults: the East pair and picf_roofs.geojson from the config paths
  python src/role2_modeling/04_picf_radiometric_match.py

  # explicit files / histogram matching / other output folder
  python src/role2_modeling/04_picf_radiometric_match.py \
      --reference data/processed/kompsat_east_20210729_0p60m.tif \
      --target    data/processed/kompsat_east_20220719_0p60m.tif \
      --roofs     data/vectors/picf_roofs.geojson \
      --method histogram --output-dir /tmp/picf

  # then run Script 05 on the two *_picf.tif files (no further stretch is applied there)

Notes
-----
* The roof pixels are pooled, so larger roofs weigh more in the fit.
* The roof-pixel RMSE also contains pixel-level misalignment (parallax of the
  roofs between 14.2 and 24.5 deg), so it never reaches 0; the roof-mean
  errors are the cleaner measure of the radiometric match.
* Cloud-masked pixels are excluded from the fit and the stretch statistics but
  are still written (Script 05 takes the cloud mask via --exclude-mask).
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

LOG = logging.getLogger("picf_match")

NODATA = 0
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "config" / "paths_and_constants.yaml"
DEFAULT_REFERENCE = "kompsat_east_20210729_0p60m.tif"   # 2021-07-29, 14.2 deg
DEFAULT_TARGET = "kompsat_east_20220719_0p60m.tif"      # 2022-07-19, 24.5 deg
DEFAULT_ROOFS = "picf_roofs.geojson"
BAND_NAMES = ("R", "G", "B")
HIST_TAIL_KNOTS = 10  # extrapolation slope is taken over the outer 10 quantile knots


# ---------------------------------------------------------------------------
# Core maths (pure numpy, unit-testable without rasterio)
# ---------------------------------------------------------------------------
def valid_mask(bands: np.ndarray, nodata: float = NODATA) -> np.ndarray:
    """(C, H, W) -> (H, W) bool: True where no band equals the nodata value."""
    return np.all(bands != nodata, axis=0)


def roof_pixel_mask(labels: np.ndarray, valid_ref: np.ndarray, valid_tgt: np.ndarray,
                    cloud_ref: np.ndarray | None = None, cloud_tgt: np.ndarray | None = None) -> np.ndarray:
    """Pixels usable for the fit: inside a roof, valid in both scenes, cloud-free in both."""
    m = (labels > 0) & valid_ref & valid_tgt
    if cloud_ref is not None:
        m &= ~cloud_ref.astype(bool)
    if cloud_tgt is not None:
        m &= ~cloud_tgt.astype(bool)
    return m


def select_roofs(labels_px: np.ndarray, min_px: int, min_roofs: int) -> tuple[dict[int, int], dict[int, int]]:
    """Split roof labels (one per usable pixel) into kept / skipped by pixel count.

    Returns (kept {label: n_px}, skipped {label: n_px}). Raises ValueError if
    fewer than `min_roofs` roofs are kept.
    """
    ids, counts = np.unique(labels_px[labels_px > 0], return_counts=True)
    kept = {int(i): int(c) for i, c in zip(ids, counts) if c >= min_px}
    skipped = {int(i): int(c) for i, c in zip(ids, counts) if c < min_px}
    if len(kept) < min_roofs:
        raise ValueError(f"only {len(kept)} PICF roofs have >= {min_px} usable pixels "
                         f"(need >= {min_roofs}); skipped: {skipped}")
    return kept, skipped


@dataclass
class BandCorrection:
    """Correction of one band, target DN -> reference DN (float)."""

    method: str
    gain: float = 1.0
    offset: float = 0.0
    x: np.ndarray | None = None      # histogram: target quantiles (strictly increasing)
    y: np.ndarray | None = None      # histogram: reference quantiles
    slope_lo: float = 1.0            # histogram: extrapolation below x[0]
    slope_hi: float = 1.0            # histogram: extrapolation above x[-1]
    extra: dict = field(default_factory=dict)

    def __call__(self, values: np.ndarray) -> np.ndarray:
        v = np.asarray(values, dtype=np.float64)
        if self.method == "identity":
            return v.copy()
        if self.method == "moment":
            return self.gain * v + self.offset
        if self.method == "histogram":
            out = np.interp(v, self.x, self.y)
            lo, hi = v < self.x[0], v > self.x[-1]
            out[lo] = self.y[0] + self.slope_lo * (v[lo] - self.x[0])
            out[hi] = self.y[-1] + self.slope_hi * (v[hi] - self.x[-1])
            return out
        raise ValueError(f"unknown correction method '{self.method}'")

    def describe(self) -> dict:
        if self.method == "histogram":
            return {"method": self.method,
                    "target_quantiles": [round(float(a), 4) for a in self.x],
                    "reference_quantiles": [round(float(b), 4) for b in self.y],
                    "slope_lo": round(self.slope_lo, 6), "slope_hi": round(self.slope_hi, 6), **self.extra}
        return {"method": self.method, "gain": round(self.gain, 6), "offset": round(self.offset, 4)}


def identity_correction() -> BandCorrection:
    return BandCorrection("identity")


def fit_moment(tgt: np.ndarray, ref: np.ndarray) -> BandCorrection:
    """gain = std_ref / std_tgt, offset = mean_ref - gain * mean_tgt."""
    tgt = np.asarray(tgt, np.float64)
    ref = np.asarray(ref, np.float64)
    s_t = tgt.std()
    if s_t <= 0:
        raise ValueError("target roof pixels have zero variance; cannot fit a gain")
    gain = float(ref.std() / s_t)
    return BandCorrection("moment", gain=gain, offset=float(ref.mean() - gain * tgt.mean()))


def fit_histogram(tgt: np.ndarray, ref: np.ndarray, q_range: tuple[float, float] = (1.0, 99.0),
                  q_step: float = 1.0, tail_knots: int = HIST_TAIL_KNOTS) -> BandCorrection:
    """Quantile mapping target -> reference over the q_range percentiles.

    Tied target quantiles (common with integer DN) are merged and their
    reference quantiles averaged, so x is strictly increasing. Outside
    [x0, xN] the map is extended linearly with the slope over the outer
    `tail_knots` knots (more stable than the last single segment).
    """
    tgt = np.asarray(tgt, np.float64)
    ref = np.asarray(ref, np.float64)
    qs = np.arange(q_range[0], q_range[1] + q_step / 2.0, q_step)
    xq = np.percentile(tgt, qs)
    yq = np.percentile(ref, qs)
    x, inv = np.unique(xq, return_inverse=True)
    y = np.bincount(inv, weights=yq) / np.bincount(inv)
    if x.size < 2:
        raise ValueError("target roof pixels are (almost) constant; cannot fit a quantile map")
    k = min(tail_knots, x.size - 1)
    slope_lo = float((y[k] - y[0]) / (x[k] - x[0]))
    slope_hi = float((y[-1] - y[-1 - k]) / (x[-1] - x[-1 - k]))
    return BandCorrection("histogram", x=x, y=y, slope_lo=slope_lo, slope_hi=slope_hi,
                          extra={"percentiles": [float(q_range[0]), float(q_range[1]), float(q_step)]})


def fit_corrections(tgt_px: np.ndarray, ref_px: np.ndarray, method: str = "moment",
                    **hist_kw) -> list[BandCorrection]:
    """Per-band fit on roof pixels. tgt_px, ref_px: (C, N)."""
    if tgt_px.shape != ref_px.shape or tgt_px.ndim != 2:
        raise ValueError(f"roof pixel arrays must both be (C, N), got {tgt_px.shape} / {ref_px.shape}")
    if tgt_px.shape[1] == 0:
        raise ValueError("no roof pixels to fit on")
    if method == "moment":
        return [fit_moment(t, r) for t, r in zip(tgt_px, ref_px)]
    if method == "histogram":
        return [fit_histogram(t, r, **hist_kw) for t, r in zip(tgt_px, ref_px)]
    raise ValueError(f"unknown method '{method}' (moment / histogram)")


def apply_corrections(bands: np.ndarray, corrections: Sequence[BandCorrection]) -> np.ndarray:
    """(C, ...) original DN -> (C, ...) float32 corrected DN."""
    if len(corrections) != bands.shape[0]:
        raise ValueError("one correction per band needed")
    return np.stack([c(b).astype(np.float32) for c, b in zip(corrections, bands)])


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2)))


def roof_quality(ref_px: np.ndarray, tgt_px: np.ndarray, tgt_corr_px: np.ndarray,
                 band_names: Sequence[str] = BAND_NAMES) -> list[dict]:
    """Per band: roof mean/std of ref and target before/after, roof-pixel RMSE before/after."""
    rows = []
    for i, (r, t, c) in enumerate(zip(ref_px, tgt_px, tgt_corr_px)):
        r, t, c = (np.asarray(a, np.float64) for a in (r, t, c))
        rows.append({
            "band": band_names[i] if i < len(band_names) else str(i + 1),
            "ref_mean": round(float(r.mean()), 3), "ref_std": round(float(r.std()), 3),
            "tgt_mean_before": round(float(t.mean()), 3), "tgt_std_before": round(float(t.std()), 3),
            "tgt_mean_after": round(float(c.mean()), 3), "tgt_std_after": round(float(c.std()), 3),
            "rmse_before": round(_rmse(t, r), 3), "rmse_after": round(_rmse(c, r), 3),
        })
    return rows


def leave_one_roof_out(ref_px: np.ndarray, tgt_px: np.ndarray, labels_px: np.ndarray,
                       method: str = "moment", band_names: Sequence[str] = BAND_NAMES,
                       **hist_kw) -> dict:
    """Fit on all roofs but one, evaluate on the left-out roof, average over roofs.

    ref_px, tgt_px: (C, N) roof pixels; labels_px: (N,) roof label per pixel.
    Per band and per left-out roof:
      roof-mean error = |mean(corrected target) - mean(reference)| on that roof
      pixel RMSE      = RMSE(corrected target, reference) on that roof
    The same numbers without correction ("before") are given for comparison.
    Returns {"n_roofs", "per_band": [...], "per_roof": [...]}.
    """
    roofs = np.unique(labels_px)
    if roofs.size < 2:
        raise ValueError("leave-one-roof-out needs at least 2 roofs")
    per_roof = []
    for rid in roofs:
        test = labels_px == rid
        corr = fit_corrections(tgt_px[:, ~test], ref_px[:, ~test], method, **hist_kw)
        pred = apply_corrections(tgt_px[:, test], corr)
        rec = {"roof": int(rid), "n_px": int(test.sum()), "bands": []}
        for b in range(ref_px.shape[0]):
            r = ref_px[b, test].astype(np.float64)
            t = tgt_px[b, test].astype(np.float64)
            p = pred[b].astype(np.float64)
            rec["bands"].append({
                "mean_err_before": float(t.mean() - r.mean()), "mean_err_after": float(p.mean() - r.mean()),
                "rmse_before": _rmse(t, r), "rmse_after": _rmse(p, r),
            })
        per_roof.append(rec)

    per_band = []
    for b in range(ref_px.shape[0]):
        col = [rec["bands"][b] for rec in per_roof]
        per_band.append({
            "band": band_names[b] if b < len(band_names) else str(b + 1),
            "mae_roof_mean_before": round(float(np.mean([abs(c["mean_err_before"]) for c in col])), 4),
            "mae_roof_mean_after": round(float(np.mean([abs(c["mean_err_after"]) for c in col])), 4),
            "rmse_px_before": round(float(np.mean([c["rmse_before"] for c in col])), 4),
            "rmse_px_after": round(float(np.mean([c["rmse_after"] for c in col])), 4),
        })
    for rec in per_roof:
        for c in rec["bands"]:
            for k in c:
                c[k] = round(c[k], 4)
    return {"n_roofs": int(roofs.size), "method": method, "per_band": per_band, "per_roof": per_roof}


def stretch_params(ref_bands: np.ndarray, ref_ok: np.ndarray,
                   percentiles: tuple[float, float] = (2.0, 98.0)) -> tuple[np.ndarray, np.ndarray]:
    """Per-band lo/hi = percentiles of the reference's valid, non-cloud pixels."""
    if not ref_ok.any():
        raise ValueError("reference scene has no valid, cloud-free pixels for the stretch")
    lo, hi = [], []
    for band in ref_bands:
        a, b = np.percentile(band[ref_ok], percentiles)
        if b <= a:
            raise ValueError(f"degenerate stretch range lo={a} hi={b}")
        lo.append(float(a))
        hi.append(float(b))
    return np.array(lo), np.array(hi)


def stretch_to_uint8(bands: np.ndarray, valid: np.ndarray, lo: Sequence[float], hi: Sequence[float]) -> np.ndarray:
    """(C, H, W) float -> (C, H, W) uint8: valid pixels linearly to 1..255, invalid -> 0."""
    out = np.zeros(bands.shape, dtype=np.uint8)
    for i, band in enumerate(bands):
        scaled = (band.astype(np.float32) - lo[i]) / np.float32(hi[i] - lo[i])
        v = 1.0 + np.round(np.clip(scaled, 0.0, 1.0) * 254.0)
        out[i] = np.where(valid, v, NODATA).astype(np.uint8)
    return out


def dn_to_uint8_levels(dn: float, lo: float, hi: float) -> float:
    """Size of a DN difference in uint8 levels of the shared stretch."""
    return float(dn) * 254.0 / float(hi - lo)


# ---------------------------------------------------------------------------
# I/O (rasterio / geopandas imported lazily)
# ---------------------------------------------------------------------------
def load_config(path: Path) -> dict:
    import yaml

    with open(path) as f:
        return yaml.safe_load(f) or {}


def read_scene(path: Path, bands: Sequence[int]) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return (bands (C,H,W) original dtype, valid (H,W) bool, georef)."""
    import rasterio

    with rasterio.open(path) as src:
        idx = list(bands)
        if src.count < max(idx):
            raise ValueError(f"{path.name}: has {src.count} bands, asked for {idx}")
        data = src.read(idx)
        masks = src.read_masks(idx)
        georef = {"crs": src.crs, "transform": src.transform, "width": src.width, "height": src.height}
    valid = valid_mask(data) & np.all(masks > 0, axis=0)
    return data, valid, georef


def same_grid(a: dict, b: dict) -> bool:
    return (a["crs"] == b["crs"] and a["transform"] == b["transform"]
            and a["width"] == b["width"] and a["height"] == b["height"])


def grid_str(g: dict) -> str:
    t = g["transform"]
    return f"{g['crs']} {g['width']}x{g['height']} origin ({t.c:.2f}, {t.f:.2f}) px ({t.a:.3f}, {t.e:.3f})"


def read_cloudmask(path: Path, georef: dict) -> np.ndarray:
    import rasterio

    with rasterio.open(path) as src:
        g = {"crs": src.crs, "transform": src.transform, "width": src.width, "height": src.height}
        if not same_grid(g, georef):
            raise ValueError(f"cloud mask {path.name} is not on the scene grid:\n"
                             f"  mask : {grid_str(g)}\n  scene: {grid_str(georef)}")
        return src.read(1) == 1  # 1 = cloud / shadow (INTERFACE.md §5.2)


def rasterize_roofs(path: Path, georef: dict) -> tuple[np.ndarray, dict[int, int], dict[int, str]]:
    """Burn PICF roofs on the grid. Returns (labels int32 (H,W), label->roof_id, roof_id->material).

    Labels are 1..N in file order (0 = no roof), so a roof_id of 0 is fine.
    A pixel belongs to a roof if its centre is inside the polygon.
    """
    import geopandas as gpd
    from rasterio.features import rasterize

    gdf = gpd.read_file(path)
    if "roof_id" not in gdf.columns:
        raise ValueError(f"{path.name}: missing required attribute 'roof_id' (INTERFACE.md §8)")
    if gdf["roof_id"].duplicated().any():
        dups = sorted(gdf.loc[gdf["roof_id"].duplicated(), "roof_id"].tolist())
        raise ValueError(f"{path.name}: roof_id must be unique, duplicates: {dups}")
    if gdf.crs is None or gdf.crs != georef["crs"]:
        raise ValueError(f"{path.name}: CRS {gdf.crs} != scene CRS {georef['crs']}")
    if "material" not in gdf.columns:
        LOG.warning("%s: no 'material' attribute (INTERFACE.md §8)", path.name)
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty]
    label_to_id = {i + 1: int(rid) for i, rid in enumerate(gdf["roof_id"])}
    materials = {int(r): str(mat) for r, mat in zip(gdf["roof_id"], gdf.get("material", ["?"] * len(gdf)))}
    shapes = [(geom, i + 1) for i, geom in enumerate(gdf.geometry)]
    labels = rasterize(shapes, out_shape=(georef["height"], georef["width"]),
                       transform=georef["transform"], fill=0, dtype="int32", all_touched=False)
    return labels, label_to_id, materials


def write_rgb8(path: Path, data: np.ndarray, georef: dict, tags: dict) -> None:
    import rasterio
    from rasterio.enums import ColorInterp

    profile = {
        "driver": "GTiff", "dtype": "uint8", "count": data.shape[0],
        "width": georef["width"], "height": georef["height"],
        "crs": georef["crs"], "transform": georef["transform"],
        "nodata": NODATA, "compress": "deflate", "predictor": 2, "BIGTIFF": "IF_SAFER",
        "photometric": "RGB",
    }
    if georef["width"] >= 256 and georef["height"] >= 256:
        profile.update(tiled=True, blockxsize=256, blockysize=256)
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data)
        for i, name in enumerate(("red", "green", "blue")[:data.shape[0]]):
            dst.set_band_description(i + 1, name)
        dst.colorinterp = [ColorInterp.red, ColorInterp.green, ColorInterp.blue][:data.shape[0]]
        dst.update_tags(**{k: (v if isinstance(v, str) else json.dumps(v)) for k, v in tags.items()})


def default_mask_path(scene: Path) -> Path:
    return scene.with_name(f"{scene.stem}_cloudmask.tif")


def output_paths(ref: Path, tgt: Path, out_dir: Path) -> dict[str, Path]:
    return {
        "reference_picf": out_dir / f"{ref.stem}_picf.tif",
        "target_picf": out_dir / f"{tgt.stem}_picf.tif",
        "reference_raw8": out_dir / f"{ref.stem}_raw8.tif",
        "target_raw8": out_dir / f"{tgt.stem}_raw8.tif",
    }


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def _log_report(quality: list[dict], loo: dict) -> None:
    LOG.info("Roof statistics (sensor DN, all used roof pixels)")
    LOG.info("  band | ref mean/std      | tgt before mean/std | tgt after mean/std | RMSE before -> after")
    for q in quality:
        LOG.info("  %-4s | %8.1f / %6.1f | %8.1f / %6.1f   | %8.1f / %6.1f  | %7.1f -> %7.1f",
                 q["band"], q["ref_mean"], q["ref_std"], q["tgt_mean_before"], q["tgt_std_before"],
                 q["tgt_mean_after"], q["tgt_std_after"], q["rmse_before"], q["rmse_after"])
    LOG.info("Leave-one-roof-out (%d roofs, %s): mean |roof-mean error| on the left-out roof",
             loo["n_roofs"], loo["method"])
    LOG.info("  band | before (DN / uint8 lv) | after (DN / uint8 lv) | pixel RMSE before -> after (DN)")
    for i, b in enumerate(loo["per_band"]):
        LOG.info("  %-4s | %8.2f / %5.2f      | %8.2f / %5.2f     | %7.1f -> %7.1f",
                 b["band"], b["mae_roof_mean_before"], b["mae_roof_mean_before_uint8"],
                 b["mae_roof_mean_after"], b["mae_roof_mean_after_uint8"],
                 b["rmse_px_before"], b["rmse_px_after"])


def run(args, cfg: dict) -> dict[str, Path]:
    """Full Script 04 pipeline. Returns the written paths (empty if skipped)."""
    processed = REPO_ROOT / cfg.get("paths", {}).get("processed", "data/processed")
    vectors = REPO_ROOT / cfg.get("paths", {}).get("vectors", "data/vectors")
    ref_path = args.reference or processed / DEFAULT_REFERENCE
    tgt_path = args.target or processed / DEFAULT_TARGET
    roofs_path = args.roofs or vectors / DEFAULT_ROOFS
    out_dir = args.output_dir or processed
    for p in (ref_path, tgt_path, roofs_path):
        if not p.exists():
            raise FileNotFoundError(p)

    outs = output_paths(ref_path, tgt_path, out_dir)
    existing = [p.name for p in outs.values() if p.exists()]
    if existing and not args.overwrite:
        LOG.info("skip: %s exist (use --overwrite)", ", ".join(existing))
        return {}

    # 1. scenes, grid check, cloud masks ----------------------------------
    ref, valid_ref, g_ref = read_scene(ref_path, args.bands)
    tgt, valid_tgt, g_tgt = read_scene(tgt_path, args.bands)
    if not same_grid(g_ref, g_tgt):
        raise ValueError("reference and target are not on an identical grid (INTERFACE.md §5.1):\n"
                         f"  reference: {grid_str(g_ref)}\n  target   : {grid_str(g_tgt)}")
    expected_crs = cfg.get("crs", "EPSG:32635")
    if g_ref["crs"] is None or g_ref["crs"].to_string() != expected_crs:
        raise ValueError(f"scene CRS {g_ref['crs']} != {expected_crs} (INTERFACE.md §1)")
    LOG.info("reference %s, target %s: %dx%d px, dtype %s, bands %s",
             ref_path.name, tgt_path.name, g_ref["width"], g_ref["height"], ref.dtype, list(args.bands))

    masks: dict[str, str | None] = {}
    clouds = []
    for key, scene, override in (("reference", ref_path, args.reference_mask),
                                 ("target", tgt_path, args.target_mask)):
        mpath = None if args.no_cloudmask else (override or default_mask_path(scene))
        if mpath is not None and mpath.exists():
            c = read_cloudmask(mpath, g_ref)
            LOG.info("  %s cloud mask %s: %.2f%% masked", key, mpath.name, 100 * c.mean())
        else:
            if override is not None:
                raise FileNotFoundError(override)
            c = None
            LOG.warning("  no cloud mask for %s (%s)", key, mpath.name if mpath else "--no-cloudmask")
        masks[key] = mpath.name if c is not None else None
        clouds.append(c)
    cloud_ref, cloud_tgt = clouds

    # 2. roofs -------------------------------------------------------------
    labels, label_to_id, materials = rasterize_roofs(roofs_path, g_ref)
    usable = roof_pixel_mask(labels, valid_ref, valid_tgt, cloud_ref, cloud_tgt)
    labels_px_all = labels[usable]
    n_in_file = len(label_to_id)
    # roofs that got no usable pixel at all are also "skipped"
    counts_all = {lab: int((labels_px_all == lab).sum()) for lab in label_to_id}
    kept, _ = select_roofs(labels_px_all, args.min_roof_px, 0)
    skipped = {label_to_id[lab]: n for lab, n in counts_all.items() if lab not in kept}
    for rid, n in sorted(skipped.items()):
        LOG.warning("  skip roof_id %s: %d usable px < %d", rid, n, args.min_roof_px)
    if len(kept) < args.min_roofs:
        raise ValueError(f"only {len(kept)} of {n_in_file} PICF roofs have >= {args.min_roof_px} usable "
                         f"pixels (need >= {args.min_roofs})")
    sel = usable & np.isin(labels, list(kept))
    labels_px = labels[sel]
    ref_px = ref[:, sel].astype(np.float64)
    tgt_px = tgt[:, sel].astype(np.float64)
    used_ids = sorted(label_to_id[lab] for lab in kept)
    mat_count: dict[str, int] = {}
    for rid in used_ids:
        mat_count[materials.get(rid, "?")] = mat_count.get(materials.get(rid, "?"), 0) + 1
    LOG.info("PICF roofs: %d in file, %d used (%s), %d skipped, %d roof pixels",
             n_in_file, len(kept), mat_count, len(skipped), labels_px.size)

    # 3. fit -------------------------------------------------------------
    hist_kw = {"q_range": tuple(args.hist_range), "q_step": args.hist_step} if args.method == "histogram" else {}
    corrections = fit_corrections(tgt_px, ref_px, args.method, **hist_kw)
    for name, c in zip(BAND_NAMES, corrections):
        if c.method == "moment":
            LOG.info("  %s: gain %.4f, offset %.2f DN", name, c.gain, c.offset)
        else:
            LOG.info("  %s: quantile map with %d knots, tail slopes %.3f / %.3f",
                     name, c.x.size, c.slope_lo, c.slope_hi)

    # 7. quality ---------------------------------------------------------
    tgt_corr_px = apply_corrections(tgt_px, corrections)
    quality = roof_quality(ref_px, tgt_px, tgt_corr_px)
    loo = leave_one_roof_out(ref_px, tgt_px, labels_px, args.method, **hist_kw)
    for rec in loo["per_roof"]:
        rec["roof_id"] = label_to_id[rec.pop("roof")]

    # 4./5. stretch & apply ------------------------------------------------
    ref_ok = valid_ref & (~cloud_ref if cloud_ref is not None else True)
    lo, hi = stretch_params(ref, ref_ok, tuple(args.percentiles))
    for i, b in enumerate(loo["per_band"]):
        b["mae_roof_mean_before_uint8"] = round(dn_to_uint8_levels(b["mae_roof_mean_before"], lo[i], hi[i]), 3)
        b["mae_roof_mean_after_uint8"] = round(dn_to_uint8_levels(b["mae_roof_mean_after"], lo[i], hi[i]), 3)
    _log_report(quality, loo)

    ref8 = stretch_to_uint8(ref, valid_ref, lo, hi)
    tgt_raw8 = stretch_to_uint8(tgt, valid_tgt, lo, hi)
    tgt_picf8 = np.zeros_like(tgt_raw8)
    for i, c in enumerate(corrections):  # band by band to keep memory down
        tgt_picf8[i] = stretch_to_uint8(c(tgt[i])[None].astype(np.float32), valid_tgt, lo[i:i + 1], hi[i:i + 1])[0]

    # 6. write -------------------------------------------------------------
    common = {
        "reference_file": ref_path.name, "target_file": tgt_path.name,
        "reference_cloudmask": masks["reference"] or "none", "target_cloudmask": masks["target"] or "none",
        "roofs_file": roofs_path.name, "bands_in": list(args.bands), "bands_out": "1=R 2=G 3=B",
        "stretch": "shared linear, reference percentiles of valid non-cloud px, valid -> 1..255, nodata 0",
        "stretch_percentiles": list(args.percentiles),
        "stretch_lo": [round(float(v), 4) for v in lo], "stretch_hi": [round(float(v), 4) for v in hi],
        "picf_method": args.method,
        "picf_corrections": [c.describe() for c in corrections],
        "picf_roof_count": len(kept), "picf_roof_pixel_count": int(labels_px.size),
        "picf_roofs_used": used_ids, "picf_roofs_skipped": {str(k): v for k, v in sorted(skipped.items())},
        "picf_min_roof_px": args.min_roof_px,
        "picf_quality": quality,
        "picf_loo": {"n_roofs": loo["n_roofs"], "method": loo["method"], "per_band": loo["per_band"]},
        "picf_loo_per_roof": loo["per_roof"],
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "script": Path(__file__).name,
    }
    if args.method == "moment":
        common["picf_gains"] = [round(c.gain, 6) for c in corrections]
        common["picf_offsets"] = [round(c.offset, 4) for c in corrections]

    def tags(role: str, applied: str, **extra) -> dict:
        return {"role": role, "correction_applied": applied, **extra, **common}

    ident = {"picf_applied_gains": [1.0] * len(corrections), "picf_applied_offsets": [0.0] * len(corrections)}
    write_rgb8(outs["reference_picf"], ref8, g_ref, tags("reference", "none (reference: gain 1, offset 0)", **ident))
    write_rgb8(outs["target_picf"], tgt_picf8, g_ref, tags("target", f"picf {args.method}"))
    write_rgb8(outs["reference_raw8"], ref8, g_ref, tags("reference", "none (raw8 ablation)", **ident))
    write_rgb8(outs["target_raw8"], tgt_raw8, g_ref, tags("target", "none (raw8 ablation)", **ident))
    for p in outs.values():
        LOG.info("  -> %s", p)
    return outs


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--reference", type=Path, help=f"default: <paths.processed>/{DEFAULT_REFERENCE}")
    p.add_argument("--target", type=Path, help=f"default: <paths.processed>/{DEFAULT_TARGET}")
    p.add_argument("--roofs", type=Path, help=f"default: <paths.vectors>/{DEFAULT_ROOFS}")
    p.add_argument("--output-dir", type=Path, help="default: paths.processed from config")
    p.add_argument("--reference-mask", type=Path, help="default: <reference stem>_cloudmask.tif if it exists")
    p.add_argument("--target-mask", type=Path, help="default: <target stem>_cloudmask.tif if it exists")
    p.add_argument("--no-cloudmask", action="store_true", help="ignore cloud masks")
    p.add_argument("--bands", type=int, nargs=3, metavar=("R", "G", "B"), default=[1, 2, 3],
                   help="1-based band indices of R,G,B (default 1 2 3)")
    p.add_argument("--method", choices=["moment", "histogram"], default="moment")
    p.add_argument("--hist-range", type=float, nargs=2, metavar=("LO", "HI"), default=[1.0, 99.0],
                   help="histogram: percentile range of the quantile map (default 1 99)")
    p.add_argument("--hist-step", type=float, default=1.0, help="histogram: percentile step (default 1)")
    p.add_argument("--min-roof-px", type=int, default=200, help="skip roofs with fewer usable pixels")
    p.add_argument("--min-roofs", type=int, default=10, help="fail if fewer roofs remain")
    p.add_argument("--percentiles", type=float, nargs=2, metavar=("LO", "HI"), default=[2.0, 98.0],
                   help="shared stretch percentiles of the reference (default 2 98)")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    cfg = load_config(args.config) if args.config.exists() else {}
    try:
        run(args, cfg)
    except Exception as e:
        LOG.error("PICF matching failed: %s", e)
        if args.verbose:
            LOG.exception(e)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
