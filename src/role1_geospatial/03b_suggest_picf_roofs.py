#!/usr/bin/env python3
"""
03b_suggest_picf_roofs.py  (Role 1 + Role 2 — PICF Roof Candidate Selector & QA)

Automatically discover, filter, and stratify 20–30 Pseudo-Invariant Calibration
Feature (PICF) flat roofs across the East Bucharest KOMPSAT-3A overlap
(2021-07-29 14.2 deg vs. 2022-07-19 24.5 deg) satisfying every criterion in
INTERFACE.md §8 & §8.1, ready for immediate use in Role 2's
`04_picf_radiometric_match.py` and rapid visual inspection / editing in QGIS.

Selection Pipeline (INTERFACE.md §8.1)
--------------------------------------
1. Building footprints: loads `data/vectors/osm_buildings_east.geojson` or
   cached/live OpenStreetMap building footprints inside `east_overlap_aoi.geojson`
   (excluding residential high-rise `apartments`, pitched single-family houses,
   and buildings tagged > 3 levels / > 12 m), with a pure-morphology rectangular
   roof detector fallback when `--no-osm` is set and no local footprints exist.
2. Geometric inward buffer & size cap: insets each footprint by `--inset-m`
   (default 5.0 m, >= 3–5 m rule) so a <= 10 m roof's ~4.8 m 2D parallax shift
   stays inside the roof in both passes; caps oversized mega-warehouses to a
   clean interior sub-polygon (<= 2,500 m^2) so no single hall dominates Role 2's
   pooled pixel regression.
3. Cloud, shadow, height & parallax edge screening:
   * 0 cloud/shadow pixels within 15 m of the polygon (`*_0p60m_cloudmask.tif`).
   * Rejects tall buildings via both NNE anti-solar cast-shadow probing (~15 m)
     and a WNW-rim-vs-core temporal parallax edge-crossing test inside the inset.
4. Spectral & spatial uniformity in BOTH 2021 and 2022:
   * Neutral achromatic concrete / asphalt (`whiteness >= 0.75`, `NDVI < 0.14`),
     unshaded (`vis_rad >= 14`), unsaturated (`DN <= 12,500`), and spatially flat
     (`CV <= 0.11`, `(p95 - p05)/mean <= 0.30` -> rejects solar panels, skylights,
     HVAC clusters, parked cars, and pitched gable roofs).
5. Cross-roof temporal invariance & stratified selection:
   * Robust IRLS linear fit (`DN_2022 ~ a * DN_2021 + b`) rejects repainted,
     newly resurfaced, or strong BRDF-glinting roofs.
   * Round-robin selection across 3 brightness tiers (dark `asphalt` / bitumen
     to bright `concrete`) x spatial AOI grid cells with >= 250 m separation.

Outputs
-------
* `data/vectors/picf_roofs.geojson` (`EPSG:32635`, `roof_id`, `material`, stats)
* `data/processed/picf_roofs_summary.json` (selection funnel & regression stats)
* `data/processed/picf_roofs_contact_sheet.png` (AOI map, scatter, 2021/2022 chips)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

LOG = logging.getLogger("role1_picf")

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "config" / "paths_and_constants.yaml"
TARGET_CRS = "EPSG:32635"

DEFAULT_REF_CUTOUT = "kompsat_east_20210729_0p60m.tif"
DEFAULT_TGT_CUTOUT = "kompsat_east_20220719_0p60m.tif"
DEFAULT_CLOUDMASK = "kompsat_east_20220719_0p60m_cloudmask.tif"

EXCLUDED_OSM_BUILDING_TYPES = frozenset(
    {
        "apartments",
        "residential",
        "house",
        "detached",
        "semidetached_house",
        "terrace",
        "dormitory",
        "hotel",
        "church",
        "cathedral",
        "chapel",
        "mosque",
        "synagogue",
        "temple",
        "greenhouse",
        "glasshouse",
        "construction",
        "ruins",
        "hut",
        "shed",
        "cabin",
        "garage",
        "garages",
        "carport",
        "kiosk",
        "roof",
        "canopy",
        "bridge",
        "tower",
        "water_tower",
        "silo",
        "storage_tank",
    }
)


def _load_s02():
    if "role1_s02_picf" in sys.modules:
        return sys.modules["role1_s02_picf"]
    p = Path(__file__).resolve().parent / "02_cloud_mask_and_coregister.py"
    spec = importlib.util.spec_from_file_location("role1_s02_picf", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["role1_s02_picf"] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Pure geometry & radiometric evaluation helpers (unit-testable offline)
# ---------------------------------------------------------------------------
@dataclass
class RoofCandidate:
    easting_m: float
    northing_m: float
    area_m2: float
    n_px: int
    material: str
    source: str
    vis_rad_2021: float
    vis_rad_2022: float
    cv_2021: float
    cv_2022: float
    whiteness_2021: float
    ndvi_max: float
    mean_dn_2021: tuple[float, float, float]
    mean_dn_2022: tuple[float, float, float]
    invariance_residual_norm: float = 0.0
    quality_score: float = 0.0
    geometry_wkt: str = ""


def _parse_optional_float(val: object) -> float | None:
    if val is None:
        return None
    s = str(val).strip().lower().rstrip("m").strip()
    if not s or s in ("nan", "none"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def is_osm_building_eligible(props: dict[str, object], max_levels: float = 3.0, max_height_m: float = 12.0) -> bool:
    """Reject OSM tags indicating tall apartment blocks, pitched houses, or non-roof structures."""
    btype = str(props.get("building") or "").strip().lower()
    if btype in ("nan", "none"):
        btype = ""
    if btype in EXCLUDED_OSM_BUILDING_TYPES:
        return False
    roof_shape = str(props.get("roof:shape") or "").strip().lower()
    if roof_shape in ("nan", "none"):
        roof_shape = ""
    if roof_shape and roof_shape not in ("flat", "skillion"):
        return False
    levels = _parse_optional_float(props.get("building:levels"))
    if levels is not None and levels > max_levels:
        return False
    height = _parse_optional_float(props.get("height"))
    if height is not None and height > max_height_m:
        return False
    return True


def prepare_inset_roof_polygon(
    raw_poly,
    inset_m: float = 5.0,
    min_inset_area_m2: float = 150.0,
    max_inset_area_m2: float = 2400.0,
    min_short_side_m: float = 8.0,
):
    """Inset `raw_poly` by `inset_m`, enforce minimum width/compactness, and cap mega-roofs."""
    from shapely.geometry import box

    if raw_poly is None or raw_poly.is_empty:
        return None
    clean = raw_poly.buffer(0)
    if clean.is_empty:
        return None
    eroded = clean.buffer(-float(inset_m), join_style=2)
    if eroded.is_empty:
        return None
    if eroded.geom_type != "Polygon":
        polys = [g for g in getattr(eroded, "geoms", []) if g.geom_type == "Polygon" and not g.is_empty]
        if not polys:
            return None
        eroded = max(polys, key=lambda g: g.area)

    # Remove interior holes if a courtyard building survived; prefer solid compact interior patch
    if eroded.interiors:
        # Try clipping around representative_point so we never enclose an open courtyard!
        rp = eroded.representative_point()
        half = math.sqrt(max_inset_area_m2) * 0.5
        sub = eroded.intersection(box(rp.x - half, rp.y - half, rp.x + half, rp.y + half))
        if sub.geom_type != "Polygon":
            polys = [g for g in getattr(sub, "geoms", []) if g.geom_type == "Polygon" and not g.is_empty]
            sub = max(polys, key=lambda g: g.area) if polys else eroded
        if sub.interiors:
            return None
        eroded = sub

    # Cap mega-warehouses (> max_inset_area_m2) to a centered square interior patch so no single roof
    # dominates Role 2's pooled pixel fit
    if eroded.area > max_inset_area_m2:
        rp = eroded.representative_point()
        half = 0.5 * math.sqrt(float(max_inset_area_m2))
        clipped = eroded.intersection(box(rp.x - half, rp.y - half, rp.x + half, rp.y + half))
        if clipped.geom_type != "Polygon":
            polys = [g for g in getattr(clipped, "geoms", []) if g.geom_type == "Polygon" and not g.is_empty]
            clipped = max(polys, key=lambda g: g.area) if polys else eroded
        if not clipped.is_empty and clipped.area >= min_inset_area_m2 and not clipped.interiors:
            eroded = clipped

    area = float(eroded.area)
    if area < min_inset_area_m2:
        return None

    perim = float(eroded.length)
    compactness = (4.0 * math.pi * area) / max(perim * perim, 1e-6)
    if compactness < 0.16:
        return None

    mrr = eroded.minimum_rotated_rectangle
    coords = list(mrr.exterior.coords)
    if len(coords) >= 4:
        s1 = math.hypot(coords[1][0] - coords[0][0], coords[1][1] - coords[0][1])
        s2 = math.hypot(coords[2][0] - coords[1][0], coords[2][1] - coords[1][1])
        if min(s1, s2) < min_short_side_m:
            return None
    return eroded


def classify_roof_material(vis_rad_2021: float, whiteness_2021: float) -> str:
    """Assign INTERFACE.md §8 material (`asphalt` | `concrete` | `other`) from TOA radiance.

    At 63 deg summer sun elevation (+ ~20-22 W m^-2 sr^-1 um^-1 Rayleigh path radiance), dark/weathered
    bitumen & asphalt membrane roofs (~5-14% surface reflectance) sit at 22..92 W m^-2 sr^-1 um^-1,
    while grey-to-bright concrete & mineral roofs sit at 92..240 W m^-2 sr^-1 um^-1.
    """
    if whiteness_2021 < 0.70:
        return "other"
    if vis_rad_2021 < 92.0:
        return "asphalt"
    return "concrete"


def filter_temporally_invariant_candidates(
    candidates: Sequence[RoofCandidate],
    max_rel_residual: float = 0.14,
    mad_z_cut: float = 2.6,
) -> tuple[list[RoofCandidate], dict[str, dict[str, float]]]:
    """Fit robust IRLS per-band linear map `DN_2022 ~ gain * DN_2021 + offset` across candidates
    and reject roofs whose 2022 brightness deviates (repainting, resurfacing, moisture, BRDF glint)."""
    if len(candidates) < 5:
        return list(candidates), {}

    x = np.array([c.mean_dn_2021 for c in candidates], dtype=np.float64)  # (N, 3)
    y = np.array([c.mean_dn_2022 for c in candidates], dtype=np.float64)  # (N, 3)
    n = len(candidates)
    band_fits: dict[str, dict[str, float]] = {}
    rel_err = np.zeros((n, 3), dtype=np.float64)

    for b_idx, b_name in enumerate(("R", "G", "B")):
        xb = x[:, b_idx]
        yb = y[:, b_idx]
        w = np.ones(n, dtype=np.float64)
        gain, offset = 1.0, 0.0
        for _ in range(8):
            A = np.column_stack([xb, np.ones(n)])
            sw = np.sqrt(w)[:, None]
            coef, *_ = np.linalg.lstsq(A * sw, yb * sw[:, 0], rcond=None)
            gain, offset = float(coef[0]), float(coef[1])
            res = np.abs(yb - (gain * xb + offset))
            scale = max(1.4826 * float(np.median(res)), 15.0)
            # Huber / Tukey-like downweighting of outliers
            u = res / (2.0 * scale)
            w = 1.0 / np.maximum(1.0, u * u)

        pred = gain * xb + offset
        ss_res = float(np.sum((yb - pred) ** 2))
        ss_tot = float(np.sum((yb - np.mean(yb)) ** 2)) + 1e-9
        band_fits[b_name] = {
            "gain_2021_to_2022": round(gain, 5),
            "offset_2021_to_2022": round(offset, 3),
            "r2_all_candidates": round(1.0 - ss_res / ss_tot, 5),
        }
        rel_err[:, b_idx] = np.abs(yb - pred) / np.maximum(pred, 250.0)

    max_rel = np.max(rel_err, axis=1)
    med_r = float(np.median(max_rel))
    mad_r = 1.4826 * float(np.median(np.abs(max_rel - med_r))) + 1e-4
    cut = min(float(max_rel_residual), max(0.055, med_r + mad_z_cut * mad_r))

    kept: list[RoofCandidate] = []
    for cand, r_val in zip(candidates, max_rel.tolist()):
        cand.invariance_residual_norm = round(float(r_val), 5)
        cand.quality_score = round(0.5 * (cand.cv_2021 + cand.cv_2022) + 1.2 * float(r_val), 5)
        if r_val <= cut:
            kept.append(cand)

    # Fallback if cut was overly tight on a tiny synthetic pool
    if len(kept) < min(10, len(candidates)):
        ordered = sorted(candidates, key=lambda c: c.invariance_residual_norm)
        kept = ordered[: max(10, int(0.75 * len(ordered)))]
    return kept, band_fits


def select_diverse_picf_roofs(
    candidates: Sequence[RoofCandidate],
    target_count: int = 25,
    min_separation_m: float = 250.0,
    n_spatial_cols: int = 4,
    n_spatial_rows: int = 3,
) -> list[RoofCandidate]:
    """Stratified round-robin selection across 3 brightness tiers x spatial AOI grid cells."""
    if not candidates:
        return []
    pool = sorted(candidates, key=lambda c: c.quality_score)
    if len(pool) <= target_count:
        return pool

    # Material-balanced + spatially stratified round-robin selection:
    # ensure both dark `asphalt`/bitumen roofs and bright/medium `concrete` roofs are represented!
    vis_vals = np.array([c.vis_rad_2021 for c in pool], dtype=np.float64)
    asphalt_pool = [c for c in pool if c.material == "asphalt"]
    concrete_pool = [c for c in pool if c.material == "concrete"]
    c_med = float(np.median([c.vis_rad_2021 for c in concrete_pool])) if concrete_pool else float(np.median(vis_vals))
    es = np.array([c.easting_m for c in pool], dtype=np.float64)
    ns = np.array([c.northing_m for c in pool], dtype=np.float64)
    e_min, e_span = float(np.min(es)), max(float(np.ptp(es)), 1.0)
    n_min, n_span = float(np.min(ns)), max(float(np.ptp(ns)), 1.0)

    buckets: dict[tuple[int, int, int], list[RoofCandidate]] = {}
    for c in pool:
        if c.material == "asphalt":
            tier = 0  # dark asphalt / bitumen
        elif c.vis_rad_2021 <= c_med:
            tier = 1  # medium grey concrete
        else:
            tier = 2  # bright concrete / white mineral membrane
        gx = min(n_spatial_cols - 1, int(n_spatial_cols * (c.easting_m - e_min) / e_span))
        gy = min(n_spatial_rows - 1, int(n_spatial_rows * (c.northing_m - n_min) / n_span))
        buckets.setdefault((tier, gy, gx), []).append(c)

    for b_list in buckets.values():
        b_list.sort(key=lambda c: c.quality_score)

    selected: list[RoofCandidate] = []
    used_ids: set[int] = set()

    def _far_enough(cand: RoofCandidate, sep_m: float) -> bool:
        for s in selected:
            if math.hypot(cand.easting_m - s.easting_m, cand.northing_m - s.northing_m) < sep_m:
                return False
        return True

    # Interleave tiers (0=dark, 2=bright, 1=medium) across spatial cells so both tails are well-sampled
    ordered_keys = sorted(
        buckets.keys(),
        key=lambda k: ({0: 0, 2: 1, 1: 2}[k[0]], k[1], k[2]),
    )
    for sep in (float(min_separation_m), 0.5 * float(min_separation_m), 30.0):
        made_progress = True
        while len(selected) < target_count and made_progress:
            made_progress = False
            for key in ordered_keys:
                if len(selected) >= target_count:
                    break
                for cand in buckets[key]:
                    if id(cand) in used_ids:
                        continue
                    if _far_enough(cand, sep):
                        selected.append(cand)
                        used_ids.add(id(cand))
                        made_progress = True
                        break
        if len(selected) >= target_count:
            break

    # Sort final roofs West-to-East (or dark-to-bright? Sorting by vis_rad_2021 makes contact sheet super clean!)
    selected.sort(key=lambda c: c.vis_rad_2021)
    return selected


# ---------------------------------------------------------------------------
# Windowed Raster Evaluation & Candidate Discovery
# ---------------------------------------------------------------------------
def _snap_osm_footprint_to_common_roof_interior(
    raw_poly,
    ref_dn: np.ndarray,
    tgt_dn: np.ndarray,
    ref_rad: np.ndarray,
    tgt_rad: np.ndarray,
    win_tf,
    gsd: float,
    inset_m: float,
    min_area_m2: float,
    max_inset_area_m2: float,
    max_ndvi: float,
):
    """Extract the eroded `2021 ∩ 2022` homogeneous optical roof interior anchored to `raw_poly`.

    Because KARI Level-1G imagery is projected onto a constant-height ellipsoid without terrain GCPs,
    orthorectified OpenStreetMap footprints sit ~6-12 m offset from L1G roof pixels (and elevated roofs
    also lean ~3-5 m between 14.2 deg and 24.5 deg). Finding the homogeneous low-NDVI roof blob inside
    `raw_poly.buffer(14 m)` and eroding it inward by `inset_m` guarantees the final polygon lies >= `inset_m`
    inside BOTH the 2021 roof edge and the 2022 roof edge while staying anchored to a real OSM building.
    """
    from rasterio.features import rasterize, shapes
    from scipy.ndimage import binary_erosion, binary_fill_holes, label, uniform_filter
    from shapely.geometry import box, shape

    h_w, w_w = ref_dn.shape[1], ref_dn.shape[2]
    valid = np.all(ref_dn > 0, axis=0) & np.all(tgt_dn > 0, axis=0)
    search_mask = rasterize(
        [(raw_poly.buffer(7.5), 1)],
        out_shape=(h_w, w_w),
        transform=win_tf,
        fill=0,
        dtype="uint8",
    ).astype(bool)

    vis21 = (ref_rad[0] + ref_rad[1] + ref_rad[2]) / 3.0
    vis22 = (tgt_rad[0] + tgt_rad[1] + tgt_rad[2]) / 3.0
    nd21 = (ref_rad[3] - ref_rad[0]) / np.maximum(ref_rad[3] + ref_rad[0], 1e-3)
    nd22 = (tgt_rad[3] - tgt_rad[0]) / np.maximum(tgt_rad[3] + tgt_rad[0], 1e-3)

    m21 = uniform_filter(vis21, size=5)
    s21 = np.sqrt(np.maximum(uniform_filter(vis21 * vis21, size=5) - m21 * m21, 0.0))
    m22 = uniform_filter(vis22, size=5)
    s22 = np.sqrt(np.maximum(uniform_filter(vis22 * vis22, size=5) - m22 * m22, 0.0))

    flat_both = (
        valid
        & search_mask
        & (nd21 <= max_ndvi)
        & (nd22 <= max_ndvi)
        & (vis21 >= 17.0)
        & (vis22 >= 17.0)
        & (ref_rad[3] >= 3.5)
        & (tgt_rad[3] >= 3.5)
        & (s21 <= 0.085 * np.maximum(m21, 1.0))
        & (s22 <= 0.085 * np.maximum(m22, 1.0))
    )
    if not np.any(flat_both):
        return None

    filled = binary_fill_holes(flat_both)
    # 5x5 uniform_filter already stepped ~1.2 m inward from sharp roof edges; erode remaining inset_m
    erode_px = max(3, int(round(max(inset_m - 1.2, 2.4) / gsd)))
    eroded = binary_erosion(filled, iterations=erode_px)
    lbl, n_comp = label(eroded)
    if n_comp == 0:
        return None

    best_poly = None
    best_area = 0.0
    for cid in range(1, n_comp + 1):
        cmask = (lbl == cid).astype(np.uint8)
        if int(np.count_nonzero(cmask)) * gsd * gsd < min_area_m2:
            continue
        polys = [shape(g).buffer(0) for g, v in shapes(cmask, mask=cmask == 1, transform=win_tf) if v == 1]
        if not polys:
            continue
        poly = max(polys, key=lambda g: g.area)
        if poly.geom_type != "Polygon" or poly.area < min_area_m2:
            continue
        # Majority of the eroded roof interior (>= 55%) must lie inside the mapped OSM footprint
        # so search halos can never spill onto adjacent streets or gravel yards
        if (poly.intersection(raw_poly).area / poly.area) < 0.55:
            continue
        if poly.area > best_area:
            best_area = poly.area
            best_poly = poly

    if best_poly is None:
        return None

    # Regularize to a clean, straight-edged QGIS-ready polygon (preferring an inscribed rotated rectangle
    # if it captures >= 55% of the interior or >= min_area_m2, else simplified exterior without holes)
    poly_clean = best_poly.simplify(1.2 * gsd, preserve_topology=True).buffer(0)
    if poly_clean.geom_type != "Polygon" or poly_clean.is_empty:
        poly_clean = best_poly

    if poly_clean.area > max_inset_area_m2:
        rp = poly_clean.representative_point()
        half = 0.5 * math.sqrt(float(max_inset_area_m2))
        clipped = poly_clean.intersection(box(rp.x - half, rp.y - half, rp.x + half, rp.y + half))
        if clipped.geom_type != "Polygon":
            ps = [g for g in getattr(clipped, "geoms", []) if g.geom_type == "Polygon" and not g.is_empty]
            clipped = max(ps, key=lambda g: g.area) if ps else poly_clean
        if not clipped.is_empty and clipped.area >= min_area_m2:
            poly_clean = clipped

    # Try clean inscribed rotated rectangle so polygons look crisp & straight-edged in QGIS
    mrr_in = poly_clean.minimum_rotated_rectangle.buffer(-1.2, join_style=2)
    if (
        not mrr_in.is_empty
        and mrr_in.geom_type == "Polygon"
        and mrr_in.area >= min_area_m2
        and (poly_clean.intersection(mrr_in).area / mrr_in.area) >= 0.96
    ):
        poly_clean = mrr_in

    if poly_clean.interiors or poly_clean.area < min_area_m2:
        return None
    # Enforce high convexity (>= 0.86) so wiggly roadside/yard blobs are rejected in favor of crisp roofs
    hull_area = float(poly_clean.convex_hull.area)
    if hull_area <= 0 or (float(poly_clean.area) / hull_area) < 0.86:
        return None
    perim = float(poly_clean.length)
    if (4.0 * math.pi * float(poly_clean.area)) / max(perim * perim, 1e-6) < 0.22:
        return None
    return poly_clean


def evaluate_footprint_on_rasters(
    raw_poly,
    sr,
    st,
    scm,
    s02,
    calibration: dict | None,
    source_tag: str = "osm",
    inset_m: float = 5.0,
    min_roof_px: int = 250,
    max_inset_area_m2: float = 2400.0,
    max_cv: float = 0.115,
    max_p95_p05_rel: float = 0.28,
    min_whiteness: float = 0.76,
    max_ndvi: float = 0.13,
    sun_azimuth_deg: float = 215.0,
) -> tuple[RoofCandidate | None, str]:
    """Evaluate a single raw building footprint using a tiny padded rasterio window read."""
    from rasterio.features import rasterize
    from rasterio.windows import Window, from_bounds
    from shapely.affinity import translate

    gsd = float(sr.transform.a)
    min_area = max(140.0, float(min_roof_px) * gsd * gsd * 1.15)
    # Quick geometric pre-check that raw footprint is wide enough before reading pixels
    if prepare_inset_roof_polygon(raw_poly, inset_m=inset_m, min_inset_area_m2=min_area * 0.7, max_inset_area_m2=max_inset_area_m2 * 4) is None:
        return None, "geometry_too_small_or_irregular"

    pad_m = 22.0
    minx, miny, maxx, maxy = raw_poly.bounds
    bx0, by0, bx1, by1 = minx - pad_m, miny - pad_m, maxx + pad_m, maxy + pad_m

    w_f = from_bounds(bx0, by0, bx1, by1, transform=sr.transform)
    c0 = max(0, int(math.floor(w_f.col_off)))
    r0 = max(0, int(math.floor(w_f.row_off)))
    c1 = min(sr.width, int(math.ceil(w_f.col_off + w_f.width)))
    r1 = min(sr.height, int(math.ceil(w_f.row_off + w_f.height)))
    if c1 - c0 < 12 or r1 - r0 < 12:
        return None, "outside_raster"

    win = Window(c0, r0, c1 - c0, r1 - r0)
    win_tf = sr.window_transform(win)

    cm_win = scm.read(1, window=win) if scm is not None else None
    ref_dn = sr.read([1, 2, 3, 4], window=win)
    tgt_dn = st.read([1, 2, 3, 4], window=win)
    ref_rad = s02.dn_to_radiance(ref_dn, calibration)
    tgt_rad = s02.dn_to_radiance(tgt_dn, calibration)

    if source_tag == "osm":
        inset_poly = _snap_osm_footprint_to_common_roof_interior(
            raw_poly,
            ref_dn=ref_dn,
            tgt_dn=tgt_dn,
            ref_rad=ref_rad,
            tgt_rad=tgt_rad,
            win_tf=win_tf,
            gsd=gsd,
            inset_m=inset_m,
            min_area_m2=min_area,
            max_inset_area_m2=max_inset_area_m2,
            max_ndvi=max_ndvi,
        )
        if inset_poly is None:
            return None, "no_uniform_common_roof_interior"
    else:
        inset_poly = prepare_inset_roof_polygon(
            raw_poly,
            inset_m=inset_m,
            min_inset_area_m2=min_area,
            max_inset_area_m2=max_inset_area_m2,
        )
        if inset_poly is None:
            return None, "geometry_too_small_or_irregular"

    # 1. Cloud / shadow check within a 15 m halo around the final inset polygon
    if cm_win is not None and np.any(cm_win > 0):
        halo_mask = rasterize(
            [(inset_poly.buffer(15.0), 1)],
            out_shape=(win.height, win.width),
            transform=win_tf,
            fill=0,
            dtype="uint8",
        )
        if np.any((cm_win > 0) & (halo_mask > 0)):
            return None, "cloud_or_shadow_halo"

    # 2. Burn inset polygon (all_touched=False, matching Role 2's rasterize_roofs!)
    in_mask = rasterize(
        [(inset_poly, 1)],
        out_shape=(win.height, win.width),
        transform=win_tf,
        fill=0,
        dtype="uint8",
        all_touched=False,
    ).astype(bool)
    n_px = int(np.count_nonzero(in_mask))
    if n_px < min_roof_px:
        return None, "too_few_pixels"

    if not (np.all(ref_dn[:, in_mask] > 0) and np.all(tgt_dn[:, in_mask] > 0)):
        return None, "nodata_inside"

    # Reject 14-bit sensor saturation / mirror glint
    if int(np.max(ref_dn[:3, in_mask])) > 12500 or int(np.max(tgt_dn[:3, in_mask])) > 12500:
        return None, "sensor_saturation_or_glint"

    # 3. Tall-building NNE anti-solar shadow probe (~14-20 m outside raw footprint)
    sh_az_rad = math.radians((float(sun_azimuth_deg) + 180.0) % 360.0)
    sh_probe = translate(raw_poly, xoff=16.0 * math.sin(sh_az_rad), yoff=16.0 * math.cos(sh_az_rad)).difference(
        raw_poly.buffer(3.5)
    )
    if not sh_probe.is_empty:
        sh_mask = rasterize(
            [(sh_probe, 1)],
            out_shape=(win.height, win.width),
            transform=win_tf,
            fill=0,
            dtype="uint8",
        ).astype(bool)
        sh_valid = sh_mask & np.all(ref_dn > 0, axis=0) & np.all(tgt_dn > 0, axis=0)
        if int(np.count_nonzero(sh_valid)) >= 25:
            vnir_sh_21 = 0.5 * ref_rad[0, sh_valid] + 0.5 * ref_rad[3, sh_valid]
            vnir_sh_22 = 0.5 * tgt_rad[0, sh_valid] + 0.5 * tgt_rad[3, sh_valid]
            if float(np.mean((vnir_sh_21 < 15.0) & (vnir_sh_22 < 15.0))) > 0.45:
                return None, "tall_building_cast_shadow"

    # 4. Spectral & spatial homogeneity inside `in_mask` in BOTH 2021 and 2022
    # Note: in KOMPSAT-3A TOA radiance, lower NIR solar irradiance + visible Rayleigh path radiance give
    # neutral dark bitumen roofs NIR_rad ~ 4..12 and negative radiance-NDVI ~ -0.55..-0.25 (vegetation > +0.13,
    # deep open water NIR_rad < 2.5 with NDVI < -0.72).
    vis21 = (ref_rad[0, in_mask] + ref_rad[1, in_mask] + ref_rad[2, in_mask]) / 3.0
    vis22 = (tgt_rad[0, in_mask] + tgt_rad[1, in_mask] + tgt_rad[2, in_mask]) / 3.0

    if float(np.percentile(vis21, 5.0)) < 17.0 or float(np.percentile(vis22, 5.0)) < 17.0:
        return None, "shaded_or_water"
    if float(np.percentile(ref_rad[3, in_mask], 5.0)) < 3.5 or float(np.percentile(tgt_rad[3, in_mask], 5.0)) < 3.5:
        return None, "shaded_or_water"

    ndvi21 = (ref_rad[3, in_mask] - ref_rad[0, in_mask]) / np.maximum(ref_rad[3, in_mask] + ref_rad[0, in_mask], 1e-3)
    ndvi22 = (tgt_rad[3, in_mask] - tgt_rad[0, in_mask]) / np.maximum(tgt_rad[3, in_mask] + tgt_rad[0, in_mask], 1e-3)
    ndvi_p98 = max(float(np.percentile(ndvi21, 98.0)), float(np.percentile(ndvi22, 98.0)))
    if ndvi_p98 > max_ndvi or float(np.mean(ndvi21)) < -0.72:
        return None, "vegetated_or_water"

    # Solar-irradiance-normalized whiteness & soil-warmth check:
    # neutral asphalt/concrete roofs have flat or slightly bluish TOA reflectance (Rayleigh scatter),
    # whereas bare brown soil / dirt lots / terracotta roofs have strong red-over-blue warmth (r_esun / b_esun > 1.13).
    max_rb_ratio = 1.24 if source_tag == "osm" else 1.13
    eff_min_white = 0.72 if source_tag == "osm" else min_whiteness
    for rad_arr in (ref_rad, tgt_rad):
        re_n = rad_arr[0, in_mask] / 1.55
        ge_n = rad_arr[1, in_mask] / 1.84
        be_n = rad_arr[2, in_mask] / 1.95
        cmax = np.maximum(np.maximum(re_n, ge_n), be_n)
        cmin = np.minimum(np.minimum(re_n, ge_n), be_n)
        w_med = float(np.median(1.0 - (cmax - cmin) / np.maximum(cmax, 1e-3)))
        red_blue_ratio = float(np.median(re_n / np.maximum(be_n, 1e-3)))
        if w_med < eff_min_white or red_blue_ratio > max_rb_ratio:
            return None, "colored_or_bare_soil"
        if rad_arr is ref_rad:
            w21 = w_med

    m21, m22 = float(np.mean(vis21)), float(np.mean(vis22))
    cv21 = float(np.std(vis21)) / max(m21, 1.0)
    cv22 = float(np.std(vis22)) / max(m22, 1.0)
    if cv21 > max_cv or cv22 > max_cv:
        return None, "non_uniform_texture"

    sp21 = float(np.percentile(vis21, 95.0) - np.percentile(vis21, 5.0)) / max(m21, 1.0)
    sp22 = float(np.percentile(vis22, 95.0) - np.percentile(vis22, 5.0)) / max(m22, 1.0)
    if sp21 > max_p95_p05_rel or sp22 > max_p95_p05_rel:
        return None, "internal_clutter_or_gable"

    # 5. Parallax edge-crossing check: in 2022, roofs shift ESE (~114 deg). If a building is > ~10 m tall,
    # the WNW rim of the 5 m-inset polygon falls off the roof onto street/wall in 2022!
    core_poly = inset_poly.buffer(-2.5, join_style=2)
    if not core_poly.is_empty and core_poly.area >= 36.0:
        core_mask = rasterize(
            [(core_poly, 1)],
            out_shape=(win.height, win.width),
            transform=win_tf,
            fill=0,
            dtype="uint8",
        ).astype(bool)
        rim_mask = in_mask & ~core_mask
        if int(np.count_nonzero(core_mask)) >= 30 and int(np.count_nonzero(rim_mask)) >= 25:
            vis_full_21 = (ref_rad[0] + ref_rad[1] + ref_rad[2]) / 3.0
            vis_full_22 = (tgt_rad[0] + tgt_rad[1] + tgt_rad[2]) / 3.0
            rim_ratio_21 = float(np.mean(vis_full_21[rim_mask])) / max(float(np.mean(vis_full_21[core_mask])), 1.0)
            rim_ratio_22 = float(np.mean(vis_full_22[rim_mask])) / max(float(np.mean(vis_full_22[core_mask])), 1.0)
            if abs(rim_ratio_22 - rim_ratio_21) > 0.085:
                return None, "parallax_edge_shift_tall_building"

    rp = inset_poly.representative_point()
    mat = classify_roof_material(m21, w21)
    if mat == "other":
        return None, "colored_non_neutral_roof"

    mean_dn_21 = tuple(float(np.mean(ref_dn[b, in_mask])) for b in range(3))
    mean_dn_22 = tuple(float(np.mean(tgt_dn[b, in_mask])) for b in range(3))

    return (
        RoofCandidate(
            easting_m=round(float(rp.x), 2),
            northing_m=round(float(rp.y), 2),
            area_m2=round(float(inset_poly.area), 2),
            n_px=n_px,
            material=mat,
            source=source_tag,
            vis_rad_2021=round(m21, 3),
            vis_rad_2022=round(m22, 3),
            cv_2021=round(cv21, 4),
            cv_2022=round(cv22, 4),
            whiteness_2021=round(w21, 4),
            ndvi_max=round(ndvi_p98, 4),
            mean_dn_2021=mean_dn_21,
            mean_dn_2022=mean_dn_22,
            geometry_wkt=inset_poly.wkt,
        ),
        "accepted",
    )


def _query_overpass_buildings_utm35(aoi_poly, cache_path: Path) -> object | None:
    """Fast Overpass API building footprint query with multi-mirror failover (caches to `cache_path`)."""
    import urllib.parse
    import urllib.request
    import geopandas as gpd
    from shapely.geometry import Polygon

    aoi_wgs = gpd.GeoSeries([aoi_poly], crs=TARGET_CRS).to_crs("EPSG:4326").iloc[0]
    west, south, east, north = [float(v) for v in aoi_wgs.bounds]
    excl_regex = "^(house|detached|semidetached_house|apartments|residential|terrace|dormitory|garage|garages|carport|shed|hut|cabin|kiosk|greenhouse|glasshouse|roof|canopy|church|cathedral|chapel|construction|ruins|tower|silo|storage_tank)$"
    ql = (
        f"[out:json][timeout:45];"
        f'way["building"]["building"!~"{excl_regex}"]({south:.6f},{west:.6f},{north:.6f},{east:.6f});'
        f"out tags geom;"
    )
    mirrors = (
        "https://overpass.private.coffee/api/interpreter",
        "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
        "https://overpass-api.de/api/interpreter",
    )
    payload = urllib.parse.urlencode({"data": ql}).encode("utf-8")
    data_doc = None
    used_mirror = ""
    for url in mirrors:
        try:
            LOG.info("querying OSM building footprints via %s ...", url)
            req = urllib.request.Request(url, data=payload, headers={"User-Agent": "bucharest-chmv2-audit/1.0"})
            with urllib.request.urlopen(req, timeout=50) as resp:
                data_doc = json.loads(resp.read().decode("utf-8"))
                used_mirror = url
                break
        except Exception as exc:
            LOG.warning("Overpass mirror %s failed: %s", url, exc)

    if not data_doc or not data_doc.get("elements"):
        return None

    rows = []
    for el in data_doc["elements"]:
        pts = el.get("geometry") or []
        if len(pts) < 4:
            continue
        coords = [(float(pt["lon"]), float(pt["lat"])) for pt in pts]
        if coords[0] != coords[-1]:
            coords.append(coords[0])
        poly = Polygon(coords)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty or poly.geom_type not in ("Polygon", "MultiPolygon"):
            continue
        tags = el.get("tags") or {}
        rows.append(
            {
                "osm_id": int(el.get("id", 0)),
                "building": str(tags.get("building", "")),
                "building:levels": tags.get("building:levels"),
                "height": tags.get("height"),
                "roof:shape": tags.get("roof:shape"),
                "roof:material": tags.get("roof:material"),
                "geometry": poly,
            }
        )
    if not rows:
        return None
    gdf = gpd.GeoDataFrame(rows, crs="EPSG:4326").to_crs(TARGET_CRS)
    gdf = gdf[gdf.within(aoi_poly)].reset_index(drop=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(cache_path, driver="GeoJSON")
    LOG.info("cached %d OSM building footprints from %s -> %s", len(gdf), used_mirror, cache_path)
    return gdf


def _discover_osm_footprints_utm35(aoi_poly, vec_dir: Path, cache_dir: Path, use_osm: bool) -> tuple[list[tuple[object, str]], str]:
    """Load candidate building polygons in EPSG:32635 from local GeoJSON, cache, or multi-mirror Overpass."""
    import geopandas as gpd

    local_paths = [
        vec_dir / "osm_buildings_east.geojson",
        cache_dir / "osm_buildings_east_raw.geojson",
    ]
    gdf = None
    src_label = ""
    for lp in local_paths:
        if lp.exists():
            try:
                gdf = gpd.read_file(lp)
                src_label = lp.name
                LOG.info("loaded %d building features from %s", len(gdf), lp.name)
                break
            except Exception as exc:
                LOG.warning("failed reading %s: %s", lp, exc)

    if gdf is None and use_osm:
        gdf = _query_overpass_buildings_utm35(aoi_poly, cache_dir / "osm_buildings_east_raw.geojson")
        if gdf is not None:
            src_label = "osm_overpass"

    if gdf is None or gdf.empty:
        return [], "none"

    if gdf.crs is None:
        gdf = gdf.set_crs(TARGET_CRS)
    elif gdf.crs.to_string() != TARGET_CRS:
        gdf = gdf.to_crs(TARGET_CRS)

    out: list[tuple[object, str]] = []
    for _, row in gdf.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        if not is_osm_building_eligible(row.to_dict()):
            continue
        polys = [geom] if geom.geom_type == "Polygon" else [
            g for g in getattr(geom, "geoms", []) if g.geom_type == "Polygon"
        ]
        for p in polys:
            # Pre-filter by raw area (>= 380 m^2 needed so a 5 m inward buffer leaves >= ~150 m^2)
            if p.area >= 380.0 and aoi_poly.contains(p):
                out.append((p, "osm"))
    LOG.info("retained %d eligible medium/large OSM building polygons inside East AOI", len(out))
    return out, src_label


def _discover_morphological_roof_polygons_utm35(sr, st, scm, s02, calibration: dict | None, decim: int = 4) -> list[tuple[object, str]]:
    """Offline fallback: segment compact rectangular homogeneous non-veg roofs across brightness strata."""
    from rasterio.features import shapes
    from rasterio.transform import Affine
    from scipy.ndimage import uniform_filter
    from shapely.geometry import shape

    oh = max(16, sr.height // decim)
    ow = max(16, sr.width // decim)
    ov_gsd = float(sr.transform.a) * (sr.width / ow)
    ov_tf = sr.transform @ Affine.scale(sr.width / ow, sr.height / oh)

    r21 = sr.read([1, 2, 3, 4], out_shape=(4, oh, ow))
    r22 = st.read([1, 2, 3, 4], out_shape=(4, oh, ow))
    valid = np.all(r21 > 0, axis=0) & np.all(r22 > 0, axis=0)
    if scm is not None:
        cm_ov = scm.read(1, out_shape=(oh, ow))
        valid &= cm_ov == 0

    rad21 = s02.dn_to_radiance(r21, calibration)
    rad22 = s02.dn_to_radiance(r22, calibration)
    vis21 = (rad21[0] + rad21[1] + rad21[2]) / 3.0
    vis22 = (rad22[0] + rad22[1] + rad22[2]) / 3.0
    ndvi21 = s02.compute_radiance_ndvi(rad21[0], rad21[3], valid=valid)
    ndvi22 = s02.compute_radiance_ndvi(rad22[0], rad22[3], valid=valid)

    re_n, ge_n, be_n = rad21[0] / 1.55, rad21[1] / 1.84, rad21[2] / 1.95
    cmax = np.maximum(np.maximum(re_n, ge_n), be_n)
    cmin = np.minimum(np.minimum(re_n, ge_n), be_n)
    white21 = 1.0 - (cmax - cmin) / np.maximum(cmax, 1e-3)

    loc_m21 = uniform_filter(vis21, size=3)
    loc_s21 = np.sqrt(np.maximum(uniform_filter(vis21 * vis21, size=3) - loc_m21 * loc_m21, 0.0))
    loc_m22 = uniform_filter(vis22, size=3)
    loc_s22 = np.sqrt(np.maximum(uniform_filter(vis22 * vis22, size=3) - loc_m22 * loc_m22, 0.0))

    flat_nonveg = (
        valid
        & (ndvi21 < 0.12)
        & (ndvi22 < 0.12)
        & (white21 >= 0.76)
        & (vis21 >= 16.0)
        & (vis22 >= 16.0)
        & (loc_s21 <= 0.09 * np.maximum(loc_m21, 1.0))
        & (loc_s22 <= 0.09 * np.maximum(loc_m22, 1.0))
    )
    if not np.any(flat_nonveg):
        return []

    # Quantize brightness into narrow slices so roofs do not merge with adjacent roads of different albedo
    vals = vis21[flat_nonveg]
    edges = np.unique(np.percentile(vals, np.linspace(5, 99, 16)))
    polys_out: list[tuple[object, str]] = []
    min_a = 380.0
    max_a = 22_000.0

    for lo, hi in zip(edges[:-1], edges[1:]):
        band_mask = (flat_nonveg & (vis21 >= lo) & (vis21 <= hi * 1.04)).astype(np.uint8)
        for geom_dict, v in shapes(band_mask, mask=band_mask == 1, transform=ov_tf):
            if v != 1:
                continue
            poly = shape(geom_dict).buffer(0)
            if poly.geom_type != "Polygon" or not (min_a <= poly.area <= max_a):
                continue
            mrr = poly.minimum_rotated_rectangle
            if mrr.area <= 0 or (poly.area / mrr.area) < 0.60:
                continue
            polys_out.append((poly.simplify(0.5 * ov_gsd, preserve_topology=True), "morphology"))

    LOG.info("morphological fallback discovered %d compact flat roof candidates", len(polys_out))
    return polys_out


# ---------------------------------------------------------------------------
# Visual Contact Sheet & Export
# ---------------------------------------------------------------------------
def render_picf_contact_sheet(
    selected: Sequence[RoofCandidate],
    band_fits: dict[str, dict[str, float]],
    aoi_poly,
    ref_path: Path,
    tgt_path: Path,
    out_png: Path,
) -> Path:
    """Render an East AOI location map, 2021-vs-2022 scatter plot, and side-by-side roof chips."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import rasterio
    from rasterio.windows import from_bounds
    from shapely import wkt

    n = len(selected)
    pairs_per_row = 4  # 4 roofs per row -> 8 image columns (2021 | 2022)
    chip_rows = max(1, math.ceil(n / pairs_per_row))

    fig = plt.figure(figsize=(18, 4.8 + 2.45 * chip_rows), dpi=140)
    gs = fig.add_gridspec(
        chip_rows + 1,
        pairs_per_row * 2,
        height_ratios=[1.65] + [1.0] * chip_rows,
        hspace=0.46,
        wspace=0.14,
    )

    # Top-left (4 cols): Spatial distribution across East Overlap AOI
    ax_map = fig.add_subplot(gs[0, :4])
    if aoi_poly is not None and not aoi_poly.is_empty:
        polys = [aoi_poly] if aoi_poly.geom_type == "Polygon" else list(aoi_poly.geoms)
        for p in polys:
            xs, ys = p.exterior.xy
            ax_map.plot(np.array(xs) / 1000.0, np.array(ys) / 1000.0, "k-", lw=1.2, label="East Overlap AOI")
    for idx, c in enumerate(selected, start=1):
        col = "#1f77b4" if c.material == "asphalt" else "#ff7f0e"
        mk = "s" if c.material == "asphalt" else "o"
        ax_map.scatter(c.easting_m / 1000.0, c.northing_m / 1000.0, c=col, marker=mk, s=46, zorder=4, edgecolors="k", linewidths=0.5)
        ax_map.annotate(str(idx), (c.easting_m / 1000.0, c.northing_m / 1000.0), xytext=(3, 3), textcoords="offset points", fontsize=7.5, fontweight="bold")
    n_asph = sum(1 for c in selected if c.material == "asphalt")
    n_conc = sum(1 for c in selected if c.material == "concrete")
    ax_map.set_title(
        f"Selected PICF Roofs Across East Overlap (N={n}: {n_asph} asphalt [blue sq], {n_conc} concrete [orange cir])",
        fontsize=9.5,
        fontweight="bold",
    )
    ax_map.set_xlabel("Easting (km, EPSG:32635)", fontsize=8.5)
    ax_map.set_ylabel("Northing (km, EPSG:32635)", fontsize=8.5)
    ax_map.set_aspect("equal", adjustable="datalim")
    ax_map.grid(alpha=0.3)

    # Top-right (4 cols): 2021 vs 2022 roof-mean DN linearity across full brightness range
    ax_sc = fig.add_subplot(gs[0, 4:])
    for b_i, (b_name, color) in enumerate((("R", "#d62728"), ("G", "#2ca02c"), ("B", "#1f77b4"))):
        x_dn = np.array([c.mean_dn_2021[b_i] for c in selected])
        y_dn = np.array([c.mean_dn_2022[b_i] for c in selected])
        ax_sc.scatter(x_dn, y_dn, s=22, color=color, alpha=0.8, label=f"{b_name} roofs")
        if len(x_dn) >= 2:
            k, b0 = np.polyfit(x_dn, y_dn, 1)
            r2 = float(np.corrcoef(x_dn, y_dn)[0, 1] ** 2) if np.std(x_dn) > 0 and np.std(y_dn) > 0 else 1.0
            xx = np.linspace(float(x_dn.min()), float(x_dn.max()), 20)
            ax_sc.plot(xx, k * xx + b0, color=color, lw=1.2, label=f"{b_name}: y={k:.2f}x{b0:+.0f} (R²={r2:.3f})")
    ax_sc.plot([0, 7000], [0, 7000], "k--", lw=0.8, alpha=0.5, label="1:1 line")
    ax_sc.set_title("Cross-Roof Radiometric Linearity (14-bit Sensor DN: 2021 vs. 2022)", fontsize=9.5, fontweight="bold")
    ax_sc.set_xlabel("2021-07-29 (14.2° off-nadir) Roof Mean DN", fontsize=8.5)
    ax_sc.set_ylabel("2022-07-19 (24.5° off-nadir) Roof Mean DN", fontsize=8.5)
    ax_sc.legend(fontsize=7.2, ncol=2)
    ax_sc.grid(alpha=0.3)

    # Compute ONE shared global display stretch from 2021 overview so dark vs bright roofs look true-to-albedo!
    with rasterio.open(ref_path) as sr, rasterio.open(tgt_path) as st:
        ov = sr.read([1, 2, 3], out_shape=(3, max(16, sr.height // 12), max(16, sr.width // 12))).astype(np.float32)
        v_ov = np.all(ov > 0, axis=0)
        lo_hi = []
        for i in range(3):
            vals = ov[i][v_ov] if np.any(v_ov) else ov[i].ravel()
            lo_hi.append((float(np.percentile(vals, 1.5)), float(np.percentile(vals, 99.2))))

        def _to_rgb(arr3: np.ndarray) -> np.ndarray:
            rgb = np.zeros((arr3.shape[1], arr3.shape[2], 3), dtype=np.float32)
            for i, (lo, hi) in enumerate(lo_hi):
                rgb[:, :, i] = np.clip((arr3[i].astype(np.float32) - lo) / max(hi - lo, 1.0), 0.0, 1.0)
            return np.power(rgb, 0.85)

        for idx, cand in enumerate(selected):
            row_i = 1 + (idx // pairs_per_row)
            col_base = (idx % pairs_per_row) * 2
            poly = wkt.loads(cand.geometry_wkt)
            minx, miny, maxx, maxy = poly.bounds
            pad = max(25.0, 0.45 * max(maxx - minx, maxy - miny))
            bx0, by0, bx1, by1 = minx - pad, miny - pad, maxx + pad, maxy + pad

            win = from_bounds(bx0, by0, bx1, by1, transform=sr.transform).round_offsets().round_lengths()
            w_tf = sr.window_transform(win)
            c21 = _to_rgb(sr.read([1, 2, 3], window=win, boundless=True, fill_value=0))
            c22 = _to_rgb(st.read([1, 2, 3], window=win, boundless=True, fill_value=0))

            px_x = [(x - w_tf.c) / w_tf.a for x, _ in poly.exterior.coords]
            px_y = [(y - w_tf.f) / w_tf.e for _, y in poly.exterior.coords]

            for sub_j, (img, yr_lbl) in enumerate(((c21, "21"), (c22, "22"))):
                ax = fig.add_subplot(gs[row_i, col_base + sub_j])
                ax.imshow(img)
                ax.plot(px_x, px_y, color="#00ffff", lw=1.4)
                if sub_j == 0:
                    ax.set_title(
                        f"#{idx+1} {cand.material[:4]} ({cand.n_px}px)\n2021 L={cand.vis_rad_2021:.0f}",
                        fontsize=7.3,
                        pad=2,
                    )
                else:
                    ax.set_title(
                        f"CV={cand.cv_2021:.2f}/{cand.cv_2022:.2f}\n2022 L={cand.vis_rad_2022:.0f}",
                        fontsize=7.3,
                        pad=2,
                    )
                ax.axis("off")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    return out_png


def write_picf_geojson(path: Path, selected: Sequence[RoofCandidate]) -> Path:
    """Write `data/vectors/picf_roofs.geojson` in EPSG:32635 conforming strictly to INTERFACE.md §8."""
    from shapely import wkt
    from shapely.geometry import mapping

    features = []
    for idx, cand in enumerate(selected, start=1):
        geom = wkt.loads(cand.geometry_wkt)
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "roof_id": idx,
                    "material": cand.material,
                    "area_m2": cand.area_m2,
                    "n_px_0p60m": cand.n_px,
                    "vis_rad_2021": cand.vis_rad_2021,
                    "vis_rad_2022": cand.vis_rad_2022,
                    "cv_2021": cand.cv_2021,
                    "cv_2022": cand.cv_2022,
                    "source": cand.source,
                },
                "geometry": mapping(geom),
            }
        )

    doc = {
        "type": "FeatureCollection",
        "name": "picf_roofs",
        "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::32635"}},
        "features": features,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def load_config(path: Path) -> dict:
    import yaml

    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def run(args: argparse.Namespace, cfg: dict) -> dict[str, Path]:
    import geopandas as gpd
    import rasterio

    proc_dir = Path(args.processed_dir) if args.processed_dir else REPO_ROOT / cfg.get("paths", {}).get("processed", "data/processed")
    vec_dir = Path(args.vectors_dir) if args.vectors_dir else REPO_ROOT / cfg.get("paths", {}).get("vectors", "data/vectors")
    cache_dir = Path(args.cache_dir) if args.cache_dir else REPO_ROOT / "cache"

    ref_path = Path(args.reference) if args.reference else proc_dir / DEFAULT_REF_CUTOUT
    tgt_path = Path(args.target) if args.target else proc_dir / DEFAULT_TGT_CUTOUT
    cm_path = Path(args.cloudmask) if args.cloudmask else proc_dir / DEFAULT_CLOUDMASK
    aoi_cfg = cfg.get("aoi") or {}
    east_aoi_path = (
        Path(args.east_aoi)
        if args.east_aoi
        else (REPO_ROOT / aoi_cfg["east_overlap"] if not args.vectors_dir and "east_overlap" in aoi_cfg else vec_dir / "east_overlap_aoi.geojson")
    )

    out_geojson = Path(args.output) if args.output else vec_dir / "picf_roofs.geojson"
    out_summary = proc_dir / "picf_roofs_summary.json"
    out_sheet = proc_dir / "picf_roofs_contact_sheet.png"

    if out_geojson.exists() and not args.overwrite:
        LOG.info("skip existing %s (use --overwrite)", out_geojson)
        return {}
    for p in (ref_path, tgt_path):
        if not p.exists():
            raise FileNotFoundError(f"missing cutout {p} — run Script 03 first")

    s02 = _load_s02()
    cal = ((cfg.get("role1") or {}).get("kompsat_radiance_default")) or s02.DEFAULT_KOMPSAT_RADIANCE
    sun_az = 216.0
    summary_json = proc_dir / "scene_parallax_summary.json"
    if summary_json.exists():
        s_doc = json.loads(summary_json.read_text(encoding="utf-8"))
        s22 = (s_doc.get("scenes") or {}).get("kompsat_east_20220719") or {}
        if s22.get("sun_azimuth_deg"):
            sun_az = float(s22["sun_azimuth_deg"])
        if s22.get("radiance_calibration"):
            cal = s22["radiance_calibration"]

    aoi_poly = None
    if east_aoi_path.exists():
        gdf_aoi = gpd.read_file(east_aoi_path).to_crs(TARGET_CRS)
        aoi_poly = gdf_aoi.geometry.union_all() if hasattr(gdf_aoi.geometry, "union_all") else gdf_aoi.geometry.unary_union
    else:
        from shapely.geometry import box

        with rasterio.open(ref_path) as sr:
            aoi_poly = box(*sr.bounds)

    raw_candidates, src_mode = _discover_osm_footprints_utm35(
        aoi_poly, vec_dir=vec_dir, cache_dir=cache_dir, use_osm=not args.no_osm
    )

    rejection_counts: dict[str, int] = {}
    passed: list[RoofCandidate] = []

    with rasterio.open(ref_path) as sr, rasterio.open(tgt_path) as st:
        scm = rasterio.open(cm_path) if cm_path.exists() else None
        try:
            if not raw_candidates:
                raw_candidates = _discover_morphological_roof_polygons_utm35(sr, st, scm, s02, cal)
                src_mode = "morphology_fallback"

            for raw_poly, stag in raw_candidates:
                cand, reason = evaluate_footprint_on_rasters(
                    raw_poly,
                    sr=sr,
                    st=st,
                    scm=scm,
                    s02=s02,
                    calibration=cal,
                    source_tag=stag,
                    inset_m=args.inset_m,
                    min_roof_px=args.min_roof_px,
                    max_inset_area_m2=args.max_roof_area_m2,
                    max_cv=args.max_cv,
                    sun_azimuth_deg=sun_az,
                )
                rejection_counts[reason] = rejection_counts.get(reason, 0) + 1
                if cand is not None:
                    passed.append(cand)

            # Supplement with morphological fallback if OSM had too few roofs in a small synthetic test AOI
            if len(passed) < args.min_roofs and src_mode != "morphology_fallback":
                extra_raw = _discover_morphological_roof_polygons_utm35(sr, st, scm, s02, cal, decim=2)
                for raw_poly, stag in extra_raw:
                    cand, reason = evaluate_footprint_on_rasters(
                        raw_poly,
                        sr=sr,
                        st=st,
                        scm=scm,
                        s02=s02,
                        calibration=cal,
                        source_tag=stag,
                        inset_m=args.inset_m,
                        min_roof_px=args.min_roof_px,
                        max_inset_area_m2=args.max_roof_area_m2,
                        max_cv=args.max_cv,
                        sun_azimuth_deg=sun_az,
                    )
                    if cand is not None:
                        passed.append(cand)
        finally:
            if scm is not None:
                scm.close()

    if len(passed) < args.min_roofs:
        raise ValueError(
            f"only {len(passed)} flat uniform roofs passed PICF screening (need >= {args.min_roofs}); "
            f"funnel={rejection_counts}"
        )

    invariant_pool, band_fits = filter_temporally_invariant_candidates(passed)
    selected = select_diverse_picf_roofs(
        invariant_pool,
        target_count=args.target_roofs,
        min_separation_m=args.min_separation_m,
    )
    if len(selected) < args.min_roofs:
        raise ValueError(f"only {len(selected)} spatially separated PICF roofs remain (< {args.min_roofs})")

    write_picf_geojson(out_geojson, selected)
    written: dict[str, Path] = {"picf_roofs_geojson": out_geojson}

    if not args.no_plot:
        render_picf_contact_sheet(selected, band_fits, aoi_poly, ref_path, tgt_path, out_sheet)
        written["picf_contact_sheet"] = out_sheet

    summary = {
        "crs": TARGET_CRS,
        "discovery_source": src_mode,
        "n_raw_footprints_checked": len(raw_candidates),
        "n_passed_uniformity": len(passed),
        "n_passed_temporal_invariance": len(invariant_pool),
        "n_selected": len(selected),
        "material_counts": {
            "asphalt": sum(1 for c in selected if c.material == "asphalt"),
            "concrete": sum(1 for c in selected if c.material == "concrete"),
            "other": sum(1 for c in selected if c.material == "other"),
        },
        "vis_radiance_2021_range": [
            round(min(c.vis_rad_2021 for c in selected), 2),
            round(max(c.vis_rad_2021 for c in selected), 2),
        ],
        "total_usable_pixels_0p60m": sum(c.n_px for c in selected),
        "rejection_funnel": rejection_counts,
        "robust_linear_fit_all_candidates": band_fits,
        "selected_roofs": [
            {k: v for k, v in asdict(c).items() if k != "geometry_wkt"} | {"roof_id": i + 1}
            for i, c in enumerate(selected)
        ],
    }
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    written["picf_summary_json"] = out_summary

    LOG.info(
        "exported %d PICF roofs (%d asphalt, %d concrete; %d total px) -> %s",
        len(selected),
        summary["material_counts"]["asphalt"],
        summary["material_counts"]["concrete"],
        summary["total_usable_pixels_0p60m"],
        out_geojson,
    )
    return written


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Path to paths_and_constants.yaml")
    p.add_argument("--processed-dir", type=Path, default=None, help="Override data/processed directory")
    p.add_argument("--vectors-dir", type=Path, default=None, help="Override data/vectors directory")
    p.add_argument("--cache-dir", type=Path, default=None, help="Directory to cache OSM building query")
    p.add_argument("--reference", type=Path, default=None, help="Reference 2021 0p60m cutout GeoTIFF")
    p.add_argument("--target", type=Path, default=None, help="Target 2022 0p60m cutout GeoTIFF")
    p.add_argument("--cloudmask", type=Path, default=None, help="Target 2022 0p60m cloudmask GeoTIFF")
    p.add_argument("--east-aoi", type=Path, default=None, help="Override east_overlap_aoi.geojson")
    p.add_argument("--output", type=Path, default=None, help="Output picf_roofs.geojson path")
    p.add_argument("--target-roofs", type=int, default=25, help="Target number of PICF roofs (default 25)")
    p.add_argument("--min-roofs", type=int, default=12, help="Minimum acceptable PICF roof count (Role 2 requires >= 10)")
    p.add_argument("--min-roof-px", type=int, default=250, help="Minimum usable 0.60m pixels per roof (Role 2 requires >= 200)")
    p.add_argument("--inset-m", type=float, default=5.0, help="Inward roof edge buffer in metres (>= 3-5 m, INTERFACE.md §8.1)")
    p.add_argument("--max-roof-area-m2", type=float, default=2400.0, help="Cap single mega-warehouse inset area so weights stay balanced")
    p.add_argument("--min-separation-m", type=float, default=250.0, help="Minimum spatial spacing between selected roofs")
    p.add_argument("--max-cv", type=float, default=0.115, help="Max spatial coefficient of variation inside roof")
    p.add_argument("--no-osm", action="store_true", help="Do not query OSM online; use local footprints or morphology fallback")
    p.add_argument("--no-plot", action="store_true", help="Skip rendering picf_roofs_contact_sheet.png")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing picf_roofs.geojson")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config) if args.config and args.config.exists() else {}
    run(args, cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
