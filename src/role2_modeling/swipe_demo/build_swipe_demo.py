#!/usr/bin/env python3
"""Build the Role 2 swipe-map demo: CHMv2 at 14.2 deg (2021) vs 24.5 deg (2022) off-nadir.

Reads two CHMv2 prediction rasters (INTERFACE.md section 7.2), warps both onto one
shared Web-Mercator grid, quantises heights to 0.25 m and writes ONE self-contained
HTML page (Leaflet inlined, data embedded). Open it in a browser; no server needed.
Only the optional basemap tiles need internet.

The page embeds derived predictions (and, if given, licensed VHR imagery), so the
default output goes to data/demo/, which git ignores. Do not publish it.

Examples (from the repo root):
    # defaults: PICF predictions of the East pair, whole common extent
    python src/role2_modeling/swipe_demo/build_swipe_demo.py

    # what the demo video uses: zone outlines, RGB under the heights, RAW8 toggle
    python src/role2_modeling/swipe_demo/build_swipe_demo.py \
        --zones data/vectors/east_zones.geojson \
        --rgb-left  data/processed/kompsat_east_20210729_0p60m_picf.tif \
        --rgb-right data/processed/kompsat_east_20220719_0p60m_picf.tif \
        --right-raw8 data/predictions/kompsat_east_20220719_0p60m_raw8_chmv2.tif \
        --crop-zone E05 --pad 300 --max-px 3000

    # quick check without real data
    python src/role2_modeling/swipe_demo/build_swipe_demo.py --synthetic
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import sys
from pathlib import Path

import numpy as np
import rasterio
import rasterio.features
from rasterio.crs import CRS
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject, transform_bounds, transform_geom

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
WEB = CRS.from_epsg(3857)
NODATA_IN = -9999.0
Q_STEP = 0.25          # metres per uint8 step
Q_NODATA = 255         # 0..254 -> 0..63.5 m

# Paper, Table II (2022 minus 2021, metres, common-valid support).
ZONE_STATS = {
    "E01": {"pixels": 616333, "picf": 0.798, "raw8": 0.654, "dp95": 1.100, "rmsd": 2.475},
    "E02": {"pixels": 144486, "picf": 0.391, "raw8": 0.822, "dp95": 0.491, "rmsd": 2.158},
    "E03": {"pixels": 317231, "picf": 2.236, "raw8": 2.508, "dp95": 2.520, "rmsd": 3.273},
    "E04": {"pixels": 130429, "picf": 2.215, "raw8": 2.720, "dp95": 5.502, "rmsd": 3.800},
    "E05": {"pixels": 231514, "picf": 4.088, "raw8": 3.635, "dp95": 4.208, "rmsd": 5.518},
    "E06": {"pixels": 145580, "picf": 0.669, "raw8": 0.861, "dp95": 1.331, "rmsd": 1.843, "exploratory": True},
    "E07": {"pixels": 415826, "picf": 0.195, "raw8": 0.308, "dp95": 0.315, "rmsd": 1.200, "exploratory": True},
}


# --------------------------------------------------------------------------- config
def load_config() -> dict:
    cfg_path = REPO / "config" / "paths_and_constants.yaml"
    if not cfg_path.exists():
        return {}
    import yaml
    with open(cfg_path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def scene_label(cfg: dict, key: str, fallback: str) -> str:
    s = (cfg.get("scenes") or {}).get(key)
    if not s:
        return fallback
    d = str(s.get("date", ""))
    try:
        import datetime as dt
        d = dt.date.fromisoformat(d).strftime("%-d %b %Y") if sys.platform != "win32" \
            else dt.date.fromisoformat(d).strftime("%#d %b %Y")
    except Exception:
        pass
    return f"{d} · {s.get('off_nadir_deg')}° off-nadir"


# --------------------------------------------------------------------------- grid
def common_bounds_3857(paths: list[Path]) -> tuple[float, float, float, float]:
    boxes = []
    for p in paths:
        with rasterio.open(p) as src:
            boxes.append(transform_bounds(src.crs, WEB, *src.bounds, densify_pts=21))
    w = max(b[0] for b in boxes); s = max(b[1] for b in boxes)
    e = min(b[2] for b in boxes); n = min(b[3] for b in boxes)
    if w >= e or s >= n:
        sys.exit("ERROR: the input rasters do not overlap.")
    return w, s, e, n


def native_res_3857(path: Path) -> float:
    """Approximate source pixel size expressed in Web-Mercator metres."""
    with rasterio.open(path) as src:
        res = abs(src.res[0])
        if src.crs and src.crs.is_geographic:
            res *= 111_320.0
        lat = transform_bounds(src.crs, "EPSG:4326", *src.bounds)[1]
    return res / math.cos(math.radians(lat))


def make_grid(bounds, res: float, max_px: int):
    w, s, e, n = bounds
    res = max(res, max(e - w, n - s) / max_px)
    width = max(1, int(round((e - w) / res)))
    height = max(1, int(round((n - s) / res)))
    e = w + width * res
    s = n - height * res
    return from_bounds(w, s, e, n, width, height), width, height, (w, s, e, n), res


def warp_band(path: Path, band: int, transform, width, height, resampling, dst_nodata, dtype="float32"):
    out = np.full((height, width), dst_nodata, dtype=dtype)
    with rasterio.open(path) as src:
        src_nodata = src.nodata if src.nodata is not None else (NODATA_IN if dtype == "float32" else 0)
        reproject(
            source=rasterio.band(src, band), destination=out,
            src_transform=src.transform, src_crs=src.crs, src_nodata=src_nodata,
            dst_transform=transform, dst_crs=WEB, dst_nodata=dst_nodata,
            resampling=resampling, num_threads=2,
        )
    return out


# --------------------------------------------------------------------------- layers
def height_layer(path: Path, transform, width, height, downsample: float) -> tuple[str, dict]:
    rs = Resampling.average if downsample > 1.5 else Resampling.bilinear
    h = warp_band(path, 1, transform, width, height, rs, NODATA_IN)
    valid = np.isfinite(h) & (h > NODATA_IN + 1)
    q = np.full(h.shape, Q_NODATA, dtype=np.uint8)
    q[valid] = np.clip(np.round(h[valid] / Q_STEP), 0, Q_NODATA - 1).astype(np.uint8)
    hv = h[valid]
    info = {
        "file": path.name,
        "valid_share": round(float(valid.mean()), 4),
        "p50": round(float(np.percentile(hv, 50)), 2) if hv.size else None,
        "p95": round(float(np.percentile(hv, 95)), 2) if hv.size else None,
        "clipped_above_63_5m": int((hv > (Q_NODATA - 1) * Q_STEP).sum()),
    }
    return base64.b64encode(q.tobytes()).decode("ascii"), info


def rgb_layer(path: Path, transform, width, height, bands=(1, 2, 3), quality=85) -> str:
    from PIL import Image
    chans = []
    with rasterio.open(path) as src:
        is8 = src.dtypes[0] == "uint8"
    for b in bands:
        a = warp_band(path, b, transform, width, height, Resampling.bilinear, 0, dtype="float32")
        if not is8:
            v = a[a > 0]
            lo, hi = (np.percentile(v, [2, 98]) if v.size else (0, 1))
            a = np.where(a > 0, (a - lo) / max(hi - lo, 1e-6) * 254 + 1, 0)
        chans.append(np.clip(a, 0, 255).astype(np.uint8))
    img = Image.fromarray(np.dstack(chans), "RGB")
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def load_zones(path: Path | None) -> list[dict]:
    if not path:
        return []
    with open(path, encoding="utf-8") as f:
        gj = json.load(f)
    src_crs = "EPSG:32635"
    name = ((gj.get("crs") or {}).get("properties") or {}).get("name", "")
    if "4326" in name or "CRS84" in name:
        src_crs = "EPSG:4326"
    zones = []
    for i, feat in enumerate(gj.get("features", [])):
        props = feat.get("properties") or {}
        zid = next((str(props[k]) for k in ("area_id", "zone_id", "zone", "id", "name") if props.get(k)), f"Z{i+1:02d}")
        geom = transform_geom(src_crs, "EPSG:4326", feat["geometry"]) if src_crs != "EPSG:4326" else feat["geometry"]
        zones.append({"id": zid, "name": str(props.get("name") or ""), "geometry": geom, "stats": ZONE_STATS.get(zid.upper())})
    zones.sort(key=lambda z: z["id"])
    return zones


def zone_bounds_3857(zones: list[dict], zid: str, pad: float):
    k = pad / math.cos(math.radians(44.43))   # ground metres -> mercator metres (Bucharest)
    if zid.upper() == "ALL":
        bb = [transform_bounds("EPSG:4326", WEB, *rasterio.features.bounds(z["geometry"])) for z in zones]
        return (min(b[0] for b in bb) - k, min(b[1] for b in bb) - k, max(b[2] for b in bb) + k, max(b[3] for b in bb) + k)
    for z in zones:
        if z["id"].upper() == zid.upper():
            w, s, e, n = rasterio.features.bounds(z["geometry"])
            w, s, e, n = transform_bounds("EPSG:4326", WEB, w, s, e, n)
            return w - k, s - k, e + k, n + k
    sys.exit(f"ERROR: zone {zid} not found in --zones (have: {', '.join(z['id'] for z in zones)})")


# --------------------------------------------------------------------------- synthetic
def make_synthetic(folder: Path) -> dict:
    """Fake East-like predictions in EPSG:32635 so the page can be tested without data."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    H = W = 1400
    x0, y0, res = 430_000.0, 4_921_000.0, 0.6      # ~ East Bucharest, UTM 35N
    tf = from_bounds(x0, y0 - H * res, x0 + W * res, y0, W, H)
    yy, xx = np.mgrid[0:H, 0:W]
    trees = np.zeros((H, W), np.float32)
    for _ in range(420):
        cy, cx = rng.integers(0, H), rng.integers(0, W)
        r, ht = rng.uniform(4, 14), rng.uniform(6, 26)
        trees = np.maximum(trees, ht * np.clip(1 - ((yy - cy) ** 2 + (xx - cx) ** 2) / r ** 2, 0, None) ** 0.5)
    shift = np.roll(np.roll(trees, 6, axis=1), -3, axis=0)            # apparent parallax
    h21 = trees + rng.normal(0, 0.3, trees.shape)
    h22 = shift * 1.08 + 0.8 + rng.normal(0, 0.4, trees.shape)
    h22[200:420, 900:1200] = NODATA_IN                                   # a "cloud"
    rgb = np.dstack([90 + 60 * (trees < 1), 110 + 40 * (trees < 1), 80 + 50 * (trees < 1)]).astype(np.uint8)
    out = {}
    meta = dict(driver="GTiff", crs="EPSG:32635", transform=tf, width=W, height=H, compress="deflate")
    for name, arr in (("left", h21), ("right", h22), ("raw8", h22 - 0.6)):
        p = folder / f"synthetic_{name}_chmv2.tif"
        with rasterio.open(p, "w", count=1, dtype="float32", nodata=NODATA_IN, **meta) as dst:
            dst.write(np.where(arr == NODATA_IN, NODATA_IN, np.clip(arr, 0, None)).astype("float32"), 1)
        out[name] = p
    for name, im in (("rgb_left", rgb), ("rgb_right", np.roll(rgb, 6, axis=1))):
        p = folder / f"synthetic_{name}.tif"
        with rasterio.open(p, "w", count=3, dtype="uint8", nodata=0, **meta) as dst:
            dst.write(np.moveaxis(im, 2, 0))
        out[name] = p
    zone = {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {"zone_id": "E05"},
            "geometry": {"type": "Polygon", "coordinates": [[[x0 + 150, y0 - 150], [x0 + 600, y0 - 150],
                         [x0 + 600, y0 - 600], [x0 + 150, y0 - 600], [x0 + 150, y0 - 150]]]}}]}
    (folder / "synthetic_zones.geojson").write_text(json.dumps(zone))
    out["zones"] = folder / "synthetic_zones.geojson"
    return out


# --------------------------------------------------------------------------- main
def main() -> None:
    cfg = load_config()
    pred = REPO / (cfg.get("paths") or {}).get("predictions", "data/predictions")
    if not (pred / "kompsat_east_20210729_0p60m_picf_chmv2.tif").exists() and (pred / "req1").is_dir():
        pred = pred / "req1"
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--left", type=Path, default=pred / "kompsat_east_20210729_0p60m_picf_chmv2.tif",
                    help="2021 (14.2 deg) prediction")
    ap.add_argument("--right", type=Path, default=pred / "kompsat_east_20220719_0p60m_picf_chmv2.tif",
                    help="2022 (24.5 deg) prediction, PICF-matched input")
    ap.add_argument("--right-raw8", type=Path, help="optional 2022 RAW8 prediction (adds a PICF/RAW8 toggle)")
    ap.add_argument("--rgb-left", type=Path, help="optional 2021 RGB cutout shown under the left side")
    ap.add_argument("--rgb-right", type=Path, help="optional 2022 RGB cutout shown under the right side")
    ap.add_argument("--rgb-bands", type=int, nargs=3, default=(1, 2, 3), metavar=("R", "G", "B"))
    ap.add_argument("--zones", type=Path, help="GeoJSON of E01-E07 polygons (property zone_id or name)")
    ap.add_argument("--crop-zone", help="crop to one zone, e.g. E05, or ALL for the box around all zones (needs --zones)")
    ap.add_argument("--bbox", type=float, nargs=4, metavar=("W", "S", "E", "N"), help="crop, lon/lat degrees")
    ap.add_argument("--pad", type=float, default=200, help="ground metres around --crop-zone (default 200)")
    ap.add_argument("--max-px", type=int, default=2400, help="longest side of the embedded grid (default 2400)")
    ap.add_argument("--left-label", default=scene_label(cfg, "kompsat_east_2021", "29 Jul 2021 · 14.2° off-nadir"))
    ap.add_argument("--right-label", default=scene_label(cfg, "kompsat_east_2022", "19 Jul 2022 · 24.5° off-nadir"))
    ap.add_argument("--title", default="Same trees, different look — CHMv2 in East Bucharest")
    ap.add_argument("--out", type=Path, default=REPO / "data" / "demo" / "swipe_demo.html")
    ap.add_argument("--synthetic", action="store_true", help="build from generated fake data (pipeline test)")
    a = ap.parse_args()

    if a.synthetic:
        syn = make_synthetic(a.out.parent / "synthetic_inputs")
        a.left, a.right, a.right_raw8 = syn["left"], syn["right"], syn["raw8"]
        a.rgb_left, a.rgb_right, a.zones = syn["rgb_left"], syn["rgb_right"], syn["zones"]
        a.title = "SYNTHETIC TEST DATA — not real predictions"

    for p in [a.left, a.right] + [p for p in (a.right_raw8, a.rgb_left, a.rgb_right, a.zones) if p]:
        if not Path(p).exists():
            sys.exit(f"ERROR: file not found: {p}\n(see INTERFACE.md section 7 for expected names, or use --synthetic)")

    zones = load_zones(a.zones)
    preds = [a.left, a.right] + ([a.right_raw8] if a.right_raw8 else [])
    bounds = common_bounds_3857(preds)
    if a.crop_zone:
        cb = zone_bounds_3857(zones, a.crop_zone, a.pad)
    elif a.bbox:
        cb = transform_bounds("EPSG:4326", WEB, *a.bbox)
    else:
        cb = bounds
    bounds = (max(bounds[0], cb[0]), max(bounds[1], cb[1]), min(bounds[2], cb[2]), min(bounds[3], cb[3]))
    if bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
        sys.exit("ERROR: the crop does not overlap the predictions.")

    nat = native_res_3857(a.left)
    transform, width, height, bounds, res = make_grid(bounds, nat, a.max_px)
    downsample = res / nat
    ground_px = res * math.cos(math.radians(transform_bounds(WEB, "EPSG:4326", *bounds)[1]))
    print(f"grid {width} x {height} px, ~{ground_px:.2f} m ground pixel (x{downsample:.1f} of native)")

    layers, info = {}, {}
    for key, p in (("left", a.left), ("right", a.right), ("raw8", a.right_raw8)):
        if p:
            print(f"  heights  {key:5s} <- {p}")
            layers[key], info[key] = height_layer(p, transform, width, height, downsample)
    rgb = {}
    for key, p in (("left", a.rgb_left), ("right", a.rgb_right)):
        if p:
            print(f"  rgb      {key:5s} <- {p}")
            rgb[key] = rgb_layer(p, transform, width, height, tuple(a.rgb_bands))

    w, s, e, n = transform_bounds(WEB, "EPSG:4326", *bounds)
    data = {
        "title": a.title, "leftLabel": a.left_label, "rightLabel": a.right_label,
        "width": width, "height": height, "bounds": [[s, w], [n, e]], "groundPx": round(ground_px, 2),
        "qStep": Q_STEP, "qNodata": Q_NODATA, "layers": layers, "rgb": rgb, "info": info,
        "zones": zones, "synthetic": bool(a.synthetic),
        "model": (cfg.get("model") or {}).get("hf_id", "facebook/dinov3-vitl16-chmv2-dpt-head"),
    }
    tpl = (HERE / "template.html").read_text(encoding="utf-8")
    html = (tpl.replace("/*__LEAFLET_CSS__*/", (HERE / "vendor" / "leaflet.css").read_text(encoding="utf-8"))
               .replace("/*__LEAFLET_JS__*/", (HERE / "vendor" / "leaflet.js").read_text(encoding="utf-8"))
               .replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")))
               .replace("__TITLE__", a.title))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(html, encoding="utf-8")
    print(f"wrote {a.out}  ({a.out.stat().st_size / 1e6:.1f} MB)")
    for k, v in info.items():
        if v["clipped_above_63_5m"]:
            print(f"  note: {v['clipped_above_63_5m']} {k} pixels above 63.5 m were clipped for display")


if __name__ == "__main__":
    main()
