#!/usr/bin/env python3
"""
06_fetch_static_wri_chmv2.py  (Role 2 — Foundation Model & ML Lead)

Clip Meta/WRI's published global CHMv2 canopy-height map over Bucharest and
put it on our grid (EPSG:32635), as a baseline for Exp 2 and a sanity check
for our own CHMv2 runs (Script 05).

Source data (public AWS Open Data, CC BY 4.0, no AWS account needed)
--------------------------------------------------------------------
  https://dataforgood-fb-data.s3.amazonaws.com/forests/v2/global/dinov3_global_chm_v2_ml3/
    chm/<quadkey>.tif            uint8 canopy height in whole metres, EPSG:3857,
                                 zoom-10 Bing quadkey tiles (~1.19 m Mercator
                                 pixels = ~0.85 m on the ground in Bucharest)
    metadata/<quadkey>.geojson   footprints of the source images (EPSG:4326)
                                 with their acquisition date (acq_date)
  The tiles declare no nodata: 0 means "0 m" AND "no image". Pixels outside
  the image footprints are therefore set to nodata here.

Outputs (float32 metres, nodata = -9999, same contract as Script 05)
--------------------------------------------------------------------
  A. native  : data/predictions/static_wri_chmv2_<aoi>.tif
               EPSG:32635 at the map's own ground resolution (~0.85 m),
               for viewing / the demo.
  B. matched : data/predictions/static_wri_chmv2_on_<raster>.tif   (--match-grid)
               resampled onto exactly the grid of a given raster (e.g. a
               Role 1 cutout or a Script 05 prediction), so pixel (r, c) is
               the same ground in both -> pixel-by-pixel comparisons.

Where the area comes from (first that applies)
----------------------------------------------
  --bbox W S E N [--name NAME]   lon/lat box
  --aoi NAME=PATH.geojson        one or more AOI files
  config aoi.* files that exist  (Role 1, Script 01)
  fallback                       Bucharest inside the ring road

Usage
-----
  python src/role2_modeling/06_fetch_static_wri_chmv2.py                 # Bucharest fallback
  python src/role2_modeling/06_fetch_static_wri_chmv2.py --bbox 26.05 44.44 26.07 44.45 --name grozavesti
  python src/role2_modeling/06_fetch_static_wri_chmv2.py --match-grid data/processed/kompsat_east_2021_0p60m.tif

Tiles are downloaded once (20-250 MB each) into data/raw/wri_chmv2/ (git-ignored).
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import shutil
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

LOG = logging.getLogger("wri_chmv2")

NODATA_OUT = -9999.0
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "config" / "paths_and_constants.yaml"
DEFAULT_CACHE = REPO_ROOT / "data" / "raw" / "wri_chmv2"

BUCKET_URL = "https://dataforgood-fb-data.s3.amazonaws.com/forests/v2/global/dinov3_global_chm_v2_ml3"
TILE_URL = BUCKET_URL + "/chm/{quadkey}.tif"
FOOTPRINT_URL = BUCKET_URL + "/metadata/{quadkey}.geojson"
ZOOM = 10
BUCHAREST_BBOX = (25.97, 44.34, 26.23, 44.54)  # W, S, E, N (lon/lat), roughly inside the ring road
CITATION = ("Meta and World Resources Institute (WRI) - 2026. Version 2 High Resolution Canopy Height "
            "Maps (CHMv2). https://registry.opendata.aws/dataforgood-fb-forestsv2. CC BY 4.0. "
            "Source imagery for CHM (c) 2016 Vantor.")

WEB_MERCATOR_HALF = 20037508.342789244  # metres, half the width of the EPSG:3857 world


# ---------------------------------------------------------------------------
# Quadkey tile maths (pure python, unit-testable)
# ---------------------------------------------------------------------------
def tile_xy(lon: float, lat: float, zoom: int = ZOOM) -> tuple[int, int]:
    """Web-Mercator tile column/row containing a lon/lat point."""
    n = 2 ** zoom
    lat = max(min(lat, 85.0511), -85.0511)
    x = int((lon + 180.0) / 360.0 * n)
    y = int((1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n)
    return min(max(x, 0), n - 1), min(max(y, 0), n - 1)


def quadkey(x: int, y: int, zoom: int = ZOOM) -> str:
    """Bing-style quadkey of tile (x, y) — Meta names its CHM tiles this way."""
    digits = []
    for i in range(zoom, 0, -1):
        mask = 1 << (i - 1)
        digits.append(str((1 if x & mask else 0) + (2 if y & mask else 0)))
    return "".join(digits)


def quadkeys_for_bounds(west: float, south: float, east: float, north: float, zoom: int = ZOOM) -> list[str]:
    """Quadkeys of all tiles that touch a lon/lat box."""
    x0, y0 = tile_xy(west, north, zoom)
    x1, y1 = tile_xy(east, south, zoom)
    return [quadkey(x, y, zoom) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]


def quadkey_bounds_3857(qk: str) -> tuple[float, float, float, float]:
    """(left, bottom, right, top) of a quadkey tile in EPSG:3857 metres."""
    x = y = 0
    for d in qk:
        x, y = 2 * x + (int(d) & 1), 2 * y + (int(d) >> 1)
    size = 2 * WEB_MERCATOR_HALF / 2 ** len(qk)
    left, top = -WEB_MERCATOR_HALF + x * size, WEB_MERCATOR_HALF - y * size
    return left, top - size, left + size, top


def snapped_grid(bounds: tuple[float, float, float, float], res: float):
    """Grid (transform, width, height) covering `bounds`, with edges on multiples of `res`."""
    from rasterio.transform import from_origin

    left, bottom, right, top = bounds
    left = math.floor(left / res) * res
    top = math.ceil(top / res) * res
    width = int(math.ceil((right - left) / res))
    height = int(math.ceil((top - bottom) / res))
    return from_origin(left, top, res, res), width, height


# ---------------------------------------------------------------------------
# Download / cache
# ---------------------------------------------------------------------------
def _download(url: str, dest: Path, timeout: int = 120) -> bool:
    """Stream url -> dest via a .part file. False if the object does not exist."""
    part = dest.with_name(dest.name + ".part")
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            size = int(r.headers.get("Content-Length") or 0)
            LOG.info("  downloading %s (%.0f MB)", url.rsplit("/", 1)[-1], size / 1e6)
            with open(part, "wb") as f:
                shutil.copyfileobj(r, f, length=8 << 20)
    except urllib.error.HTTPError as e:
        if e.code in (403, 404):  # S3 answers 403 for missing keys in a public bucket
            return False
        raise
    if size and part.stat().st_size != size:
        part.unlink()
        raise OSError(f"incomplete download of {url}")
    part.replace(dest)
    return True


def fetch_tile(qk: str, cache: Path, offline: bool = False) -> tuple[Path | None, Path | None]:
    """Return local (tile.tif, footprints.geojson); None for parts that do not exist."""
    cache.mkdir(parents=True, exist_ok=True)
    tif, fp = cache / f"{qk}.tif", cache / f"{qk}.geojson"
    if not tif.exists():
        if offline:
            raise FileNotFoundError(f"{tif} not cached and --offline is set")
        if not _download(TILE_URL.format(quadkey=qk), tif):
            LOG.warning("  tile %s not in the bucket (no coverage) - skipped", qk)
            return None, None
    if not fp.exists() and not offline:
        if not _download(FOOTPRINT_URL.format(quadkey=qk), fp):
            LOG.warning("  no image footprints for %s - tile used unmasked", qk)
    return tif, (fp if fp.exists() else None)


# ---------------------------------------------------------------------------
# Footprints
# ---------------------------------------------------------------------------
@dataclass
class Footprints:
    geoms_wgs84: list = field(default_factory=list)
    dates: list = field(default_factory=list)  # acq_date per geometry (str or None)

    @classmethod
    def load(cls, paths: Sequence[Path]) -> "Footprints":
        fps = cls()
        for p in paths:
            for feat in json.loads(Path(p).read_text()).get("features", []):
                if feat.get("geometry"):
                    fps.geoms_wgs84.append(feat["geometry"])
                    fps.dates.append((feat.get("properties") or {}).get("acq_date"))
        return fps

    def date_range(self, bbox_wgs84: tuple[float, float, float, float]) -> list[str] | None:
        """Earliest/latest acquisition date of the images that touch the box."""
        try:
            from shapely.geometry import box, shape
        except ImportError:
            ds = sorted(str(d) for d in self.dates if d)
            return [ds[0], ds[-1]] if ds else None
        aoi = box(*bbox_wgs84)
        ds = sorted(str(d) for g, d in zip(self.geoms_wgs84, self.dates) if d and shape(g).intersects(aoi))
        return [ds[0], ds[-1]] if ds else None


# ---------------------------------------------------------------------------
# Areas of interest and target grids
# ---------------------------------------------------------------------------
@dataclass
class Target:
    name: str
    out_path: Path
    crs: object
    transform: object
    width: int
    height: int
    bbox_wgs84: tuple[float, float, float, float]
    kind: str  # "native" or "matched"


def geojson_bounds_wgs84(path: Path) -> tuple[float, float, float, float]:
    """Lon/lat bounds of every geometry in a GeoJSON (handles a legacy 'crs' member)."""
    data = json.loads(Path(path).read_text())
    feats = data.get("features") or [data]
    xs, ys = [], []

    def walk(c):
        if isinstance(c[0], (int, float)):
            xs.append(c[0]); ys.append(c[1])
        else:
            for cc in c:
                walk(cc)

    for f in feats:
        geom = f.get("geometry", f)
        if geom and geom.get("coordinates"):
            walk(geom["coordinates"])
    if not xs:
        raise ValueError(f"{path}: no coordinates")
    crs_name = ((data.get("crs") or {}).get("properties") or {}).get("name", "EPSG:4326")
    if "32635" in crs_name:
        crs_name = "EPSG:32635"
    elif "CRS84" in crs_name or "4326" in crs_name:
        crs_name = "EPSG:4326"
    b = (min(xs), min(ys), max(xs), max(ys))
    if crs_name == "EPSG:4326":
        return b
    from rasterio.warp import transform_bounds

    return tuple(transform_bounds(crs_name, "EPSG:4326", *b, densify_pts=21))


def native_target(name: str, bbox_wgs84, res: float, crs: str, out_dir: Path) -> Target:
    from rasterio.crs import CRS
    from rasterio.warp import transform_bounds

    b = transform_bounds("EPSG:4326", crs, *bbox_wgs84, densify_pts=21)
    transform, w, h = snapped_grid(b, res)
    return Target(name, out_dir / f"static_wri_chmv2_{name}.tif", CRS.from_string(crs),
                  transform, w, h, tuple(bbox_wgs84), "native")


def matched_target(raster: Path, out_dir: Path) -> Target:
    import rasterio
    from rasterio.warp import transform_bounds

    with rasterio.open(raster) as src:
        if src.crs is None:
            raise ValueError(f"{raster.name} has no CRS")
        bbox = transform_bounds(src.crs, "EPSG:4326", *src.bounds, densify_pts=21)
        return Target(raster.stem, out_dir / f"static_wri_chmv2_on_{raster.stem}.tif", src.crs,
                      src.transform, src.width, src.height, tuple(bbox), "matched")


def ground_resolution(tile: Path, lat: float) -> float:
    """Ground pixel size (m) of a Web-Mercator tile at a latitude: res * cos(lat)."""
    import rasterio

    with rasterio.open(tile) as src:
        return abs(src.res[0]) * math.cos(math.radians(lat))


# ---------------------------------------------------------------------------
# Reprojection
# ---------------------------------------------------------------------------
def build_output(target: Target, tiles: Sequence[Path], footprints: Footprints | None,
                 resampling: str = "bilinear", max_block_px: int = 32_000_000) -> dict:
    """Warp all tiles onto the target grid in full-width row bands, mask outside the
    image footprints, write a float32 GeoTIFF. Returns a summary dict.

    Full-width bands (not square blocks) because Meta's tiles may be stored in
    strips: each source row is then decompressed about once, not once per block."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.features import geometry_mask
    from rasterio.warp import reproject, transform_bounds, transform_geom
    from rasterio.windows import Window, bounds as win_bounds, transform as win_transform

    srcs = [rasterio.open(t) for t in tiles]
    try:
        src_bounds = [transform_bounds(s.crs, target.crs, *s.bounds, densify_pts=21) for s in srcs]
        geoms = ([transform_geom("EPSG:4326", target.crs, g) for g in footprints.geoms_wgs84]
                 if footprints and footprints.geoms_wgs84 else None)

        profile = {
            "driver": "GTiff", "dtype": "float32", "count": 1, "width": target.width,
            "height": target.height, "crs": target.crs, "transform": target.transform,
            "nodata": NODATA_OUT, "compress": "deflate", "predictor": 3, "BIGTIFF": "IF_SAFER",
        }
        if target.width >= 256 and target.height >= 256:
            profile.update(tiled=True, blockxsize=256, blockysize=256)

        n = s1 = n_gt2 = 0
        vmin, vmax = math.inf, -math.inf
        target.out_path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(target.out_path, "w", **profile) as dst:
            band_rows = max(256, max_block_px // max(target.width, 1))
            for row in range(0, target.height, band_rows):
                win = Window(0, row, target.width, min(band_rows, target.height - row))
                wt = win_transform(win, target.transform)
                l, b, r, t = win_bounds(win, target.transform)
                out = np.full((int(win.height), int(win.width)), np.nan, np.float32)
                for s, (sl, sb, sr, st) in zip(srcs, src_bounds):
                    if sr <= l or sl >= r or st <= b or sb >= t:
                        continue
                    reproject(
                        source=rasterio.band(s, 1), destination=out,
                        src_transform=s.transform, src_crs=s.crs, src_nodata=None,
                        dst_transform=wt, dst_crs=target.crs, dst_nodata=np.nan,
                        init_dest_nodata=False, resampling=Resampling[resampling],
                    )
                if geoms:
                    inside = geometry_mask(geoms, out.shape, wt, invert=True)
                    out[~inside] = np.nan
                v = out[np.isfinite(out)]
                if v.size:
                    n += v.size; s1 += float(v.sum()); n_gt2 += int((v > 2.0).sum())
                    vmin, vmax = min(vmin, float(v.min())), max(vmax, float(v.max()))
                dst.write(np.where(np.isfinite(out), out, NODATA_OUT).astype(np.float32), 1, window=win)
            dst.set_band_description(1, "canopy_height_m")
            summary = ({"valid_px": 0} if n == 0 else
                       {"valid_px": n, "min": round(vmin, 2), "mean": round(s1 / n, 2),
                        "max": round(vmax, 2), "frac_gt_2m": round(n_gt2 / n, 4)})
            dst.update_tags(
                source="Meta/WRI CHMv2 global map (dinov3_global_chm_v2_ml3)",
                source_tiles=json.dumps([t.stem for t in tiles]),
                source_url=BUCKET_URL,
                acq_date_range=json.dumps(footprints.date_range(target.bbox_wgs84) if footprints and footprints.geoms_wgs84 else None),
                footprint_masked=str(bool(geoms)),
                grid=target.kind, resampling=resampling, units="metres",
                summary=json.dumps(summary), citation=CITATION,
                created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            )
        return summary
    finally:
        for s in srcs:
            s.close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def load_config(path: Path) -> dict:
    if not path.exists():
        return {}
    import yaml

    with open(path) as f:
        return yaml.safe_load(f) or {}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--bbox", type=float, nargs=4, metavar=("W", "S", "E", "N"), help="lon/lat box")
    p.add_argument("--name", default="custom", help="AOI name for --bbox")
    p.add_argument("--aoi", nargs="+", metavar="NAME=PATH", help="AOI GeoJSON files")
    p.add_argument("--match-grid", type=Path, nargs="+", metavar="RASTER",
                   help="also write the map on exactly these rasters' grids")
    p.add_argument("--no-native", action="store_true", help="only write --match-grid outputs")
    p.add_argument("--res", type=float, help="native output pixel size in m (default: the map's ground res)")
    p.add_argument("--resampling", default="bilinear", choices=["bilinear", "nearest", "cubic", "average"])
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--output-dir", type=Path, help="default: paths.predictions from config")
    p.add_argument("--offline", action="store_true", help="use only already-cached tiles")
    p.add_argument("--overwrite", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    cfg = load_config(args.config)
    crs = cfg.get("crs", "EPSG:32635")
    out_dir = args.output_dir or REPO_ROOT / cfg.get("paths", {}).get("predictions", "data/predictions")

    # 1. which areas?
    aois: dict[str, tuple] = {}
    if args.bbox:
        aois[args.name] = tuple(args.bbox)
    for spec in args.aoi or []:
        name, _, path = spec.partition("=")
        aois[name] = geojson_bounds_wgs84(Path(path))
    if not aois and not args.match_grid:
        for name, rel in (cfg.get("aoi") or {}).items():
            if (REPO_ROOT / rel).exists():
                aois[name] = geojson_bounds_wgs84(REPO_ROOT / rel)
        if not aois:
            LOG.info("no AOI files yet -> using the Bucharest fallback box %s", BUCHAREST_BBOX)
            aois["bucharest"] = BUCHAREST_BBOX

    # 2. which tiles? download them once
    boxes = list(aois.values()) if not args.no_native else []
    match_targets = [matched_target(r, out_dir) for r in (args.match_grid or [])]
    boxes += [t.bbox_wgs84 for t in match_targets]
    keys = sorted({qk for b in boxes for qk in quadkeys_for_bounds(*b)})
    LOG.info("tiles needed: %s", keys)
    tiles, fp_files = [], []
    for qk in keys:
        tif, fp = fetch_tile(qk, args.cache_dir, args.offline)
        if tif:
            tiles.append(tif)
        if fp:
            fp_files.append(fp)
    if not tiles:
        LOG.error("no CHMv2 tiles available for this area")
        return 1
    footprints = Footprints.load(fp_files) if fp_files else None
    if footprints is None:
        LOG.warning("no footprints: 0 m and 'no image' cannot be told apart")

    # 3. which output grids?
    targets = list(match_targets)
    if not args.no_native:
        for name, b in aois.items():
            res = args.res or round(ground_resolution(tiles[0], (b[1] + b[3]) / 2), 2)
            targets.append(native_target(name, b, res, crs, out_dir))

    # 4. warp + mask + write
    failed = 0
    for t in targets:
        if t.out_path.exists() and not args.overwrite:
            LOG.info("skip %s (exists, use --overwrite)", t.out_path.name)
            continue
        try:
            res = abs(t.transform.a)
            LOG.info("%s: %s grid %dx%d px at %.2f m", t.out_path.name, t.kind, t.width, t.height, res)
            summary = build_output(t, tiles, footprints, args.resampling)
            LOG.info("  heights %s -> %s", summary, t.out_path)
        except Exception as e:
            failed += 1
            LOG.error("%s failed: %s", t.out_path.name, e)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
