"""Build prediction-independent, exploratory optical vegetation proximity strata.

Uses radiance NDVI from two inspected VHR dates, never CHMv2 heights. Coverage
means valid optical support, not independently validated vegetation completeness.
Thresholds are required scientific protocol parameters; sensitivity is essential.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import hashlib
import logging
import math
from pathlib import Path
from typing import Any, Sequence

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import geometry_mask, shapes
from rasterio.windows import Window, from_bounds
from shapely.geometry import box, shape
from shapely.ops import unary_union
import yaml

ROOT = Path(__file__).resolve().parents[2]
LOG = logging.getLogger("rq3_vegetation")


def radiance_ndvi(red: np.ndarray, nir: np.ndarray, calibration: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return unclipped radiance NDVI and support; nonpositive radiances invalid."""
    red_rad = red.astype(np.float64) * float(calibration['Red']['gain']) + float(calibration['Red']['offset'])
    nir_rad = nir.astype(np.float64) * float(calibration['NIR']['gain']) + float(calibration['NIR']['offset'])
    valid = np.isfinite(red_rad) & np.isfinite(nir_rad) & (red_rad > 0) & (nir_rad > 0)
    out = np.full(red.shape, np.nan, dtype=np.float64)
    np.divide(nir_rad - red_rad, nir_rad + red_rad, out=out, where=valid)
    return out, valid


def classify_neighborhood(geometry: Any, vegetation: np.ndarray, valid: np.ndarray,
                          transform: Any, buffer_m: float, extent_complete: bool = True) -> dict:
    """Classify entire surface by exact distance to mapped vegetation pixel cells.

    All pixels touching the 15m neighborhood require valid two-date support.
    No vegetation within the searched rectangle gives a censored distance, never
    a fabricated nearest distance. Exact 15m belongs to Zone 2.
    """
    neighborhood = geometry.buffer(buffer_m)
    needed = geometry_mask([neighborhood.__geo_interface__], valid.shape, transform, invert=True, all_touched=True)
    complete = extent_complete and bool(needed.any()) and bool(valid[needed].all())
    polygons = [shape(g) for g, value in shapes(vegetation.astype('uint8'), mask=vegetation, transform=transform) if value == 1]
    distance = float(geometry.distance(unary_union(polygons))) if polygons else None
    # Local search includes buffer plus a pixel diagonal. A measured >buffer
    # distance can be censored by the window; publish a lower bound instead.
    censored = distance is None or distance > buffer_m
    zone = 'unknown' if not complete else ('zone1' if censored else 'zone2')
    return {'zone': zone, 'coverage_status': 'verified_present' if complete else 'unverified',
            'reference_completeness': 'unvalidated_optical_screening',
            'optical_neighborhood_complete': complete, 'distance_m': None if censored else distance,
            'distance_lower_bound_m': buffer_m if censored and complete else None,
            'distance_is_censored': censored, 'neighborhood_pixel_count': int(needed.sum()),
            'invalid_neighborhood_pixel_count': int((needed & ~valid).sum()),
            'vegetation_neighborhood_pixel_count': int((needed & vegetation).sum())}


def classify_features(buildings: gpd.GeoDataFrame, images: list[Path], cloud_mask: Path,
                      metadata: dict, thresholds: list[float], buffer_m: float,
                      expected_crs: str) -> tuple[dict[float, gpd.GeoDataFrame], dict]:
    """Window each footprint plus its buffer and classify an optical union.

    Every date must have valid Red/NIR pixels, positive calibrated radiances,
    and clear cloud support. Union vegetation across dates is conservative with
    respect to mapping trees visible in either pass; grass also counts.
    """
    if buildings.crs is None or buildings.empty:
        raise ValueError('Building input must have a CRS and at least one polygon')
    if 'source_id' not in buildings or buildings.source_id.isna().any() or buildings.source_id.duplicated().any():
        raise ValueError('Building source_id must be present, non-null and unique')
    if not thresholds or not all(math.isfinite(t) and -1 < t < 1 for t in thresholds):
        raise ValueError('Explicit NDVI thresholds must be finite and between -1 and 1')
    if not math.isfinite(buffer_m) or buffer_m < 0:
        raise ValueError('Buffer must be finite and nonnegative')
    records: dict[float, list[dict]] = {t: [] for t in thresholds}
    input_info = []
    with ExitStack() as stack:
        scenes = [stack.enter_context(rasterio.open(p)) for p in images]
        if len(scenes) != 2:
            raise ValueError('Exactly two image dates required')
        reference = scenes[0]
        if reference.crs != rasterio.crs.CRS.from_user_input(expected_crs) or not reference.crs.is_projected:
            raise ValueError('Image CRS must equal configured projected metre CRS')
        if reference.crs.linear_units != 'metre':
            raise ValueError('Image CRS axes must be metres')
        if reference.transform.b or reference.transform.d or reference.transform.a <= 0 or reference.transform.e >= 0:
            raise ValueError('Only north-up metric grids supported')
        cloud = stack.enter_context(rasterio.open(cloud_mask))
        grid = lambda ds: (ds.crs, ds.transform, ds.width, ds.height)
        if any(grid(d) != grid(reference) for d in scenes[1:] + [cloud]) or cloud.count != 1:
            raise ValueError('Image/cloud CRS or grid mismatch')
        calibrations = []
        for path, ds in zip(images, scenes):
            if ds.count != 4 or tuple(str(d).lower() for d in ds.descriptions) != ('red', 'green', 'blue', 'nir'):
                raise ValueError(f'Expected inspected red/green/blue/nir band descriptions: {path}')
            scene_id = ds.tags().get('scene_id')
            calibration = metadata.get('scenes', {}).get(scene_id, {}).get('radiance_calibration')
            if not calibration or not all(k in calibration for k in ('Red', 'NIR')):
                raise ValueError(f'Missing scene-specific radiance calibration for {scene_id}')
            calibrations.append(calibration)
            input_info.append({'path': str(path.resolve()), 'size_bytes': path.stat().st_size, 'mtime_ns': path.stat().st_mtime_ns, 'tags': ds.tags(), 'crs': str(ds.crs),
                               'shape': [ds.height, ds.width], 'transform': list(ds.transform),
                               'descriptions': ds.descriptions, 'nodata': ds.nodata,
                               'radiance_calibration': {k: calibration[k] for k in ('Red', 'NIR')}})
        projected = buildings.to_crs(reference.crs).sort_values('source_id')
        pad = buffer_m + math.hypot(reference.transform.a, reference.transform.e)
        bounds_geometry = box(*reference.bounds)
        for position, (_, row) in enumerate(projected.iterrows()):
            geometry = row.geometry
            if geometry is None or geometry.is_empty or not geometry.is_valid or geometry.geom_type not in ('Polygon', 'MultiPolygon'):
                raise ValueError(f'Invalid/unsupported footprint geometry: {row.source_id}')
            x0, y0, x1, y1 = geometry.bounds
            raw = from_bounds(x0-pad, y0-pad, x1+pad, y1+pad, reference.transform)
            c0, r0 = math.floor(raw.col_off), math.floor(raw.row_off)
            c1, r1 = math.ceil(raw.col_off+raw.width), math.ceil(raw.row_off+raw.height)
            # Clip reads while explicitly tracking incomplete neighborhoods.
            c0, r0, c1, r1 = max(c0, 0), max(r0, 0), min(c1, reference.width), min(r1, reference.height)
            base = {k: row.get(k) for k in ('source_id', 'source', 'type', 'osm_id', 'osm_type') if k in row.index}
            base['geometry'] = geometry
            if c1 <= c0 or r1 <= r0:
                for threshold in thresholds:
                    records[threshold].append({**base, 'zone': 'unknown', 'coverage_status': 'unverified',
                        'reference_completeness': 'unvalidated_optical_screening', 'optical_neighborhood_complete': False,
                        'exclusion_reason': 'outside_optical_extent', 'ndvi_threshold': threshold})
                continue
            window = Window(c0, r0, c1-c0, r1-r0)
            transform = reference.window_transform(window)
            cloud_values = cloud.read(1, window=window)
            if not np.isin(cloud_values, (0, 1)).all():
                raise ValueError('Cloud mask must use 0=clear, 1=exclude')
            valid = (cloud_values == 0) & (cloud.read_masks(1, window=window) > 0)
            ndvis = []
            for ds, calibration in zip(scenes, calibrations):
                red, nir = ds.read([1, 4], window=window)
                ndvi, support = radiance_ndvi(red, nir, calibration)
                valid &= support & (ds.read_masks(1, window=window) > 0) & (ds.read_masks(4, window=window) > 0)
                ndvis.append(ndvi)
            extent_complete = bounds_geometry.covers(geometry.buffer(buffer_m))
            for threshold in thresholds:
                vegetation = valid & ((ndvis[0] > threshold) | (ndvis[1] > threshold))
                stats = classify_neighborhood(geometry, vegetation, valid, transform, buffer_m, extent_complete)
                records[threshold].append({**base, **stats, 'ndvi_threshold': threshold})
            if position % 250 == 0:
                LOG.info('Classified %d/%d footprints', position+1, len(projected))
    frames = {t: gpd.GeoDataFrame(items, geometry='geometry', crs=expected_crs) for t, items in records.items()}
    return frames, {'images': input_info, 'cloud_mask': str(cloud_mask.resolve()), 'thresholds': thresholds,
        'buffer_m': buffer_m, 'feature_count': len(buildings), 'model_predictions_used_for_selection': False,
        'method': 'Radiance NDVI > threshold in either date; complete two-date positive-radiance and cloud-clear support required throughout buffered surface; exact distances to pixel-cell polygons',
        'coverage_assertion': 'verified_present asserts valid optical support only; not validated vegetation detection completeness',
        'limitations': ['Radiance NDVI is not surface-reflectance NDVI; thresholds exploratory.',
            'All mapped vegetation including grass counts; no tree-height selection.',
            'Dark/shadow pixels with nonpositive calibrated radiance are unknown, never zero vegetation.',
            'Current OSM footprints can differ from acquisition-date buildings.',
            'No independent field or height truth; Zone 1 is an operational stratum, never proof of hallucination.']}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'config/paths_and_constants.yaml')
    parser.add_argument('--images', type=Path, nargs=2, required=True)
    parser.add_argument('--cloud-mask', type=Path, required=True)
    parser.add_argument('--metadata', type=Path, required=True)
    parser.add_argument('--buildings', type=Path, required=True)
    parser.add_argument('--thresholds', type=float, nargs='+', required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--max-features', type=int)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')
    resolve = lambda p: p if p.is_absolute() else ROOT/p
    config = yaml.safe_load(resolve(args.config).read_text())
    out = resolve(args.output_dir)
    if out.exists() and any(out.iterdir()) and not args.overwrite:
        raise FileExistsError(f'Output exists: {out}; use --overwrite')
    buildings = gpd.read_file(resolve(args.buildings))
    if args.max_features is not None:
        if args.max_features <= 0:
            raise ValueError('--max-features must be positive')
        buildings = buildings.sort_values('source_id').head(args.max_features)
    frames, manifest = classify_features(buildings, [resolve(p) for p in args.images],
        resolve(args.cloud_mask), json.loads(resolve(args.metadata).read_text()), args.thresholds,
        float(config['controls']['vegetation_buffer_m']), config['crs'])
    out.mkdir(parents=True, exist_ok=True)
    manifest.update(buildings=str(resolve(args.buildings)), metadata=str(resolve(args.metadata)), max_features=args.max_features)
    manifest['sha256'] = {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (resolve(args.buildings), resolve(args.metadata), resolve(args.config), Path(__file__))}
    manifest['zone_counts'] = {}
    for threshold, frame in frames.items():
        name = f'threshold_{threshold:g}'.replace('.', 'p')
        folder = out/name
        folder.mkdir(exist_ok=True)
        frame.to_file(folder/'all_controls.geojson', driver='GeoJSON')
        manifest['zone_counts'][str(threshold)] = frame.zone.value_counts().to_dict()
        for zone, filename in [('zone1', 'zone1_pure_builtup.geojson'), ('zone2', 'zone2_canopy_spillover.geojson'), ('unknown', 'unknown_controls.geojson')]:
            frame[frame.zone == zone].to_file(folder/filename, driver='GeoJSON')
    (out/'vegetation_protocol.json').write_text(json.dumps(manifest, indent=2))
    LOG.info('Zone counts: %s', manifest['zone_counts'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
