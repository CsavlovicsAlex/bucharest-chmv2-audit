"""Unique-pixel RQ3 summaries on joint prediction-valid spatial support.

Inputs are independently selected operational controls, not height truth. Vector
geometries must already use ``expected_crs``; no reprojection is implicit.
"""
from __future__ import annotations

from contextlib import ExitStack
import logging
from pathlib import Path
import tempfile
from typing import Mapping, Sequence

import numpy as np
import rasterio
from rasterio.features import geometry_mask
from rasterio.windows import Window
from shapely import STRtree
from shapely.geometry import box
from shapely.geometry.base import BaseGeometry

LOG = logging.getLogger(__name__)


def unique_zone_masks(masks: Mapping[str, np.ndarray]) -> tuple[dict[str, np.ndarray], int]:
    """Exclude pixel centres assigned to multiple zones, retaining within-zone union."""
    if not masks:
        return {}, 0
    shape = next(iter(masks.values())).shape
    if any(mask.shape != shape for mask in masks.values()):
        raise ValueError("Zone mask grid mismatch")
    membership = np.zeros(shape, dtype=np.uint16)
    for mask in masks.values():
        membership += mask.astype(bool)
    conflict = membership > 1
    return {zone: mask.astype(bool) & ~conflict for zone, mask in masks.items()}, int(conflict.sum())


def _validate_prediction(ds: rasterio.io.DatasetReader, expected_crs: str) -> None:
    if ds.crs != rasterio.crs.CRS.from_user_input(expected_crs):
        raise ValueError(f"Prediction CRS does not match {expected_crs}: {ds.name}")
    if not ds.crs.is_projected or ds.crs.linear_units != "metre":
        raise ValueError("Prediction CRS must be projected in metres")
    if ds.count != 1 or ds.dtypes != ("float32",) or ds.nodata != -9999:
        raise ValueError(f"Prediction requires one float32 band and NoData -9999: {ds.name}")
    if ds.descriptions[0] != "canopy_height_m":
        raise ValueError(f"Missing canopy_height_m band description: {ds.name}")
    units = ds.tags().get("units", "").casefold()
    if units not in {"m", "metre", "metres", "meter", "meters"}:
        raise ValueError(f"Prediction units must be metres: {ds.name}")
    if ds.transform.b != 0 or ds.transform.d != 0 or ds.transform.a <= 0 or ds.transform.e >= 0:
        raise ValueError("Only north-up, unrotated prediction grids are supported")


def summarize_zones(
    zone_geometries: Mapping[str, Sequence[BaseGeometry]],
    prediction_paths: Mapping[str, Path],
    *,
    thresholds: Sequence[float],
    expected_crs: str,
    cloud_mask_path: Path | None = None,
    tile_size: int = 512,
    temporary_dir: Path | None = None,
) -> list[dict]:
    """Pool unique zone pixels, using identical valid support for every prediction.

    Pixel centres define membership. Cross-zone conflicts are excluded from all
    zones and counted. Duplicate/overlapping features within a zone contribute
    each pixel once. All prediction masks/NoData and the optional binary cloud
    mask are intersected. Values remain raw, including finite negative heights.
    Exact quantiles use temporary disk files and in-place memory-mapped selection;
    raster arrays are limited to ``tile_size`` windows. Empty zones return zero
    counts and null statistics. The caller must declare geometries in the supplied
    projected CRS; plain Shapely geometries carry no CRS metadata.
    """
    if not prediction_paths:
        raise ValueError("At least one prediction is required")
    if tile_size <= 0:
        raise ValueError("tile_size must be positive")
    thresholds = tuple(float(value) for value in thresholds)
    if not thresholds or len(set(thresholds)) != len(thresholds) or not np.isfinite(thresholds).all():
        raise ValueError("Thresholds must be nonempty, distinct, finite values")
    geometries = {zone: list(items) for zone, items in zone_geometries.items()}
    for zone, items in geometries.items():
        for geom in items:
            if geom is None or geom.is_empty or not geom.is_valid or geom.geom_type not in {"Polygon", "MultiPolygon"}:
                raise ValueError(f"Zone {zone} contains invalid, empty or nonpolygon geometry")
    trees = {zone: STRtree(items) for zone, items in geometries.items()}
    with ExitStack() as stack:
        datasets = {name: stack.enter_context(rasterio.open(path)) for name, path in prediction_paths.items()}
        first = next(iter(datasets.values()))
        for ds in datasets.values():
            _validate_prediction(ds, expected_crs)
            if (ds.crs, ds.transform, ds.shape) != (first.crs, first.transform, first.shape):
                raise ValueError(f"Prediction grid mismatch: {ds.name}")
        cloud = stack.enter_context(rasterio.open(cloud_mask_path)) if cloud_mask_path else None
        if cloud is not None and (cloud.count != 1 or (cloud.crs, cloud.transform, cloud.shape) != (first.crs, first.transform, first.shape)):
            raise ValueError("Cloud mask grid mismatch")
        scratch = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=temporary_dir)))
        counts = {zone: 0 for zone in geometries}
        total_counts = counts.copy()
        conflicts = 0
        sums = {(zone, name): 0.0 for zone in geometries for name in datasets}
        exceed = {(zone, name): np.zeros(len(thresholds), dtype=np.int64) for zone in geometries for name in datasets}
        paths = {key: scratch / f"values_{i}.bin" for i, key in enumerate(sums)}
        streams = {key: stack.enter_context(path.open("wb")) for key, path in paths.items()}
        for row in range(0, first.height, tile_size):
            for col in range(0, first.width, tile_size):
                window = Window(col, row, min(tile_size, first.width-col), min(tile_size, first.height-row))
                extent = box(*rasterio.windows.bounds(window, first.transform))
                selected = {zone: tree.query(extent) for zone, tree in trees.items()}
                if not any(len(indices) for indices in selected.values()):
                    continue
                shape = (int(window.height), int(window.width))
                masks = {zone: geometry_mask([geometries[zone][i].__geo_interface__ for i in indices],
                    out_shape=shape, transform=first.window_transform(window), invert=True)
                    if len(indices) else np.zeros(shape, dtype=bool) for zone, indices in selected.items()}
                masks, conflict_count = unique_zone_masks(masks)
                conflicts += conflict_count
                common = np.ones(shape, dtype=bool)
                blocks = {}
                for name, ds in datasets.items():
                    block = ds.read(1, window=window)
                    if not np.isfinite(block).all():
                        raise ValueError(f"Nonfinite prediction values in control-intersecting window: {ds.name}")
                    common &= (block != ds.nodata) & (ds.read_masks(1, window=window) > 0)
                    blocks[name] = block
                if cloud is not None:
                    cloud_values = cloud.read(1, window=window)
                    if not np.isin(cloud_values, [0, 1]).all():
                        raise ValueError("Cloud mask must contain only 0=clear and 1=exclude")
                    common &= (cloud_values == 0) & (cloud.read_masks(1, window=window) > 0)
                for zone, mask in masks.items():
                    total_counts[zone] += int(mask.sum())
                    valid = mask & common
                    counts[zone] += int(valid.sum())
                    for name, block in blocks.items():
                        values = block[valid]
                        key = (zone, name)
                        sums[key] += float(values.sum(dtype=np.float64))
                        exceed[key] += np.array([np.count_nonzero(values > value) for value in thresholds])
                        values.tofile(streams[key])
            if row % (tile_size * 16) == 0:
                LOG.info("Scored RQ3 rows %d/%d", row, first.height)
        for stream in streams.values():
            stream.flush()
        area = abs(first.transform.a * first.transform.e)
        output = []
        for (zone, name), path in paths.items():
            count = counts[zone]
            p95 = None
            if count:
                values = np.memmap(path, dtype="float32", mode="r+", shape=(count,))
                p95 = float(np.percentile(values, 95, overwrite_input=True))
                del values
            result = {"zone": zone, "prediction_id": name,
                "unique_in_raster_control_pixels": total_counts[zone],
                "valid_pixel_count": count, "valid_area_m2": count * area,
                "valid_pixel_fraction": count / total_counts[zone] if total_counts[zone] else None,
                "mean_m": sums[(zone, name)] / count if count else None, "p95_m": p95,
                "excluded_cross_zone_conflict_pixels": conflicts,
                "support": "intersection of all supplied prediction masks and cloud-clear pixels",
                "interpretation": "operational control exceedance; not absolute canopy-height accuracy"}
            for index, threshold in enumerate(thresholds):
                numerator = int(exceed[(zone, name)][index])
                result[f"count_above_{threshold:g}m"] = numerator
                result[f"fraction_above_{threshold:g}m"] = numerator / count if count else None
            output.append(result)
        return output
