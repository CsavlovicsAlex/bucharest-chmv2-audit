"""Summarize CHMv2 predictions over reference crowns and eligible controls.

All prediction comparisons are descriptive agreement summaries. Crown polygons
are sampling geometries and are not reference canopy heights.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
from pathlib import Path
from typing import Sequence

import geopandas as gpd
import numpy as np
import rasterio
import yaml
from rasterio.features import geometry_mask
from rasterio.errors import WindowError
from rasterio.windows import Window, from_bounds

LOG = logging.getLogger("role3_score")
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PREDICTIONS = ROOT / "data" / "predictions"
DEFAULT_OUTPUT = ROOT / "reports" / "role3" / "scoring"
DEFAULT_CONFIG = ROOT / "config" / "paths_and_constants.yaml"


FEATURE_FIELDS = ["feature_id", "prediction_id", "prediction_path", "layer_kind", "sensor", "scene",
    "resolution_m", "geometry_valid", "exclusion_reason", "coverage_status", "zone",
    "total_pixel_count", "in_raster_pixel_count", "valid_pixel_count", "valid_pixel_fraction",
    "mean_m", "median_m", "std_m", "p95_m", "max_m"]


def feature_fields(thresholds: Sequence[float]) -> list[str]:
    """Stable feature-table schema, including zero-row outputs."""
    return FEATURE_FIELDS + [f"fraction_above_{t:g}m" for t in thresholds]


def load_config(path: Path = DEFAULT_CONFIG) -> dict:
    """Read shared prediction paths and control thresholds."""
    with path.open(encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Configuration must contain a mapping: {path}")
    return value


def summarize_geometry(ds: rasterio.DatasetReader, geometry: dict, *, nodata: float | None,
                       cloud_mask: np.ndarray | None = None, thresholds: Sequence[float] = (1.0, 2.0)) -> dict:
    """Return masked pixel summaries for one geometry on the raster grid."""
    # Caller supplies geometry already transformed to the raster CRS. Read only
    # the intersecting raster window; VHR scenes can be several gigabytes. The
    # denominator includes pixel centers over the full feature, even outside the
    # raster, so partial spatial coverage lowers valid_pixel_fraction.
    try:
        from shapely.geometry import shape
        raw_window = from_bounds(*shape(geometry).bounds, transform=ds.transform)
        full_col0 = int(np.floor(raw_window.col_off)); full_row0 = int(np.floor(raw_window.row_off))
        full_col1 = int(np.ceil(raw_window.col_off + raw_window.width))
        full_row1 = int(np.ceil(raw_window.row_off + raw_window.height))
    except (ValueError, TypeError, WindowError):
        full_col0 = full_row0 = full_col1 = full_row1 = 0
    if full_col1 <= full_col0 or full_row1 <= full_row0:
        return {"total_pixel_count": 0, "in_raster_pixel_count": 0, "valid_pixel_count": 0, "valid_pixel_fraction": 0.0,
                "mean_m": None, "median_m": None, "std_m": None, "p95_m": None, "max_m": None,
                **{f"fraction_above_{t:g}m": None for t in thresholds}}
    full_window = Window(full_col0, full_row0, full_col1 - full_col0, full_row1 - full_row0)
    total_mask = geometry_mask([geometry], out_shape=(int(full_window.height), int(full_window.width)),
                               transform=ds.window_transform(full_window), invert=True, all_touched=False)
    total = int(total_mask.sum())
    if total == 0:
        return {"total_pixel_count": 0, "in_raster_pixel_count": 0, "valid_pixel_count": 0, "valid_pixel_fraction": 0.0,
                "mean_m": None, "median_m": None, "std_m": None, "p95_m": None, "max_m": None,
                **{f"fraction_above_{t:g}m": None for t in thresholds}}
    col0 = max(0, full_col0); row0 = max(0, full_row0)
    col1 = min(ds.width, full_col1); row1 = min(ds.height, full_row1)
    if col1 <= col0 or row1 <= row0:
        return {"total_pixel_count": total, "in_raster_pixel_count": 0, "valid_pixel_count": 0, "valid_pixel_fraction": 0.0,
                "mean_m": None, "median_m": None, "std_m": None, "p95_m": None, "max_m": None,
                **{f"fraction_above_{t:g}m": None for t in thresholds}}
    window = Window(col0, row0, col1 - col0, row1 - row0)
    data = ds.read(1, window=window, masked=False).astype(np.float64, copy=False)
    row_offset, col_offset = row0 - full_row0, col0 - full_col0
    inside = total_mask[row_offset:row_offset + (row1 - row0), col_offset:col_offset + (col1 - col0)]
    in_raster_count = int(inside.sum())
    valid = inside & np.isfinite(data)
    if nodata is not None:
        valid &= data != nodata
    if cloud_mask is not None:
        if isinstance(cloud_mask, rasterio.io.DatasetReader):
            valid &= cloud_mask.read(1, window=window) == 0
        else:
            valid &= ~cloud_mask[row0:row1, col0:col1]
    vals = data[valid]
    result = {"total_pixel_count": total, "in_raster_pixel_count": in_raster_count,
              "valid_pixel_count": int(vals.size),
              "valid_pixel_fraction": float(vals.size / total)}
    if vals.size:
        result.update(mean_m=float(np.mean(vals)), median_m=float(np.median(vals)),
                      std_m=float(np.std(vals)), p95_m=float(np.percentile(vals, 95)),
                      max_m=float(np.max(vals)))
        result.update({f"fraction_above_{t:g}m": float(np.mean(vals > t)) for t in thresholds})
    else:
        result.update(mean_m=None, median_m=None, std_m=None, p95_m=None, max_m=None)
        result.update({f"fraction_above_{t:g}m": None for t in thresholds})
    return result


def _read_mask(path: Path | None, ds: rasterio.DatasetReader) -> rasterio.io.DatasetReader | None:
    if path is None:
        return None
    mask = rasterio.open(path)
    if mask.count != 1:
        mask.close()
        raise ValueError(f"Cloud mask must have one band: {path}")
    if (mask.crs != ds.crs or mask.transform != ds.transform or
            (mask.width, mask.height) != (ds.width, ds.height)):
        mask.close()
        raise ValueError(f"Cloud mask grid does not match prediction: {path}")
    for _, window in mask.block_windows(1):
        values = np.unique(mask.read(1, window=window))
        if not np.isin(values, [0, 1]).all():
            mask.close()
            raise ValueError(f"Cloud mask values must be 0=clear or 1=exclude: {path} has {values[:8]}")
    # Project convention: 1 = exclude cloud/shadow, 0 = clear. Read by feature
    # window in summarize_geometry, not as a full-scene array.
    return mask


def score_layer(vector_path: Path, raster_path: Path, *, id_field: str,
                output_path: Path, cloud_mask_path: Path | None = None,
                thresholds: Sequence[float] = (1.0, 2.0), layer_kind: str = "crown",
                expected_crs: str | None = None) -> list[dict]:
    """Score features from one layer against one prediction; retain exclusions."""
    frame = gpd.read_file(vector_path)
    if frame.crs is None:
        raise ValueError(f"Vector has no CRS: {vector_path}")
    if id_field not in frame.columns:
        raise ValueError(f"ID field {id_field!r} absent from {vector_path}; fields={list(frame.columns)}")
    if layer_kind == "crown" and frame[id_field].duplicated().any():
        raise ValueError(f"Duplicate {id_field!r} values in {vector_path}")
    with rasterio.open(raster_path) as ds:
        if ds.count != 1:
            raise ValueError(f"Prediction must be single-band, got {ds.count}: {raster_path}")
        if not ds.crs:
            raise ValueError(f"Prediction has no CRS: {raster_path}")
        if expected_crs and ds.crs != rasterio.crs.CRS.from_user_input(expected_crs):
            raise ValueError(f"Prediction CRS {ds.crs} does not match configured CRS {expected_crs}: {raster_path}")
        if ds.dtypes[0] != "float32":
            raise ValueError(f"Prediction dtype must be float32, got {ds.dtypes[0]}: {raster_path}")
        if ds.descriptions[0] != "canopy_height_m":
            raise ValueError(f"Prediction band description must be 'canopy_height_m', got {ds.descriptions[0]!r}: {raster_path}")
        if ds.nodata is None or not np.isclose(ds.nodata, -9999.0):
            raise ValueError(f"Prediction NoData must be -9999, got {ds.nodata}: {raster_path}")
        tags = ds.tags()
        units = (tags.get("units") or tags.get("height_units") or "").strip().casefold()
        if units not in {"metre", "metres", "meter", "meters", "m"}:
            raise ValueError(f"Prediction height units are absent or not metres ({units!r}): {raster_path}")
        valid_pixels = 0
        for _, window in ds.block_windows(1):
            block = ds.read(1, window=window, masked=False)
            valid = ds.read_masks(1, window=window) > 0
            if np.any(~np.isfinite(block)):
                raise ValueError(f"Prediction contains nonfinite values: {raster_path}")
            valid &= np.isfinite(block)
            valid &= block != ds.nodata
            valid_pixels += int(valid.sum())
        if valid_pixels == 0:
            raise ValueError(f"Prediction contains no valid height pixels: {raster_path}")
        if cloud_mask_path is not None and (tags.get("exclude_mask") or tags.get("cloud_mask_applied") == "true"):
            LOG.warning("Prediction tags indicate an exclude mask may already have been applied; check provenance before reapplying %s", cloud_mask_path)
        cloud = _read_mask(cloud_mask_path, ds)
        projected = frame.to_crs(ds.crs)
        rows = []
        try:
            for _, feature in projected.iterrows():
                geom = feature.geometry
                row = {"feature_id": feature[id_field], "prediction_id": raster_path.stem,
                       "prediction_path": str(raster_path.resolve()), "layer_kind": layer_kind,
                       "sensor": tags.get("sensor", "unknown"), "scene": tags.get("scene_id", tags.get("source_file", "unknown")),
                       "resolution_m": tags.get("input_gsd_m", "unknown"),
                       "geometry_valid": bool(geom is not None and not geom.is_empty and geom.is_valid),
                       "exclusion_reason": None}
                if layer_kind == "control":
                    status = feature.get("coverage_status", "unknown")
                    zone = feature.get("zone", feature.get("type", "unknown"))
                    row.update(coverage_status=str(status), zone=str(zone))
                    if str(status).casefold() not in {"verified_present", "verified_complete", "complete"}:
                        row["exclusion_reason"] = "vegetation_coverage_not_verified"
                    elif str(zone).casefold() not in {"zone1", "zone2"}:
                        row["exclusion_reason"] = "control_zone_unknown_or_unsupported"
                if not row["geometry_valid"]:
                    row["exclusion_reason"] = "invalid_or_empty_geometry"
                if row["exclusion_reason"]:
                    stats = {"total_pixel_count": 0, "valid_pixel_count": 0, "valid_pixel_fraction": 0,
                             "mean_m": None, "median_m": None, "std_m": None, "p95_m": None, "max_m": None,
                             **{f"fraction_above_{t:g}m": None for t in thresholds}}
                else:
                    stats = summarize_geometry(ds, geom.__geo_interface__, nodata=ds.nodata,
                                               cloud_mask=cloud, thresholds=thresholds)
                    if stats["in_raster_pixel_count"] == 0:
                        row["exclusion_reason"] = "outside_raster_or_no_pixel_centres"
                    elif stats["valid_pixel_count"] == 0:
                        row["exclusion_reason"] = "no_valid_prediction_pixels"
                row.update(stats)
                rows.append(row)
        finally:
            if cloud is not None:
                cloud.close()
    _write_csv(output_path, rows, feature_fields(thresholds))
    return rows


def _write_csv(path: Path, rows: list[dict], fieldnames: Sequence[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(fieldnames) if fieldnames is not None else list(dict.fromkeys(k for row in rows for k in row))
    if not fields:
        fields = feature_fields([1.0, 2.0])
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def paired_crowns(rows: list[dict]) -> list[dict]:
    """Pair per-crown medians by prediction; differences describe disagreement."""
    groups: dict[object, list[dict]] = {}
    for row in rows:
        if row.get("layer_kind") == "crown" and not row.get("exclusion_reason") and row.get("median_m") is not None:
            groups.setdefault(row["feature_id"], []).append(row)
    output = []
    for crown_id, items in groups.items():
        for i, a in enumerate(items):
            for b in items[i + 1:]:
                output.append({"crown_id": crown_id, "prediction_a": a["prediction_id"],
                               "prediction_b": b["prediction_id"], "paired_count": 1,
                               "sensor_a": a.get("sensor"), "sensor_b": b.get("sensor"),
                               "scene_a": a.get("scene"), "scene_b": b.get("scene"),
                               "resolution_a_m": a.get("resolution_m"), "resolution_b_m": b.get("resolution_m"),
                               "valid_pixel_fraction_a": a.get("valid_pixel_fraction"),
                               "valid_pixel_fraction_b": b.get("valid_pixel_fraction"),
                               "valid_pixel_count_a": a.get("valid_pixel_count"),
                               "valid_pixel_count_b": b.get("valid_pixel_count"),
                               "median_height_a_m": a["median_m"], "median_height_b_m": b["median_m"],
                               "pair_mean_m": (a["median_m"] + b["median_m"]) / 2,
                               "median_height_difference_b_minus_a_m": b["median_m"] - a["median_m"],
                               "interpretation": "prediction disagreement; not absolute accuracy"})
    return output


def control_threshold_summary(rows: list[dict], thresholds: Sequence[float]) -> list[dict]:
    """Aggregate eligible per-control exceedance fractions by zone and raster."""
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        if (row.get("layer_kind") == "control" and not row.get("exclusion_reason")
                and row.get("median_m") is not None):
            groups.setdefault((row["prediction_id"], str(row.get("zone", "unknown"))), []).append(row)
    result = []
    for (prediction, zone), features in sorted(groups.items()):
        total_pixels = sum(int(f.get("valid_pixel_count", 0) or 0) for f in features)
        record = {"prediction_id": prediction, "zone": zone,
                  "eligible_feature_count": len(features), "valid_pixel_count": total_pixels,
                  "summary": "featurewise control summaries; Zone 2 is not pure negative ground truth" if zone.casefold() == "zone2" else "featurewise control summaries; Zone 1 requires independent true-negative confirmation"}
        for threshold in thresholds:
            key = f"fraction_above_{threshold:g}m"
            exceed = sum(float(f[key]) * int(f.get("valid_pixel_count", 0) or 0)
                         for f in features if f.get(key) is not None)
            record[f"fraction_valid_pixels_above_{threshold:g}m"] = exceed / total_pixels if total_pixels else None
        result.append(record)
    return result


def select_cloud_masks(predictions: Sequence[Path], shared_mask: Path | None,
                       mappings: Sequence[str]) -> tuple[dict[str, Path | None], list[dict]]:
    """Select masks by prediction stem; never reproject or silently ignore a mapped mask.

    The legacy shared mask applies only to identical grids. Same-grid scenes may
    still have different dates, so explicit per-prediction mappings are preferred.
    """
    names = {p.stem for p in predictions}
    explicit: dict[str, Path] = {}
    for item in mappings:
        name, separator, value = item.partition("=")
        if not separator or not name or not value:
            raise ValueError("Expected --prediction-cloud-mask PREDICTION_STEM=MASK_PATH")
        if name not in names:
            raise ValueError(f"Cloud mask refers to an undiscovered prediction: {name}")
        if name in explicit:
            raise ValueError(f"Duplicate cloud mask mapping for prediction: {name}")
        explicit[name] = Path(value)
    selected: dict[str, Path | None] = {}
    records = []
    for prediction in predictions:
        path = explicit.get(prediction.stem, shared_mask)
        reason = "not_supplied"
        if path is not None:
            with rasterio.open(prediction) as ds, rasterio.open(path) as mask:
                match = (mask.crs == ds.crs and mask.transform == ds.transform and
                         mask.shape == ds.shape)
                if not match and prediction.stem not in explicit:
                    LOG.warning("Skipping shared cloud mask %s for %s: grid mismatch", path, prediction)
                    reason = "shared_mask_skipped_grid_mismatch"
                    path = None
                else:
                    checked = _read_mask(path, ds)
                    if checked is not None:
                        checked.close()
                    reason = "explicit_prediction_mapping" if prediction.stem in explicit else "shared_mask_matching_grid"
        selected[prediction.stem] = path
        records.append({"prediction_id": prediction.stem,
                        "cloud_mask_path": str(path.resolve()) if path else None,
                        "reason": reason})
    return selected, records


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--crowns", type=Path, help="crown vector with crown_id")
    parser.add_argument("--controls", type=Path, nargs="+", help="eligible Zone 1 and Zone 2 layers; unknown controls excluded")
    parser.add_argument("--overwrite", action="store_true", help="replace existing derived scoring outputs")
    parser.add_argument("--predictions", type=Path, nargs="*", help="prediction rasters; defaults to discovered *chmv2*.tif")
    parser.add_argument("--cloud-mask", type=Path, help="shared mask for matching grids only; mismatched grids are logged and unmasked")
    parser.add_argument("--prediction-cloud-mask", action="append", default=[], metavar="PREDICTION_STEM=MASK_PATH",
                        help="repeatable per-prediction mask; overrides shared mask and requires exact alignment (1=exclude)")
    parser.add_argument("--cloud-mask-already-applied", action="store_true",
                        help="do not apply --cloud-mask; Role 2 tags currently do not fully record mask provenance")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--thresholds", type=float, nargs="+", help="default: controls.fpr_thresholds_m")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = load_config(args.config)
    thresholds = args.thresholds or config.get("controls", {}).get("fpr_thresholds_m", [1.0, 2.0])
    prediction_dir = ROOT / config.get("paths", {}).get("predictions", "data/predictions")
    predictions = args.predictions or sorted(prediction_dir.glob("*chmv2*.tif"))
    if not predictions:
        LOG.error("No prediction rasters provided or found under %s", prediction_dir)
        return 2
    if len({p.stem for p in predictions}) != len(predictions):
        raise ValueError("Prediction stems must be unique to prevent output collisions")
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Scoring output directory is nonempty: {args.output_dir}; pass --overwrite")
    if len({p.resolve() for p in args.controls or []}) != len(args.controls or []):
        raise ValueError("Repeated controls input would duplicate scientific observations")
    if args.cloud_mask_already_applied and args.prediction_cloud_mask:
        parser.error("--prediction-cloud-mask cannot be combined with --cloud-mask-already-applied")
    for raster in predictions:
        if not raster.is_file():
            LOG.error("Prediction is missing: %s", raster)
            return 2
    cloud_masks, mask_records = select_cloud_masks(
        predictions, None if args.cloud_mask_already_applied else args.cloud_mask,
        args.prediction_cloud_mask)
    if args.cloud_mask_already_applied:
        for record in mask_records:
            record["reason"] = "already_applied_by_user_declaration"
    all_rows = []
    for raster in predictions:
        if args.crowns:
            all_rows.extend(score_layer(args.crowns, raster, id_field="crown_id",
                output_path=args.output_dir / f"crowns_{raster.stem}.csv", cloud_mask_path=cloud_masks[raster.stem],
                thresholds=thresholds, layer_kind="crown", expected_crs=config.get("crs")))
        for control in args.controls or []:
            identity = hashlib.sha256(str(control.resolve()).encode()).hexdigest()[:16]
            all_rows.extend(score_layer(control, raster, id_field="source_id",
                output_path=args.output_dir / f"controls_{control.stem}_{identity}_{raster.stem}.csv", cloud_mask_path=cloud_masks[raster.stem],
                thresholds=thresholds, layer_kind="control", expected_crs=config.get("crs")))
    _write_csv(args.output_dir / "all_feature_statistics.csv", all_rows, feature_fields(thresholds))
    _write_csv(args.output_dir / "paired_crown_disagreement.csv", paired_crowns(all_rows),
        ["crown_id", "prediction_a", "prediction_b", "paired_count", "sensor_a", "sensor_b",
         "scene_a", "scene_b", "resolution_a_m", "resolution_b_m", "valid_pixel_fraction_a",
         "valid_pixel_fraction_b", "valid_pixel_count_a", "valid_pixel_count_b",
         "median_height_a_m", "median_height_b_m", "pair_mean_m",
         "median_height_difference_b_minus_a_m", "interpretation"])
    control_fields = ["prediction_id", "zone", "eligible_feature_count", "valid_pixel_count", "summary"] + [
        f"fraction_valid_pixels_above_{threshold:g}m" for threshold in thresholds]
    _write_csv(args.output_dir / "control_threshold_summary.csv", control_threshold_summary(all_rows, thresholds), control_fields)
    provenance = {"predictions": [str(p.resolve()) for p in predictions], "crowns": str(args.crowns.resolve()) if args.crowns else None,
                  "controls": [str(p.resolve()) for p in args.controls or []],
                  "thresholds_m": thresholds,
                  "cloud_mask_path": str(args.cloud_mask.resolve()) if args.cloud_mask and not args.cloud_mask_already_applied else None,
                  "cloud_mask_already_applied": bool(args.cloud_mask_already_applied),
                  "cloud_masks_by_prediction": mask_records,
                  "interpretation": "agreement/disagreement summaries; no independent height truth supplied"}
    (args.output_dir / "run_provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    LOG.info("Wrote %d feature summaries under %s", len(all_rows), args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
