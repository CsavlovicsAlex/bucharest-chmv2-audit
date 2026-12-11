"""Measure paired image-feature displacement and separate ground translation.

This is an observation-based audit, not an automatic matcher or height
retrieval. Pixel observations must be independently identified and reviewed.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from pyproj import CRS, Transformer
from pyproj.exceptions import CRSError
from shapely.geometry import LineString, mapping

LOG = logging.getLogger("offnadir_displacement")
ROOT = Path(__file__).resolve().parents[2]
REQUIRED_COLUMNS = (
    "point_id", "feature_class", "reference_col", "reference_row",
    "comparison_col", "comparison_row", "quality_status",
)
OPTIONAL_COLUMNS = ("object_id", "reviewer", "notes")
ACCEPTED_CLASSES = {"ground", "elevated"}
QUALITY_STATUSES = {"accepted", "rejected", "unreviewed"}


def _read_metadata(path: Path) -> dict[str, Any]:
    """Read acquisition metadata without filling missing geometry values."""
    if not path.is_file():
        raise FileNotFoundError(f"Acquisition metadata JSON does not exist: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read acquisition metadata {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Acquisition metadata must be a JSON object: {path}")
    for key in ("acquisition_id", "sensor", "metadata_source"):
        if not isinstance(value.get(key), str) or not value[key].strip():
            raise ValueError(f"{path}: required non-empty metadata field {key!r} is missing")
    for key in ("off_nadir_deg", "viewing_azimuth_deg"):
        raw = value.get(key)
        if raw is not None:
            try:
                number = float(raw)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}: {key} must be numeric or null") from exc
            if not math.isfinite(number):
                raise ValueError(f"{path}: {key} must be finite or null")
            if key == "off_nadir_deg" and not 0 <= number < 90:
                raise ValueError(f"{path}: off_nadir_deg must be in [0, 90)")
            if key == "viewing_azimuth_deg" and not 0 <= number < 360:
                raise ValueError(f"{path}: viewing_azimuth_deg must be in [0, 360)")
            value[key] = number
    if value.get("viewing_azimuth_deg") is not None:
        for key in ("azimuth_convention", "azimuth_source"):
            if not isinstance(value.get(key), str) or not value[key].strip():
                raise ValueError(f"{path}: viewing azimuth requires documented {key}")
    return value


def _metric_crs(value: str) -> CRS:
    try:
        crs = CRS.from_user_input(value)
    except (CRSError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid analysis CRS {value!r}: {exc}") from exc
    if not crs.is_projected or not crs.axis_info or any(
        not axis.unit_name or axis.unit_name.casefold() not in {"metre", "meter", "metres", "meters"}
        or not math.isclose(float(axis.unit_conversion_factor), 1.0, abs_tol=1e-12)
        for axis in crs.axis_info[:2]
    ):
        raise ValueError(f"Analysis CRS must be projected with metre axes; got {crs.to_string()}")
    return crs


def _load_observations(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Observation CSV does not exist: {path}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"Observation CSV has no header: {path}")
        missing = [field for field in REQUIRED_COLUMNS if field not in reader.fieldnames]
        if missing:
            raise ValueError(f"Observation CSV missing required columns {missing}; found {reader.fieldnames}")
        rows = list(reader)
    ids = [row.get("point_id", "").strip() for row in rows]
    counts = Counter(point_id for point_id in ids if point_id)
    duplicates = sorted(point_id for point_id, count in counts.items() if count > 1)
    if duplicates:
        raise ValueError(f"Duplicate point_id values: {duplicates[:10]}")
    for row in rows:
        for name in OPTIONAL_COLUMNS:
            if name not in row:
                row[name] = ""
    return rows


def _pixel_to_map(ds: rasterio.DatasetReader, col: float, row: float) -> tuple[float, float]:
    """Convert zero-based pixel-centre coordinates to map coordinates."""
    return ds.transform @ (col + 0.5, row + 0.5)


def _summary(vectors: list[tuple[float, float]]) -> dict[str, Any]:
    if not vectors:
        return {"n": 0, "median_dx_m": None, "median_dy_m": None,
                "median_magnitude_m": None, "p95_magnitude_m": None,
                "rmse_magnitude_m": None, "mad_dx_m": None, "mad_dy_m": None}
    arr = np.asarray(vectors, dtype=float)
    mag = np.hypot(arr[:, 0], arr[:, 1])
    med_x, med_y = np.median(arr, axis=0)
    return {"n": int(len(arr)), "median_dx_m": float(med_x), "median_dy_m": float(med_y),
            "median_magnitude_m": float(np.median(mag)), "p95_magnitude_m": float(np.percentile(mag, 95)),
            "rmse_magnitude_m": float(np.sqrt(np.mean(mag ** 2))),
            "mad_dx_m": float(np.median(np.abs(arr[:, 0] - med_x))),
            "mad_dy_m": float(np.median(np.abs(arr[:, 1] - med_y)))}


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run_audit(*, reference_image: Path, comparison_image: Path, observations_csv: Path,
              reference_band: int, comparison_band: int, reference_metadata_path: Path,
              comparison_metadata_path: Path, analysis_crs: str, output_dir: Path,
              min_ground_points: int = 3, overwrite: bool = False) -> dict[str, Any]:
    """Run the tie-point displacement audit and write auditable outputs."""
    if min_ground_points < 1:
        raise ValueError("min_ground_points must be at least 1")
    analysis = _metric_crs(analysis_crs)
    ref_meta = _read_metadata(reference_metadata_path)
    cmp_meta = _read_metadata(comparison_metadata_path)
    observations = _load_observations(observations_csv)
    if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
        raise FileExistsError(f"Output directory is not empty: {output_dir}; use --overwrite or a fresh directory")
    output_dir.mkdir(parents=True, exist_ok=True)
    # Remove only this script's conditional artifacts so a new summary cannot
    # coexist with figures from a different observation set.
    if overwrite:
        for name in ("displacement_vectors.png", "ground_displacement_distribution.png",
                     "elevated_displacement_comparison.png", "diagnostic.md"):
            (output_dir / name).unlink(missing_ok=True)
    audit_rows: list[dict[str, Any]] = []
    accepted: list[dict[str, Any]] = []
    exclusions: Counter[str] = Counter()
    with rasterio.open(reference_image) as ref, rasterio.open(comparison_image) as cmp:
        if ref.crs is None or cmp.crs is None:
            raise ValueError("Both imagery rasters must have CRS metadata")
        if reference_band < 1 or reference_band > ref.count:
            raise ValueError(f"Reference band {reference_band} outside 1..{ref.count}")
        if comparison_band < 1 or comparison_band > cmp.count:
            raise ValueError(f"Comparison band {comparison_band} outside 1..{cmp.count}")
        for label, ds in (("reference", ref), ("comparison", cmp)):
            if not all(math.isfinite(float(x)) for x in ds.transform[:6]):
                raise ValueError(f"{label} raster has a non-finite affine transform")
            if math.isclose(ds.transform.a * ds.transform.e - ds.transform.b * ds.transform.d, 0.0):
                raise ValueError(f"{label} raster transform is not invertible")
            if ds.width <= 0 or ds.height <= 0 or not ds.res or any(not math.isfinite(abs(v)) or v == 0 for v in ds.res):
                raise ValueError(f"{label} raster has invalid dimensions or pixel size")
        ref_to_analysis = Transformer.from_crs(ref.crs, analysis, always_xy=True)
        cmp_to_analysis = Transformer.from_crs(cmp.crs, analysis, always_xy=True)
        for source in observations:
            row = dict(source)
            row.update(exclusion_reason="", analysis_crs=analysis.to_string())
            point_id = str(source.get("point_id", "")).strip()
            quality = str(source.get("quality_status", "")).strip().casefold()
            feature_class = str(source.get("feature_class", "")).strip().casefold()
            row["point_id"] = point_id
            reason = ""
            if not point_id:
                reason = "missing_point_id"
            elif quality not in QUALITY_STATUSES:
                reason = "invalid_quality_status"
            elif quality != "accepted":
                reason = f"quality_status_{quality or 'missing'}"
            elif feature_class not in ACCEPTED_CLASSES:
                reason = "unknown_or_unsupported_feature_class"
            coords: dict[str, float] = {}
            if not reason:
                try:
                    for key in ("reference_col", "reference_row", "comparison_col", "comparison_row"):
                        value = float(source.get(key, ""))
                        if not math.isfinite(value):
                            raise ValueError
                        coords[key] = value
                except (TypeError, ValueError):
                    reason = "missing_or_non_numeric_pixel_coordinate"
            if not reason and (
                not (-0.5 <= coords["reference_col"] < ref.width - 0.5 and -0.5 <= coords["reference_row"] < ref.height - 0.5)
                or not (-0.5 <= coords["comparison_col"] < cmp.width - 0.5 and -0.5 <= coords["comparison_row"] < cmp.height - 0.5)
            ):
                reason = "pixel_coordinate_out_of_bounds"
            if not reason:
                rc = (math.floor(coords["reference_row"] + 0.5), math.floor(coords["reference_col"] + 0.5))
                cc = (math.floor(coords["comparison_row"] + 0.5), math.floor(coords["comparison_col"] + 0.5))
                if not ref.read_masks(reference_band, window=rasterio.windows.Window(rc[1], rc[0], 1, 1))[0, 0] or not cmp.read_masks(comparison_band, window=rasterio.windows.Window(cc[1], cc[0], 1, 1))[0, 0]:
                    reason = "observation_on_nodata_or_invalid_image_pixel"
            if reason:
                row["exclusion_reason"] = reason
                exclusions[reason] += 1
                audit_rows.append(row)
                continue
            rx, ry = _pixel_to_map(ref, coords["reference_col"], coords["reference_row"])
            cx, cy = _pixel_to_map(cmp, coords["comparison_col"], coords["comparison_row"])
            r_e, r_n = ref_to_analysis.transform(rx, ry)
            c_e, c_n = cmp_to_analysis.transform(cx, cy)
            if not all(math.isfinite(v) for v in (r_e, r_n, c_e, c_n)):
                row["exclusion_reason"] = "coordinate_transform_failed"
                exclusions[row["exclusion_reason"]] += 1
                audit_rows.append(row)
                continue
            dx, dy = c_e - r_e, c_n - r_n
            row.update(reference_x_m=r_e, reference_y_m=r_n, comparison_x_m=c_e, comparison_y_m=c_n,
                       raw_dx_m=dx, raw_dy_m=dy, raw_magnitude_m=math.hypot(dx, dy),
                       raw_bearing_deg=(math.degrees(math.atan2(dx, dy)) + 360) % 360,
                       ground_corrected_dx_m=None, ground_corrected_dy_m=None,
                       ground_corrected_magnitude_m=None, ground_corrected_bearing_deg=None,
                       exclusion_reason="")
            accepted.append(row)
            audit_rows.append(row)

    ground = [r for r in accepted if str(r["feature_class"]).casefold() == "ground"]
    elevated = [r for r in accepted if str(r["feature_class"]).casefold() == "elevated"]
    ground_vectors = [(float(r["raw_dx_m"]), float(r["raw_dy_m"])) for r in ground]
    ground_center = np.median(np.asarray(ground_vectors), axis=0) if ground_vectors else None
    correction_available = len(ground) >= min_ground_points
    corrected_vectors: list[tuple[float, float]] = []
    if correction_available and ground_center is not None:
        ground_residuals = [(dx - ground_center[0], dy - ground_center[1]) for dx, dy in ground_vectors]
        for row in accepted:
            dx = float(row["raw_dx_m"]) - float(ground_center[0])
            dy = float(row["raw_dy_m"]) - float(ground_center[1])
            row.update(ground_corrected_dx_m=dx, ground_corrected_dy_m=dy,
                       ground_corrected_magnitude_m=math.hypot(dx, dy),
                       ground_corrected_bearing_deg=(math.degrees(math.atan2(dx, dy)) + 360) % 360)
            if str(row["feature_class"]).casefold() == "elevated":
                corrected_vectors.append((dx, dy))
    else:
        ground_residuals = []

    ref_angle, cmp_angle = ref_meta.get("off_nadir_deg"), cmp_meta.get("off_nadir_deg")
    angle_delta = float(cmp_angle - ref_angle) if ref_angle is not None and cmp_angle is not None else None
    raw_ground_summary = _summary(ground_vectors)
    ground_residual_summary = _summary(ground_residuals)
    elevated_raw_summary = _summary([(float(r["raw_dx_m"]), float(r["raw_dy_m"])) for r in elevated])
    elevated_corrected_summary = _summary(corrected_vectors) if correction_available else None
    summary = {
        "analysis_crs": analysis.to_string(), "observation_count": len(observations),
        "accepted_count": len(accepted), "excluded_count": len(observations) - len(accepted),
        "exclusion_counts": dict(exclusions), "minimum_ground_points_for_correction": min_ground_points,
        "ground_correction_available": correction_available,
        "ground_correction_status": ("median_translation_applied" if correction_available else
            (f"insufficient_ground_points:{len(ground)}<{min_ground_points}" if ground else "no_ground_tie_points_raw_only")),
        "ground_translation_dx_m": float(ground_center[0]) if correction_available else None,
        "ground_translation_dy_m": float(ground_center[1]) if correction_available else None,
        "ground_raw_displacement": raw_ground_summary,
        "ground_residual_after_median_correction": ground_residual_summary if correction_available else None,
        "elevated_raw_apparent_displacement": elevated_raw_summary,
        "elevated_ground_corrected_relative_displacement": elevated_corrected_summary,
        "acquisitions": {"reference": ref_meta, "comparison": cmp_meta},
        "off_nadir_difference_comparison_minus_reference_deg": angle_delta,
        "interpretation": "Observed image-feature displacement; corrected elevated displacement is relative to the median ground translation, not a height estimate or causal effect of angle alone.",
        "limitations": ["Image registration residual and elevated-feature displacement are distinct and both are reported.",
            "No automatic outlier removal is performed; accepted observations remain included.",
            "A single acquisition pair cannot establish a general causal relationship with off-nadir angle.",
            "Azimuth, dates, temporal change, sensor effects, registration and feature identification may confound displacement.",
            "Incidence angle is not substituted for off-nadir angle; missing geometry metadata remains null."],
    }
    fields = list(dict.fromkeys([*REQUIRED_COLUMNS, *OPTIONAL_COLUMNS, "analysis_crs", "reference_x_m", "reference_y_m",
        "comparison_x_m", "comparison_y_m", "raw_dx_m", "raw_dy_m", "raw_magnitude_m", "raw_bearing_deg",
        "ground_corrected_dx_m", "ground_corrected_dy_m", "ground_corrected_magnitude_m",
        "ground_corrected_bearing_deg", "exclusion_reason"]))
    _write_csv(output_dir / "paired_observation_displacements.csv", audit_rows, fields)
    (output_dir / "ground_registration_summary.json").write_text(json.dumps({
        "status": summary["ground_correction_status"], "n_ground": len(ground),
        "median_ground_translation_dx_m": summary["ground_translation_dx_m"],
        "median_ground_translation_dy_m": summary["ground_translation_dy_m"],
        "raw_ground_displacement": raw_ground_summary,
        "ground_residual_after_correction": summary["ground_residual_after_median_correction"]}, indent=2), encoding="utf-8")
    (output_dir / "elevated_displacement_summary.json").write_text(json.dumps({
        "n_elevated": len(elevated), "raw_apparent_displacement": elevated_raw_summary,
        "ground_corrected_relative_displacement": elevated_corrected_summary,
        "ground_correction_status": summary["ground_correction_status"]}, indent=2), encoding="utf-8")
    (output_dir / "methods_and_provenance.json").write_text(json.dumps({
        **summary, "inputs": {"reference_image": str(reference_image.resolve()), "comparison_image": str(comparison_image.resolve()),
        "observations_csv": str(observations_csv.resolve()), "reference_metadata_json": str(reference_metadata_path.resolve()),
        "comparison_metadata_json": str(comparison_metadata_path.resolve()), "reference_band": reference_band,
        "comparison_band": comparison_band}, "coordinate_convention": "zero-based pixel coordinates identify pixel centres; affine map coordinates use (col+0.5,row+0.5). Bearings are clockwise from grid north, computed with atan2(dx,dy).",
        "ground_method": "component-wise median translation over accepted ground tie points; no outlier rejection"}, indent=2), encoding="utf-8")
    _write_vectors(output_dir / "displacement_vectors.geojson", accepted, analysis.to_string(), correction_available)
    _make_figures(output_dir, accepted, ground, elevated, correction_available, ref_meta, cmp_meta, angle_delta)
    if not observations:
        (output_dir / "diagnostic.md").write_text("# Off-nadir displacement audit: no observations\n\nThe CSV had a valid header but no observation rows. No displacement estimates or figures were generated. Supply independently reviewed ground and elevated tie points to continue.\n", encoding="utf-8")
    return summary


def _write_vectors(path: Path, rows: list[dict[str, Any]], crs: str, corrected: bool) -> None:
    features = []
    for row in rows:
        dx = row.get("ground_corrected_dx_m") if corrected else row["raw_dx_m"]
        dy = row.get("ground_corrected_dy_m") if corrected else row["raw_dy_m"]
        x, y = float(row["reference_x_m"]), float(row["reference_y_m"])
        props = {k: row.get(k) for k in ("point_id", "object_id", "feature_class", "quality_status", "reviewer", "notes", "raw_dx_m", "raw_dy_m", "raw_magnitude_m", "raw_bearing_deg", "ground_corrected_dx_m", "ground_corrected_dy_m", "ground_corrected_magnitude_m", "ground_corrected_bearing_deg")}
        props["vector_basis"] = "ground_corrected_relative" if corrected else "raw_apparent"
        features.append({"type": "Feature", "geometry": mapping(LineString([(x, y), (x + float(dx), y + float(dy))])), "properties": props})
    doc = {"type": "FeatureCollection", "name": "offnadir_displacement_vectors", "crs": {"type": "name", "properties": {"name": crs}}, "features": features}
    path.write_text(json.dumps(doc, allow_nan=False), encoding="utf-8")


def _make_figures(out: Path, rows: list[dict[str, Any]], ground: list[dict[str, Any]], elevated: list[dict[str, Any]],
                  corrected: bool, ref_meta: dict[str, Any], cmp_meta: dict[str, Any], angle_delta: float | None) -> None:
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(8, 7))
    for klass, color in (("ground", "tab:blue"), ("elevated", "tab:orange")):
        subset = [r for r in rows if str(r["feature_class"]).casefold() == klass]
        for r in subset:
            dx = r.get("ground_corrected_dx_m") if corrected else r["raw_dx_m"]
            dy = r.get("ground_corrected_dy_m") if corrected else r["raw_dy_m"]
            ax.annotate("", (float(r["reference_x_m"]) + float(dx), float(r["reference_y_m"]) + float(dy)),
                        (float(r["reference_x_m"]), float(r["reference_y_m"])), arrowprops={"arrowstyle": "->", "color": color, "alpha": .65})
        if subset:
            ax.scatter([], [], color=color, label=f"{klass} (n={len(subset)})")
    ax.set_aspect("equal", adjustable="datalim"); ax.set_xlabel("Easting (m)"); ax.set_ylabel("Northing (m)")
    ax.set_title("Ground-corrected relative vectors" if corrected else "Raw apparent displacement vectors")
    ax.legend(); fig.tight_layout(); fig.savefig(out / "displacement_vectors.png", dpi=200); plt.close(fig)
    if ground:
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.scatter([r["raw_dx_m"] for r in ground], [r["raw_dy_m"] for r in ground], color="tab:blue")
        ax.axvline(np.median([r["raw_dx_m"] for r in ground]), color="black", linestyle="--")
        ax.axhline(np.median([r["raw_dy_m"] for r in ground]), color="black", linestyle="--")
        ax.set_xlabel("Raw ground dx (m)"); ax.set_ylabel("Raw ground dy (m)"); ax.set_title(f"Ground registration observations (n={len(ground)})")
        fig.tight_layout(); fig.savefig(out / "ground_displacement_distribution.png", dpi=200); plt.close(fig)
    if elevated:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
        axes[0].scatter([r["raw_dx_m"] for r in elevated], [r["raw_dy_m"] for r in elevated], label="raw", color="tab:orange")
        axes[0].set_xlabel("Elevated raw dx (m)"); axes[0].set_ylabel("Elevated raw dy (m)")
        if corrected:
            axes[1].scatter([r["ground_corrected_dx_m"] for r in elevated], [r["ground_corrected_dy_m"] for r in elevated], color="tab:green")
            axes[1].set_title("After median ground translation")
        else:
            axes[1].text(.5, .5, "Not calculated: insufficient ground controls", ha="center", va="center", transform=axes[1].transAxes)
        axes[1].set_xlabel("Elevated dx (m)"); axes[1].set_ylabel("Elevated dy (m)")
        fig.suptitle(f"Off-nadir: {ref_meta.get('off_nadir_deg')}° → {cmp_meta.get('off_nadir_deg')}°; Δ={angle_delta}°")
        fig.tight_layout(); fig.savefig(out / "elevated_displacement_comparison.png", dpi=200); plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-image", required=True, type=Path)
    parser.add_argument("--comparison-image", required=True, type=Path)
    parser.add_argument("--observations", required=True, type=Path, help="reviewed tie-point CSV")
    parser.add_argument("--reference-band", required=True, type=int)
    parser.add_argument("--comparison-band", required=True, type=int)
    parser.add_argument("--reference-metadata", required=True, type=Path, help="JSON acquisition record")
    parser.add_argument("--comparison-metadata", required=True, type=Path, help="JSON acquisition record")
    parser.add_argument("--analysis-crs", default="EPSG:32635", help="projected CRS with metre axes")
    parser.add_argument("--min-ground-points", type=int, default=3)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--overwrite", action="store_true", help="Replace audit outputs and remove stale conditional figures")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        summary = run_audit(reference_image=args.reference_image, comparison_image=args.comparison_image,
            observations_csv=args.observations, reference_band=args.reference_band,
            comparison_band=args.comparison_band, reference_metadata_path=args.reference_metadata,
            comparison_metadata_path=args.comparison_metadata, analysis_crs=args.analysis_crs,
            output_dir=args.output_dir, min_ground_points=args.min_ground_points, overwrite=args.overwrite)
    except (OSError, ValueError, rasterio.errors.RasterioError) as exc:
        LOG.error("Displacement audit failed: %s", exc)
        return 2
    LOG.info("Accepted %d/%d observations; ground correction: %s", summary["accepted_count"],
             summary["observation_count"], summary["ground_correction_status"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
