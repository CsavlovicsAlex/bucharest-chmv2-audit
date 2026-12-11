"""Build built-up control zones from inspected vector sources.

The geometry functions are independently testable. Production inputs remain
explicit; this module does not infer vegetation from imagery or choose schemas.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import math
import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Sequence

import geopandas as gpd
from pyproj import CRS
import yaml
from shapely import make_valid, STRtree
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union
from shapely.errors import GEOSException

LOG = logging.getLogger("stratified_controls")
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "config" / "paths_and_constants.yaml"
SOURCE_LABEL_RE = re.compile(r"^[a-z][a-z0-9_-]{0,47}$")


def validate_source_label(label: str) -> str:
    """Require a canonical, path-safe source slug for output naming."""
    if not isinstance(label, str) or not SOURCE_LABEL_RE.fullmatch(label):
        raise ValueError(
            "Source labels must be lowercase ASCII slugs beginning with a letter "
            "and containing only letters, digits, '_' or '-'; "
            f"got {label!r}"
        )
    return label


def feature_identity(source: str, kind: str, path: Path, original: object, position: int) -> str:
    """Namespace source identity by category, canonical file and original row.

    Absolute file identity is explicit: moving a source changes its namespace.
    Row position disambiguates repeated source IDs without losing provenance.
    """
    file_key = hashlib.sha256(str(path.resolve()).encode()).hexdigest()
    return f"{source}:{kind}:{file_key}:{original}:{position}"


class ControlZone(str, Enum):
    """Operational distance stratum relative to mapped vegetation."""

    ZONE_1 = "zone1"
    ZONE_2 = "zone2"
    UNKNOWN = "unknown"


class VegetationCoverageStatus(str, Enum):
    """Reference evidence state; VERIFIED_PRESENT means vegetation is mapped somewhere in the reference, not complete coverage."""

    UNVERIFIED = "unverified"
    VERIFIED_PRESENT = "verified_present"
    CONFIRMED_ABSENT = "confirmed_absent"


@dataclass(frozen=True)
class SourceGeometry:
    """Geometry plus source identity retained through classification."""

    source_id: Any
    source_type: str
    geometry: BaseGeometry


@dataclass(frozen=True)
class GeometryRepairReport:
    """Counts describing geometry validation and repair."""

    input_count: int
    repaired_count: int
    discarded_count: int
    repair_outcomes: tuple["GeometryRepairOutcome", ...] = ()
    unexpected_geometry_types: tuple[str, ...] = ()


@dataclass(frozen=True)
class GeometryRepairOutcome:
    """One invalid geometry's type transition and collection components."""

    source_id: Any
    input_type: str
    output_type: str
    collection_component_types: tuple[str, ...]
    excluded_component_types: tuple[str, ...] = ()


@dataclass(frozen=True)
class ClassifiedGeometry:
    """A source geometry's distance and operational vegetation stratum."""

    source_id: Any
    source_type: str
    geometry: BaseGeometry
    distance_m: float | None
    zone: ControlZone
    coverage_status: VegetationCoverageStatus = VegetationCoverageStatus.UNVERIFIED


def load_config(config_path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Load the shared YAML and validate the CRS and control distance keys."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file does not exist: {config_path}")
    with config_path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must contain a YAML mapping: {config_path}")
    if not config.get("crs"):
        raise ValueError(f"Missing required 'crs' setting in {config_path}")
    controls = config.get("controls")
    if not isinstance(controls, dict) or "vegetation_buffer_m" not in controls:
        raise ValueError(f"Missing required controls.vegetation_buffer_m in {config_path}")
    try:
        distance = float(controls["vegetation_buffer_m"])
    except (TypeError, ValueError) as exc:
        raise ValueError("controls.vegetation_buffer_m must be numeric") from exc
    validate_buffer_distance(distance)
    validate_metric_crs(config["crs"])
    return config


def validate_buffer_distance(buffer_m: float) -> float:
    """Return a finite, non-negative vegetation buffer distance in metres."""
    try:
        value = float(buffer_m)
    except (TypeError, ValueError) as exc:
        raise ValueError("Vegetation buffer distance must be numeric") from exc
    if not math.isfinite(value) or value < 0:
        raise ValueError(
            f"Vegetation buffer distance must be finite and non-negative; got {buffer_m!r}"
        )
    return value


def validate_metric_crs(crs: str | CRS) -> CRS:
    """Parse a CRS and require projected axes expressed in metres."""
    try:
        parsed = CRS.from_user_input(crs)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid analysis CRS {crs!r}: {exc}") from exc
    if not parsed.is_projected:
        raise ValueError(
            f"Analysis CRS {parsed.to_string()} is geographic; planar metre distances require a projected CRS"
        )
    axes = parsed.axis_info
    if not axes or any(
        axis.unit_name is None
        or axis.unit_name.casefold() not in {"metre", "meter", "metres", "meters"}
        or not math.isclose(float(axis.unit_conversion_factor), 1.0, rel_tol=0.0, abs_tol=1e-12)
        for axis in axes[:2]
    ):
        units = ", ".join(axis.unit_name or "unknown" for axis in axes[:2]) or "unknown"
        raise ValueError(
            f"Analysis CRS {parsed.to_string()} must use metres on both horizontal axes; got {units}"
        )
    return parsed


def load_and_validate_vector(
    path: Path,
    *,
    source_type: str,
    source_id_field: str | None = None,
) -> tuple[list[SourceGeometry], str, GeometryRepairReport]:
    """Read a vector file and validate its CRS, geometries and optional ID field.

    ``source_id_field`` must be supplied from inspected source metadata when a
    stable source ID is needed. When omitted, the row index is retained as an
    explicitly positional identifier; no source field name is assumed.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Vector input does not exist: {path}")
    try:
        frame = gpd.read_file(path)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Could not read vector input {path}: {exc}") from exc
    if frame.crs is None:
        raise ValueError(f"Vector input has no CRS metadata: {path}")
    if source_id_field is not None and source_id_field not in frame.columns:
        raise ValueError(
            f"Requested source ID field {source_id_field!r} is absent from {path}; "
            f"available fields: {list(frame.columns)}"
        )
    records = [
        SourceGeometry(
            source_id=(row[source_id_field] if source_id_field else index),
            source_type=source_type,
            geometry=row.geometry,
        )
        for index, row in frame.iterrows()
    ]
    cleaned, report = repair_geometries(records)
    return cleaned, frame.crs.to_string(), report


def repair_geometries(
    geometries: Iterable[SourceGeometry],
) -> tuple[list[SourceGeometry], GeometryRepairReport]:
    """Repair invalid geometries; discard empty, missing or unusable results.

    Shapely ``make_valid`` is used without silently replacing source identity.
    Any repaired result that becomes empty or raises a geometry error is
    discarded and counted.
    """
    records = list(geometries)
    kept: list[SourceGeometry] = []
    repaired_count = 0
    discarded_count = 0
    outcomes: list[GeometryRepairOutcome] = []
    unexpected_types: set[str] = set()
    for record in records:
        geom = record.geometry
        if geom is None or geom.is_empty:
            discarded_count += 1
            continue
        was_invalid = not geom.is_valid
        if was_invalid:
            try:
                geom = make_valid(geom)
            except (TypeError, ValueError, GEOSException) as exc:
                LOG.warning("Discarding invalid geometry for %s %r: %s", record.source_type, record.source_id, exc)
                discarded_count += 1
                continue
            if geom is None or geom.is_empty or not geom.is_valid:
                discarded_count += 1
                continue
            repaired_count += 1
            component_types = (
                tuple(sorted({part.geom_type for part in geom.geoms}))
                if geom.geom_type == "GeometryCollection"
                else ()
            )
            excluded_types = tuple(
                sorted(t for t in component_types if t not in {"Polygon", "MultiPolygon"})
            )
            if geom.geom_type == "GeometryCollection":
                unexpected_types.add(geom.geom_type)
                LOG.warning(
                    "Repair of %s %r produced GeometryCollection components %s; preserving all valid components",
                    record.source_type,
                    record.source_id,
                    component_types,
                )
        else:
            component_types = (
                tuple(sorted({part.geom_type for part in geom.geoms}))
                if geom.geom_type == "GeometryCollection" else ()
            )
            excluded_types = tuple(sorted(t for t in component_types if t not in {"Polygon", "MultiPolygon"}))
        if was_invalid or geom.geom_type == "GeometryCollection":
            outcomes.append(GeometryRepairOutcome(
                source_id=record.source_id,
                input_type=record.geometry.geom_type,
                output_type=geom.geom_type,
                collection_component_types=component_types,
                excluded_component_types=excluded_types,
            ))
        if excluded_types:
            LOG.warning("Geometry components excluded from surface distance for %s %r: %s", record.source_type, record.source_id, excluded_types)
        kept.append(SourceGeometry(record.source_id, record.source_type, geom))
    report = GeometryRepairReport(
        input_count=len(records),
        repaired_count=repaired_count,
        discarded_count=discarded_count,
        repair_outcomes=tuple(outcomes),
        unexpected_geometry_types=tuple(sorted(unexpected_types)),
    )
    return kept, report


def reproject_geometries(
    geometries: Sequence[SourceGeometry],
    source_crs: str,
    target_crs: str,
) -> list[SourceGeometry]:
    """Reproject source geometries to the configured analysis CRS.

    Distances in metres are meaningful only when ``target_crs`` is a
    projected CRS with metre units; the caller supplies it from shared config.
    """
    if not source_crs:
        raise ValueError("A source CRS is required before reprojecting geometries")
    if not target_crs:
        raise ValueError("A target CRS is required for geometry reprojection")
    validate_metric_crs(target_crs)
    try:
        frame = gpd.GeoDataFrame(
            {"_source_id": [g.source_id for g in geometries],
             "_source_type": [g.source_type for g in geometries]},
            geometry=[g.geometry for g in geometries],
            crs=source_crs,
        )
        projected = frame.to_crs(target_crs)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Could not reproject geometries from {source_crs!r} to {target_crs!r}: {exc}") from exc
    return [
        SourceGeometry(row["_source_id"], row["_source_type"], row.geometry)
        for _, row in projected.iterrows()
    ]


def extract_polygonal_components(geometry: BaseGeometry) -> tuple[BaseGeometry | None, tuple[str, ...]]:
    """Return polygon-only geometry and the types excluded from a repaired collection.

    Lower-dimensional remnants are reported so they cannot affect surface distance
    while their removal remains auditable.
    """
    if geometry is None or geometry.is_empty:
        return None, ()
    components = list(geometry.geoms) if geometry.geom_type == "GeometryCollection" else [geometry]
    polygons = [part for part in components if part.geom_type in {"Polygon", "MultiPolygon"} and not part.is_empty]
    excluded = tuple(sorted(part.geom_type for part in components if part not in polygons))
    if not polygons:
        return None, excluded
    return (polygons[0] if len(polygons) == 1 else unary_union(polygons)), excluded


def distances_to_vegetation(
    built_up: Sequence[SourceGeometry],
    vegetation: Sequence[BaseGeometry] | None,
    analysis_crs: str | CRS,
    geometry_crs: str | CRS,
) -> list[float | None]:
    """Return minimum planar distance to mapped vegetation, or ``None``.

    ``None`` vegetation (or an empty collection) means coverage is unknown;
    it is not interpreted as infinite distance or proof of vegetation absence.
    Geometries must already use the same projected metric CRS.
    """
    effective_crs = validate_metric_crs(analysis_crs)
    actual_crs = CRS.from_user_input(geometry_crs)
    if not actual_crs.equals(effective_crs):
        raise ValueError(f"Distance geometries must be reprojected to configured analysis CRS {effective_crs.to_string()}; got {actual_crs.to_string()}")
    if vegetation is None or len(vegetation) == 0:
        return [None for _ in built_up]
    valid_vegetation = [g for g in vegetation if g is not None and not g.is_empty]
    if not valid_vegetation:
        return [None for _ in built_up]
    try:
        polygonal_built = [extract_polygonal_components(item.geometry)[0] for item in built_up]
        tree = STRtree(valid_vegetation)
        return [float(geom.distance(valid_vegetation[tree.nearest(geom)])) if geom is not None else None
                for geom in polygonal_built]
    except (TypeError, ValueError, GEOSException) as exc:
        raise ValueError(f"Could not calculate distances to vegetation: {exc}") from exc


def classify_distance(distance_m: float | None, buffer_m: float) -> ControlZone:
    """Classify distance: Zone 2 includes the boundary; unknown stays unknown."""
    buffer_m = validate_buffer_distance(buffer_m)
    if distance_m is None:
        return ControlZone.UNKNOWN
    try:
        distance = float(distance_m)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Distance to vegetation must be numeric or None; got {distance_m!r}") from exc
    if not math.isfinite(distance):
        return ControlZone.UNKNOWN
    if distance < 0:
        raise ValueError(f"Distance to vegetation cannot be negative: {distance_m}")
    return ControlZone.ZONE_2 if distance <= buffer_m else ControlZone.ZONE_1


def classify_built_up(
    built_up: Sequence[SourceGeometry],
    vegetation: Sequence[BaseGeometry] | None,
    buffer_m: float,
    *,
    coverage_status: VegetationCoverageStatus = VegetationCoverageStatus.UNVERIFIED,
    analysis_crs: str | CRS | None = None,
    geometry_crs: str | CRS | None = None,
    coverage_geometry: BaseGeometry | None = None,
) -> list[ClassifiedGeometry]:
    """Classify whole features by minimum distance, retaining source identity.

    VERIFIED_PRESENT means vegetation is verified somewhere in the reference. For
    classification, coverage_geometry must cover each feature buffered by the
    configured threshold; otherwise the local distance could be understated.
    This is a conservative completeness design, not an implemented production
    coverage loader. Confirmed absence remains UNKNOWN pending agreed semantics.
    """
    validate_buffer_distance(buffer_m)
    if not isinstance(coverage_status, VegetationCoverageStatus):
        raise ValueError(f"Unsupported vegetation coverage status: {coverage_status!r}")
    target_crs = load_config()["crs"] if analysis_crs is None else analysis_crs
    # A confirmed-absence record intentionally carries no measurable distance.
    # Returning UNKNOWN does not inspect coordinates and keeps absence distinct
    # from a computed large distance (which would incorrectly create Zone 1).
    if coverage_status == VegetationCoverageStatus.CONFIRMED_ABSENT and not vegetation:
        return [ClassifiedGeometry(item.source_id, item.source_type, item.geometry, None,
                                   ControlZone.UNKNOWN, coverage_status)
                for item in built_up]
    if geometry_crs is None:
        raise ValueError("geometry_crs is required; Shapely geometries alone cannot prove their coordinate system")
    distances = distances_to_vegetation(built_up, vegetation, target_crs, geometry_crs)
    local_coverage = []
    for item in built_up:
        surface, _ = extract_polygonal_components(item.geometry)
        local_coverage.append(
            surface is not None
            and coverage_geometry is not None
            and coverage_geometry.covers(surface.buffer(buffer_m))
        )
    return [
        ClassifiedGeometry(
            source_id=item.source_id,
            source_type=item.source_type,
            geometry=item.geometry,
            distance_m=distance,
            zone=(
                classify_distance(distance, buffer_m)
                if coverage_status == VegetationCoverageStatus.VERIFIED_PRESENT and distance is not None and local_coverage[index]
                else ControlZone.UNKNOWN
            ),
            coverage_status=coverage_status,
        )
        for index, (item, distance) in enumerate(zip(built_up, distances, strict=True))
    ]


def main(argv: Sequence[str] | None = None) -> int:
    """Build built-up controls from explicitly supplied polygon sources.

    Road centerlines are intentionally not buffered. Supply actual polygonal
    road surfaces if they are to enter the controls.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--buildings", action="append", default=[], metavar="SOURCE=PATH",
                        help="building footprint source, repeat for OSM/GBA; requires polygon geometries")
    parser.add_argument("--roads", action="append", default=[], metavar="SOURCE=PATH",
                        help="actual road-surface polygon source; centerlines are excluded, never buffered")
    parser.add_argument("--vegetation", type=Path, help="mapped vegetation polygons; classification threshold/source must be externally validated")
    parser.add_argument("--vegetation-coverage", type=Path, help="polygon delineating spatial support of the vegetation reference")
    parser.add_argument("--vectors-dir", type=Path, default=None,
                        help="base directory for relative vector input paths")
    parser.add_argument("--processed-dir", type=Path, default=Path(os.environ.get("ROLE3_PROCESSED_DIR", REPO_ROOT / "processed")),
                        help="base directory for relative processed raster inputs")
    parser.add_argument("--coverage-complete", action="store_true",
                        help="explicitly assert vegetation reference completeness within coverage layer")
    parser.add_argument("--id-field", help="stable source identifier field; without it row position is recorded")
    parser.add_argument("--output-dir", type=Path, help="default: configured paths.vectors/role3 (derived outputs only)")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = load_config(args.config)
    if not args.buildings:
        parser.error("at least one --buildings SOURCE=PATH is required")
    if not args.vegetation:
        parser.error("--vegetation is required; incomplete/missing coverage cannot establish Zone 1")
    if args.coverage_complete and not args.vegetation_coverage:
        parser.error("--coverage-complete requires --vegetation-coverage")
    configured_vectors = Path(config.get("paths", {}).get("vectors", "data/vectors"))
    args.vectors_dir = args.vectors_dir or Path(os.environ.get("ROLE3_VECTORS_DIR", configured_vectors))
    if not args.vectors_dir.is_absolute():
        args.vectors_dir = REPO_ROOT / args.vectors_dir
    out = args.output_dir or (REPO_ROOT / configured_vectors / "role3")
    out.mkdir(parents=True, exist_ok=True)
    target_crs = config["crs"]
    audit_exclusions: list[dict[str, Any]] = []

    def parse_sources(values: list[str], kind: str) -> list[tuple[str, Path]]:
        result = []
        for value in values:
            if "=" not in value:
                parser.error(f"{kind} must use SOURCE=PATH syntax, got {value!r}")
            source, raw_path = value.split("=", 1)
            try:
                source = validate_source_label(source)
            except ValueError as exc:
                parser.error(str(exc))
            if not raw_path:
                parser.error(f"{kind} input path is empty for source {source!r}")
            path = Path(raw_path)
            if not path.is_absolute():
                path = args.vectors_dir / path
            if not path.is_file():
                raise FileNotFoundError(f"{kind} input does not exist: {path}")
            result.append((source, path))
        return result

    building_inputs = sorted(parse_sources(args.buildings, "buildings"), key=lambda item: (item[0], str(item[1])))
    road_inputs = sorted(parse_sources(args.roads, "roads"), key=lambda item: (item[0], str(item[1])))
    building_sources = sorted({source for source, _ in building_inputs})
    road_sources = sorted({source for source, _ in road_inputs})
    output_names = ([f"{source}_buildings_east.geojson" for source in building_sources]
                    + [f"{source}_roads_east.geojson" for source in road_sources]
                    + ["zone1_pure_builtup.geojson", "zone2_canopy_spillover.geojson",
                       "unknown_controls.geojson", "unknown_and_excluded_controls.csv", "geometry_diagnostics.json"])
    if len(output_names) != len(set(output_names)):
        raise ValueError("Source labels produce colliding output filenames")
    if not args.overwrite and any((out / name).exists() for name in output_names):
        raise FileExistsError(f"Role 3 output exists under {out}; pass --overwrite to replace derived outputs")

    def read_projected(path: Path, source: str, kind: str):
        frame = gpd.read_file(path)
        if frame.crs is None:
            raise ValueError(f"Input vector has no CRS: {path}")
        if args.id_field and args.id_field not in frame.columns:
            raise ValueError(f"Requested ID field {args.id_field!r} is absent from {path}; fields={list(frame.columns)}")
        id_field = args.id_field if args.id_field in frame.columns else None
        records = [SourceGeometry(
            source_id=feature_identity(source, kind, path, row[id_field] if id_field else position, position),
            source_type=kind, geometry=row.geometry)
            for position, (_, row) in enumerate(frame.iterrows())]
        repaired, repair_report = repair_geometries(records)
        projected = reproject_geometries(repaired, frame.crs.to_string(), target_crs)
        valid_ids = {str(record.source_id) for record in repaired}
        repair_details = {str(outcome.source_id):
            f"repaired:{outcome.input_type}->{outcome.output_type};excluded_components={','.join(outcome.excluded_component_types)}"
            for outcome in repair_report.repair_outcomes}
        for record in records:
            if str(record.source_id) not in valid_ids:
                reason = "missing_or_empty_geometry" if record.geometry is None or record.geometry.is_empty else "geometry_repair_failed_or_empty"
                audit_exclusions.append({"source_id": str(record.source_id), "source_type": kind,
                                         "zone": "excluded", "distance_m": None,
                                         "coverage_status": "not_assessed", "reason": reason})
        LOG.info("%s %s: %d features, %d repaired, %d discarded", source, path,
                 repair_report.input_count, repair_report.repaired_count, repair_report.discarded_count)
        return frame, {str(g.source_id): g for g in projected}, repair_details

    built_records: list[SourceGeometry] = []
    built_attrs: dict[str, dict[str, Any]] = {}
    for source, path in building_inputs:
        frame, projected, repair_details = read_projected(path, source, "building")
        for position, (idx, row) in enumerate(frame.iterrows()):
            source_id = feature_identity(source, "building", path, row[args.id_field] if args.id_field in frame.columns else position, position)
            rec = projected.get(source_id)
            if rec is not None:
                if source_id in built_attrs:
                    raise ValueError(f"Duplicate source feature ID {source_id!r}; retain a unique inspected source ID")
                built_records.append(rec)
                source_attributes = {k: v for k, v in row.drop(labels=[frame.geometry.name]).to_dict().items()}
                source_attributes["_role3_geometry_repair"] = repair_details.get(source_id, "unchanged")
                source_attributes["_source_provenance"] = [{
                    "source": source, "source_id": source_id,
                    "source_file": str(path.resolve()), "source_row": position,
                    "original_source_id": row[args.id_field] if args.id_field in frame.columns else None,
                    "attributes": {k: v for k, v in source_attributes.items() if not k.startswith("_")},
                    "geometry_repair": source_attributes["_role3_geometry_repair"],
                }]
                built_attrs[source_id] = source_attributes
    for source, path in road_inputs:
        frame, projected, repair_details = read_projected(path, source, "road")
        for position, (idx, row) in enumerate(frame.iterrows()):
            source_id = feature_identity(source, "road", path, row[args.id_field] if args.id_field in frame.columns else position, position)
            rec = projected.get(source_id)
            if rec is not None:
                if source_id in built_attrs:
                    raise ValueError(f"Duplicate source feature ID {source_id!r}; retain a unique inspected source ID")
                built_records.append(rec)
                source_attributes = {k: v for k, v in row.drop(labels=[frame.geometry.name]).to_dict().items()}
                source_attributes["_role3_geometry_repair"] = repair_details.get(source_id, "unchanged")
                source_attributes["_source_provenance"] = [{
                    "source": source, "source_id": source_id,
                    "source_file": str(path.resolve()), "source_row": position,
                    "original_source_id": row[args.id_field] if args.id_field in frame.columns else None,
                    "attributes": {k: v for k, v in source_attributes.items() if not k.startswith("_")},
                    "geometry_repair": source_attributes["_role3_geometry_repair"],
                }]
                built_attrs[source_id] = source_attributes

    # Exact duplicate surfaces from separate sources are represented once while
    # retaining the source IDs and attributes in a provenance field.
    unique_records: list[SourceGeometry] = []
    seen_surfaces: dict[tuple[str, bytes], int] = {}
    for record in built_records:
        surface, _ = extract_polygonal_components(record.geometry)
        geometry_key = surface.normalize().wkb if surface is not None else record.geometry.normalize().wkb
        key = (record.source_type, geometry_key)
        if key not in seen_surfaces:
            seen_surfaces[key] = len(unique_records)
            unique_records.append(record)
            continue
        index = seen_surfaces[key]
        prior = unique_records[index]
        prior_id, duplicate_id = str(prior.source_id), str(record.source_id)
        merged_entries = list(built_attrs[prior_id].get("_source_provenance", []))
        merged_entries.extend(built_attrs[duplicate_id].get("_source_provenance", []))
        merged_id = "|".join(entry["source_id"] for entry in merged_entries)
        merged_attrs = dict(built_attrs.get(prior_id, {}))
        merged_attrs["_source_provenance"] = merged_entries
        merged_attrs["duplicate_source_provenance"] = json.dumps(merged_entries, default=str, sort_keys=True)
        merged_attrs["_role3_geometry_repair"] = "duplicate_surfaces_merged"
        built_attrs.pop(prior_id, None); built_attrs.pop(duplicate_id, None)
        built_attrs[merged_id] = merged_attrs
        unique_records[index] = SourceGeometry(merged_id, prior.source_type, prior.geometry)
    if len(unique_records) < len(built_records):
        LOG.info("Merged %d exact duplicate built-up surface geometries", len(built_records) - len(unique_records))
    built_records = unique_records

    vegetation_path = args.vegetation if args.vegetation.is_absolute() else args.vectors_dir / args.vegetation
    veg_frame = gpd.read_file(vegetation_path)
    if veg_frame.crs is None:
        raise ValueError(f"Vegetation vector has no CRS: {vegetation_path}")
    veg_records, veg_report = repair_geometries([
        SourceGeometry(i, "vegetation", row.geometry) for i, (_, row) in enumerate(veg_frame.iterrows())])
    if veg_report.discarded_count:
        LOG.warning("Vegetation reference has %d discarded geometries; local completeness needs review", veg_report.discarded_count)
    veg_projected = reproject_geometries(veg_records, veg_frame.crs.to_string(), target_crs)
    veg_polygons = [extract_polygonal_components(item.geometry)[0] for item in veg_projected]
    veg_polygons = [geom for geom in veg_polygons if geom is not None]
    if args.coverage_complete and not veg_polygons:
        LOG.warning("Vegetation input has no usable polygon features; keeping coverage unverified and controls UNKNOWN")
    vegetation_loss = veg_report.discarded_count > 0 or len(veg_polygons) != len(veg_projected) or any(
        extract_polygonal_components(item.geometry)[1] for item in veg_projected)
    coverage_geom = None
    coverage_loss = False
    if args.vegetation_coverage:
        coverage_path = args.vegetation_coverage if args.vegetation_coverage.is_absolute() else args.vectors_dir / args.vegetation_coverage
        cov = gpd.read_file(coverage_path)
        if cov.crs is None:
            raise ValueError(f"Vegetation coverage vector has no CRS: {coverage_path}")
        cov_records, cov_report = repair_geometries([
            SourceGeometry(i, "coverage", row.geometry) for i, (_, row) in enumerate(cov.iterrows())])
        cov_projected = reproject_geometries(cov_records, cov.crs.to_string(), target_crs)
        cov_parts = [extract_polygonal_components(item.geometry) for item in cov_projected]
        coverage_loss = cov_report.discarded_count > 0 or any(g is None or excluded for g, excluded in cov_parts)
        coverage_geom = unary_union([g for g, _ in cov_parts if g is not None])
        LOG.info("Coverage: %d inputs, %d repaired, %d discarded; trusted=%s",
                 cov_report.input_count, cov_report.repaired_count, cov_report.discarded_count, not coverage_loss)
    if vegetation_loss or coverage_loss:
        LOG.warning("Vegetation/coverage geometry loss: globally downgrading coverage to unverified")
    completeness = (VegetationCoverageStatus.VERIFIED_PRESENT
                    if args.coverage_complete and veg_polygons and not vegetation_loss and not coverage_loss
                    else VegetationCoverageStatus.UNVERIFIED)
    diagnostics = {"vegetation": {"input_count": veg_report.input_count,
        "repaired_count": veg_report.repaired_count, "discarded_count": veg_report.discarded_count,
        "polygon_count": len(veg_polygons), "geometry_loss": vegetation_loss},
        "coverage": {"geometry_loss": coverage_loss}, "coverage_status": completeness.value,
        "vegetation_file": str(vegetation_path.resolve()),
        "coverage_file": str(coverage_path.resolve()) if args.vegetation_coverage else None}
    if args.vegetation_coverage:
        diagnostics["coverage"].update(input_count=cov_report.input_count,
            repaired_count=cov_report.repaired_count, discarded_count=cov_report.discarded_count)
    (out / "geometry_diagnostics.json").write_text(json.dumps(diagnostics, indent=2))
    classified = classify_built_up(built_records, veg_polygons, float(config["controls"]["vegetation_buffer_m"]),
        coverage_status=completeness, analysis_crs=target_crs, geometry_crs=target_crs,
        coverage_geometry=coverage_geom)

    out_crs = target_crs
    def write_features(path: Path, features: list[ClassifiedGeometry], zone: ControlZone | None = None,
                       source_filter: str | None = None):
        records = []
        for item in features:
            if zone is not None and item.zone != zone:
                continue
            surface, excluded = extract_polygonal_components(item.geometry)
            if surface is None:
                continue
            internal = built_attrs.get(str(item.source_id), {})
            entries = internal.get("_source_provenance", [])
            if not entries:
                entries = [{"source": str(item.source_id).split(":", 1)[0],
                            "source_id": str(item.source_id), "attributes": {},
                            "geometry_repair": internal.get("_role3_geometry_repair", "unchanged")}]
            labels = sorted({entry["source"] for entry in entries})
            source_entries = [entry for entry in entries if entry["source"] == source_filter]
            output_labels = [source_filter] if source_filter is not None else labels
            if source_filter is not None and len(source_entries) > 1:
                selected = [{
                    "source": source_filter,
                    "source_id": "|".join(entry["source_id"] for entry in source_entries),
                    "attributes": source_entries[0]["attributes"],
                    "geometry_repair": ";".join(sorted({entry["geometry_repair"] for entry in source_entries})),
                    "_provenance": source_entries,
                }]
            else:
                selected = source_entries if source_filter is not None else [None]
            for entry in selected if source_filter is not None else [None]:
                attributes = (entry["attributes"] if entry is not None else
                              {k: v for k, v in internal.items()
                               if not k.startswith("_") and k != "duplicate_source_provenance"})
                record = {**attributes,
                          "source_id": entry["source_id"] if entry is not None else str(item.source_id),
                          "source": entry["source"] if entry is not None else (labels[0] if len(labels) == 1 else "multiple"),
                          "source_labels": ",".join(output_labels),
                          "source_file": entry.get("source_file") if entry else (entries[0].get("source_file") if len(entries) == 1 else None),
                          "source_row": entry.get("source_row") if entry else (entries[0].get("source_row") if len(entries) == 1 else None),
                          "original_source_id": entry.get("original_source_id") if entry else (entries[0].get("original_source_id") if len(entries) == 1 else None),
                          "type": item.source_type, "zone": item.zone.value,
                          "distance_m": item.distance_m, "coverage_status": item.coverage_status.value,
                          "geometry_repair": (entry["geometry_repair"] if entry is not None else
                                              (";".join(sorted({p["geometry_repair"] for p in entries}))
                                               or "unchanged")) +
                                             (";polygonal_components_only" if excluded else ""),
                          "excluded_components": json.dumps(excluded),
                          "duplicate_source_provenance": json.dumps(
                              entry.get("_provenance", [entry]) if entry is not None else entries,
                              default=str, sort_keys=True)
                                                   if len(entry.get("_provenance", [entry]) if entry is not None else entries) > 1 else None,
                          "geometry": surface}
                records.append(record)
        frame = gpd.GeoDataFrame(records, geometry="geometry", crs=out_crs) if records else gpd.GeoDataFrame(
            {"source_id": [], "source": [], "source_labels": [], "type": [], "zone": [],
             "distance_m": [], "coverage_status": [], "geometry_repair": [],
             "excluded_components": [], "duplicate_source_provenance": []},
            geometry=[], crs=out_crs)
        frame.to_file(path, driver="GeoJSON")
        return len(frame)

    source_outputs = {}
    for source in building_sources:
        path = out / f"{source}_buildings_east.geojson"
        source_outputs[path.name] = write_features(
            path, [f for f in classified if f.source_type == "building"], source_filter=source)
    for source in road_sources:
        path = out / f"{source}_roads_east.geojson"
        source_outputs[path.name] = write_features(
            path, [f for f in classified if f.source_type == "road"], source_filter=source)
    n_zone1 = write_features(out / "zone1_pure_builtup.geojson", classified, ControlZone.ZONE_1)
    n_zone2 = write_features(out / "zone2_canopy_spillover.geojson", classified, ControlZone.ZONE_2)
    n_unknown = write_features(out / "unknown_controls.geojson", classified, ControlZone.UNKNOWN)
    with (out / "unknown_and_excluded_controls.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = ["source_id", "source_type", "zone", "distance_m", "coverage_status", "reason"]
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        for item in classified:
            if item.zone == ControlZone.UNKNOWN:
                surface, _ = extract_polygonal_components(item.geometry)
                if surface is None:
                    reason = "no_polygonal_surface;road_width_required_if_centerline"
                elif item.distance_m is None:
                    reason = "unknown_distance_or_no_usable_vegetation_geometry"
                elif vegetation_loss or coverage_loss:
                    reason = "vegetation_or_coverage_geometry_loss"
                elif not args.coverage_complete:
                    reason = "vegetation_reference_completeness_not_asserted"
                elif coverage_geom is None or not coverage_geom.covers(surface.buffer(float(config["controls"]["vegetation_buffer_m"]))):
                    reason = "incomplete_local_vegetation_reference_support"
                else:
                    reason = "unclassified_distance_or_invalid_result"
                writer.writerow({"source_id": item.source_id, "source_type": item.source_type,
                    "zone": item.zone.value, "distance_m": item.distance_m,
                    "coverage_status": item.coverage_status.value,
                    "reason": reason})
        for row in audit_exclusions:
            writer.writerow(row)
    LOG.info("Wrote source-specific exports %s, %d Zone 1, %d Zone 2 and %d unknown features to %s",
             source_outputs, n_zone1, n_zone2, n_unknown, out)
    if not args.roads:
        LOG.warning("No road surface input supplied; road outputs are empty. Centerlines were not buffered.")
    if not args.coverage_complete:
        LOG.warning("Vegetation completeness was not asserted; all otherwise-classifiable features remain UNKNOWN.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
