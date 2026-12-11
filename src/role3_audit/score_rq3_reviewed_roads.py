"""Score road patches accepted by every listed blind optical reviewer.

The eligibility file contains one ``reviewer_*_decision`` column per reviewer.
Every listed reviewer must accept a patch; uncertain or missing decisions fail
closed. Prediction overlays are not used to decide inclusion. Results remain a
purposive, exploratory sample.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
import re
from typing import Iterable

import geopandas as gpd
import pandas as pd
import rasterio
import yaml

from expand_rq3_road_controls import per_feature_scores, write_csv
from rq3_pixel_metrics import summarize_zones

ROOT = Path(__file__).resolve().parents[2]
LOG = logging.getLogger("rq3_reviewed_roads")


def _review_bool(value: object) -> bool:
    """Parse explicit review decisions; uncertain/missing values never pass."""
    if isinstance(value, bool):
        return value
    if value is None or pd.isna(value):
        return False
    text = str(value).strip().casefold()
    if text in {"eligible", "accepted", "yes", "true", "1"}:
        return True
    if text in {"ineligible", "excluded", "no", "false", "0", "uncertain", "unknown", ""}:
        return False
    raise ValueError(f"Unrecognized optical eligibility decision: {value!r}")


def _reviewer_decision_columns(decisions: pd.DataFrame) -> list[str]:
    """Return reviewer decision columns, requiring at least two reviewers."""
    columns = sorted(
        column for column in decisions.columns
        if re.fullmatch(r"reviewer_.+_decision", str(column))
    )
    if len(columns) < 2:
        raise ValueError("Review decisions need at least two reviewer_*_decision columns")
    return columns


def conservative_accepted_ids(decisions: pd.DataFrame) -> set[str]:
    """Return IDs accepted by every reviewer decision column in the table."""
    if "case_id" not in decisions.columns:
        raise ValueError("Review decisions missing columns: ['case_id']")
    reviewer_columns = _reviewer_decision_columns(decisions)
    if decisions.case_id.isna().any() or decisions.case_id.duplicated().any():
        raise ValueError("Review decisions need unique, non-null case_id values")
    accepted_mask = pd.Series(True, index=decisions.index)
    for column in reviewer_columns:
        accepted_mask &= decisions[column].map(_review_bool)
    accepted = decisions[accepted_mask]
    return set(accepted.case_id.astype(str))


def add_third_reviewer_decision(
    decisions: pd.DataFrame,
    reviewer: pd.DataFrame,
    *,
    reviewer_name: str = "reviewer_c",
    visible_fields: tuple[str, str] = (
        "paved_carriageway_visible_2021",
        "paved_carriageway_visible_2022",
    ),
) -> pd.DataFrame:
    """Join a blind review and require ``yes`` in both visibility fields.

    Other visibility values, including missing or uncertain calls, produce an
    ``uncertain`` decision. Case IDs must match one-to-one across both tables.
    Original reviewer fields are retained with a reviewer-specific prefix.
    """
    if "case_id" not in decisions.columns or "case_id" not in reviewer.columns:
        raise ValueError("Both review tables must contain case_id")
    if decisions.case_id.isna().any() or decisions.case_id.duplicated().any():
        raise ValueError("Base decisions need unique, non-null case_id values")
    if reviewer.case_id.isna().any() or reviewer.case_id.duplicated().any():
        raise ValueError("Third-reviewer table needs unique, non-null case_id values")
    missing_fields = set(visible_fields) - set(reviewer.columns)
    if missing_fields:
        raise ValueError(f"Third-reviewer table missing visibility fields: {sorted(missing_fields)}")
    base_ids = set(decisions.case_id.astype(str))
    reviewer_ids = set(reviewer.case_id.astype(str))
    if reviewer_ids != base_ids:
        raise ValueError(
            "Third-reviewer case IDs must exactly match the base decision table; "
            f"missing={sorted(base_ids - reviewer_ids)}, extra={sorted(reviewer_ids - base_ids)}"
        )

    indexed = reviewer.assign(case_id=reviewer.case_id.astype(str)).set_index("case_id")
    joined = decisions.copy()
    case_ids = joined.case_id.astype(str)
    for column in reviewer.columns:
        if column == "case_id":
            continue
        joined[f"{reviewer_name}_{column}"] = case_ids.map(indexed[column])
    first, second = visible_fields
    joined[f"{reviewer_name}_decision"] = [
        "eligible" if str(a).strip().casefold() == "yes" and str(b).strip().casefold() == "yes"
        else "uncertain"
        for a, b in zip(joined[f"{reviewer_name}_{first}"], joined[f"{reviewer_name}_{second}"])
    ]
    return joined


def _sha256_file(path: Path) -> str:
    """Hash a file in bounded-memory chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_ids(case_ids: Iterable[str]) -> set[str]:
    """Map stable M## case IDs to frozen manual:R## feature IDs."""
    result = set()
    for case_id in case_ids:
        if len(case_id) != 3 or not case_id.startswith("M") or not case_id[1:].isdigit():
            raise ValueError(f"Unexpected manual road case ID: {case_id!r}")
        result.add(f"manual:R{case_id[1:]}")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/paths_and_constants.yaml")
    parser.add_argument("--controls-dir", type=Path, required=True,
                        help="Frozen v2 controls with threshold_0p1/0p2/0p3 subfolders")
    parser.add_argument("--decisions", type=Path, required=True,
                        help="CSV with case_id and >=2 reviewer_*_decision columns")
    parser.add_argument("--reviewer-tables", type=Path, nargs="+", default=None,
                        help="Optional source reviewer tables to record with SHA256 in the protocol")
    parser.add_argument("--predictions", type=Path, nargs=4, required=True,
                        help="Order: 2021 PICF, 2022 PICF, 2021 RAW8, 2022 RAW8")
    parser.add_argument("--cloud-mask", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.1, 0.2, 0.3])
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    resolve = lambda path: path if path.is_absolute() else ROOT / path
    config = yaml.safe_load(resolve(args.config).read_text())
    controls_dir, decision_path, output_dir = map(resolve, (args.controls_dir, args.decisions, args.output_dir))
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Choose an empty output directory or pass --overwrite: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    geometry_path = controls_dir / "frozen_optical_road_interiors.geojson"
    digitization_path = controls_dir / "digitization_protocol.json"
    digitization = json.loads(digitization_path.read_text())
    geometry_sha256 = hashlib.sha256(geometry_path.read_bytes()).hexdigest()
    if geometry_sha256 != digitization.get("sha256"):
        raise ValueError("Frozen road geometry hash does not match its digitization protocol")
    decisions = pd.read_csv(decision_path, dtype={"case_id": str})
    decisions_sha256 = hashlib.sha256(decision_path.read_bytes()).hexdigest()
    accepted_case_ids = conservative_accepted_ids(decisions)
    accepted_sources = _source_ids(accepted_case_ids)
    reviewer_columns = _reviewer_decision_columns(decisions)
    if not accepted_sources:
        raise ValueError("No road patch was accepted by every reviewer")

    prediction_paths = [resolve(path) for path in args.predictions]
    predictions = {path.stem: path for path in prediction_paths}
    cloud_path = resolve(args.cloud_mask)
    pooled: list[dict] = []
    feature_rows: list[dict] = []
    eligibility_counts: dict[str, dict[str, int]] = {}
    seen_sources: set[str] | None = None
    for threshold in args.thresholds:
        label = f"{threshold:g}".replace(".", "p")
        controls_path = controls_dir / f"threshold_{label}" / "all_controls.geojson"
        frame = gpd.read_file(controls_path)
        if frame.source_id.duplicated().any():
            raise ValueError(f"Duplicate source IDs in {controls_path}")
        sources = set(frame.source_id.astype(str))
        if seen_sources is None:
            seen_sources = sources
        elif sources != seen_sources:
            raise ValueError("Threshold control files do not contain identical source IDs")
        decided_sources = _source_ids(decisions.case_id.astype(str))
        if decided_sources != sources:
            raise ValueError(
                "Review decisions must cover exactly the frozen road-control IDs; "
                f"missing={sorted(sources - decided_sources)}, extra={sorted(decided_sources - sources)}"
            )
        missing = accepted_sources - sources
        if missing:
            raise ValueError(f"Accepted review IDs absent from controls: {sorted(missing)}")
        subset = frame[frame.source_id.isin(accepted_sources)].copy()
        if len(subset) != len(accepted_sources):
            raise ValueError("Accepted source IDs did not map one-to-one to control features")
        eligibility_counts[str(threshold)] = {
                "accepted_by_all_reviewers": len(subset),
            "zone1": int((subset.zone == "zone1").sum()),
            "zone2": int((subset.zone == "zone2").sum()),
            "unknown": int((subset.zone == "unknown").sum()),
        }
        zones = {zone: list(subset.loc[subset.zone == zone].geometry)
                 for zone in ("zone1", "zone2")}
        statistics = summarize_zones(
            zones,
            predictions,
            thresholds=config["controls"]["fpr_thresholds_m"],
            expected_crs=config["crs"],
            cloud_mask_path=cloud_path,
            temporary_dir=output_dir,
        )
        for row in statistics:
            row.update(
                ndvi_threshold=threshold,
                accepted_patches_in_zone=eligibility_counts[str(threshold)][row["zone"]],
                all_review_accepted_patches=len(subset),
                unknown_review_accepted_patches=eligibility_counts[str(threshold)]["unknown"],
                inclusion_rule=f"all {len(reviewer_columns)} reviewers accepted visible paved support in both dates",
            )
        pooled.extend(statistics)
        feature_rows.extend(per_feature_scores(subset, predictions, cloud_path))

    write_csv(output_dir / "pooled_accepted_road_statistics.csv", pooled)
    write_csv(output_dir / "per_accepted_road_patch_statistics.csv", feature_rows)
    explicit_reviewer_tables = args.reviewer_tables is not None
    reviewer_tables = (
        [resolve(path) for path in args.reviewer_tables]
        if explicit_reviewer_tables else
        [decision_path.parent / f"{column.removesuffix('_decision')}.csv" for column in reviewer_columns]
    )
    if not explicit_reviewer_tables:
        reviewer_tables = [path for path in reviewer_tables if path.is_file()]
    reviewer_table_hashes = {}
    for path in reviewer_tables:
        if not path.is_file():
            raise FileNotFoundError(f"Reviewer table does not exist: {path}")
        reviewer_table_hashes[str(path)] = _sha256_file(path)
    protocol = {
        "decision_file": str(decision_path),
        "decision_file_sha256": decisions_sha256,
        "reviewer_columns": reviewer_columns,
        "reviewer_tables": [str(path) for path in reviewer_tables],
        "reviewer_table_sha256": reviewer_table_hashes,
        "geometry_file": str(geometry_path),
        "geometry_sha256": geometry_sha256,
        "digitization_protocol": str(digitization_path),
        "accepted_case_ids": sorted(accepted_case_ids),
        "rejected_or_uncertain_case_ids": sorted(set(decisions.case_id.astype(str)) - accepted_case_ids),
        "rule": f"include only cases every one of {len(reviewer_columns)} listed reviewers accepted as visible paved support in both optical dates before overlay interpretation",
        "zone_counts_by_ndvi_threshold": eligibility_counts,
        "predictions": [str(path) for path in prediction_paths],
        "prediction_sha256": {str(path): _sha256_file(path) for path in prediction_paths},
        "cloud_mask": str(cloud_path),
        "cloud_mask_sha256": _sha256_file(cloud_path),
        "interpretation": "purposive visually screened sample; exploratory operational prediction exceedances, not road-network prevalence, absolute error, or causal attribution",
    }
    (output_dir / "accepted_road_scoring_protocol.json").write_text(json.dumps(protocol, indent=2))
    LOG.info("Scored %d cases accepted by all %d reviewers", len(accepted_case_ids), len(reviewer_columns))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
