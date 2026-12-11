"""Summarize reviewed vectors and a blinded AI review of the selected image points.

The AI assessment is not a second human review or positional measurement.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics as stats
from pathlib import Path

BASE = Path(__file__).resolve().parents[3] / 'reports/role3/RQ1/points'


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, records: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main() -> None:
    inputs = [BASE / "reviewed_analysis/independently_checked_vectors.csv",
              BASE / "observations_class_corrected.csv",
              BASE / "ground_review/ground_observations_reviewed.csv",
              BASE / "ai_blind_clicked_feature/decisions.json"]
    hashes = {str(p.relative_to(BASE)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in inputs}
    vectors = read_csv(inputs[0])
    ground = [r for r in vectors if r["kind"] == "ground"]
    crowns = [r for r in vectors if r["kind"] == "crown" and r["site"] == "E07"]
    assert len(ground) == 6 and len(crowns) == 8
    groups = {"roundabout": ["GC01", "GC02"],
              "access_islands": ["GC03", "GC04"],
              "parking_island": ["GC05", "GC06"]}
    subsets = {"all_six": [r["point_id"] for r in ground]}
    subsets.update({"leave_out_" + name: [r["point_id"] for r in ground
                                          if r["point_id"] not in ids]
                    for name, ids in groups.items()})
    subsets.update({name + "_only_diagnostic": ids for name, ids in groups.items()})
    grouped = []
    for label, ids in subsets.items():
        selected = [r for r in ground if r["point_id"] in ids]
        tx = stats.median(float(r["raw_east_m"]) for r in selected)
        ty = stats.median(float(r["raw_north_m"]) for r in selected)
        magnitudes = [math.hypot(float(r["raw_east_m"]) - tx,
                                 float(r["raw_north_m"]) - ty) for r in crowns]
        grouped.append(dict(controls=label, n_controls=len(ids),
                            at_least_three_controls=len(ids) >= 3,
                            translation_east_m=tx, translation_north_m=ty,
                            median_crown_magnitude_m=stats.median(magnitudes)))
    packet = json.loads(inputs[3].read_text())
    assert packet["blinded_to_coordinates"] is True
    expected_ids = expected_crown_ids() | {r["point_id"] for r in ground}
    assessments = [d for d in packet["decisions"] if d["point_id"] in expected_ids]
    by_id = {d["point_id"]: d for d in assessments}
    assert len(by_id) == len(assessments) == len(expected_ids)
    assert set(by_id) == expected_ids
    for d in assessments:
        assert d["status"] in {"correspondence_visible", "ambiguous", "not_same_feature"}
        assert all(d[k] is None for k in ["reference_offset_col_px", "reference_offset_row_px",
                                          "comparison_offset_col_px", "comparison_offset_row_px"])
    output = BASE / "followup_assessment"
    output.mkdir(exist_ok=True)
    write_csv(output / "grouped_control_sensitivity.csv", grouped)
    write_csv(output / "ai_correspondence_assessment.csv", assessments)
    tx, ty = grouped[0]["translation_east_m"], grouped[0]["translation_north_m"]
    for r in ground + crowns:
        assert math.isclose(float(r["raw_east_m"]) - tx, float(r["corrected_east_m"]), abs_tol=1e-8)
        assert math.isclose(float(r["raw_north_m"]) - ty, float(r["corrected_north_m"]), abs_tol=1e-8)
    crown_assessments = [d for d in assessments if d["point_id"] in expected_crown_ids()]
    visible_crowns = [d for d in crown_assessments if d["status"] == "correspondence_visible"]
    result = dict(input_sha256=hashes, analysis_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  grouped_control_sensitivity=grouped, ai_assessments=assessments,
                  ai_visible_crown_correspondences=len(visible_crowns),
                  ai_total_crown_candidates=len(crown_assessments),
                  ai_repeat_placement_offsets="not estimated; montage did not support defensible pixel placements",
                  interpretation="Selected apparent image-feature offsets; no causal off-nadir estimate, human repeatability study or independently validated physical displacement.")
    (output / "RESULTS.json").write_text(json.dumps(result, indent=2) + "\n")
    table = ["| Point | Raw east | Raw north | Corrected east | Corrected north | Corrected magnitude |",
             "|---|---:|---:|---:|---:|---:|"]
    for r in crowns:
        keys = ["raw_east_m", "raw_north_m", "corrected_east_m", "corrected_north_m", "corrected_magnitude_m"]
        table.append("| " + r["point_id"] + " | " + " | ".join(f"{float(r[k]):.3f}" for k in keys) + " |")
    group_table = ["| Controls | n | Translation east | Translation north | Crown median magnitude |",
                   "|---|---:|---:|---:|---:|"]
    for r in grouped:
        group_table.append(f"| {r['controls']} | {r['n_controls']} | {r['translation_east_m']:.3f} | {r['translation_north_m']:.3f} | {r['median_crown_magnitude_m']:.3f} |")
    decisions = ["| Point | AI visual assessment | Reason |", "|---|---|---|"]
    for r in assessments:
        decisions.append(f"| {r['point_id']} | {r['status']} | {r['reason'].replace('|', '/')} |")
    for p in inputs:
        assert hashlib.sha256(p.read_bytes()).hexdigest() == hashes[str(p.relative_to(BASE))]
    print(json.dumps({"ai_visible_crown_correspondences": len(visible_crowns), "groups": grouped}, indent=2))


def expected_crown_ids() -> set[str]:
    return {"G02", "G03", "G04", "T01", "T02", "T03", "T04", "T05"}


if __name__ == "__main__":
    main()
