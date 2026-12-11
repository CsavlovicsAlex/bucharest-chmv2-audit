"""Audit Role 1 viewing metadata and holdout registration; no image matching."""
from __future__ import annotations
import argparse
import csv
import json
import logging
import math
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

ROOT = Path(__file__).resolve().parents[2]
LOG = logging.getLogger("offnadir_physics")


def displacement(scene: dict, height: float) -> dict:
    """Hypothetical relief vector away from satellite, azimuth clockwise from north."""
    incidence = float(scene["incidence_deg"])
    azimuth = float(scene["sat_azimuth_deg"])
    off_nadir = float(scene["off_nadir_deg"])
    if not all(math.isfinite(v) for v in (height, incidence, azimuth, off_nadir)) or height < 0:
        raise ValueError("Height and scene angles must be finite; height nonnegative")
    if not 0 <= incidence < 90 or not 0 <= off_nadir < 90 or not 0 <= azimuth < 360:
        raise ValueError("Invalid incidence, off-nadir or satellite azimuth")
    radial = height * math.tan(math.radians(incidence))
    return {"scene_id": scene["scene_id"], "height_m": height,
            "off_nadir_deg": off_nadir, "incidence_deg": incidence,
            "sat_azimuth_deg": azimuth, "radial_m": radial,
            "east_m": -radial * math.sin(math.radians(azimuth)),
            "north_m": -radial * math.cos(math.radians(azimuth))}


def audit(metadata: Path, registration: Path, heights: list[float], coregistration: Path | None = None) -> dict:
    """Read authoritative fields without substituting off-nadir for incidence."""
    with metadata.open(newline="") as stream:
        scenes = {row["scene_id"]: row for row in csv.DictReader(stream)}
    ids = ("kompsat_east_20210729", "kompsat_east_20220719")
    rows, differences = [], []
    for height in heights:
        a, b = [displacement(scenes[key], height) for key in ids]
        rows.extend([a, b]); east = b["east_m"] - a["east_m"]; north = b["north_m"] - a["north_m"]
        differences.append({"height_m": height, "radial_difference_m": b["radial_m"] - a["radial_m"],
            "east_m": east, "north_m": north, "magnitude_m": math.hypot(east, north),
            "azimuth_deg": math.degrees(math.atan2(east, north)) % 360})
    reg = json.loads(registration.read_text())
    summary = reg["summary"]
    if summary["method"] != "independent_holdout_patches_on_exported_cutouts":
        raise ValueError("Registration evidence must be independent post-export holdout validation")
    if len(reg["points"]) != summary["n_measured"]:
        raise ValueError("Registration patch count disagrees with point records")
    fit = json.loads(coregistration.read_text()) if coregistration else None
    return {"ground_offset_and_transform": fit["coregistration"] if fit else None,
        "shift_convention_note": "Role 1 labels +20.7855 E/-11.5335 N as target-minus-reference offset; source transform correction has opposite signs. Preserve both; do not reapply either to delivered aligned rasters/masks.",
        "category": "real metadata and registration audit plus theoretical calculation",
        "inputs": {"metadata": str(metadata.resolve()), "registration": str(registration.resolve()),
                   "coregistration": str(coregistration.resolve()) if coregistration else None},
        "convention": "relief displacement away from satellite; B minus A; projected East/North",
        "theoretical": rows, "differential": differences, "independent_registration": summary,
        "measured_crown_displacement": {"status": "unavailable", "reason":
            "No independent paired East elevated-object references supplied. Grozavesti crowns are a different area."},
        "limitations": "Hypothetical heights, not measured crown shifts. Ground holdout residuals reflect registration and terrain relative to the constant-height L1G projection plane. Fit scatter and leave-one-out RMSE are not independent accuracy. Cloud mask aligned_to_reference_2021 must not be shifted again."}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/paths_and_constants.yaml")
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--registration", type=Path)
    parser.add_argument("--coregistration", type=Path)
    parser.add_argument("--heights", type=float, nargs="+", default=[0, 10, 20, 30])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text()); processed = ROOT / config["paths"]["processed"]
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError("Output directory nonempty; pass --overwrite")
    coregistration = args.coregistration
    if coregistration is None:
        default_coregistration = processed / "coregistration_east.json"
        if default_coregistration.is_file():
            coregistration = default_coregistration
        else:
            LOG.info("Optional coregistration fit is unavailable: %s", default_coregistration)
    result = audit(args.metadata or processed / "scene_metadata.csv",
                   args.registration or processed / "registration_validation_east.json", args.heights,
                   coregistration)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "offnadir_audit.json").write_text(json.dumps(result, indent=2))
    fig, ax = plt.subplots()
    for scene in sorted({r["scene_id"] for r in result["theoretical"]}):
        rows = [r for r in result["theoretical"] if r["scene_id"] == scene]
        ax.plot([r["height_m"] for r in rows], [r["radial_m"] for r in rows], marker="o", label=scene)
    ax.set(xlabel="Hypothetical object height (m)", ylabel="Theoretical radial displacement (m)",
           title="Theoretical relief displacement using ground incidence")
    ax.legend(); fig.tight_layout(); fig.savefig(args.output_dir / "theoretical_relief.png", dpi=300); plt.close(fig)
    reg = json.loads((args.registration or processed / "registration_validation_east.json").read_text())
    fig, ax = plt.subplots()
    ax.scatter([p["dE_residual_m"] for p in reg["points"]], [p["dN_residual_m"] for p in reg["points"]])
    ax.axhline(0, color="gray"); ax.axvline(0, color="gray"); ax.set_aspect("equal")
    ax.set(xlabel="Residual East (m)", ylabel="Residual North (m)",
           title="Real independent flat-ground holdout residuals (all 28 patches)")
    fig.tight_layout(); fig.savefig(args.output_dir / "independent_ground_residuals.png", dpi=300); plt.close(fig)
    LOG.warning("Measured East crown displacement unavailable; theoretical values only")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
