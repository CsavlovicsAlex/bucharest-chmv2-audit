"""Create figures only from observed Script 08 tables and index their limits."""
from __future__ import annotations

import argparse
import csv
import logging
import re
from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml

LOG = logging.getLogger("role3_figures")
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "reports" / "role3" / "scoring"
DEFAULT_OUTPUT = ROOT / "figures" / "role3"
DEFAULT_CONFIG = ROOT / "config" / "paths_and_constants.yaml"


def _index_row(filename: str, purpose: str, inputs: str, count: int, method: str, limitations: str) -> dict:
    return {"filename": filename, "purpose": purpose, "input_tables": inputs,
            "sample_count": count, "method": method, "limitations": limitations}


def generate(input_dir: Path, output_dir: Path) -> list[dict]:
    """Generate a conservative figure set from available scoring outputs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    index: list[dict] = []
    stats_path = input_dir / "all_feature_statistics.csv"
    if not stats_path.is_file():
        LOG.warning("Script 08 table missing; omitting data figures: %s", stats_path)
        table = pd.DataFrame()
    else:
        try:
            table = pd.read_csv(stats_path)
        except pd.errors.EmptyDataError:
            table = pd.DataFrame()
    if table.empty:
        LOG.warning("Scoring table is empty; no plots are scientifically supported")
    else:
        crowns = table[(table.get("layer_kind", pd.Series(index=table.index, dtype=str)) == "crown")
                       & table["median_m"].notna()]
        if not crowns.empty:
            fig, ax = plt.subplots(figsize=(8, 5))
            grouped = [g["median_m"].to_numpy() for _, g in crowns.groupby("prediction_id", sort=True)]
            labels = [str(name) for name, _ in crowns.groupby("prediction_id", sort=True)]
            ax.boxplot(grouped, tick_labels=labels, showfliers=False)
            ax.set_ylabel("Median predicted canopy height (m)")
            ax.set_title(f"Crown-level prediction distributions (n={crowns['feature_id'].nunique()} crowns)")
            ax.tick_params(axis="x", labelrotation=25)
            fig.tight_layout()
            name = "crown_prediction_distributions.png"
            fig.savefig(output_dir / name, dpi=300)
            plt.close(fig)
            index.append(_index_row(name, "Compare crown median prediction distributions by raster",
                str(stats_path), int(crowns["feature_id"].nunique()), "Boxplots; outliers hidden for readability",
                "Sampling geometries do not provide ground-truth heights; groups may cover different valid pixels."))
        pairs_path = input_dir / "paired_crown_disagreement.csv"
        if pairs_path.is_file():
            try:
                pairs = pd.read_csv(pairs_path)
            except pd.errors.EmptyDataError:
                pairs = pd.DataFrame()
            diff_col = "median_height_difference_b_minus_a_m"
            if not pairs.empty and diff_col in pairs:
                fig, ax = plt.subplots(figsize=(8, 5))
                labels = pairs["prediction_a"].astype(str) + " → " + pairs["prediction_b"].astype(str)
                data = [pairs.loc[labels == label, diff_col].dropna().to_numpy() for label in sorted(labels.unique())]
                pair_labels = sorted(labels.unique())
                ax.boxplot(data, tick_labels=pair_labels, showfliers=False)
                ax.axhline(0, color="black", linewidth=0.8)
                ax.set_ylabel("Difference in crown median prediction (m)")
                ax.set_title(f"Paired prediction disagreement (n={pairs['crown_id'].nunique()} crowns)")
                ax.tick_params(axis="x", labelrotation=25)
                fig.tight_layout()
                name = "paired_crown_prediction_disagreement.png"
                fig.savefig(output_dir / name, dpi=300)
                plt.close(fig)
                index.append(_index_row(name, "Show paired differences between prediction rasters",
                    str(pairs_path), int(pairs["crown_id"].nunique()), "Boxplots of paired differences",
                    "Agreement comparison only; not absolute accuracy. Only pairs retained in the input table are shown."))
                if {"pair_mean_m", diff_col}.issubset(pairs.columns):
                    for pair_name, group in pairs.groupby(labels, sort=True):
                        complete = group[["pair_mean_m", diff_col]].dropna()
                        if complete.empty:
                            continue
                        difference = complete[diff_col].to_numpy(dtype=float)
                        bias = float(difference.mean())
                        spread = float(difference.std(ddof=1)) if len(difference) > 1 else float("nan")
                        fig, ax = plt.subplots(figsize=(7, 5))
                        ax.scatter(complete["pair_mean_m"], difference, s=12, alpha=0.65)
                        ax.axhline(bias, color="tab:red", label=f"mean difference {bias:.2f} m")
                        if len(difference) > 1:
                            ax.axhline(bias + 1.96 * spread, color="tab:gray", linestyle="--", label="±1.96 SD")
                            ax.axhline(bias - 1.96 * spread, color="tab:gray", linestyle="--")
                        ax.axhline(0, color="black", linewidth=0.8)
                        ax.set_xlabel("Mean of paired crown median predictions (m)")
                        ax.set_ylabel("Difference in crown median prediction (m)")
                        ax.set_title(f"Prediction agreement: {pair_name} (n={len(complete)} crowns)")
                        ax.legend(frameon=False)
                        fig.tight_layout()
                        slug = re.sub(r"[^A-Za-z0-9]+", "_", str(pair_name)).strip("_").lower()
                        ba_name = f"bland_altman_{slug}.png"
                        fig.savefig(output_dir / ba_name, dpi=300)
                        plt.close(fig)
                        index.append(_index_row(ba_name, "Bland–Altman agreement plot for crown median predictions",
                            str(pairs_path), len(complete), "Mean paired difference with ±1.96 SD where n≥2",
                            "Agreement only, not accuracy. Limits assume an interpretable paired distribution; crown polygons are not reference heights."))
        controls = table[(table.get("layer_kind", pd.Series(index=table.index, dtype=str)) == "control")
                         & table["median_m"].notna()]
        if not controls.empty and "zone" in controls:
            fig, ax = plt.subplots(figsize=(7, 5))
            vals, labels = [], []
            controls = controls[controls["zone"].isin(["zone1", "zone2"])]
            if "exclusion_reason" in controls:
                controls = controls[controls["exclusion_reason"].astype("string").fillna("") == ""]
            if "coverage_status" in controls:
                controls = controls[controls["coverage_status"].isin(["verified_present", "verified_complete", "complete"])]
            for (prediction, zone), group in controls.groupby(["prediction_id", "zone"], sort=True):
                values = group["median_m"].dropna().to_numpy()
                if values.size:
                    vals.append(values); labels.append(f"{prediction} / {zone} (n={values.size})")
            if vals:
                ax.boxplot(vals, tick_labels=labels, showfliers=False)
                ax.set_ylabel("Median predicted canopy height (m)")
                ax.set_title("Control strata predictions")
                fig.tight_layout()
                name = "control_zone_prediction_distributions.png"
                fig.savefig(output_dir / name, dpi=300)
                plt.close(fig)
                index.append(_index_row(name, "Summarize available control-zone predictions", str(stats_path),
                    sum(len(v) for v in vals), "Prediction × zone boxplots; counts are plotted rows",
                    "Zone 1 is a false-positive-style control only if independently confirmed as a true negative; Zone 2 is an edge/spillover stratum."))
    with (output_dir / "figure_index.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["filename", "purpose", "input_tables", "sample_count", "method", "limitations"])
        writer.writeheader(); writer.writerows(index)
    methods = ["# Role 3 figure methods and limitations", "",
        "Figures are generated only from Script 08 CSV outputs. An empty or missing table does not produce a placeholder figure.",
        f"Input table: `{stats_path}`. " + ("No Script 08 table was available; all data-dependent figures were skipped." if not stats_path.is_file() else f"Loaded {len(table)} rows."),
        "Prediction differences and Bland–Altman limits describe model-output agreement over the same sampling geometries. They do not measure absolute accuracy because no independent reference heights are used.",
        "Control-zone figures require verified vegetation coverage metadata. Zone 2 represents potential canopy spillover/edge context and is not pure negative ground truth.",
        "Sample counts refer to available features or paired crowns after upstream exclusions; see the Script 08 tables for exclusions and valid-pixel fractions.",
        "No Carol crown figure is produced without a separate Carol crown layer. East figures remain provisional until registration and mask-grid questions are resolved.", ""]
    (output_dir / "scientific_methods_and_limitations.md").write_text("\n".join(methods), encoding="utf-8")
    return index


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    with args.config.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    output_dir = args.output_dir or (ROOT / config.get("paths", {}).get("figures", "figures") / Path("role3"))
    index = generate(args.input_dir, output_dir)
    LOG.info("Created %d figures; index: %s", len(index), output_dir / "figure_index.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
