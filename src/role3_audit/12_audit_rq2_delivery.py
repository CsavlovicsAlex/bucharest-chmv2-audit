"""Validate an RQ2 delivery and summarize crown sensitivity on original grids.

Real-data outputs remain local. No source raster is rewritten or resampled.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
from pathlib import Path
from typing import Any

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import yaml

ROOT = Path(__file__).resolve().parents[2]
MODEL = "facebook/dinov3-vitl16-chmv2-dpt-head"
LOG = logging.getLogger("rq2_delivery")


def scoring_module():
    """Reuse Script 08's validation, zonal statistics and pairing implementation."""
    spec = importlib.util.spec_from_file_location("rq2_score", Path(__file__).with_name("08_score_crowns_and_controls.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fingerprint(path: Path) -> str:
    """SHA-256 of actual delivery bytes for provenance."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_prediction(path: Path, image_dir: Path, *, max_height_m: float = 96) -> dict[str, Any]:
    """Audit metadata, blocks, exact source grid and RGB support without edits.

    Whole-cutout quantiles are exact; block reads are retained as valid-value
    arrays (at most the supplied cutouts, not East full-scene imagery). Masked
    values and negative predictions are never clamped. The explicit 96 m bound
    is the reported model depth maximum, not a YAML control FPR threshold.
    """
    failures: list[str] = []
    with rasterio.open(path) as ds:
        tags = ds.tags()
        wri = path.name.startswith("static_wri_")
        source = tags.get("source_file")
        if wri:
            source = path.name.removeprefix("static_wri_chmv2_on_")
        if source and (Path(source).name != source or "\\" in source):
            raise ValueError(f"Source identity must be a filename: {source}")
        image = image_dir / source if source else None
        grid_matches = None
        image_metadata = None
        if image and image.is_file():
            with rasterio.open(image) as im:
                grid_matches = (ds.crs == im.crs and ds.transform == im.transform and ds.shape == im.shape)
                image_metadata = {"path": str(image.resolve()), "shape": list(im.shape),
                    "transform": list(im.transform), "crs": str(im.crs), "dtypes": im.dtypes,
                    "descriptions": im.descriptions, "tags": im.tags()}
        if grid_matches is not True:
            failures.append("corresponding_imagery_missing" if grid_matches is None else "imagery_grid_mismatch")
        checks = {"one_band": ds.count == 1, "float32": ds.dtypes == ("float32",),
            "crs": ds.crs == rasterio.crs.CRS.from_epsg(32635), "nodata": ds.nodata == -9999,
            "description": ds.descriptions[0] == "canopy_height_m",
            "metres": tags.get("units", "").casefold() in {"m", "metres", "meters", "metre", "meter"}}
        failures.extend(k for k, good in checks.items() if not good)
        if not wri:
            for key, value in {"model": MODEL, "chip_size_px": "512", "chip_overlap": "0.5", "blend_window": "hann"}.items():
                if tags.get(key) != value:
                    failures.append(f"provenance_{key}")
        nonfinite = nodata_count = masked_other = rgb_disagreement = 0
        below_zero = above_max = valid_count = 0
        values: list[np.ndarray] = []
        row_count = np.zeros(ds.height, dtype=np.int64)
        col_count = np.zeros(ds.width, dtype=np.int64)
        row_sum = np.zeros(ds.height, dtype=np.float64)
        col_sum = np.zeros(ds.width, dtype=np.float64)
        with rasterio.open(image) if grid_matches else _NullImage() as im:
            for _, window in ds.block_windows(1):
                block = ds.read(1, window=window, masked=False)
                mask = ds.read_masks(1, window=window) > 0
                finite = np.isfinite(block)
                nonfinite += int((~finite).sum())
                nodata_count += int((block == -9999).sum())
                masked_other += int((~mask & (block != -9999)).sum())
                valid = finite & mask & (block != -9999)
                v = block[valid]
                valid_count += v.size
                below_zero += int((v < 0).sum()); above_max += int((v > max_height_m).sum())
                values.append(v)
                if im is not None and not wri:
                    rgb = im.read([1, 2, 3], window=window, masked=True)
                    rgb_valid = (~np.ma.getmaskarray(rgb)).all(axis=0) & np.isfinite(rgb.data).all(axis=0)
                    rgb_disagreement += int((rgb_valid != valid).sum())
                row0, col0 = int(window.row_off), int(window.col_off)
                row1, col1 = row0 + block.shape[0], col0 + block.shape[1]
                row_count[row0:row1] += valid.sum(axis=1)
                col_count[col0:col1] += valid.sum(axis=0)
                clean = np.where(valid, block, 0).astype(np.float64)
                row_sum[row0:row1] += clean.sum(axis=1)
                col_sum[col0:col1] += clean.sum(axis=0)
        v = np.concatenate(values)
        if nonfinite: failures.append("nonfinite_pixels")
        if not valid_count: failures.append("all_nodata")
        if below_zero or above_max: failures.append("outside_explicit_model_range")
        if rgb_disagreement: failures.append("rgb_prediction_support_disagreement")
        n = ds.width * ds.height
        summary = {"valid_pixel_count": int(valid_count), "valid_fraction": valid_count / n,
            "nodata_count": nodata_count, "nodata_fraction": nodata_count / n,
            "nonfinite_count": nonfinite, "other_masked_count": masked_other,
            "rgb_support_disagreement_pixels": rgb_disagreement, "negative_valid_count": below_zero,
            "above_model_max_count": above_max, "min_m": float(v.min()) if v.size else None,
            "max_m": float(v.max()) if v.size else None, "mean_m": float(v.mean(dtype=np.float64)) if v.size else None,
            "median_m": float(np.median(v)) if v.size else None, "p95_m": float(np.percentile(v, 95)) if v.size else None}
        profiles = []
        for axis, counts, sums in (("row", row_count, row_sum), ("column", col_count, col_sum)):
            for i, (count, total) in enumerate(zip(counts, sums)):
                profiles.append({"axis": axis, "pixel_index": i, "valid_count": int(count),
                    "mean_m": float(total / count) if count else None})
        return {"file": path.name, "sha256": fingerprint(path), "category": "separate Meta/WRI product" if wri else "real CHMv2 inference",
            "status": "pass" if not failures else "requires_upstream_review", "failures": failures,
            "source_file": source, "grid_matches_imagery": grid_matches, "shape": list(ds.shape),
            "transform": list(ds.transform), "crs": str(ds.crs), "dtype": ds.dtypes, "count": ds.count,
            "nodata": ds.nodata, "description": ds.descriptions, "tags": tags,
            "image_metadata": image_metadata, "whole_cutout": summary, "profiles": profiles}


class _NullImage:
    """Context for predictions whose source imagery cannot be matched."""
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False


def paired_summary(pairs: list[dict], total_crowns: int) -> dict:
    """Equal-weight crown summaries; B minus A sign, no pixel pseudoreplication."""
    if not pairs:
        return {"paired_crowns": 0, "total_crowns": total_crowns}
    a = np.array([r["median_height_a_m"] for r in pairs], dtype=float)
    b = np.array([r["median_height_b_m"] for r in pairs], dtype=float)
    diff = b - a
    def distribution(x):
        return {"mean": float(x.mean()), "median": float(np.median(x)),
                **{f"q{p:02d}": float(np.percentile(x, p)) for p in (5, 25, 75, 95)}}
    complete = [r for r in pairs if r["valid_pixel_fraction_a"] == 1 and r["valid_pixel_fraction_b"] == 1]
    return {"paired_crowns": len(pairs), "total_crowns": total_crowns,
        "paired_percent": 100 * len(pairs) / total_crowns,
        "complete_support_pairs": len(complete), "complete_support_percent": 100 * len(complete) / total_crowns,
        "native_crown_medians_m": distribution(a), "resampled_crown_medians_m": distribution(b),
        "signed_change_resampled_minus_native_m": distribution(diff),
        "absolute_difference_m": distribution(np.abs(diff)),
        "decreased_count": int((diff < 0).sum()), "increased_count": int((diff > 0).sum()),
        "unchanged_count": int((diff == 0).sum()),
        "interpretation": "resolution/input-representation sensitivity of predictions; no independent height accuracy evidence"}


def plot_pairs(table: pd.DataFrame, output: Path, *, label: str, comparison: str) -> None:
    """Plot only scored crown rows; explicit acquisition, sample size and units."""
    n = len(table)
    a = table["median_height_a_m"].to_numpy()
    b = table["median_height_b_m"].to_numpy()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    axes[0].scatter(a, b, s=8, alpha=.5)
    lim = max(a.max(), b.max()); axes[0].plot([0, lim], [0, lim], color="gray")
    axes[0].set(xlabel="Native crown median prediction (m)", ylabel="Resampled crown median prediction (m)")
    axes[1].hist(b - a, bins=35); axes[1].axvline(0, color="gray")
    axes[1].set(xlabel="Resampled minus native crown median (m)", ylabel="Crowns")
    axes[2].scatter((a + b) / 2, b - a, s=8, alpha=.5)
    axes[2].axhline(float((b - a).mean()), color="tab:red", label="Mean paired change")
    axes[2].set(xlabel="Mean of paired crown medians (m)", ylabel="Resampled minus native (m)")
    axes[2].legend()
    fig.suptitle(f"CHMv2 DINOv3 ViT-L/DPT · Grozăvești · {label}\n{comparison} · n={n} paired crowns · sensitivity, not accuracy")
    fig.tight_layout(); fig.savefig(output, dpi=300); plt.close(fig)


def run(delivery: Path, images: Path, crowns_path: Path, output: Path, *, max_height_m: float = 96) -> dict:
    """Validate entire delivery, then score primary and secondary crown pairs."""
    if output.exists():
        raise FileExistsError(f"Use a new output directory: {output}")
    output.mkdir(parents=True)
    crowns = gpd.read_file(crowns_path)
    if len(crowns) != 661 or crowns.crs is None or crowns.crs.to_epsg() != 32635:
        raise ValueError("Expected 661 Grozavesti crowns in EPSG:32635")
    if "crown_id" not in crowns or crowns.crown_id.isna().any() or crowns.crown_id.duplicated().any():
        raise ValueError("Crown IDs must be present, unique and non-null")
    files = sorted(delivery.glob("*.tif"))
    if not files:
        raise FileNotFoundError(f"No prediction TIFFs: {delivery}")
    audits = []
    for path in files:
        result = validate_prediction(path, images, max_height_m=max_height_m)
        profile = pd.DataFrame(result.pop("profiles"))
        profile.to_csv(output / f"edge_profile_{path.stem}.csv", index=False)
        audits.append(result)
        LOG.info("%s: %s %s", path.name, result["status"], result["failures"])
    (output / "prediction_validation.json").write_text(json.dumps(audits, indent=2))
    pd.DataFrame([{"file": a["file"], "status": a["status"], "grid_matches_imagery": a["grid_matches_imagery"],
                   **a["whole_cutout"]} for a in audits]).to_csv(output / "whole_cutout_statistics.csv", index=False)
    scoring = scoring_module()
    manifest = {"model": MODEL, "delivery": str(delivery.resolve()), "crowns": str(crowns_path.resolve()),
        "crowns_sha256": fingerprint(crowns_path), "total_crowns": len(crowns),
        "max_height_m": max_height_m, "max_height_source": "explicit reported model depth bound; shared YAML has no prediction height maximum",
        "method": "Script 08 pixel-centre zonal summaries on each original raster grid; no prediction resampling; equal-weight paired crowns",
        "upper_quantile": "P95 descriptive only where valid_pixel_count >=20; maxima are not primary endpoints",
        "area_support": "valid sampled pixel area and valid/total crown-centre-pixel fraction; not exact fractional polygon coverage",
        "warnings": ["Raw Pléiades source dtype/range/clipping provenance unresolved", "Independent SPOT source-band ordering unresolved",
                     "Carol Pléiades/SPOT scene angle/sun records unavailable; no values invented",
                     "RTX 3060 Ti is reported by Role 2; logs establish bfloat16 but do not independently record GPU identity"],
        "comparisons": {}, "logs": []}
    for log in sorted((delivery / "logs").glob("*.log")):
        content = log.read_text()
        manifest["logs"].append({"file": log.name, "sha256": fingerprint(log), "records_bfloat16": "torch.bfloat16" in content,
            "records_model": MODEL in content})
    by_name = {a["file"]: a for a in audits}
    for sensor, native, date, secondary in (("pleiades", "0p30m", "20230802", False), ("spot7", "1p50m", "20210820", True)):
        names = [f"{sensor}_groz_{date}_{gsd}_chmv2.tif" for gsd in (native, "0p60m")]
        if any(name not in by_name or by_name[name]["status"] != "pass" for name in names):
            manifest["comparisons"][sensor] = {"status": "blocked: prediction validation failed"}
            continue
        scoring.main(["--crowns", str(crowns_path), "--predictions", *[str(delivery / name) for name in names],
                      "--output-dir", str(output / sensor)])
        table_path = output / sensor / "all_feature_statistics.csv"
        stats = pd.read_csv(table_path)
        # Additional derived support columns preserve all original Script 08 statistics.
        stats["valid_sampled_area_m2"] = stats.valid_pixel_count * pd.to_numeric(stats.resolution_m) ** 2
        stats["p95_sufficient_pixels"] = stats.valid_pixel_count >= 20
        stats["p95_m_min20pixels"] = stats.p95_m.where(stats.p95_sufficient_pixels)
        stats.to_csv(output / sensor / "crown_support_and_quantiles.csv", index=False)
        pairs_path = output / sensor / "paired_crown_disagreement.csv"
        pair_table = pd.read_csv(pairs_path)
        pair_table["absolute_median_difference_m"] = pair_table.median_height_difference_b_minus_a_m.abs()
        pair_table.to_csv(output / sensor / "paired_crown_sensitivity.csv", index=False)
        summary = paired_summary(pair_table.to_dict("records"), len(crowns))
        summary.update(status="real prediction evidence; upstream imagery provenance unresolved",
            secondary=secondary, sign="0.60 m minus native", sensor=sensor, acquisition_date=date,
            description="upsampled input representation; no added detail" if secondary else "same-acquisition resolution degradation 0.30 to 0.60 m")
        manifest["comparisons"][sensor] = summary
        if len(pair_table):
            plot_pairs(pd.read_csv(output / sensor / "paired_crown_sensitivity.csv"), output / f"{sensor}_crown_sensitivity.png",
                label=f"{sensor} {date[:4]}-{date[4:6]}-{date[6:]}", comparison=summary["description"])
    k_names = [f"kompsat_carol_20210825_{gsd}_chmv2.tif" for gsd in ("0p55m", "0p60m")]
    if all(name in by_name for name in k_names):
        stretches = [json.loads(by_name[name]["tags"].get("stretch", "{}")) for name in k_names]
        manifest["kompsat_stretch"] = {"parameters": stretches, "identical": stretches[0] == stretches[1],
            "interpretation": "small GSD sanity check confounded by independently calculated stretches; native source grid cannot be validated locally"}
    (output / "rq2_summary.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/paths_and_constants.yaml")
    parser.add_argument("--delivery-dir", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path)
    parser.add_argument("--crowns", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-height-m", type=float, default=96, help="explicit reported model bound, never a clamp")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = yaml.safe_load(args.config.read_text())
    run(args.delivery_dir, args.image_dir or ROOT / config["paths"]["processed"],
        args.crowns or ROOT / config["paths"]["vectors"] / "grozavesti_crowns.geojson", args.output_dir,
        max_height_m=args.max_height_m)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
