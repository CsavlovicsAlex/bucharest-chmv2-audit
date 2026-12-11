"""Preflight controlled Pléiades scale comparison; never infer detail from upsampling."""
from __future__ import annotations
import argparse
import importlib.util
import json
import logging
from pathlib import Path
import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import geometry_mask
from rasterio.windows import from_bounds
import yaml

ROOT = Path(__file__).resolve().parents[2]
LOG = logging.getLogger("resolution_audit")
PRIMARY = {"sensor": "pleiades", "scene_id": "pleiades_groz_20230802", "date": "2023-08-02",
           "area": "Grozavesti", "native_gsd_m": 0.30, "coarse_gsd_m": 0.60,
           "held_constant": ["sensor", "acquisition", "area", "crown geometries"],
           "changes": "input spatial sampling; Role 1 single-pass cubic warp products",
           "limitation": "Role 1 native and coarse products are separately warped from the source; processing equivalence needs provenance review."}


def inspect_image(path: Path, *, require_project_crs: bool = True) -> dict:
    """Block-scan per-band valid DN distributions and 255 saturation, preserving zeros."""
    with rasterio.open(path) as ds:
        if ds.count < 3 or (require_project_crs and (ds.crs is None or ds.crs.to_epsg() != 32635)):
            raise ValueError(f"Imagery must have RGB bands and EPSG:32635: {path}")
        bands = []
        for band in range(1, ds.count + 1):
            count = at255 = 0; low = float("inf"); high = float("-inf"); histogram = np.zeros(256, dtype=np.int64)
            for _, window in ds.block_windows(band):
                values = ds.read(band, window=window, masked=True).compressed()
                if not np.isfinite(values).all():
                    raise ValueError(f"Nonfinite image pixels: {path}, band {band}")
                if values.size:
                    count += values.size; at255 += int((values == 255).sum())
                    low = min(low, float(values.min())); high = max(high, float(values.max()))
                    if ds.dtypes[band - 1] == "uint8":
                        histogram += np.bincount(values, minlength=256)
            bands.append({"band": band, "dtype": ds.dtypes[band - 1], "valid_pixels": int(count),
                "min": low if count else None, "max": high if count else None,
                "percent_at_255": 100 * at255 / count if count else None,
                "uint8_histogram": histogram.tolist() if ds.dtypes[band - 1] == "uint8" else None})
        return {"path": str(path.resolve()), "crs": str(ds.crs), "resolution": list(ds.res),
                "width": ds.width, "height": ds.height, "transform": list(ds.transform),
                "nodata": ds.nodata, "descriptions": list(ds.descriptions), "tags": ds.tags(), "bands": bands}


def crown_support(image: Path, crowns: gpd.GeoDataFrame) -> list[dict]:
    """Count RGB-supported crown-centre pixels on each product's own grid."""
    rows = []
    with rasterio.open(image) as ds:
        if crowns.crs != ds.crs:
            raise ValueError("Crown/image CRS mismatch; explicit upstream interface review required")
        for _, crown in crowns.iterrows():
            geom = crown.geometry
            if geom is None or geom.is_empty or not geom.is_valid or geom.geom_type not in {"Polygon", "MultiPolygon"}:
                raise ValueError("Crown geometry invalid or nonpolygonal")
            window = from_bounds(*geom.bounds, ds.transform).round_offsets().round_lengths()
            # Expand by one pixel to retain edge pixel centres; boundless reads preserve outside support.
            from rasterio.windows import Window
            window = Window(window.col_off - 1, window.row_off - 1, window.width + 2, window.height + 2)
            data = ds.read([1, 2, 3], window=window, boundless=True, masked=True)
            inside = geometry_mask([geom.__geo_interface__], out_shape=data.shape[1:],
                                   transform=ds.window_transform(window), invert=True)
            valid = inside & (~np.ma.getmaskarray(data)).all(axis=0) & np.isfinite(data.data).all(axis=0)
            total = int(inside.sum()); count = int(valid.sum())
            rows.append({"crown_id": str(crown["crown_id"]), "total_pixels": total,
                         "valid_rgb_pixels": count, "valid_fraction": count / total if total else 0})
    return rows


def validate_pair(native: dict, coarse: dict) -> list[str]:
    """Only the same Pléiades acquisition and the stated grid scales qualify."""
    failures = []
    for product, gsd in ((native, 0.30), (coarse, 0.60)):
        if not np.allclose(product["resolution"], [gsd, gsd], rtol=0, atol=1e-8):
            failures.append(f"Expected {gsd} m grid")
        for key in ("sensor", "scene_id", "date"):
            if product["tags"].get(key) != PRIMARY[key]:
                failures.append(f"Product {key} does not establish controlled acquisition")
        if any(b["valid_pixels"] == 0 for b in product["bands"][:3]):
            failures.append("Product has empty RGB band")
    return failures


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/paths_and_constants.yaml")
    parser.add_argument("--native", type=Path); parser.add_argument("--coarse", type=Path)
    parser.add_argument("--crowns", type=Path, required=True)
    parser.add_argument("--source-pleiades", type=Path, help="raw RGB source for dtype and DN comparison")
    parser.add_argument("--spot-native", type=Path)
    parser.add_argument("--predictions", type=Path, nargs=2, help="native then coarse; each must match its imagery grid")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv); config = yaml.safe_load(args.config.read_text())
    processed = ROOT / config["paths"]["processed"]
    native = args.native or processed / "pleiades_groz_20230802_0p30m.tif"
    coarse = args.coarse or processed / "pleiades_groz_20230802_0p60m.tif"
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError("Output directory nonempty; pass --overwrite")
    crowns = gpd.read_file(args.crowns)
    if crowns.empty or "crown_id" not in crowns or crowns.crown_id.isna().any() or crowns.crown_id.duplicated().any():
        raise ValueError("Nonempty crowns with unique non-null crown_id required")
    products = [inspect_image(p) for p in (native, coarse)]
    failures = validate_pair(*products)
    if len(crowns) != 661:
        failures.append(f"Expected 661 Grozavesti crowns, got {len(crowns)}")
    source = inspect_image(args.source_pleiades, require_project_crs=False) if args.source_pleiades else None
    warnings = []
    if source is None:
        warnings.append("Role 1: raw Pléiades RGB unavailable; original Byte representation/clipping unresolved")
    elif any(b["dtype"] != "uint8" for b in source["bands"][:3]):
        warnings.append("Role 1: non-Byte raw Pléiades source; uint8 clipping requires radiometric review")
    support = {p.stem: crown_support(p, crowns) for p in (native, coarse)}
    valid_ids = set.intersection(*[{r["crown_id"] for r in rows if r["valid_fraction"] == 1 and r["total_pixels"] > 0}
                                   for rows in support.values()])
    if not valid_ids:
        failures.append("No crowns have complete RGB support in both primary conditions")
    prediction_status = "blocked: no predictions supplied"
    prediction_rows = []
    if args.predictions:
        if args.predictions[0].stem == args.predictions[1].stem:
            raise ValueError("Native and coarse predictions require distinct identities")
        spec = importlib.util.spec_from_file_location("resolution_scoring", Path(__file__).with_name("08_score_crowns_and_controls.py"))
        scoring = importlib.util.module_from_spec(spec); spec.loader.exec_module(scoring)
        for image, prediction in zip((native, coarse), args.predictions):
            with rasterio.open(image) as im, rasterio.open(prediction) as pred:
                if (im.crs, im.transform, im.width, im.height) != (pred.crs, pred.transform, pred.width, pred.height):
                    raise ValueError(f"Prediction grid mismatch: {prediction}")
            # Validate prediction contract through Script 08, even when scientific preflight blocks interpretation.
            prediction_rows.extend(scoring.score_layer(args.crowns, prediction, id_field="crown_id",
                output_path=args.output_dir / f"validation_{prediction.stem}.csv", expected_crs=config["crs"]))
        prediction_status = "validated; upstream imagery provenance warning" if failures or warnings else "validated"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {"category": "real imagery preflight; prediction-based result unavailable" if prediction_status.startswith("blocked") or failures else "validated prediction comparison",
        "primary_comparison": PRIMARY, "products": products, "raw_source": source,
        "crowns_path": str(args.crowns.resolve()), "crown_count": len(crowns), "support": support,
        "complete_rgb_support_in_both": len(valid_ids), "preflight_failures": failures,
        "preflight_warnings": warnings,
        "prediction_status": prediction_status,
        "spot7": {"status": "band order unverified upstream; exported labels alone are not independent evidence",
                  "product": inspect_image(args.spot_native) if args.spot_native else None,
                  "interpretation": "1.50 to 0.60 m is upsampling, not added detail; sensor/date confounded"},
        "other_comparisons": "East 0.55/0.60 minor scale change; do not mix dates. Carol has no crowns. WRI baseline is independent imagery/dates."}
    if prediction_rows and not failures:
        eligible = [r for r in prediction_rows if str(r["feature_id"]) in valid_ids and not r["exclusion_reason"] and r["valid_pixel_fraction"] == 1]
        scoring._write_csv(args.output_dir / "paired_resolution_disagreement.csv", scoring.paired_crowns(eligible))
    (args.output_dir / "resolution_preflight.json").write_text(json.dumps(report, indent=2))
    LOG.warning("Prediction status: %s; preflight blockers: %s", prediction_status, failures)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
