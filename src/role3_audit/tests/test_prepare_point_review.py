"""Review chips must preserve pixel coordinates and require valid labelled RGB."""
import importlib.util
import csv
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

spec = importlib.util.spec_from_file_location("point_review", Path(__file__).parents[1] / "prepare_point_review.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def raster(path, descriptions=("red", "green", "blue"), zero=False):
    with rasterio.open(path, "w", driver="GTiff", width=40, height=40, count=3,
                       dtype="uint16", crs="EPSG:32635", transform=from_origin(100, 200, .6, .6), nodata=0) as ds:
        a = np.zeros((40, 40), dtype="uint16") if zero else np.arange(1, 1601, dtype="uint16").reshape(40, 40)
        ds.write(np.stack([a, a, a])); ds.descriptions = descriptions


def test_chip_pixel_centre_origin_and_validity(tmp_path):
    p = tmp_path / "rgb.tif"; raster(p)
    with rasterio.open(p) as ds:
        chip = mod.make_chip(ds, 20, 20, 16)
        assert (chip["col0"], chip["row0"], chip["size"]) == (12, 12, 16)
        assert chip["valid_fraction"] == 1
        assert chip["url"].startswith("data:image/png;base64,")
        with pytest.raises(ValueError, match="boundary"):
            mod.make_chip(ds, 0, 0, 16)


def test_missing_band_labels_and_nodata_rejected(tmp_path):
    p = tmp_path / "wrong.tif"; raster(p, ("blue", "green", "red"))
    with rasterio.open(p) as ds:
        with pytest.raises(ValueError, match="descriptions"):
            mod.make_chip(ds, 20, 20, 16)
    p = tmp_path / "empty.tif"; raster(p, zero=True)
    with rasterio.open(p) as ds:
        with pytest.raises(ValueError, match="All-NoData"):
            mod.make_chip(ds, 20, 20, 16)


def test_ground_only_packet_has_separate_exports_and_no_automatic_acceptance(tmp_path, monkeypatch):
    image = tmp_path / "rgb.tif"; raster(image)
    candidates = tmp_path / "candidates.csv"
    row = dict(point_id="GC01", feature_class="ground", reference_col=20, reference_row=20,
               comparison_col=20, comparison_row=20, object_id="curb", notes="Ground only", target_radius_px=5)
    def write():
        with candidates.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row)); writer.writeheader(); writer.writerow(row)
    write()
    out = tmp_path / "review"
    monkeypatch.setattr(sys, "argv", ["review", "--reference-image", str(image), "--comparison-image", str(image),
        "--candidates", str(candidates), "--output-dir", str(out), "--chip-size", "16", "--ground-only", "--export-prefix", "ground_"])
    assert mod.main() == 0
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["ground_only"] is True
    assert manifest["export_prefix"] == "ground_"
    assert manifest["accepted_observations"] == 0
    html = (out / "review.html").read_text()
    assert '"groundOnly": true' in html and '"target_radius_px": "5"' in html
    row["feature_class"] = "elevated"; write()
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--overwrite"])
    with pytest.raises(ValueError, match="Ground-only"):
        mod.main()
