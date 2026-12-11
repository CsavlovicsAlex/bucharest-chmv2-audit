"""Synthetic checks for publication adapters; no project observations embedded."""
import importlib.util
import json
from pathlib import Path
import pytest

BASE = Path(__file__).resolve().parents[1] / "publication"

def load(name):
    spec = importlib.util.spec_from_file_location(name, BASE / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def test_patch_input(tmp_path):
    module = load("digitize_rq3_road_interiors")
    path = tmp_path / "synthetic.json"
    path.write_text(json.dumps([["synthetic", [0, 0, 1, 2], "synthetic test"]]))
    assert module.load_patches(path) == [("synthetic", (0, 0, 1, 2), "synthetic test")]
    for rows in [[], [["test", [0, 0, 0, 2], ""]], [["test", [0, 0, 1, 2], ""]] * 2]:
        path.write_text(json.dumps(rows))
        with pytest.raises(ValueError):
            module.load_patches(path)

def test_regression_reads_arrays():
    import numpy as np
    module = load("analyze_existing")
    slope, intercept, r2 = module.fit(np.array([1., 2., 3.]), np.array([3., 5., 7.]))
    assert (slope, intercept, r2) == (2., 1., 1.)
