"""Synthetic tests for figure generation; no Bucharest outputs are fabricated."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd
SCRIPT = Path(__file__).resolve().parents[1] / "09_generate_paper_figures.py"
spec = importlib.util.spec_from_file_location("figures_role3", SCRIPT)
figures = importlib.util.module_from_spec(spec); sys.modules[spec.name] = figures; spec.loader.exec_module(figures)


def test_empty_table_creates_index_and_no_fake_figure(tmp_path):
    source = tmp_path / "in"; output = tmp_path / "out"; source.mkdir()
    pd.DataFrame(columns=["feature_id", "prediction_id", "layer_kind", "median_m", "exclusion_reason"]).to_csv(
        source / "all_feature_statistics.csv", index=False)
    assert figures.generate(source, output) == []
    assert list(output.glob("*.png")) == []
    assert (output / "figure_index.csv").is_file()
    assert (output / "scientific_methods_and_limitations.md").is_file()


def test_missing_input_fails_clearly(tmp_path):
    output = tmp_path / "figs"
    assert figures.generate(tmp_path, output) == []
    assert list(output.glob("*.png")) == []
    assert "No Script 08 table was available" in (output / "scientific_methods_and_limitations.md").read_text()


def test_agreement_figures_show_pair_count_and_are_labelled_not_accuracy(tmp_path):
    source = tmp_path / "tables"; output = tmp_path / "figs"; source.mkdir()
    pd.DataFrame([
        {"feature_id": 1, "prediction_id": "a", "layer_kind": "crown", "median_m": 5.0, "exclusion_reason": ""},
        {"feature_id": 1, "prediction_id": "b", "layer_kind": "crown", "median_m": 6.0, "exclusion_reason": ""},
        {"feature_id": 2, "prediction_id": "a", "layer_kind": "crown", "median_m": 7.0, "exclusion_reason": ""},
        {"feature_id": 2, "prediction_id": "b", "layer_kind": "crown", "median_m": 8.0, "exclusion_reason": ""},
    ]).to_csv(source / "all_feature_statistics.csv", index=False)
    pd.DataFrame([
        {"crown_id": 1, "prediction_a": "a", "prediction_b": "b", "pair_mean_m": 5.5,
         "median_height_difference_b_minus_a_m": 1.0},
        {"crown_id": 2, "prediction_a": "a", "prediction_b": "b", "pair_mean_m": 7.5,
         "median_height_difference_b_minus_a_m": 1.0},
    ]).to_csv(source / "paired_crown_disagreement.csv", index=False)
    index = figures.generate(source, output)
    assert any(row["filename"].startswith("bland_altman_") and row["sample_count"] == 2 for row in index)
    assert "do not measure absolute accuracy" in (output / "scientific_methods_and_limitations.md").read_text()
