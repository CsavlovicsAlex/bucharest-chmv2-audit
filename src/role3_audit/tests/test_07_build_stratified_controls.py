"""Synthetic unit tests for Script 07 geometry behavior, not study findings."""
from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml
from shapely.geometry import GeometryCollection, LineString, MultiPolygon, Polygon, box

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "07_build_stratified_controls.py"
SPEC = importlib.util.spec_from_file_location("stratified_controls", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
controls = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = controls
SPEC.loader.exec_module(controls)


class StratifiedControlGeometryTests(unittest.TestCase):
    """Exercise deterministic geometry boundaries with synthetic fixtures."""

    def setUp(self) -> None:
        self.vegetation = [box(0, 0, 1, 1)]
        self.analysis_crs = controls.load_config()["crs"]
        self.coverage = box(-1000, -1000, 1000, 1000)

    def classify_at_gap(self, gap: float) -> controls.ClassifiedGeometry:
        # The right edge of this synthetic building is exactly `gap` from vegetation.
        building = controls.SourceGeometry("building-A", "building", box(1 + gap, 0, 2 + gap, 1))
        return controls.classify_built_up(
            [building],
            self.vegetation,
            controls.load_config()["controls"]["vegetation_buffer_m"],
            coverage_status=controls.VegetationCoverageStatus.VERIFIED_PRESENT,
            analysis_crs=self.analysis_crs, geometry_crs=self.analysis_crs,
            coverage_geometry=self.coverage,
        )[0]

    def test_distance_below_15m_is_zone_2(self) -> None:
        result = self.classify_at_gap(14.5)
        self.assertAlmostEqual(result.distance_m, 14.5)
        self.assertEqual(result.zone, controls.ControlZone.ZONE_2)

    def test_exactly_15m_is_zone_2(self) -> None:
        result = self.classify_at_gap(15.0)
        self.assertEqual(result.distance_m, 15.0)
        self.assertEqual(result.zone, controls.ControlZone.ZONE_2)

    def test_above_15m_is_zone_1(self) -> None:
        result = self.classify_at_gap(15.01)
        self.assertAlmostEqual(result.distance_m, 15.01)
        self.assertEqual(result.zone, controls.ControlZone.ZONE_1)

    def test_building_vegetation_overlap_has_zero_distance_and_keeps_identity(self) -> None:
        building = controls.SourceGeometry("bldg-7", "building", box(0.5, 0.5, 2, 2))
        result = controls.classify_built_up(
            [building], self.vegetation, 15.0,
            coverage_status=controls.VegetationCoverageStatus.VERIFIED_PRESENT,
            analysis_crs=self.analysis_crs, geometry_crs=self.analysis_crs,
            coverage_geometry=self.coverage,
        )[0]
        self.assertEqual(result.distance_m, 0.0)
        self.assertEqual(result.zone, controls.ControlZone.ZONE_2)
        self.assertEqual((result.source_id, result.source_type), ("bldg-7", "building"))

    def test_invalid_is_repaired_and_empty_is_discarded(self) -> None:
        bowtie = Polygon([(0, 0), (2, 2), (0, 2), (2, 0), (0, 0)])
        records = [
            controls.SourceGeometry("bad", "building", bowtie),
            controls.SourceGeometry("empty", "road", GeometryCollection()),
        ]
        repaired, report = controls.repair_geometries(records)
        self.assertEqual(report.input_count, 2)
        self.assertEqual(report.repaired_count, 1)
        self.assertEqual(report.discarded_count, 1)
        self.assertEqual(len(report.repair_outcomes), 1)
        self.assertEqual(report.repair_outcomes[0].input_type, "Polygon")
        self.assertEqual(report.repair_outcomes[0].output_type, "MultiPolygon")
        self.assertEqual(len(repaired), 1)
        self.assertTrue(repaired[0].geometry.is_valid)
        self.assertEqual(repaired[0].source_id, "bad")

    def test_missing_vegetation_coverage_is_unknown_not_zone_1(self) -> None:
        building = controls.SourceGeometry("building-A", "building", box(100, 100, 101, 101))
        for vegetation in (None, []):
            result = controls.classify_built_up([building], vegetation, 15.0,
                analysis_crs=self.analysis_crs, geometry_crs=self.analysis_crs)[0]
            self.assertIsNone(result.distance_m)
            self.assertEqual(result.zone, controls.ControlZone.UNKNOWN)
            self.assertEqual(result.coverage_status, controls.VegetationCoverageStatus.UNVERIFIED)

    def test_unverified_partial_vegetation_never_produces_zone_1(self) -> None:
        building = controls.SourceGeometry("far", "building", box(100, 100, 101, 101))
        result = controls.classify_built_up([building], self.vegetation, 15.0,
            analysis_crs=self.analysis_crs, geometry_crs=self.analysis_crs)[0]
        self.assertGreater(result.distance_m, 15.0)
        self.assertEqual(result.zone, controls.ControlZone.UNKNOWN)

    def test_confirmed_absence_is_distinct_from_missing_coverage(self) -> None:
        building = controls.SourceGeometry("building-A", "building", box(100, 100, 101, 101))
        result = controls.classify_built_up(
            [building], [], 15.0,
            coverage_status=controls.VegetationCoverageStatus.CONFIRMED_ABSENT,
        )[0]
        self.assertEqual(result.zone, controls.ControlZone.UNKNOWN)
        self.assertEqual(result.coverage_status, controls.VegetationCoverageStatus.CONFIRMED_ABSENT)

    def test_non_finite_and_negative_buffer_values_are_rejected(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf"), -0.1):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "finite and non-negative"):
                controls.validate_buffer_distance(value)

    def test_config_rejects_non_finite_buffer_values(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as temp_dir:
                config_path = Path(temp_dir) / "config.yaml"
                config_path.write_text(
                    yaml.safe_dump({"crs": "EPSG:32635", "controls": {"vegetation_buffer_m": value}}),
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(ValueError, "finite and non-negative"):
                    controls.load_config(config_path)

    def test_non_finite_distances_are_unknown(self) -> None:
        for distance in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(distance=distance):
                self.assertEqual(controls.classify_distance(distance, 15.0), controls.ControlZone.UNKNOWN)

    def test_analysis_crs_must_be_projected_metres(self) -> None:
        parsed = controls.validate_metric_crs("EPSG:32635")
        self.assertTrue(parsed.is_projected)
        with self.assertRaisesRegex(ValueError, "is geographic"):
            controls.validate_metric_crs("EPSG:4326")
        with self.assertRaisesRegex(ValueError, "is geographic"):
            controls.distances_to_vegetation([], self.vegetation, "EPSG:4326", "EPSG:4326")

    def test_multipart_polygon_is_preserved_and_measured(self) -> None:
        multipart = MultiPolygon([box(20, 0, 21, 1), box(40, 0, 41, 1)])
        record = controls.SourceGeometry("multi", "building", multipart)
        result = controls.classify_built_up(
            [record], self.vegetation, 15.0,
            coverage_status=controls.VegetationCoverageStatus.VERIFIED_PRESENT,
            analysis_crs=self.analysis_crs, geometry_crs=self.analysis_crs,
            coverage_geometry=self.coverage,
        )[0]
        self.assertEqual(len(result.geometry.geoms), 2)
        self.assertEqual(result.distance_m, 19.0)

    def test_empty_feature_and_vegetation_inputs_are_supported(self) -> None:
        self.assertEqual(controls.classify_built_up([], self.vegetation, 15.0,
            analysis_crs=self.analysis_crs, geometry_crs=self.analysis_crs), [])
        self.assertEqual(controls.distances_to_vegetation([], [], self.analysis_crs, self.analysis_crs), [])
        building = controls.SourceGeometry("b", "building", box(1, 1, 2, 2))
        self.assertEqual(controls.distances_to_vegetation([building], [], self.analysis_crs, self.analysis_crs), [None])

    def test_collection_distance_ignores_nearby_line_remnant(self) -> None:
        mixed = GeometryCollection([box(30, 0, 31, 1), LineString([(1, 0), (1, 1)])])
        record = controls.SourceGeometry("mixed", "building", mixed)
        result = controls.classify_built_up(
            [record], self.vegetation, 15.0,
            coverage_status=controls.VegetationCoverageStatus.VERIFIED_PRESENT,
            analysis_crs=self.analysis_crs, geometry_crs=self.analysis_crs,
            coverage_geometry=self.coverage,
        )[0]
        self.assertEqual(result.distance_m, 29.0)
        self.assertEqual(result.zone, controls.ControlZone.ZONE_1)

    def test_incomplete_vegetation_coverage_remains_unknown(self) -> None:
        feature = controls.SourceGeometry("partial", "building", box(100, 0, 101, 1))
        result = controls.classify_built_up(
            [feature], self.vegetation, 15.0,
            coverage_status=controls.VegetationCoverageStatus.VERIFIED_PRESENT,
            analysis_crs=self.analysis_crs, geometry_crs=self.analysis_crs,
            coverage_geometry=box(0, 0, 105, 10),
        )[0]
        self.assertEqual(result.zone, controls.ControlZone.UNKNOWN)

    def test_valid_collection_records_excluded_component_diagnostic(self) -> None:
        mixed = GeometryCollection([box(0, 0, 1, 1), LineString([(2, 2), (3, 3)])])
        _, report = controls.repair_geometries([controls.SourceGeometry("valid", "building", mixed)])
        self.assertEqual(report.repair_outcomes[0].excluded_component_types, ("LineString",))

    def test_source_and_analysis_crs_are_separate(self) -> None:
        source = controls.SourceGeometry("source", "building", box(1, 1, 2, 2))
        projected = controls.reproject_geometries([source], "EPSG:4326", self.analysis_crs)
        self.assertNotEqual(projected[0].geometry.bounds, source.geometry.bounds)
        with self.assertRaisesRegex(ValueError, "cannot prove their coordinate system"):
            controls.classify_built_up([source], self.vegetation, 15.0)

    def test_geometry_collection_repair_preserves_polygon_components_and_reports_types(self) -> None:
        invalid = Polygon([(0, 0), (2, 2), (0, 2), (2, 0), (0, 0)])
        repaired_collection = GeometryCollection([box(0, 0, 1, 1), LineString([(0, 0), (2, 2)])])
        with patch.object(controls, "make_valid", return_value=repaired_collection):
            repaired, report = controls.repair_geometries(
                [controls.SourceGeometry("mixed", "surface", invalid)]
            )
        self.assertEqual(len(repaired), 1)
        self.assertEqual(repaired[0].geometry.geom_type, "GeometryCollection")
        self.assertEqual(sum(part.geom_type == "Polygon" for part in repaired[0].geometry.geoms), 1)
        self.assertEqual(report.unexpected_geometry_types, ("GeometryCollection",))
        self.assertEqual(
            report.repair_outcomes[0].collection_component_types,
            ("LineString", "Polygon"),
        )


if __name__ == "__main__":
    unittest.main()
