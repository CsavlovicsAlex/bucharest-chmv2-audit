"""Tests for 01_parse_metadata_and_overlap.py

Run from the repo root:
    pytest src/role1_geospatial/tests -v
"""
from __future__ import annotations

import csv
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "01_parse_metadata_and_overlap.py"
_spec = importlib.util.spec_from_file_location("role1_s01", SCRIPT)
s01 = importlib.util.module_from_spec(_spec)
sys.modules["role1_s01"] = s01
_spec.loader.exec_module(s01)


SAMPLE_KOMPSAT_XML = """<?xml version="1.0" encoding="UTF-8"?>
<AuxData>
  <ProductName>K3A_20220719113917_40388_00046443_L1G</ProductName>
  <ImagingTime>
    <Start>2022-07-19T11:39:17.120Z</Start>
  </ImagingTime>
  <Angle>
    <Incidence>26.74</Incidence>
    <OffNadir>24.53</OffNadir>
    <Azimuth>261.63</Azimuth>
  </Angle>
  <SunAngle>
    <Elevation>63.18</Elevation>
    <Azimuth>158.75</Azimuth>
  </SunAngle>
  <CloudGrade>C</CloudGrade>
  <UpperLeftLatitude>44.5000</UpperLeftLatitude>
  <UpperLeftLongitude>26.1000</UpperLeftLongitude>
  <UpperRightLatitude>44.5000</UpperRightLatitude>
  <UpperRightLongitude>26.2600</UpperRightLongitude>
  <LowerRightLatitude>44.3600</LowerRightLatitude>
  <LowerRightLongitude>26.2600</LowerRightLongitude>
  <LowerLeftLatitude>44.3600</LowerLeftLatitude>
  <LowerLeftLongitude>26.1000</LowerLeftLongitude>
  <Image>
    <Band>
      <ImageColor>Blue</ImageColor>
      <RadianceConversion><Gain>0.0362</Gain><Offset>-22.1416</Offset></RadianceConversion>
    </Band>
    <Band>
      <ImageColor>Green</ImageColor>
      <RadianceConversion><Gain>0.0249</Gain><Offset>-14.0210</Offset></RadianceConversion>
    </Band>
    <Band>
      <ImageColor>Red</ImageColor>
      <RadianceConversion><Gain>0.0229</Gain><Offset>-13.0457</Offset></RadianceConversion>
    </Band>
    <Band>
      <ImageColor>Near-infrared</ImageColor>
      <RadianceConversion><Gain>0.0130</Gain><Offset>-10.2834</Offset></RadianceConversion>
    </Band>
  </Image>
</AuxData>
"""

SAMPLE_PNEO_DIM_XML = """<?xml version="1.0" encoding="UTF-8"?>
<Dimap_Document xmlns="http://www.geo-airbusds.com/dimapv2">
  <Dataset_Id><DATASET_NAME>PNEO4_BUCHAREST</DATASET_NAME></Dataset_Id>
  <Dataset_Frame>
    <Vertex><FRAME_LON>26.010</FRAME_LON><FRAME_LAT>44.475</FRAME_LAT></Vertex>
    <Vertex><FRAME_LON>26.100</FRAME_LON><FRAME_LAT>44.475</FRAME_LAT></Vertex>
    <Vertex><FRAME_LON>26.100</FRAME_LON><FRAME_LAT>44.410</FRAME_LAT></Vertex>
    <Vertex><FRAME_LON>26.010</FRAME_LON><FRAME_LAT>44.410</FRAME_LAT></Vertex>
  </Dataset_Frame>
  <Dataset_Sources>
    <Source_Identification>
      <Strip_Source>
        <MISSION>PNEO</MISSION>
        <IMAGING_DATE>2023-08-02</IMAGING_DATE>
        <IMAGING_TIME>09:14:22.4Z</IMAGING_TIME>
      </Strip_Source>
    </Source_Identification>
  </Dataset_Sources>
  <Quality_Assessment>
    <Imaging_Quality_Measurement><CLOUD_COVERAGE>0.09</CLOUD_COVERAGE></Imaging_Quality_Measurement>
  </Quality_Assessment>
  <Geometric_Data>
    <Use_Area>
      <Located_Geometric_Values>
        <Acquisition_Angles>
          <INCIDENCE_ANGLE>11.2</INCIDENCE_ANGLE>
          <AZIMUTH_ANGLE>358.0</AZIMUTH_ANGLE>
        </Acquisition_Angles>
        <Solar_Incidences>
          <SUN_ELEVATION>57.4</SUN_ELEVATION>
          <SUN_AZIMUTH>141.0</SUN_AZIMUTH>
        </Solar_Incidences>
      </Located_Geometric_Values>
      <Located_Geometric_Values>
        <Acquisition_Angles>
          <INCIDENCE_ANGLE>11.6</INCIDENCE_ANGLE>
          <AZIMUTH_ANGLE>2.0</AZIMUTH_ANGLE>
        </Acquisition_Angles>
        <Solar_Incidences>
          <SUN_ELEVATION>57.6</SUN_ELEVATION>
          <SUN_AZIMUTH>141.4</SUN_AZIMUTH>
        </Solar_Incidences>
      </Located_Geometric_Values>
    </Use_Area>
  </Geometric_Data>
</Dimap_Document>
"""


def test_off_nadir_to_incidence_and_parallax_displacement():
    inc_21 = s01.off_nadir_to_incidence_deg(14.21, altitude_km=528.0)
    inc_22 = s01.off_nadir_to_incidence_deg(24.53, altitude_km=528.0)
    assert math.isclose(inc_21, 15.42, abs_tol=0.03)
    assert math.isclose(inc_22, 26.72, abs_tol=0.03)

    d_21 = s01.relief_displacement_m(20.0, inc_21)
    d_22 = s01.relief_displacement_m(20.0, inc_22)
    assert math.isclose(d_21, 5.51, abs_tol=0.03)
    assert math.isclose(d_22, 10.07, abs_tol=0.03)

    # Satellite in South (az=180) -> tree leans North (+dy, dx ~ 0)
    dx, dy = s01.parallax_vector_per_m(inc_22, 180.0)
    assert abs(dx) < 1e-12
    assert math.isclose(dy, math.tan(math.radians(inc_22)), rel_tol=1e-9)

    diff = s01.differential_parallax_summary(
        inc_21,
        193.54,
        inc_22,
        261.63,
        reference_tree_h_m=20.0,
        off_nadir_ref_deg=14.21,
        off_nadir_tgt_deg=24.53,
    )
    assert math.isclose(diff["delta_radial_displacement_m"], d_22 - d_21, abs_tol=0.01)
    assert math.isclose(diff["vector_tree_shift_m"]["magnitude_m"], 9.50, abs_tol=0.05)


def test_circular_mean_wraps_across_north():
    assert math.isclose(s01.circular_mean_deg([358.0, 2.0]), 0.0, abs_tol=1e-6) or math.isclose(
        s01.circular_mean_deg([358.0, 2.0]), 360.0, abs_tol=1e-6
    )
    assert math.isclose(s01.circular_mean_deg([80.0, 100.0]), 90.0, abs_tol=1e-6)


def test_solar_position_geometry_and_matched_east_elevation():
    # At Bucharest (44.4375 N, 26.057 E), the two July East passes (~11:25 vs ~11:39 UTC)
    # have closely matched high summer sun elevations (~61 deg true topocentric; KARI reports ~62.6/63.2 deg).
    el_21, az_21 = s01.solar_position("2021-07-29", "11:25:15")
    el_22, az_22 = s01.solar_position("2022-07-19", "11:39:17")
    assert 60.5 < el_21 < 63.5
    assert 60.5 < el_22 < 63.5
    assert abs(el_22 - el_21) < 1.0
    assert 205.0 < az_21 < 225.0
    assert 210.0 < az_22 < 230.0


def test_wgs84_to_utm35n_bucharest_accuracy():
    # Parcul Grozavesti (~26.057 E, 44.4375 N) in UTM Zone 35N (central meridian 27 E -> E < 500,000)
    e, n = s01.wgs84_to_utm35n_xy(26.057, 44.4375)
    assert 424_800.0 < float(e) < 425_100.0
    assert 4_920_700.0 < float(n) < 4_921_100.0


def test_parse_kompsat_aux_xml_extracts_geometry_and_radiance():
    rec = s01.parse_kompsat_aux_xml(SAMPLE_KOMPSAT_XML)
    assert rec.scene_id == "kompsat_east_20220719"
    assert rec.sensor == "kompsat"
    assert rec.date == "2022-07-19"
    assert rec.time_utc == "11:39:17"
    assert math.isclose(rec.off_nadir_deg, 24.53, abs_tol=1e-4)
    assert math.isclose(rec.incidence_deg, 26.74, abs_tol=1e-4)
    assert math.isclose(rec.sat_azimuth_deg, 261.63, abs_tol=1e-4)
    assert math.isclose(rec.sun_elevation_deg, 63.18, abs_tol=1e-4)
    assert rec.cloud_grade == "C"
    assert math.isclose(rec.radiance_calibration["Red"]["gain"], 0.0229)
    assert math.isclose(rec.radiance_calibration["NIR"]["offset"], -10.2834)
    assert len(rec.footprint_utm35) == 5

    row = rec.to_csv_row()
    assert tuple(row.keys()) == s01.CSV_COLUMNS
    assert row["off_nadir_deg"] == "24.53"
    assert row["incidence_deg"] == "26.74"


def test_parse_kompsat_roll_pitch_and_spherical_incidence_fallback():
    xml = """<AuxData>
      <ProductName>K3A_20210729112515_35023_00114588_L1G</ProductName>
      <RollTiltAngle>-10.0</RollTiltAngle>
      <PitchTiltAngle>10.1</PitchTiltAngle>
      <SatellitePosition><Altitude>533.0</Altitude></SatellitePosition>
    </AuxData>"""
    rec = s01.parse_kompsat_aux_xml(xml)
    expected_off = math.degrees(math.acos(math.cos(math.radians(10.0)) * math.cos(math.radians(10.1))))
    expected_inc = s01.off_nadir_to_incidence_deg(expected_off, altitude_km=533.0)
    assert math.isclose(rec.off_nadir_deg, expected_off, abs_tol=1e-3)
    assert math.isclose(rec.incidence_deg, expected_inc, abs_tol=1e-3)
    assert rec.incidence_deg > rec.off_nadir_deg
    assert rec.scene_id == "kompsat_east_20210729"


def test_parse_dimap_xml_keeps_off_nadir_blank_when_viewing_angle_absent():
    rec = s01.parse_dimap_xml(SAMPLE_PNEO_DIM_XML)
    assert rec.scene_id == "pleiades_groz_20230802"
    assert rec.sensor == "pleiades"
    assert rec.date == "2023-08-02"
    assert rec.time_utc == "09:14:22"
    assert rec.off_nadir_deg is None
    assert rec.to_csv_row()["off_nadir_deg"] == ""
    assert math.isclose(rec.incidence_deg, 11.4, abs_tol=1e-4)
    assert rec.sat_azimuth_deg < 1e-4 or rec.sat_azimuth_deg > 359.999
    assert math.isclose(rec.sun_elevation_deg, 57.5, abs_tol=1e-4)
    assert rec.native_gsd_m == 0.30
    assert rec.cloud_grade == "0.09%"
    assert len(rec.footprint_utm35) == 5


def test_parse_dimap_xml_separates_viewing_angle_and_incidence_angle():
    xml_with_viewing = SAMPLE_PNEO_DIM_XML.replace(
        "<INCIDENCE_ANGLE>11.2</INCIDENCE_ANGLE>",
        "<VIEWING_ANGLE>10.2</VIEWING_ANGLE><INCIDENCE_ANGLE>11.2</INCIDENCE_ANGLE>",
    ).replace(
        "<INCIDENCE_ANGLE>11.6</INCIDENCE_ANGLE>",
        "<VIEWING_ANGLE>10.6</VIEWING_ANGLE><INCIDENCE_ANGLE>11.6</INCIDENCE_ANGLE>",
    )
    rec = s01.parse_dimap_xml(xml_with_viewing)
    assert math.isclose(rec.off_nadir_deg, 10.4, abs_tol=1e-4)
    assert math.isclose(rec.incidence_deg, 11.4, abs_tol=1e-4)


def test_parse_spot7_without_dim(tmp_path):
    tif = tmp_path / "SPOT7_202108200843366_Cropped.tif"
    tif.write_bytes(b"placeholder")
    rec = s01.parse_spot7_without_dim(tif)
    assert rec.scene_id == "spot7_groz_20210820"
    assert rec.date == "2021-08-20"
    assert rec.time_utc == "08:43:36"
    assert 48.0 < rec.sun_elevation_deg < 60.0
    assert rec.native_gsd_m == 1.50


def test_end_to_end_discovery_and_aoi_export(tmp_path):
    shapely = pytest.importorskip("shapely")
    raw = tmp_path / "raw"
    proc = tmp_path / "processed"
    vec = tmp_path / "vectors"

    k21 = raw / "01_KOMPSAT-3A" / "K3A_20210729112515_35023_00114588_L1G"
    k22 = raw / "01_KOMPSAT-3A" / "K3A_20220719113917_40388_00046443_L1G"
    pneo = raw / "02_Pleiades-Neo" / "IMG_01_PNEO4_PMS-FS"
    k21.mkdir(parents=True)
    k22.mkdir(parents=True)
    pneo.mkdir(parents=True)

    xml_21 = SAMPLE_KOMPSAT_XML.replace("K3A_20220719113917_40388_00046443_L1G", "K3A_20210729112515_35023_00114588_L1G")
    xml_21 = xml_21.replace("2022-07-19T11:39:17.120Z", "2021-07-29T11:25:15.000Z")
    xml_21 = xml_21.replace("<Incidence>26.74</Incidence>", "<Incidence>15.42</Incidence>")
    xml_21 = xml_21.replace("<OffNadir>24.53</OffNadir>", "<OffNadir>14.21</OffNadir>")
    xml_21 = xml_21.replace("<Azimuth>261.63</Azimuth>", "<Azimuth>193.54</Azimuth>")
    xml_21 = xml_21.replace("<CloudGrade>C</CloudGrade>", "<CloudGrade>A</CloudGrade>")
    (k21 / "K3A_20210729112515_35023_00114588_L1G_Aux.xml").write_text(xml_21, encoding="utf-8")
    (k22 / "K3A_20220719113917_40388_00046443_L1G_Aux.xml").write_text(SAMPLE_KOMPSAT_XML, encoding="utf-8")
    (pneo / "DIM_PNEO4_20230802.XML").write_text(SAMPLE_PNEO_DIM_XML, encoding="utf-8")

    args = s01.build_parser().parse_args(
        ["--raw-dir", str(raw), "--processed-dir", str(proc), "--vectors-dir", str(vec), "--overwrite"]
    )
    written = s01.run(args, cfg={})

    assert (proc / "scene_metadata.csv").exists()
    assert (proc / "scene_parallax_summary.json").exists()
    assert (vec / "east_overlap_aoi.geojson").exists()
    assert (vec / "grozavesti_park_aoi.geojson").exists()

    with open(proc / "scene_metadata.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3
    by_sid = {r["scene_id"]: r for r in rows}
    assert by_sid["kompsat_east_20210729"]["off_nadir_deg"] == "14.21"
    assert by_sid["kompsat_east_20210729"]["incidence_deg"] == "15.42"
    assert by_sid["pleiades_groz_20230802"]["off_nadir_deg"] == ""
    assert by_sid["pleiades_groz_20230802"]["incidence_deg"] == "11.40"

    summary = json.loads((proc / "scene_parallax_summary.json").read_text(encoding="utf-8"))
    assert math.isclose(
        summary["east_pair_differential_parallax"]["displacement_tgt_m"],
        20.0 * math.tan(math.radians(26.74)),
        abs_tol=0.01,
    )
    east_doc = json.loads((vec / "east_overlap_aoi.geojson").read_text(encoding="utf-8"))
    assert east_doc["features"][0]["geometry"]["type"] == "Polygon"
    assert "east_overlap_aoi" in written
