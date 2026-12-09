"""Tests for 03_resample_and_export_cutouts.py + End-to-End Role 1 -> Role 2 Handoff

Run from the repo root:
    pytest src/role1_geospatial/tests -v
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT_01 = Path(__file__).resolve().parents[1] / "01_parse_metadata_and_overlap.py"
SCRIPT_02 = Path(__file__).resolve().parents[1] / "02_cloud_mask_and_coregister.py"
SCRIPT_03 = Path(__file__).resolve().parents[1] / "03_resample_and_export_cutouts.py"
SCRIPT_04 = Path(__file__).resolve().parents[2] / "role2_modeling" / "04_picf_radiometric_match.py"
SCRIPT_05 = Path(__file__).resolve().parents[2] / "role2_modeling" / "05_chmv2_sliding_inference.py"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


s03 = _load("role1_s03", SCRIPT_03)


def test_format_gsd_token_and_cutout_filename():
    assert s03.format_gsd_token(0.30) == "0p30m"
    assert s03.format_gsd_token(0.55) == "0p55m"
    assert s03.format_gsd_token(0.60) == "0p60m"
    assert s03.format_gsd_token(1.50) == "1p50m"
    assert s03.cutout_filename("kompsat_east_20220719", 0.60) == "kompsat_east_20220719_0p60m.tif"
    assert (
        s03.cutout_filename("kompsat_east_20220719", 0.60, step="cloudmask")
        == "kompsat_east_20220719_0p60m_cloudmask.tif"
    )


def test_snapped_grid_params_align_to_exact_multiples():
    left, top, w, h = s03.snapped_grid_params((424800.13, 4920700.09, 425400.41, 4921300.77), 0.60)
    assert math.isclose(left / 0.60, round(left / 0.60), abs_tol=1e-9)
    assert math.isclose(top / 0.60, round(top / 0.60), abs_tol=1e-9)
    assert left <= 424800.13
    assert top >= 4921300.77
    assert left + w * 0.60 >= 425400.41 - 1e-9
    assert top - h * 0.60 <= 4920700.09 + 1e-9


def test_clamp_valid_pixels_guarantees_role2_valid_mask_compatibility():
    s04 = _load("role2_s04_check", SCRIPT_04)
    arr = np.array(
        [
            [[0, 120, 0], [50, 0, 200]],   # Red has a dark 0 inside valid mask at (0,0) and (1,1)
            [[15, 130, 0], [60, 25, 210]],
            [[20, 140, 0], [70, 30, 220]],
            [[35, 150, 0], [80, 40, 230]],
        ],
        dtype=np.uint16,
    )
    valid = np.array([[True, True, False], [True, True, False]], dtype=bool)
    cleaned = s03.clamp_valid_pixels(arr, valid)

    # Outside valid -> strictly 0 in all bands
    assert np.all(cleaned[:, :, 2] == 0)
    # Inside valid -> dark 0s clamped to 1, non-zeros untouched
    assert cleaned[0, 0, 0] == 1
    assert cleaned[0, 1, 1] == 1
    assert cleaned[0, 0, 1] == 120

    # Role 2's valid_mask(rgb) MUST match `valid` pixel-for-pixel!
    r2_valid = s04.valid_mask(cleaned[:3])
    np.testing.assert_array_equal(r2_valid, valid)


def test_full_pipeline_handoff_into_role2_scripts_04_and_05(tmp_path):
    """Synthetic end-to-end integration test: Role 1 (01 -> 02 -> 03) -> Role 2 (04 -> 05 --dummy)."""
    rasterio = pytest.importorskip("rasterio")
    gpd = pytest.importorskip("geopandas")
    from rasterio.transform import from_origin
    from shapely.geometry import box

    s01 = _load("role1_s01_int", SCRIPT_01)
    s02 = _load("role1_s02_int", SCRIPT_02)
    s04 = _load("role2_s04_int", SCRIPT_04)
    s05 = _load("role2_s05_int", SCRIPT_05)

    raw = tmp_path / "raw"
    proc = tmp_path / "processed"
    vec = tmp_path / "vectors"
    pred = tmp_path / "predictions"

    k21_dir = raw / "01_KOMPSAT" / "K3A_20210729112515_35023_00114588_L1G"
    k22_dir = raw / "01_KOMPSAT" / "K3A_20220719113917_40388_00046443_L1G"
    sp_dir = raw / "03_SPOT7"
    k21_dir.mkdir(parents=True)
    k22_dir.mkdir(parents=True)
    sp_dir.mkdir(parents=True)

    # Create 300 x 300 px @ 0.55 m synthetic East KOMPSAT scenes in EPSG:32635
    # With a large +13.75 m East, -8.25 m North (~16.0 m > 12 m tolerance) header offset on 2022!
    h, w = 300, 300
    gsd = 0.55
    off_e, off_n = 13.75, -8.25
    e0, n0 = 432000.0, 4922000.0
    tf_21 = from_origin(e0, n0, gsd, gsd)
    tf_22 = from_origin(e0 + off_e, n0 + off_n, gsd, gsd)  # same pixel array + shifted origin => (+13.75 E, -8.25 N) L1G error

    rng = np.random.default_rng(123)
    yy, xx = np.mgrid[:h, :w]
    # Aperiodic multi-scale urban street grid so shifts > 12 m never alias to a periodic street spacing
    ew_roads = (np.abs(yy - 52) < 3) | (np.abs(yy - 129) < 4) | (np.abs(yy - 214) < 3)
    ns_roads = (np.abs(xx - 47) < 3) | (np.abs(xx - 138) < 4) | (np.abs(xx - 209) < 3)
    road_tex = (
        28.0
        + 18.0 * (ew_roads | ns_roads).astype(np.float32)
        + 5.0 * np.sin(xx / 17.0) * np.cos(yy / 23.0)
        + 3.5 * np.cos((xx + 0.7 * yy) / 11.0)
        + rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32)
    )
    rad_21 = np.stack([road_tex, road_tex * 1.05, road_tex * 1.08, road_tex * 1.02])
    # Add 12 invariant flat bright roofs across the scene for Role 2's Script 04 (min_roofs=10)
    roof_polys = []
    for idx in range(12):
        rr = 20 + (idx // 4) * 58
        cc = 20 + (idx % 4) * 48
        lvl = 45.0 + idx * 6.5  # up to ~116.5 TOA radiance (bright white concrete PICF roofs!)
        rad_21[:, rr : rr + 22, cc : cc + 22] = np.array([lvl, lvl * 1.02, lvl * 1.04, lvl * 0.96])[:, None, None]
        # Inset polygon by 2 m inside each roof
        rx0 = e0 + (cc + 4) * gsd
        rx1 = e0 + (cc + 18) * gsd
        ry1 = n0 - (rr + 4) * gsd
        ry0 = n0 - (rr + 18) * gsd
        roof_polys.append({"roof_id": idx + 1, "material": "concrete", "geometry": box(rx0, ry0, rx1, ry1)})

    cal = s02.DEFAULT_KOMPSAT_RADIANCE
    dn_21 = np.empty((4, h, w), dtype=np.uint16)
    dn_22 = np.empty((4, h, w), dtype=np.uint16)
    rad_22 = rad_21.copy()
    # Add a real cloud in 2022 at rows 225..255, cols 225..255 (away from the 12 PICF roofs)
    rad_22[:, 225:255, 225:255] = np.array([155.0, 158.0, 162.0, 140.0])[:, None, None]
    cloud_true_e = e0 + 240 * gsd
    cloud_true_n = n0 - 240 * gsd
    for b_i, b_name in enumerate(("Red", "Green", "Blue", "NIR")):
        dn_21[b_i] = np.clip(np.rint((rad_21[b_i] - cal[b_name]["offset"]) / cal[b_name]["gain"]), 10, 16000).astype(np.uint16)
        # Apply linear haze gain/offset on 2022
        dn_22[b_i] = np.clip(np.rint(((rad_22[b_i] - cal[b_name]["offset"]) / cal[b_name]["gain"]) * 1.08 + 35.0), 10, 16000).astype(np.uint16)

    for folder, prefix, tf, dn_arr, ang, grade in (
        (k21_dir, "K3A_20210729112515_35023_00114588_L1G", tf_21, dn_21, 14.2, "A"),
        (k22_dir, "K3A_20220719113917_40388_00046443_L1G", tf_22, dn_22, 24.5, "C"),
    ):
        for b_i, suf in enumerate(("PR", "PG", "PB", "PN")):
            with rasterio.open(
                folder / f"{prefix}_{suf}.tif",
                "w",
                driver="GTiff",
                dtype="uint16",
                count=1,
                width=w,
                height=h,
                crs="EPSG:32635",
                transform=tf,
                nodata=0,
            ) as dst:
                dst.write(dn_arr[b_i], 1)
        xml = f"""<AuxData>
          <ProductName>{prefix}</ProductName>
          <Angle><Incidence>{ang}</Incidence><Azimuth>205.0</Azimuth></Angle>
          <SunAngle><Elevation>63.0</Elevation><Azimuth>218.0</Azimuth></SunAngle>
          <CloudGrade>{grade}</CloudGrade>
        </AuxData>"""
        (folder / f"{prefix}_Aux.xml").write_text(xml, encoding="utf-8")

    # Minimal SPOT 7 crop over Grozavesti so Script 01 & 03 also exercise Grozavesti
    ge0, gn0 = 424800.0, 4921200.0
    with rasterio.open(
        sp_dir / "SPOT7_202108200843366_Cropped.tif",
        "w",
        driver="GTiff",
        dtype="uint8",
        count=4,
        width=80,
        height=80,
        crs="EPSG:32635",
        transform=from_origin(ge0, gn0, 1.50, 1.50),
        nodata=0,
    ) as dst:
        dst.write(np.full((4, 80, 80), 90, dtype=np.uint8))

    cfg = {
        "crs": "EPSG:32635",
        "role1": {
            "aoi_erosion_m": 4.0,
            "cloud_mask": {"buffer_m": 6.0, "min_area_m2": 30.0},
            "coregistration": {"patch_size_px": 96, "patch_stride_px": 64, "veg_buffer_m": 5.0},
        },
    }

    # Run Script 01
    a01 = s01.build_parser().parse_args(
        ["--raw-dir", str(raw), "--processed-dir", str(proc), "--vectors-dir", str(vec), "--overwrite"]
    )
    s01.run(a01, cfg)

    # Run Script 02
    a02 = s02.build_parser().parse_args(
        ["--raw-dir", str(raw), "--processed-dir", str(proc), "--vectors-dir", str(vec), "--cloud-gsd-m", "1.10", "--no-osm", "--overwrite"]
    )
    s02.run(a02, cfg)
    c_rep = json.loads((proc / "coregistration_east.json").read_text(encoding="utf-8"))
    assert c_rep["raw_cloudmask_coordinate_frame"] == "aligned_to_reference_2021"
    assert abs(c_rep["coregistration"]["shift_tgt_minus_ref_m"]["dE_m"] - off_e) < 0.12
    assert abs(c_rep["coregistration"]["shift_tgt_minus_ref_m"]["dN_m"] - off_n) < 0.12

    # Run Script 03
    a03 = s03.build_parser().parse_args(
        ["--raw-dir", str(raw), "--processed-dir", str(proc), "--vectors-dir", str(vec), "--area", "east", "--overwrite"]
    )
    s03.run(a03, cfg)

    ref_060 = proc / "kompsat_east_20210729_0p60m.tif"
    tgt_060 = proc / "kompsat_east_20220719_0p60m.tif"
    cm_060 = proc / "kompsat_east_20220719_0p60m_cloudmask.tif"
    assert ref_060.exists() and tgt_060.exists() and cm_060.exists()

    # Verify exported 2022 pixels are genuinely aligned to < 0.25 px with 2021,
    # AND the cloud mask lands right on the aligned 2022 cloud (not double-shifted!) while sparing bright roofs!
    with rasterio.open(ref_060) as sr, rasterio.open(tgt_060) as st, rasterio.open(cm_060) as scm:
        assert scm.tags().get("coordinate_frame") == "aligned_to_reference_2021"
        r_mid = sr.read(1)[20:160, 20:160].astype(np.float64)
        t_mid = st.read(1)[20:160, 20:160].astype(np.float64)
        cm_arr = scm.read(1)
        cr_idx, cc_idx = scm.index(cloud_true_e, cloud_true_n)
        assert cm_arr[cr_idx, cc_idx] == 1
        # Brightest PICF roof (#12, idx=11: rr=136, cc=164) must NOT be cloud-masked!
        rr_idx, rc_idx = scm.index(e0 + 175 * gsd, n0 - 147 * gsd)
        assert cm_arr[rr_idx, rc_idx] == 0
    dr_res, dc_res, _ = s02.subpixel_patch_shift_tgt_minus_ref(r_mid, t_mid, upsample_factor=20, max_shift_px=15.0)
    assert abs(dr_res) < 0.25 and abs(dc_res) < 0.25

    # Feed directly into Role 2's Script 04 (PICF radiometric matching)!
    roofs_path = vec / "picf_roofs.geojson"
    gpd.GeoDataFrame(roof_polys, crs="EPSG:32635").to_file(roofs_path, driver="GeoJSON")
    a04 = s04.build_parser().parse_args(
        [
            "--reference", str(ref_060),
            "--target", str(tgt_060),
            "--roofs", str(roofs_path),
            "--output-dir", str(proc),
            "--min-roof-px", "20",
            "--min-roofs", "10",
            "--overwrite",
        ]
    )
    outs_04 = s04.run(a04, cfg)
    assert outs_04["target_picf"].exists()

    # Feed directly into Role 2's Script 05 (--dummy sliding inference)!
    rc = s05.main(
        [
            "--dummy",
            "--exclude-mask", str(cm_060),
            "--output-dir", str(pred),
            str(outs_04["target_picf"]),
        ]
    )
    assert rc == 0
    assert any(pred.glob("*.tif"))
