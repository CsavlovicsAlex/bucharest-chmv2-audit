"""Tests for 03b_suggest_picf_roofs.py + Handoff into Role 2 Script 04."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT_02 = Path(__file__).resolve().parents[1] / "02_cloud_mask_and_coregister.py"
SCRIPT_03B = Path(__file__).resolve().parents[1] / "03b_suggest_picf_roofs.py"
SCRIPT_04 = Path(__file__).resolve().parents[2] / "role2_modeling" / "04_picf_radiometric_match.py"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


s02 = _load("role1_s02_t03b", SCRIPT_02)
s03b = _load("role1_s03b", SCRIPT_03B)


def _rad_to_dn(rad_rgbn: np.ndarray) -> np.ndarray:
    cal = s02.DEFAULT_KOMPSAT_RADIANCE
    out = np.zeros_like(rad_rgbn, dtype=np.uint16)
    for i, name in enumerate(("Red", "Green", "Blue", "NIR")):
        dn = (rad_rgbn[i] - cal[name]["offset"]) / cal[name]["gain"]
        out[i] = np.clip(np.rint(dn), 1, 16383).astype(np.uint16)
    return out


def test_osm_building_tag_eligibility():
    assert s03b.is_osm_building_eligible({"building": "warehouse", "building:levels": "2", "roof:shape": float("nan")})
    assert s03b.is_osm_building_eligible({"building": "commercial", "roof:shape": "flat"})
    assert s03b.is_osm_building_eligible({"building": "yes"})
    assert not s03b.is_osm_building_eligible({"building": "apartments"})
    assert not s03b.is_osm_building_eligible({"building": "house"})
    assert not s03b.is_osm_building_eligible({"building": "industrial", "building:levels": "6"})
    assert not s03b.is_osm_building_eligible({"building": "office", "height": "22 m"})
    assert not s03b.is_osm_building_eligible({"building": "school", "roof:shape": "gabled"})


def test_prepare_inset_roof_polygon_insets_and_caps_mega_warehouses():
    shapely = pytest.importorskip("shapely")
    from shapely.geometry import box

    # Too narrow (14 x 30 m -> after 5 m inset becomes 4 x 20 m -> short side < 8 m)
    assert s03b.prepare_inset_roof_polygon(box(0, 0, 14, 30), inset_m=5.0) is None

    # Good 30 x 30 m warehouse -> 20 x 20 m = 400 m^2 inset
    good = s03b.prepare_inset_roof_polygon(box(0, 0, 30, 30), inset_m=5.0)
    assert good is not None and abs(good.area - 400.0) < 1.0

    # Mega 200 x 200 m logistics hall -> capped to max_inset_area_m2 = 2400 m^2
    capped = s03b.prepare_inset_roof_polygon(box(0, 0, 200, 200), inset_m=5.0, max_inset_area_m2=2400.0)
    assert capped is not None and abs(capped.area - 2400.0) < 5.0


def test_temporal_invariance_filter_rejects_repainted_outlier_roof():
    cands = []
    for i in range(12):
        dn21 = (800.0 + i * 250.0, 900.0 + i * 260.0, 950.0 + i * 270.0)
        dn22 = (1.08 * dn21[0] + 60.0, 1.06 * dn21[1] + 55.0, 1.10 * dn21[2] + 75.0)
        cands.append(
            s03b.RoofCandidate(
                easting_m=435000.0 + i * 400.0,
                northing_m=4918000.0 + (i % 3) * 500.0,
                area_m2=400.0,
                n_px=1100,
                material="asphalt" if i < 5 else "concrete",
                source="osm",
                vis_rad_2021=25.0 + i * 6.0,
                vis_rad_2022=28.0 + i * 6.4,
                cv_2021=0.03,
                cv_2022=0.03,
                whiteness_2021=0.92,
                ndvi_max=0.04,
                mean_dn_2021=dn21,
                mean_dn_2022=dn22,
            )
        )
    # Inject a repainted roof whose 2022 brightness jumped +55%
    cands.append(
        s03b.RoofCandidate(
            easting_m=441000.0,
            northing_m=4920000.0,
            area_m2=450.0,
            n_px=1250,
            material="concrete",
            source="osm",
            vis_rad_2021=45.0,
            vis_rad_2022=92.0,
            cv_2021=0.03,
            cv_2022=0.03,
            whiteness_2021=0.90,
            ndvi_max=0.04,
            mean_dn_2021=(2200.0, 2300.0, 2400.0),
            mean_dn_2022=(3800.0, 3950.0, 4100.0),
        )
    )
    kept, fits = s03b.filter_temporally_invariant_candidates(cands)
    assert len(kept) == 12
    assert all(c.easting_m != 441000.0 for c in kept)
    assert fits["R"]["r2_all_candidates"] > 0.70


def test_end_to_end_picf_suggestion_rejects_bad_roofs_and_feeds_script_04(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    gpd = pytest.importorskip("geopandas")
    from rasterio.transform import from_origin
    from shapely.geometry import box

    s04 = _load("role2_s04_t03b", SCRIPT_04)

    proc = tmp_path / "processed"
    vec = tmp_path / "vectors"
    proc.mkdir()
    vec.mkdir()

    gsd = 0.60
    h, w = 640, 800  # 384 x 480 m scene
    e0, n0 = 436000.0, 4920000.0
    tf = from_origin(e0, n0, gsd, gsd)

    rng = np.random.default_rng(77)
    # Vegetated / urban background
    rad21 = np.empty((4, h, w), dtype=np.float32)
    for b_i, base in enumerate((22.0, 26.0, 27.0, 42.0)):
        rad21[b_i] = base + rng.normal(0.0, 0.7, size=(h, w)).astype(np.float32)

    rad22 = rad21.copy()
    cm = np.zeros((h, w), dtype=np.uint8)
    osm_rows = []

    # 12 clean flat roofs (4x3 grid): dark asphalt (albedo 0.14) -> bright concrete (albedo 0.58)
    # Use solar-irradiance proportions (1.55 : 1.84 : 1.95 : 1.35) so neutral roofs have high whiteness!
    esun = np.array([1.55, 1.84, 1.95, 1.35], dtype=np.float32)
    for idx in range(12):
        gr, gc = idx // 4, idx % 4
        r0 = 30 + gr * 140
        c0 = 30 + gc * 180
        rh, rw = 46, 50  # 27.6 x 30.0 m roof -> after 5 m inset = 17.6 x 20.0 m (~352 m^2 = ~978 px!)
        alb = 15.0 + idx * 4.8
        for b_i in range(4):
            patch = alb * esun[b_i] + rng.normal(0.0, 0.4, size=(rh, rw)).astype(np.float32)
            rad21[b_i, r0 : r0 + rh, c0 : c0 + rw] = patch
            # Linear atmospheric haze difference in 2022
            rad22[b_i, r0 : r0 + rh, c0 : c0 + rw] = 1.10 * patch + 4.5 + rng.normal(0.0, 0.4, size=(rh, rw)).astype(np.float32)
        osm_rows.append(
            {
                "building": "warehouse" if idx % 2 == 0 else "commercial",
                "geometry": box(e0 + c0 * gsd, n0 - (r0 + rh) * gsd, e0 + (c0 + rw) * gsd, n0 - r0 * gsd),
            }
        )

    # Bad roof #1: Solar-panel / HVAC cluttered roof (high spatial CV!) at row 470, col 40
    r_cl, c_cl = 470, 40
    checker = (((np.mgrid[:50, :50].sum(axis=0) // 4) % 2) * 35.0 + 25.0).astype(np.float32)
    for b_i in range(4):
        rad21[b_i, r_cl : r_cl + 50, c_cl : c_cl + 50] = checker * esun[b_i] * 0.6
        rad22[b_i, r_cl : r_cl + 50, c_cl : c_cl + 50] = checker * esun[b_i] * 0.66 + 4.0
    osm_rows.append(
        {
            "building": "industrial",
            "geometry": box(e0 + c_cl * gsd, n0 - (r_cl + 50) * gsd, e0 + (c_cl + 50) * gsd, n0 - r_cl * gsd),
        }
    )

    # Bad roof #2: Cloud-masked roof at row 470, col 240
    r_cm, c_cm = 470, 240
    for b_i in range(4):
        rad21[b_i, r_cm : r_cm + 50, c_cm : c_cm + 50] = 40.0 * esun[b_i]
        rad22[b_i, r_cm : r_cm + 50, c_cm : c_cm + 50] = 95.0 * esun[b_i]
    cm[r_cm + 10 : r_cm + 40, c_cm + 10 : c_cm + 40] = 1
    osm_rows.append(
        {
            "building": "warehouse",
            "geometry": box(e0 + c_cm * gsd, n0 - (r_cm + 50) * gsd, e0 + (c_cm + 50) * gsd, n0 - r_cm * gsd),
        }
    )

    # Bad roof #3: Repainted roof in 2022 (+75% brightness jump!) at row 470, col 440
    r_rp, c_rp = 470, 440
    for b_i in range(4):
        rad21[b_i, r_rp : r_rp + 50, c_rp : c_rp + 50] = 25.0 * esun[b_i]
        rad22[b_i, r_rp : r_rp + 50, c_rp : c_rp + 50] = 58.0 * esun[b_i]
    osm_rows.append(
        {
            "building": "retail",
            "geometry": box(e0 + c_rp * gsd, n0 - (r_rp + 50) * gsd, e0 + (c_rp + 50) * gsd, n0 - r_rp * gsd),
        }
    )

    dn21 = _rad_to_dn(rad21)
    dn22 = _rad_to_dn(rad22)

    ref_tif = proc / "kompsat_east_20210729_0p60m.tif"
    tgt_tif = proc / "kompsat_east_20220719_0p60m.tif"
    cm_tif = proc / "kompsat_east_20220719_0p60m_cloudmask.tif"
    for p, arr in ((ref_tif, dn21), (tgt_tif, dn22)):
        with rasterio.open(p, "w", driver="GTiff", dtype="uint16", count=4, width=w, height=h, crs="EPSG:32635", transform=tf, nodata=0) as dst:
            dst.write(arr)
    with rasterio.open(cm_tif, "w", driver="GTiff", dtype="uint8", count=1, width=w, height=h, crs="EPSG:32635", transform=tf) as dst:
        dst.write(cm, 1)

    aoi_gdf = gpd.GeoDataFrame([{"name": "east", "geometry": box(e0, n0 - h * gsd, e0 + w * gsd, n0)}], crs="EPSG:32635")
    aoi_gdf.to_file(vec / "east_overlap_aoi.geojson", driver="GeoJSON")
    gpd.GeoDataFrame(osm_rows, crs="EPSG:32635").to_file(vec / "osm_buildings_east.geojson", driver="GeoJSON")

    args = s03b.build_parser().parse_args(
        [
            "--processed-dir", str(proc),
            "--vectors-dir", str(vec),
            "--min-roofs", "10",
            "--min-separation-m", "40",
            "--no-osm",
            "--overwrite",
        ]
    )
    written = s03b.run(args, cfg={"crs": "EPSG:32635"})
    roofs_geojson = written["picf_roofs_geojson"]
    assert roofs_geojson.exists()
    assert written["picf_contact_sheet"].exists()

    out_gdf = gpd.read_file(roofs_geojson)
    assert len(out_gdf) == 12
    assert set(out_gdf["material"]).issubset({"asphalt", "concrete"})
    assert "asphalt" in set(out_gdf["material"]) and "concrete" in set(out_gdf["material"])
    # None of the 3 bad roofs (northing < n0 - 460 * gsd) may be selected!
    assert all(geom.centroid.y > n0 - 450 * gsd for geom in out_gdf.geometry)

    # Feed directly into Role 2's Script 04 and verify leave-one-roof-out MAE < 1.0 uint8 level!
    a04 = s04.build_parser().parse_args(
        [
            "--reference", str(ref_tif),
            "--target", str(tgt_tif),
            "--roofs", str(roofs_geojson),
            "--output-dir", str(proc),
            "--overwrite",
        ]
    )
    outs_04 = s04.run(a04, {"crs": "EPSG:32635"})
    assert outs_04["target_picf"].exists()
    with rasterio.open(outs_04["target_picf"]) as s_picf:
        loo = json.loads(s_picf.tags()["picf_loo"])
    for b_stats in loo["per_band"]:
        assert b_stats["mae_roof_mean_after_uint8"] < 1.0
