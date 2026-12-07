#!/usr/bin/env python3
"""
01_parse_metadata_and_overlap.py  (Role 1 — Geospatial Data & Optical Physics Lead)

Parse viewing and solar geometry from Masterclass satellite deliveries
(KOMPSAT-3A *_Aux.xml, Pléiades Neo DIM_*.XML, and SPOT 7 metadata/rasters),
compute theoretical ground-incidence parallax factors tan(theta_inc) and 2D
crown shift vectors, and export the shared EPSG:32635 study area polygons.

Outputs (INTERFACE.md §5.3 & §8)
--------------------------------
1. data/processed/scene_metadata.csv
   Columns: scene_id, sensor, date, time_utc, off_nadir_deg, incidence_deg,
            sat_azimuth_deg, sun_elevation_deg, sun_azimuth_deg, native_gsd_m,
            cloud_grade, source_file
2. data/processed/scene_parallax_summary.json
   Per-scene tan(theta_inc) (using ground incidence angle), 20 m reference tree
   displacement, KOMPSAT radiance calibration constants, discovered band paths,
   and the 2D differential parallax vector between the 2021 (14.2 deg off-nadir /
   15.4 deg incidence) and 2022 (24.5 deg off-nadir / 26.7 deg incidence) East passes.
3. data/vectors/east_overlap_aoi.geojson
   1-polygon intersection of the 2021 and 2022 KOMPSAT-3A East valid footprints
   in EPSG:32635 (eroded by 10 m so co-registration shifts avoid border nodata).
4. data/vectors/grozavesti_park_aoi.geojson
   1-polygon Parcul Grozăvești study area in EPSG:32635 (buffered around the
   661 digitised crowns / park sections and intersected with sensor footprints).
5. data/vectors/grozavesti_crowns.geojson (convenience export if Coroane_Copaci.shp
   is in data/raw/06_Vector_Data and Role 3 has not yet written it).

Usage
-----
  python src/role1_geospatial/01_parse_metadata_and_overlap.py
  python src/role1_geospatial/01_parse_metadata_and_overlap.py --raw-dir data/raw --overwrite
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import logging
import math
import re
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

LOG = logging.getLogger("role1_metadata")

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "config" / "paths_and_constants.yaml"
TARGET_CRS = "EPSG:32635"

CSV_COLUMNS = (
    "scene_id",
    "sensor",
    "date",
    "time_utc",
    "off_nadir_deg",
    "incidence_deg",
    "sat_azimuth_deg",
    "sun_elevation_deg",
    "sun_azimuth_deg",
    "native_gsd_m",
    "cloud_grade",
    "source_file",
)

EARTH_MEAN_RADIUS_KM = 6371.0
DEFAULT_SAT_ALTITUDE_KM: dict[str, float] = {
    "kompsat": 528.0,
    "pleiades": 620.0,
    "spot7": 694.0,
}

# Canonical KOMPSAT-3A frame -> (area_tag, cloud_grade, off_nadir_deg, sun_elev_deg)
# from 01_DATA_GUIDE.pdf §3.1 (used as validation / fallback when optional tags are omitted).
KOMPSAT_KNOWN_FRAMES: dict[str, dict[str, object]] = {
    "00026799": {"area": "groz", "part": "centre_north", "off_nadir_deg": 5.5, "sun_elevation_deg": 65.8, "cloud_grade": "A"},
    "00003640": {"area": "south", "part": "centre_south", "off_nadir_deg": 5.5, "sun_elevation_deg": 65.8, "cloud_grade": "A"},
    "00114588": {"area": "east", "part": "east", "off_nadir_deg": 14.2, "sun_elevation_deg": 62.6, "cloud_grade": "A"},
    "00069107": {"area": "groz", "part": "south_central", "off_nadir_deg": 15.6, "sun_elevation_deg": 54.7, "cloud_grade": "B"},
    "00071434": {"area": "northwest", "part": "north_west", "off_nadir_deg": 17.3, "sun_elevation_deg": 65.0, "cloud_grade": "A"},
    "00048761": {"area": "west", "part": "west_sector6", "off_nadir_deg": 17.3, "sun_elevation_deg": 65.0, "cloud_grade": "A"},
    "00067946": {"area": "northeast", "part": "north_east", "off_nadir_deg": 24.5, "sun_elevation_deg": 63.2, "cloud_grade": "C"},
    "00046443": {"area": "east", "part": "east", "off_nadir_deg": 24.5, "sun_elevation_deg": 63.2, "cloud_grade": "C"},
}

BUCHAREST_CENTER_LAT = 44.4375
BUCHAREST_CENTER_LON = 26.0570


# ---------------------------------------------------------------------------
# Pure physics, astronomy & projection maths (unit-testable with numpy only)
# ---------------------------------------------------------------------------
def circular_mean_deg(angles_deg: Sequence[float]) -> float:
    """Circular mean of azimuth angles in degrees, returned in [0, 360)."""
    vals = [float(a) for a in angles_deg if a is not None and not math.isnan(float(a))]
    if not vals:
        return float("nan")
    rads = np.radians(vals)
    mean_rad = math.atan2(float(np.mean(np.sin(rads))), float(np.mean(np.cos(rads))))
    return mean_rad * (180.0 / math.pi) % 360.0


def off_nadir_to_incidence_deg(
    off_nadir_deg: float | None,
    altitude_km: float = DEFAULT_SAT_ALTITUDE_KM["kompsat"],
    earth_radius_km: float = EARTH_MEAN_RADIUS_KM,
) -> float | None:
    """Convert spacecraft off-nadir angle to ground incidence (view zenith) angle.

    Because Earth is curved, the viewing angle from the local vertical at the
    target (`incidence_deg`) exceeds the off-nadir angle at the satellite:
        sin(incidence) = ((R + H) / R) * sin(off_nadir)
    """
    if off_nadir_deg is None or math.isnan(off_nadir_deg):
        return None
    sin_inc = ((float(earth_radius_km) + float(altitude_km)) / float(earth_radius_km)) * math.sin(
        math.radians(abs(float(off_nadir_deg)))
    )
    if sin_inc > 1.0:
        return None
    return math.degrees(math.asin(sin_inc))


def parallax_factor(incidence_deg: float | None) -> float | None:
    """Return tan(theta_inc) for a ground incidence (view zenith) angle in degrees."""
    if incidence_deg is None or math.isnan(incidence_deg):
        return None
    return math.tan(math.radians(float(incidence_deg)))


def relief_displacement_m(height_m: float, incidence_deg: float) -> float:
    """Horizontal radial displacement Delta_d = h * tan(theta_inc) on a flat DTM."""
    return float(height_m) * math.tan(math.radians(float(incidence_deg)))


def parallax_vector_per_m(
    incidence_deg: float | None,
    sat_azimuth_deg: float | None,
) -> tuple[float, float] | None:
    """(dx_east, dy_north) displacement per 1 m of tree height in EPSG:32635.

    Physical convention: `incidence_deg` is the ground incidence (view zenith)
    angle measured from the local vertical at the target, and `sat_azimuth_deg`
    is the target-to-satellite azimuth measured clockwise from North (0 = North,
    90 = East). On a bare-earth DTM, an elevated tree top projects radially AWAY
    from the satellite nadir point, along `(sat_azimuth_deg + 180) % 360`.
    """
    if (
        incidence_deg is None
        or sat_azimuth_deg is None
        or math.isnan(incidence_deg)
        or math.isnan(sat_azimuth_deg)
    ):
        return None
    t = math.tan(math.radians(float(incidence_deg)))
    lean_az_rad = math.radians((float(sat_azimuth_deg) + 180.0) % 360.0)
    dx_east = t * math.sin(lean_az_rad)
    dy_north = t * math.cos(lean_az_rad)
    return dx_east, dy_north


def differential_parallax_summary(
    incidence_ref_deg: float,
    sat_az_ref_deg: float | None,
    incidence_tgt_deg: float,
    sat_az_tgt_deg: float | None,
    reference_tree_h_m: float = 20.0,
    off_nadir_ref_deg: float | None = None,
    off_nadir_tgt_deg: float | None = None,
) -> dict[str, object]:
    """Compute scalar and 2D vector parallax differences (target minus reference) using ground incidence angles."""
    tan_ref = math.tan(math.radians(incidence_ref_deg))
    tan_tgt = math.tan(math.radians(incidence_tgt_deg))
    out: dict[str, object] = {
        "incidence_ref_deg": round(float(incidence_ref_deg), 4),
        "incidence_tgt_deg": round(float(incidence_tgt_deg), 4),
        "theta_ref_deg": round(float(incidence_ref_deg), 4),
        "theta_tgt_deg": round(float(incidence_tgt_deg), 4),
        "tan_theta_ref": round(tan_ref, 6),
        "tan_theta_tgt": round(tan_tgt, 6),
        "delta_tan_scalar": round(tan_tgt - tan_ref, 6),
        "reference_tree_h_m": reference_tree_h_m,
        "displacement_ref_m": round(reference_tree_h_m * tan_ref, 3),
        "displacement_tgt_m": round(reference_tree_h_m * tan_tgt, 3),
        "delta_radial_displacement_m": round(reference_tree_h_m * (tan_tgt - tan_ref), 3),
    }
    if off_nadir_ref_deg is not None:
        out["off_nadir_ref_deg"] = round(float(off_nadir_ref_deg), 4)
    if off_nadir_tgt_deg is not None:
        out["off_nadir_tgt_deg"] = round(float(off_nadir_tgt_deg), 4)
    v_ref = parallax_vector_per_m(incidence_ref_deg, sat_az_ref_deg)
    v_tgt = parallax_vector_per_m(incidence_tgt_deg, sat_az_tgt_deg)
    if v_ref is not None and v_tgt is not None:
        ddx = v_tgt[0] - v_ref[0]
        ddy = v_tgt[1] - v_ref[1]
        mag = math.hypot(ddx, ddy)
        az = math.degrees(math.atan2(ddx, ddy)) % 360.0
        out["vector_per_m"] = {
            "dx_east_per_m": round(ddx, 6),
            "dy_north_per_m": round(ddy, 6),
            "magnitude_per_m": round(mag, 6),
            "shift_azimuth_deg": round(az, 2),
        }
        out["vector_tree_shift_m"] = {
            "dx_east_m": round(reference_tree_h_m * ddx, 3),
            "dy_north_m": round(reference_tree_h_m * ddy, 3),
            "magnitude_m": round(reference_tree_h_m * mag, 3),
        }
    return out


def solar_position(
    date_iso: str,
    time_utc: str,
    lat_deg: float = BUCHAREST_CENTER_LAT,
    lon_deg: float = BUCHAREST_CENTER_LON,
) -> tuple[float, float]:
    """Compute (sun_elevation_deg, sun_azimuth_deg) from UTC date/time and lat/lon.

    Uses standard NOAA solar geometry equations (accurate to ~0.05 deg).
    """
    clean_t = time_utc.strip().rstrip("Z")
    fmt = "%H:%M:%S.%f" if "." in clean_t else "%H:%M:%S"
    if clean_t.count(":") == 1:
        fmt = "%H:%M"
    t_obj = dt.datetime.strptime(f"{date_iso} {clean_t}", f"%Y-%m-%d {fmt}")
    # Julian Day & Julian Century from J2000.0
    a = (14 - t_obj.month) // 12
    y = t_obj.year + 4800 - a
    m = t_obj.month + 12 * a - 3
    jdn = t_obj.day + (153 * m + 2) // 5 + 365 * y + y // 4 - y // 100 + y // 400 - 32045
    day_frac = (t_obj.hour - 12.0) / 24.0 + t_obj.minute / 1440.0 + (t_obj.second + t_obj.microsecond / 1e6) / 86400.0
    jd = jdn + day_frac
    jc = (jd - 2451545.0) / 36525.0

    geom_mean_lon = (280.46646 + jc * (36000.76983 + jc * 0.0003032)) % 360.0
    geom_mean_anom = 357.52911 + jc * (35999.05029 - 0.0001537 * jc)
    eccent = 0.016708634 - jc * (0.000042037 + 0.0000001267 * jc)

    m_rad = math.radians(geom_mean_anom)
    sun_eq_ctr = (
        math.sin(m_rad) * (1.914602 - jc * (0.004817 + 0.000014 * jc))
        + math.sin(2 * m_rad) * (0.019993 - 0.000101 * jc)
        + math.sin(3 * m_rad) * 0.000289
    )
    sun_true_lon = geom_mean_lon + sun_eq_ctr
    omega = 125.04 - 1934.136 * jc
    sun_app_lon = sun_true_lon - 0.00569 - 0.00478 * math.sin(math.radians(omega))

    mean_obliq = 23.0 + (26.0 + (21.448 - jc * (46.815 + jc * (0.00059 - jc * 0.001813))) / 60.0) / 60.0
    obliq_corr = mean_obliq + 0.00256 * math.cos(math.radians(omega))

    declin_rad = math.asin(math.sin(math.radians(obliq_corr)) * math.sin(math.radians(sun_app_lon)))
    var_y = math.tan(math.radians(obliq_corr / 2.0)) ** 2
    l0_rad = math.radians(geom_mean_lon)
    eq_of_time_min = 4.0 * math.degrees(
        var_y * math.sin(2 * l0_rad)
        - 2.0 * eccent * math.sin(m_rad)
        + 4.0 * eccent * var_y * math.sin(m_rad) * math.cos(2 * l0_rad)
        - 0.5 * var_y * var_y * math.sin(4 * l0_rad)
        - 1.25 * eccent * eccent * math.sin(2 * m_rad)
    )

    utc_minutes = t_obj.hour * 60.0 + t_obj.minute + (t_obj.second + t_obj.microsecond / 1e6) / 60.0
    true_solar_time_min = (utc_minutes + eq_of_time_min + 4.0 * lon_deg) % 1440.0
    hour_angle_deg = true_solar_time_min / 4.0 - 180.0
    if hour_angle_deg < -180.0:
        hour_angle_deg += 360.0

    lat_rad = math.radians(lat_deg)
    ha_rad = math.radians(hour_angle_deg)
    cos_zenith = (
        math.sin(lat_rad) * math.sin(declin_rad)
        + math.cos(lat_rad) * math.cos(declin_rad) * math.cos(ha_rad)
    )
    cos_zenith = max(-1.0, min(1.0, cos_zenith))
    zenith_rad = math.acos(cos_zenith)
    zenith_deg = math.degrees(zenith_rad)
    elevation_deg = 90.0 - zenith_deg

    if zenith_rad > 1e-9:
        cos_az = (math.sin(declin_rad) - math.sin(lat_rad) * cos_zenith) / (
            math.cos(lat_rad) * math.sin(zenith_rad)
        )
        cos_az = max(-1.0, min(1.0, cos_az))
        az_deg = math.degrees(math.acos(cos_az))
        if hour_angle_deg > 0:
            az_deg = (360.0 - az_deg) % 360.0
    else:
        az_deg = 180.0
    return elevation_deg, az_deg


def wgs84_to_utm35n_xy(lon_deg: np.ndarray | float, lat_deg: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """Project WGS84 (EPSG:4326) lon/lat degrees to EPSG:32635 (UTM Zone 35N) metres.

    Uses pyproj when available; otherwise uses exact Snyder Transverse Mercator
    series on the WGS84 ellipsoid (< 1 mm accuracy across Romania).
    """
    lon_arr = np.asarray(lon_deg, dtype=np.float64)
    lat_arr = np.asarray(lat_deg, dtype=np.float64)
    try:
        from pyproj import Transformer

        tr = Transformer.from_crs("EPSG:4326", TARGET_CRS, always_xy=True)
        return tr.transform(lon_arr, lat_arr)
    except ImportError:
        pass

    a = 6378137.0
    f = 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    ep2 = e2 / (1.0 - e2)
    k0 = 0.9996
    lon0 = math.radians(27.0)  # UTM Zone 35 central meridian = 27 deg E

    phi = np.radians(lat_arr)
    lam = np.radians(lon_arr)
    sin_phi = np.sin(phi)
    cos_phi = np.cos(phi)
    tan_phi = np.tan(phi)

    n = a / np.sqrt(1.0 - e2 * sin_phi * sin_phi)
    t = tan_phi * tan_phi
    c = ep2 * cos_phi * cos_phi
    aa = cos_phi * (lam - lon0)

    e4 = e2 * e2
    e6 = e4 * e2
    m = a * (
        (1.0 - e2 / 4.0 - 3.0 * e4 / 64.0 - 5.0 * e6 / 256.0) * phi
        - (3.0 * e2 / 8.0 + 3.0 * e4 / 32.0 + 45.0 * e6 / 1024.0) * np.sin(2.0 * phi)
        + (15.0 * e4 / 256.0 + 45.0 * e6 / 1024.0) * np.sin(4.0 * phi)
        - (35.0 * e6 / 3072.0) * np.sin(6.0 * phi)
    )

    easting = 500000.0 + k0 * n * (
        aa
        + (1.0 - t + c) * (aa ** 3) / 6.0
        + (5.0 - 18.0 * t + t * t + 72.0 * c - 58.0 * ep2) * (aa ** 5) / 120.0
    )
    northing = k0 * (
        m
        + n * tan_phi * (
            (aa ** 2) / 2.0
            + (5.0 - t + 9.0 * c + 4.0 * c * c) * (aa ** 4) / 24.0
            + (61.0 - 58.0 * t + t * t + 600.0 * c - 330.0 * ep2) * (aa ** 6) / 720.0
        )
    )
    return easting, northing


# ---------------------------------------------------------------------------
# Scene metadata dataclass & XML parsers
# ---------------------------------------------------------------------------
@dataclass
class SceneRecord:
    scene_id: str
    sensor: str
    date: str
    time_utc: str
    off_nadir_deg: float | None
    incidence_deg: float | None
    sat_azimuth_deg: float | None
    sun_elevation_deg: float | None
    sun_azimuth_deg: float | None
    native_gsd_m: float
    cloud_grade: str
    source_file: str
    area: str = ""
    radiance_calibration: dict[str, dict[str, float]] = field(default_factory=dict)
    band_files: dict[str, str] = field(default_factory=dict)
    footprint_utm35: list[tuple[float, float]] = field(default_factory=list)
    extra: dict[str, object] = field(default_factory=dict)

    def to_csv_row(self) -> dict[str, str]:
        def _fmt(val: float | None, ndigits: int = 2) -> str:
            if val is None or (isinstance(val, float) and math.isnan(val)):
                return ""
            return f"{val:.{ndigits}f}"

        return {
            "scene_id": self.scene_id,
            "sensor": self.sensor,
            "date": self.date,
            "time_utc": self.time_utc,
            "off_nadir_deg": _fmt(self.off_nadir_deg, 2),
            "incidence_deg": _fmt(self.incidence_deg, 2),
            "sat_azimuth_deg": _fmt(self.sat_azimuth_deg, 2),
            "sun_elevation_deg": _fmt(self.sun_elevation_deg, 2),
            "sun_azimuth_deg": _fmt(self.sun_azimuth_deg, 2),
            "native_gsd_m": _fmt(self.native_gsd_m, 2),
            "cloud_grade": self.cloud_grade or "",
            "source_file": self.source_file,
        }


def _strip_xml_namespaces(xml_text: str) -> ET.Element:
    root = ET.fromstring(xml_text)
    for elem in root.iter():
        if "}" in elem.tag:
            elem.tag = elem.tag.split("}", 1)[1]
    return root


def _find_first_float(root: ET.Element, tag_candidates: Sequence[str]) -> float | None:
    """Case-insensitive lookup of the first finite float matching any candidate tag path or leaf."""
    by_lower: dict[str, list[str]] = {}
    for elem in root.iter():
        txt = (elem.text or "").strip()
        if txt:
            by_lower.setdefault(elem.tag.lower(), []).append(txt)

    for cand in tag_candidates:
        if "/" in cand:
            xpath = cand if cand.startswith(".//") else f".//{cand}"
            found = root.find(xpath)
            if found is not None and found.text:
                try:
                    return float(found.text.strip())
                except ValueError:
                    pass
            continue
        vals = by_lower.get(cand.lower(), [])
        for raw in vals:
            try:
                return float(raw)
            except ValueError:
                continue
    return None


def _find_first_text(root: ET.Element, tag_candidates: Sequence[str]) -> str | None:
    by_lower: dict[str, list[str]] = {}
    for elem in root.iter():
        txt = (elem.text or "").strip()
        if txt:
            by_lower.setdefault(elem.tag.lower(), []).append(txt)
    for cand in tag_candidates:
        if "/" in cand:
            xpath = cand if cand.startswith(".//") else f".//{cand}"
            found = root.find(xpath)
            if found is not None and found.text and found.text.strip():
                return found.text.strip()
            continue
        vals = by_lower.get(cand.lower(), [])
        if vals:
            return vals[0]
    return None


def parse_kompsat_tile_id(text: str) -> dict[str, str]:
    """Extract date, UTC time, orbit, and frame from K3A_YYYYMMDDHHMMSS_<orbit>_<frame>_L1G."""
    m = re.search(r"K3A_(\d{8})(\d{6})_(\d+)_(\d+)_L1G", text, flags=re.IGNORECASE)
    if not m:
        return {}
    ymd, hms, orbit, frame = m.groups()
    date_iso = f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:8]}"
    time_utc = f"{hms[:2]}:{hms[2:4]}:{hms[4:6]}"
    known = KOMPSAT_KNOWN_FRAMES.get(frame, {})
    area = str(known.get("area", f"f{frame}"))
    return {
        "date": date_iso,
        "time_utc": time_utc,
        "ymd": ymd,
        "orbit": orbit,
        "frame": frame,
        "area": area,
        "scene_id": f"kompsat_{area}_{ymd}",
    }


def _parse_datetime_string(raw: str) -> tuple[str, str] | None:
    """Parse KARI/ISO timestamp strings into (YYYY-MM-DD, HH:MM:SS)."""
    s = raw.strip()
    m_iso = re.search(r"(\d{4})-(\d{2})-(\d{2})[T\s_](\d{2}):(\d{2}):(\d{2})", s)
    if m_iso:
        y, mo, d, hh, mm, ss = m_iso.groups()
        return f"{y}-{mo}-{d}", f"{hh}:{mm}:{ss}"
    m_compact = re.search(r"(\d{4})(\d{2})(\d{2})[T\s_]?(\d{2})(\d{2})(\d{2})", s)
    if m_compact:
        y, mo, d, hh, mm, ss = m_compact.groups()
        return f"{y}-{mo}-{d}", f"{hh}:{mm}:{ss}"
    return None


def parse_kompsat_aux_xml(
    xml_input: Path | str,
    source_name: str | None = None,
    rel_source: str | None = None,
) -> SceneRecord:
    """Parse a KOMPSAT-3A *_Aux.xml file (or XML string) into a SceneRecord."""
    if isinstance(xml_input, Path):
        xml_text = xml_input.read_text(encoding="utf-8", errors="replace")
        src_label = rel_source or xml_input.name
        hint = source_name or str(xml_input)
    else:
        xml_text = xml_input
        src_label = rel_source or (source_name or "kompsat_aux.xml")
        hint = source_name or src_label

    root = _strip_xml_namespaces(xml_text)
    prod_id = _find_first_text(root, ("ProductName", "SceneID", "GranuleID", "FileName")) or hint
    id_info = parse_kompsat_tile_id(prod_id) or parse_kompsat_tile_id(hint)

    # Date & UTC time
    date_iso = id_info.get("date", "")
    time_utc = id_info.get("time_utc", "")
    raw_dt = _find_first_text(
        root,
        (
            "ImagingTime/Start",
            "CenterTime",
            "SceneCenterTime",
            "UTCTime",
            "AcquisitionDateTime",
            "StartTime",
        ),
    )
    if raw_dt:
        parsed_dt = _parse_datetime_string(raw_dt)
        if parsed_dt:
            if not date_iso:
                date_iso = parsed_dt[0]
            if not time_utc:
                time_utc = parsed_dt[1]

    # Spacecraft off-nadir angle vs. ground target incidence (view zenith) angle:
    # keep off_nadir strictly as the angle at the satellite (<Angle>/<OffNadir> or Roll/Pitch),
    # and fill incidence_deg from <Angle>/<Incidence> (or spherical Earth conversion if absent).
    off_nadir = _find_first_float(
        root,
        (
            "Angle/OffNadir",
            "OffNadirAngle",
            "OffNadir",
            "TiltAngle",
        ),
    )
    if off_nadir is None:
        roll = _find_first_float(root, ("RollTiltAngle", "RollAngle", "Angle/Roll"))
        pitch = _find_first_float(root, ("PitchTiltAngle", "PitchAngle", "Angle/Pitch"))
        if roll is not None and pitch is not None:
            cos_total = math.cos(math.radians(roll)) * math.cos(math.radians(pitch))
            off_nadir = math.degrees(math.acos(max(-1.0, min(1.0, cos_total))))
        elif roll is not None:
            off_nadir = abs(roll)
    if off_nadir is not None:
        off_nadir = abs(off_nadir)

    incidence = _find_first_float(
        root,
        (
            "Angle/Incidence",
            "IncidenceAngle",
            "ViewingIncidenceAngle",
        ),
    )
    if incidence is None:
        elev = _find_first_float(root, ("Angle/Elevation", "SatelliteElevation", "ElevationAngle"))
        if elev is not None and 30.0 <= elev <= 90.0:
            incidence = 90.0 - elev
    if incidence is not None:
        incidence = abs(incidence)

    sat_alt_km = _find_first_float(
        root,
        ("SatellitePosition/Altitude", "SatelliteAltitude", "Altitude"),
    )
    if sat_alt_km is not None and sat_alt_km > 10_000.0:
        sat_alt_km = sat_alt_km / 1000.0
    if sat_alt_km is None or not (100.0 <= sat_alt_km <= 2000.0):
        sat_alt_km = DEFAULT_SAT_ALTITUDE_KM["kompsat"]

    sat_az = _find_first_float(
        root,
        (
            "Angle/Azimuth",
            "SatelliteAzimuth",
            "SatelliteAzimuthAngle",
            "AzimuthAngle",
            "ViewingAzimuthAngle",
        ),
    )
    if sat_az is not None:
        sat_az = sat_az % 360.0

    sun_elev = _find_first_float(
        root,
        ("SunAngle/Elevation", "SunElevation", "SolarElevation", "SolarElevationAngle", "SunElevationAngle"),
    )
    sun_az = _find_first_float(
        root,
        ("SunAngle/Azimuth", "SunAzimuth", "SolarAzimuth", "SolarAzimuthAngle", "SunAzimuthAngle"),
    )
    if sun_az is not None:
        sun_az = sun_az % 360.0

    # Radiance calibration per band (Data Guide §3.4 & §10.3)
    radiance_cal: dict[str, dict[str, float]] = {}
    img_elem = root.find(".//Image")
    band_containers = list(img_elem) if img_elem is not None else list(root.findall(".//Band"))
    for b_elem in band_containers:
        color = (
            b_elem.findtext("ImageColor")
            or b_elem.findtext("BandName")
            or b_elem.attrib.get("name", "")
        ).strip()
        gain_txt = b_elem.findtext("RadianceConversion/Gain") or b_elem.findtext("Gain")
        off_txt = b_elem.findtext("RadianceConversion/Offset") or b_elem.findtext("Offset")
        if color and gain_txt and off_txt:
            norm_color = "NIR" if "near" in color.lower() or color.upper() in ("N", "NIR") else color.capitalize()
            try:
                radiance_cal[norm_color] = {"gain": float(gain_txt), "offset": float(off_txt)}
            except ValueError:
                pass

    # Cloud grade / cover
    cloud_grade = _find_first_text(root, ("CloudGrade", "CloudQuality", "CloudCoverGrade")) or ""
    if not cloud_grade:
        cloud_pct = _find_first_float(root, ("CloudCover", "CloudCoverage", "CloudRate"))
        if cloud_pct is not None:
            cloud_grade = f"{cloud_pct:.1f}%"

    # Known KARI frame table fallback / enrichment
    frame = id_info.get("frame", "")
    known = KOMPSAT_KNOWN_FRAMES.get(frame, {})
    if off_nadir is None and "off_nadir_deg" in known:
        off_nadir = float(known["off_nadir_deg"])
    if incidence is None and off_nadir is not None:
        incidence = off_nadir_to_incidence_deg(off_nadir, altitude_km=sat_alt_km)
    if sun_elev is None and "sun_elevation_deg" in known:
        sun_elev = float(known["sun_elevation_deg"])
    if not cloud_grade and "cloud_grade" in known:
        cloud_grade = str(known["cloud_grade"])

    if (sun_elev is None or sun_az is None) and date_iso and time_utc:
        calc_el, calc_az = solar_position(date_iso, time_utc)
        if sun_elev is None:
            sun_elev = calc_el
        if sun_az is None:
            sun_az = calc_az

    # Corner coordinates in XML if present
    footprint_utm: list[tuple[float, float]] = []
    corner_latlons: list[tuple[float, float]] = []
    for tag_pair in (
        ("UpperLeftLatitude", "UpperLeftLongitude"),
        ("UpperRightLatitude", "UpperRightLongitude"),
        ("LowerRightLatitude", "LowerRightLongitude"),
        ("LowerLeftLatitude", "LowerLeftLongitude"),
    ):
        lat_v = _find_first_float(root, (tag_pair[0],))
        lon_v = _find_first_float(root, (tag_pair[1],))
        if lat_v is not None and lon_v is not None:
            corner_latlons.append((lon_v, lat_v))
    if len(corner_latlons) == 4:
        lons = [p[0] for p in corner_latlons]
        lats = [p[1] for p in corner_latlons]
        xs, ys = wgs84_to_utm35n_xy(lons, lats)
        footprint_utm = [(float(x), float(y)) for x, y in zip(xs, ys)]
        footprint_utm.append(footprint_utm[0])

    ymd = date_iso.replace("-", "") if date_iso else "unknown"
    area = id_info.get("area", "bucharest")
    scene_id = id_info.get("scene_id") or f"kompsat_{area}_{ymd}"

    return SceneRecord(
        scene_id=scene_id,
        sensor="kompsat",
        date=date_iso,
        time_utc=time_utc,
        off_nadir_deg=off_nadir,
        incidence_deg=incidence,
        sat_azimuth_deg=sat_az,
        sun_elevation_deg=sun_elev,
        sun_azimuth_deg=sun_az,
        native_gsd_m=0.55,
        cloud_grade=cloud_grade,
        source_file=src_label,
        area=area,
        radiance_calibration=radiance_cal,
        footprint_utm35=footprint_utm,
        extra={
            "frame": frame,
            "orbit": id_info.get("orbit", ""),
            "satellite_altitude_km": sat_alt_km,
        },
    )


def parse_dimap_xml(
    xml_input: Path | str,
    sensor_override: str | None = None,
    area_override: str = "groz",
    rel_source: str | None = None,
) -> SceneRecord:
    """Parse an Airbus DIMAP v2 metadata file (Pléiades Neo or SPOT 7 DIM_*.XML)."""
    if isinstance(xml_input, Path):
        xml_text = xml_input.read_text(encoding="utf-8", errors="replace")
        src_label = rel_source or xml_input.name
        hint = str(xml_input)
    else:
        xml_text = xml_input
        src_label = rel_source or "DIM_AIRBUS.XML"
        hint = src_label

    root = _strip_xml_namespaces(xml_text)

    mission = (_find_first_text(root, ("MISSION", "PLATFORM", "MISSION_INDEX")) or hint).upper()
    if sensor_override:
        sensor = sensor_override
    elif "SPOT" in mission:
        sensor = "spot7"
    else:
        sensor = "pleiades"

    native_gsd = 1.50 if sensor == "spot7" else 0.30

    date_iso = _find_first_text(root, ("IMAGING_DATE",)) or ""
    raw_time = _find_first_text(root, ("IMAGING_TIME",)) or ""
    time_utc = raw_time.rstrip("Z").split(".")[0] if raw_time else ""

    # Located geometric values across the scene grid.
    # DIMAP INCIDENCE_ANGLE is the ground target incidence angle, whereas VIEWING_ANGLE
    # (when provided, e.g. Pléiades Neo DIMAP v2) is the true spacecraft off-nadir angle.
    inc_vals: list[float] = []
    view_vals: list[float] = []
    alt_vals: list[float] = []
    sat_az_vals: list[float] = []
    sun_el_vals: list[float] = []
    sun_az_vals: list[float] = []

    for loc in root.findall(".//Located_Geometric_Values"):
        for tag, bucket in (
            ("INCIDENCE_ANGLE", inc_vals),
            ("VIEWING_ANGLE", view_vals),
            ("SATELLITE_ALTITUDE", alt_vals),
            ("AZIMUTH_ANGLE", sat_az_vals),
            ("SUN_ELEVATION", sun_el_vals),
            ("SUN_AZIMUTH", sun_az_vals),
        ):
            el = loc.find(f".//{tag}")
            if el is not None and el.text:
                try:
                    bucket.append(float(el.text.strip()))
                except ValueError:
                    pass

    raw_off_nadir = (
        float(np.mean(np.abs(view_vals)))
        if view_vals
        else _find_first_float(root, ("VIEWING_ANGLE", "OFF_NADIR_ANGLE"))
    )
    off_nadir = abs(raw_off_nadir) if raw_off_nadir is not None else None

    raw_incidence = (
        float(np.mean(np.abs(inc_vals)))
        if inc_vals
        else _find_first_float(root, ("INCIDENCE_ANGLE",))
    )
    incidence = abs(raw_incidence) if raw_incidence is not None else None

    sat_alt_km = float(np.mean(alt_vals)) if alt_vals else _find_first_float(root, ("SATELLITE_ALTITUDE",))
    if sat_alt_km is not None and sat_alt_km > 10_000.0:
        sat_alt_km = sat_alt_km / 1000.0
    if sat_alt_km is None or not (100.0 <= sat_alt_km <= 2000.0):
        sat_alt_km = DEFAULT_SAT_ALTITUDE_KM.get(sensor, 620.0)

    if incidence is None and off_nadir is not None:
        incidence = off_nadir_to_incidence_deg(off_nadir, altitude_km=sat_alt_km)

    sat_az = circular_mean_deg(sat_az_vals) if sat_az_vals else _find_first_float(root, ("AZIMUTH_ANGLE", "ORIENTATION_ANGLE"))
    sun_elev = float(np.mean(sun_el_vals)) if sun_el_vals else _find_first_float(root, ("SUN_ELEVATION",))
    sun_az = circular_mean_deg(sun_az_vals) if sun_az_vals else _find_first_float(root, ("SUN_AZIMUTH",))

    if (sun_elev is None or (isinstance(sun_elev, float) and math.isnan(sun_elev))) and date_iso and time_utc:
        sun_elev, sun_az_calc = solar_position(date_iso, time_utc)
        if sun_az is None or math.isnan(sun_az):
            sun_az = sun_az_calc

    cloud_pct = _find_first_float(root, ("CLOUD_COVERAGE", "Cloud_Coverage"))
    cloud_grade = f"{cloud_pct:.2f}%" if cloud_pct is not None else "A"

    # Dataset_Frame or Dataset_Extent vertices in WGS84 -> EPSG:32635
    verts_lonlat: list[tuple[float, float]] = []
    for container_tag, lon_tag, lat_tag in (
        (".//Dataset_Frame", "FRAME_LON", "FRAME_LAT"),
        (".//Dataset_Extent", "LON", "LAT"),
    ):
        frame_elem = root.find(container_tag)
        if frame_elem is not None:
            for v in frame_elem.findall("Vertex"):
                lon_txt = v.findtext(lon_tag)
                lat_txt = v.findtext(lat_tag)
                if lon_txt and lat_txt:
                    try:
                        verts_lonlat.append((float(lon_txt), float(lat_txt)))
                    except ValueError:
                        pass
        if len(verts_lonlat) >= 3:
            break

    footprint_utm: list[tuple[float, float]] = []
    if len(verts_lonlat) >= 3:
        lons = [p[0] for p in verts_lonlat]
        lats = [p[1] for p in verts_lonlat]
        xs, ys = wgs84_to_utm35n_xy(lons, lats)
        footprint_utm = [(float(x), float(y)) for x, y in zip(xs, ys)]
        if footprint_utm[0] != footprint_utm[-1]:
            footprint_utm.append(footprint_utm[0])

    ymd = date_iso.replace("-", "") if date_iso else "unknown"
    scene_id = f"{sensor}_{area_override}_{ymd}"

    return SceneRecord(
        scene_id=scene_id,
        sensor=sensor,
        date=date_iso,
        time_utc=time_utc,
        off_nadir_deg=off_nadir,
        incidence_deg=incidence,
        sat_azimuth_deg=sat_az,
        sun_elevation_deg=sun_elev,
        sun_azimuth_deg=sun_az,
        native_gsd_m=native_gsd,
        cloud_grade=cloud_grade,
        source_file=src_label,
        area=area_override,
        footprint_utm35=footprint_utm,
        extra={"satellite_altitude_km": sat_alt_km},
    )


def parse_spot7_without_dim(
    raster_path: Path,
    cfg_spot: dict | None = None,
    rel_source: str | None = None,
) -> SceneRecord:
    """Build a SPOT 7 SceneRecord when only SPOT7_YYYYMMDDHHMMSSd*.tif/.JP2 is delivered."""
    cfg_spot = cfg_spot or {}
    m = re.search(r"SPOT7_(\d{8})(\d{6})(\d?)", raster_path.name, flags=re.IGNORECASE)
    if m:
        ymd, hms, tenth = m.groups()
        date_iso = f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:8]}"
        sec = f"{hms[4:6]}.{tenth}" if tenth else hms[4:6]
        time_utc = f"{hms[:2]}:{hms[2:4]}:{sec}"
    else:
        date_iso = str(cfg_spot.get("date", "2021-08-20"))
        time_utc = str(cfg_spot.get("time_utc", "08:43:37"))
        ymd = date_iso.replace("-", "")

    sun_el, sun_az = solar_position(date_iso, time_utc)
    off_nadir = cfg_spot.get("off_nadir_deg")
    incidence = cfg_spot.get("incidence_deg")
    sat_az = cfg_spot.get("sat_azimuth_deg")
    off_nadir_f = float(off_nadir) if off_nadir is not None else None
    incidence_f = float(incidence) if incidence is not None else None
    if incidence_f is None and off_nadir_f is not None:
        alt_km = float(cfg_spot.get("altitude_km", DEFAULT_SAT_ALTITUDE_KM["spot7"]))
        incidence_f = off_nadir_to_incidence_deg(off_nadir_f, altitude_km=alt_km)

    return SceneRecord(
        scene_id=f"spot7_groz_{ymd}",
        sensor="spot7",
        date=date_iso,
        time_utc=time_utc.split(".")[0],
        off_nadir_deg=off_nadir_f,
        incidence_deg=incidence_f,
        sat_azimuth_deg=float(sat_az) if sat_az is not None else None,
        sun_elevation_deg=sun_el,
        sun_azimuth_deg=sun_az,
        native_gsd_m=float(cfg_spot.get("native_gsd_m", 1.50)),
        cloud_grade=str(cfg_spot.get("cloud_grade", "A")),
        source_file=rel_source or raster_path.name,
        area="groz",
        band_files={"RGBN": str(raster_path)},
    )


# ---------------------------------------------------------------------------
# Geospatial footprint & AOI helpers (lazy shapely / geopandas / rasterio)
# ---------------------------------------------------------------------------
def _largest_polygon(geom):
    """Keep the exterior-valid largest Polygon if `geom` is a MultiPolygon or GeometryCollection."""
    if geom.is_empty:
        return geom
    if geom.geom_type == "Polygon":
        return geom
    polys = [g for g in getattr(geom, "geoms", []) if g.geom_type == "Polygon" and not g.is_empty]
    if not polys:
        return geom
    return max(polys, key=lambda g: g.area)


def _raster_valid_polygon_utm35(raster_path: Path, max_dim: int = 1024):
    """Extract the true valid (DN > 0) polygon of a raster in EPSG:32635 using a decimated read."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.features import shapes
    from rasterio.transform import Affine
    from shapely.geometry import shape
    from shapely.ops import unary_union

    with rasterio.open(raster_path) as src:
        scale = max(src.width / max_dim, src.height / max_dim, 1.0)
        out_w = max(16, int(round(src.width / scale)))
        out_h = max(16, int(round(src.height / scale)))
        arr = src.read(1, out_shape=(out_h, out_w), resampling=Resampling.nearest)
        mask = (arr > 0).astype(np.uint8)
        dec_transform = src.transform @ Affine.scale(src.width / out_w, src.height / out_h)
        polys = [shape(g) for g, v in shapes(mask, mask=mask == 1, transform=dec_transform) if v == 1]
        if not polys:
            return None
        merged = unary_union(polys).buffer(0)
        geom = _largest_polygon(merged)
        if src.crs and src.crs.to_string() != TARGET_CRS:
            import geopandas as gpd

            gs = gpd.GeoSeries([geom], crs=src.crs).to_crs(TARGET_CRS)
            geom = gs.iloc[0]
        return geom


def _kompsat_band_files(folder: Path) -> dict[str, str]:
    """Locate pan-sharpened (_PR/_PG/_PB/_PN) or L1G (_R/_G/_B/_N) band GeoTIFFs in `folder`."""
    bands: dict[str, str] = {}
    for code, suffixes in (
        ("R", ("*_PR.tif", "*_PR.TIF", "*_R.tif", "*_R.TIF")),
        ("G", ("*_PG.tif", "*_PG.TIF", "*_G.tif", "*_G.TIF")),
        ("B", ("*_PB.tif", "*_PB.TIF", "*_B.tif", "*_B.TIF")),
        ("NIR", ("*_PN.tif", "*_PN.TIF", "*_N.tif", "*_N.TIF")),
    ):
        for pat in suffixes:
            matches = sorted(folder.glob(pat))
            if matches:
                bands[code] = str(matches[0])
                break
    return bands


def _kompsat_footprint_utm35(folder: Path, rec: SceneRecord):
    """Prefer true valid-pixel (`DN > 0`) rotated footprint so 0-filled corners are never included."""
    from shapely.geometry import Polygon

    if "R" in rec.band_files:
        try:
            r_geom = _raster_valid_polygon_utm35(Path(rec.band_files["R"]))
            if r_geom is not None and not r_geom.is_empty:
                return r_geom
        except Exception as exc:
            LOG.warning("failed extracting raster footprint for %s: %s", rec.scene_id, exc)

    shps = sorted(folder.glob("*.shp"))
    if shps:
        try:
            import geopandas as gpd

            gdf = gpd.read_file(shps[0])
            if not gdf.empty:
                if gdf.crs is None:
                    minx, miny, maxx, maxy = gdf.total_bounds
                    assumed_crs = "EPSG:4326" if (abs(maxx) <= 180.0 and abs(maxy) <= 90.0) else TARGET_CRS
                    gdf = gdf.set_crs(assumed_crs)
                if gdf.crs.to_string() != TARGET_CRS:
                    gdf = gdf.to_crs(TARGET_CRS)
                geom = _largest_polygon(
                    gdf.geometry.union_all() if hasattr(gdf.geometry, "union_all") else gdf.geometry.unary_union
                )
                if not geom.is_empty:
                    return geom
        except Exception as exc:
            LOG.warning("failed reading shapefile %s: %s", shps[0].name, exc)

    if len(rec.footprint_utm35) >= 4:
        return Polygon(rec.footprint_utm35)
    return None


def compute_east_overlap_polygon(poly_2021, poly_2022, erosion_m: float = 10.0):
    """Intersect 2021 and 2022 East footprints in EPSG:32635 and apply an inward margin."""
    inter = poly_2021.intersection(poly_2022)
    if inter.is_empty:
        raise ValueError("2021 and 2022 East footprints do not overlap in EPSG:32635")
    if erosion_m > 0:
        eroded = inter.buffer(-float(erosion_m), join_style=2)
        if not eroded.is_empty:
            inter = eroded
    return _largest_polygon(inter)


def compute_grozavesti_aoi_polygon(
    raw_dir: Path,
    sensor_footprints: Sequence,
    bbox_wgs84: Sequence[float] = (26.053, 44.434, 26.061, 44.441),
    buffer_m: float = 50.0,
    export_crowns_path: Path | None = None,
    overwrite_crowns: bool = False,
):
    """Build Parcul Grozăvești AOI in EPSG:32635 from 06_Vector_Data (or bbox fallback)."""
    from shapely.geometry import Polygon, box

    park_geom = None
    crowns_shp = list(raw_dir.rglob("Coroane_Copaci.shp"))
    park_shp = list(raw_dir.rglob("Parcul-Grozavesti.shp"))

    if crowns_shp or park_shp:
        try:
            import geopandas as gpd

            parts = []
            if crowns_shp:
                gdf_c = gpd.read_file(crowns_shp[0])
                if gdf_c.crs is None:
                    gdf_c = gdf_c.set_crs("EPSG:3857")
                gdf_c = gdf_c.to_crs(TARGET_CRS)
                parts.append(
                    gdf_c.geometry.union_all() if hasattr(gdf_c.geometry, "union_all") else gdf_c.geometry.unary_union
                )

                if export_crowns_path is not None and (overwrite_crowns or not export_crowns_path.exists()):
                    out_c = gdf_c.copy()
                    # INTERFACE.md §8 requires `crown_id` to be a unique integer; Nr_Copac has hierarchical strings like '1.2.3'
                    out_c["crown_id"] = list(range(1, len(out_c) + 1))
                    keep_cols = ["crown_id"] + [c for c in ("Nr_Copac", "PSect_ID", "Nume_Parc") if c in out_c.columns] + ["geometry"]
                    export_crowns_path.parent.mkdir(parents=True, exist_ok=True)
                    out_c[keep_cols].to_file(export_crowns_path, driver="GeoJSON")
                    LOG.info("exported %d park crowns -> %s", len(out_c), export_crowns_path.name)

            if park_shp:
                gdf_p = gpd.read_file(park_shp[0])
                if gdf_p.crs is None:
                    gdf_p = gdf_p.set_crs("EPSG:4326")
                gdf_p = gdf_p.to_crs(TARGET_CRS)
                parts.append(
                    gdf_p.geometry.union_all() if hasattr(gdf_p.geometry, "union_all") else gdf_p.geometry.unary_union
                )

            if parts:
                from shapely.ops import unary_union

                merged = unary_union(parts)
                minx, miny, maxx, maxy = merged.bounds
                park_geom = box(minx - buffer_m, miny - buffer_m, maxx + buffer_m, maxy + buffer_m)
        except Exception as exc:
            LOG.warning("failed reading Parcul Grozavesti shapefiles (%s); using bbox fallback", exc)

    if park_geom is None:
        w, s, e, n = [float(v) for v in bbox_wgs84]
        xs, ys = wgs84_to_utm35n_xy([w, e, e, w], [s, s, n, n])
        park_geom = box(float(np.min(xs)), float(np.min(ys)), float(np.max(xs)), float(np.max(ys)))

    for fp in sensor_footprints:
        if fp is not None and not fp.is_empty and park_geom.intersects(fp):
            park_geom = park_geom.intersection(fp)

    if park_geom.is_empty:
        raise ValueError("Parcul Grozavesti AOI became empty after intersecting sensor footprints")
    return _largest_polygon(park_geom)


def write_single_polygon_geojson(path: Path, poly, properties: dict[str, object] | None = None) -> None:
    """Write a single-polygon EPSG:32635 GeoJSON FeatureCollection without extra dependencies."""
    from shapely.geometry import mapping

    doc = {
        "type": "FeatureCollection",
        "name": path.stem,
        "crs": {"type": "name", "properties": {"name": f"urn:ogc:def:crs:{TARGET_CRS.replace(':', '::')}"}},
        "features": [
            {
                "type": "Feature",
                "properties": properties or {},
                "geometry": mapping(poly),
            }
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Discovery & Main Pipeline
# ---------------------------------------------------------------------------
def load_config(path: Path) -> dict:
    import yaml

    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def discover_scenes(raw_dir: Path, cfg: dict) -> tuple[list[SceneRecord], dict[str, object]]:
    """Scan `raw_dir` for KOMPSAT-3A, Pléiades Neo, and SPOT 7 scenes and footprints."""
    records_by_id: dict[str, SceneRecord] = {}
    footprints_by_id: dict[str, object] = {}

    # 1. KOMPSAT-3A (*_Aux.xml; prefer pan-sharpened folder when both L1G and PS exist)
    aux_files = sorted(raw_dir.rglob("*_Aux.xml")) + sorted(raw_dir.rglob("*_aux.xml"))
    seen_paths: set[Path] = set()
    for aux in aux_files:
        resolved = aux.resolve()
        if resolved in seen_paths:
            continue
        seen_paths.add(resolved)
        rel = str(aux.relative_to(raw_dir)).replace("\\", "/")
        rec = parse_kompsat_aux_xml(aux, source_name=aux.parent.name, rel_source=rel)
        rec.band_files = _kompsat_band_files(aux.parent)
        # Detect whether pan-sharpened (0.55 m) or unsharpened colour (2.20 m)
        r_file = rec.band_files.get("R", "")
        is_pansharpened = "_PR." in Path(r_file).name.upper() or "pansharpen" in str(aux).lower()
        if not is_pansharpened and r_file:
            rec.native_gsd_m = 2.20

        # Verify whether a candidate `groz` KOMPSAT tile actually has valid pixels over Parcul Grozavesti
        fp = _kompsat_footprint_utm35(aux.parent, rec)
        if rec.area == "groz" and fp is not None:
            from shapely.geometry import box

            gx, gy = wgs84_to_utm35n_xy([26.053, 26.061], [44.434, 44.441])
            park_probe = box(float(np.min(gx)), float(np.min(gy)), float(np.max(gx)), float(np.max(gy)))
            cov = fp.intersection(park_probe).area / max(park_probe.area, 1.0)
            if cov < 0.50:
                carol_b = ((cfg.get("role1") or {}).get("carol_park_bounds_utm35")) or [427440.0, 4918150.0, 428340.0, 4919050.0]
                carol_probe = box(*[float(v) for v in carol_b])
                carol_cov = fp.intersection(carol_probe).area / max(carol_probe.area, 1.0)
                new_area = "carol" if carol_cov >= 0.99 else "centrenorth"
                LOG.warning(
                    "KOMPSAT tile %s (%s) covers only %.1f%% of Parcul Grozavesti (rotated nodata corner!) "
                    "— marking area='%s' (Parcul Carol I coverage=%.1f%%)",
                    aux.parent.name,
                    rec.date,
                    100.0 * cov,
                    new_area,
                    100.0 * carol_cov,
                )
                rec.area = new_area
                rec.scene_id = f"kompsat_{new_area}_{rec.date.replace('-', '')}"

        prev = records_by_id.get(rec.scene_id)
        if prev is not None and prev.native_gsd_m <= rec.native_gsd_m:
            continue

        records_by_id[rec.scene_id] = rec
        if fp is not None:
            footprints_by_id[rec.scene_id] = fp

    # 2. Pléiades Neo (DIM_*PNEO*.XML, skipping derived_SNAP_mosaic)
    dim_files = [
        p for p in sorted(raw_dir.rglob("DIM_*.XML")) + sorted(raw_dir.rglob("*.DIM"))
        if "derived_snap_mosaic" not in str(p).lower()
    ]
    for dim in dim_files:
        rel = str(dim.relative_to(raw_dir)).replace("\\", "/")
        rec = parse_dimap_xml(dim, rel_source=rel)
        if rec.sensor == "pleiades":
            rgb_raw = list(dim.parent.glob("*_RGB_*.TIF")) + list(dim.parent.glob("*_RGB_*.tif"))
            ned_raw = list(dim.parent.glob("*_NED_*.TIF")) + list(dim.parent.glob("*_NED_*.tif"))
            rgb_tiles = sorted({p.resolve(): p for p in rgb_raw}.values())
            ned_tiles = sorted({p.resolve(): p for p in ned_raw}.values())
            rec.band_files = {
                "RGB_tiles": json.dumps([str(p) for p in rgb_tiles]),
                "NED_tiles": json.dumps([str(p) for p in ned_tiles]),
            }
        records_by_id[rec.scene_id] = rec
        if len(rec.footprint_utm35) >= 4:
            from shapely.geometry import Polygon

            footprints_by_id[rec.scene_id] = Polygon(rec.footprint_utm35)

    # 3. SPOT 7 (if not already discovered via a DIM file)
    if not any(r.sensor == "spot7" for r in records_by_id.values()):
        spot_candidates = (
            sorted(raw_dir.rglob("SPOT7_*Cropped*.tif"))
            + sorted(raw_dir.rglob("SPOT7_*.tif"))
            + sorted(raw_dir.rglob("SPOT7_*.JP2"))
            + sorted(raw_dir.rglob("SPOT7_*.jp2"))
        )
        if spot_candidates:
            # Prefer Cropped.tif for Parcul Grozavesti speed, keep full JP2 reference too
            chosen = spot_candidates[0]
            rel = str(chosen.relative_to(raw_dir)).replace("\\", "/")
            cfg_spot = (cfg.get("scenes") or {}).get("spot7_groz_2021") or {}
            rec = parse_spot7_without_dim(chosen, cfg_spot=cfg_spot, rel_source=rel)
            all_spot = {p.suffix.upper().lstrip("."): str(p) for p in spot_candidates}
            rec.band_files.update(all_spot)
            records_by_id[rec.scene_id] = rec
            try:
                fp = _raster_valid_polygon_utm35(chosen)
                if fp is not None:
                    footprints_by_id[rec.scene_id] = fp
            except Exception as exc:
                LOG.warning("failed extracting SPOT 7 footprint (%s)", exc)

    ordered = sorted(records_by_id.values(), key=lambda r: (r.sensor, r.date, r.scene_id))
    return ordered, footprints_by_id


def write_scene_metadata_csv(path: Path, records: Iterable[SceneRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(CSV_COLUMNS))
        writer.writeheader()
        for rec in records:
            writer.writerow(rec.to_csv_row())


def build_parallax_summary(records: Sequence[SceneRecord], cfg: dict) -> dict[str, object]:
    default_rad = ((cfg.get("role1") or {}).get("kompsat_radiance_default")) or {}
    scenes_out: dict[str, object] = {}
    by_id = {r.scene_id: r for r in records}

    for rec in records:
        t_val = parallax_factor(rec.incidence_deg)
        vec = parallax_vector_per_m(rec.incidence_deg, rec.sat_azimuth_deg)
        rad = rec.radiance_calibration or (default_rad if rec.sensor == "kompsat" else {})
        scenes_out[rec.scene_id] = {
            **rec.to_csv_row(),
            "tan_theta": round(t_val, 6) if t_val is not None else None,
            "displacement_20m_tree_m": round(20.0 * t_val, 3) if t_val is not None else None,
            "parallax_vector_per_m": (
                {"dx_east": round(vec[0], 6), "dy_north": round(vec[1], 6)} if vec is not None else None
            ),
            "radiance_calibration": rad,
            "band_files": rec.band_files,
        }

    summary: dict[str, object] = {"crs": TARGET_CRS, "scenes": scenes_out}
    r21 = by_id.get("kompsat_east_20210729")
    r22 = by_id.get("kompsat_east_20220719")
    if r21 and r22 and r21.incidence_deg is not None and r22.incidence_deg is not None:
        summary["east_pair_differential_parallax"] = differential_parallax_summary(
            r21.incidence_deg,
            r21.sat_azimuth_deg,
            r22.incidence_deg,
            r22.sat_azimuth_deg,
            off_nadir_ref_deg=r21.off_nadir_deg,
            off_nadir_tgt_deg=r22.off_nadir_deg,
        )
    return summary


def run(args: argparse.Namespace, cfg: dict) -> dict[str, Path]:
    raw_dir = Path(args.raw_dir) if args.raw_dir else REPO_ROOT / cfg.get("paths", {}).get("raw", "data/raw")
    proc_dir = Path(args.processed_dir) if args.processed_dir else REPO_ROOT / cfg.get("paths", {}).get("processed", "data/processed")
    vec_dir = Path(args.vectors_dir) if args.vectors_dir else REPO_ROOT / cfg.get("paths", {}).get("vectors", "data/vectors")

    aoi_cfg = cfg.get("aoi") or {}
    east_aoi_path = (
        Path(args.east_aoi)
        if args.east_aoi
        else (REPO_ROOT / aoi_cfg["east_overlap"] if not args.vectors_dir and "east_overlap" in aoi_cfg else vec_dir / "east_overlap_aoi.geojson")
    )
    groz_aoi_path = (
        Path(args.groz_aoi)
        if args.groz_aoi
        else (REPO_ROOT / aoi_cfg["grozavesti_park"] if not args.vectors_dir and "grozavesti_park" in aoi_cfg else vec_dir / "grozavesti_park_aoi.geojson")
    )
    carol_aoi_path = (
        REPO_ROOT / aoi_cfg["carol_park"]
        if not args.vectors_dir and "carol_park" in aoi_cfg
        else vec_dir / "carol_park_aoi.geojson"
    )
    crowns_out_path = vec_dir / "grozavesti_crowns.geojson"
    csv_path = proc_dir / "scene_metadata.csv"
    summary_path = proc_dir / "scene_parallax_summary.json"

    if not raw_dir.exists():
        raise FileNotFoundError(f"raw directory does not exist: {raw_dir}")

    records, footprints = discover_scenes(raw_dir, cfg)
    if not records:
        raise FileNotFoundError(
            f"no satellite scenes (*_Aux.xml, DIM_*.XML, SPOT7_*) found under {raw_dir}. "
            "Unpack the Masterclass zip packs into data/raw/ first."
        )

    written: dict[str, Path] = {}
    if args.overwrite or not csv_path.exists():
        write_scene_metadata_csv(csv_path, records)
        written["scene_metadata_csv"] = csv_path
        LOG.info("wrote %d scene rows -> %s", len(records), csv_path)
    else:
        LOG.info("skip existing %s (use --overwrite)", csv_path)

    summary = build_parallax_summary(records, cfg)
    if args.overwrite or not summary_path.exists():
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        written["scene_parallax_summary"] = summary_path

    role1_cfg = cfg.get("role1") or {}
    erosion_m = float(role1_cfg.get("aoi_erosion_m", 10.0))

    # East overlap AOI
    fp21 = footprints.get("kompsat_east_20210729")
    fp22 = footprints.get("kompsat_east_20220719")
    if fp21 is not None and fp22 is not None:
        if args.overwrite or not east_aoi_path.exists():
            east_poly = compute_east_overlap_polygon(fp21, fp22, erosion_m=erosion_m)
            write_single_polygon_geojson(
                east_aoi_path,
                east_poly,
                properties={
                    "name": "east_overlap_aoi",
                    "ref_scene": "kompsat_east_20210729",
                    "tgt_scene": "kompsat_east_20220719",
                    "erosion_m": erosion_m,
                    "area_km2": round(east_poly.area / 1e6, 3),
                },
            )
            written["east_overlap_aoi"] = east_aoi_path
            LOG.info("wrote East overlap AOI (%.2f km^2) -> %s", east_poly.area / 1e6, east_aoi_path)
    else:
        LOG.warning("East KOMPSAT-3A pair footprints incomplete; east_overlap_aoi.geojson not written")

    # Parcul Grozavesti AOI
    park_fps = [
        fp for sid, fp in footprints.items()
        if any(sid.startswith(p) for p in ("pleiades_groz", "spot7_groz", "kompsat_groz"))
    ]
    if args.overwrite or not groz_aoi_path.exists():
        groz_poly = compute_grozavesti_aoi_polygon(
            raw_dir=raw_dir,
            sensor_footprints=park_fps,
            bbox_wgs84=role1_cfg.get("grozavesti_bbox_wgs84", [26.053, 44.434, 26.061, 44.441]),
            buffer_m=float(role1_cfg.get("grozavesti_buffer_m", 50.0)),
            export_crowns_path=crowns_out_path if not args.no_export_crowns else None,
            overwrite_crowns=args.overwrite,
        )
        write_single_polygon_geojson(
            groz_aoi_path,
            groz_poly,
            properties={
                "name": "grozavesti_park_aoi",
                "area_km2": round(groz_poly.area / 1e6, 4),
            },
        )
        written["grozavesti_park_aoi"] = groz_aoi_path
        LOG.info("wrote Parcul Grozavesti AOI (%.3f km^2) -> %s", groz_poly.area / 1e6, groz_aoi_path)

    # Parcul Carol I 3-sensor overlap AOI (Pléiades Neo 0.30m + KOMPSAT 2021-08-25 0.55m + SPOT7 JP2 1.50m)
    fp_pneo = next((fp for sid, fp in footprints.items() if sid.startswith("pleiades_")), None)
    fp_k_carol = footprints.get("kompsat_carol_20210825")
    spot_rec = next((r for r in records if r.sensor == "spot7"), None)
    spot_jp2 = Path(spot_rec.band_files["JP2"]) if spot_rec and "JP2" in spot_rec.band_files else None
    if fp_pneo is not None and fp_k_carol is not None and spot_jp2 is not None and spot_jp2.exists():
        if args.overwrite or not carol_aoi_path.exists():
            from shapely.geometry import box

            carol_b = role1_cfg.get("carol_park_bounds_utm35", [427440.0, 4918150.0, 428340.0, 4919050.0])
            carol_poly = box(*[float(v) for v in carol_b])
            write_single_polygon_geojson(
                carol_aoi_path,
                carol_poly,
                properties={
                    "name": "carol_park_aoi",
                    "description": "Parcul Carol I 100%-valid triple-sensor (Pleiades 0.30m, KOMPSAT 0.55m, SPOT7 1.50m) overlap",
                    "sensors": ["pleiades_20230802", "kompsat_20210825", "spot7_20210820"],
                    "area_km2": round(carol_poly.area / 1e6, 4),
                },
            )
            written["carol_park_aoi"] = carol_aoi_path
            LOG.info("wrote Parcul Carol I 3-sensor AOI (%.3f km^2) -> %s", carol_poly.area / 1e6, carol_aoi_path)

    return written


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Path to paths_and_constants.yaml")
    p.add_argument("--raw-dir", type=Path, default=None, help="Override data/raw directory")
    p.add_argument("--processed-dir", type=Path, default=None, help="Override data/processed directory")
    p.add_argument("--vectors-dir", type=Path, default=None, help="Override data/vectors directory")
    p.add_argument("--east-aoi", type=Path, default=None, help="Explicit output path for east_overlap_aoi.geojson")
    p.add_argument("--groz-aoi", type=Path, default=None, help="Explicit output path for grozavesti_park_aoi.geojson")
    p.add_argument("--no-export-crowns", action="store_true", help="Do not auto-export grozavesti_crowns.geojson from 06_Vector_Data")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing CSV / GeoJSON outputs")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config) if args.config and args.config.exists() else {}
    run(args, cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
