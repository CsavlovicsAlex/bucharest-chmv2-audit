"""Explicit acquisition of independent OSM RQ3 surface candidates.

Network access occurs only with --download. The raw Overpass response and exact
query are retained beside projected, AOI-clipped geometries. No model output is
read and no road widths are inferred. Buildings are candidates, not verified
zero-canopy truth; the mapping date can differ from the satellite acquisitions.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
from pathlib import Path
from typing import Any
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

import geopandas as gpd
import yaml
from shapely import make_valid
from shapely.geometry import LineString, Polygon, MultiPolygon
from shapely.ops import polygonize, unary_union

ROOT = Path(__file__).resolve().parents[2]
LOG = logging.getLogger("rq3_osm")


def polygonal(geometry):
    """Extract polygonal parts after explicit validity repair."""
    if geometry.is_empty:
        return None
    if not geometry.is_valid:
        geometry = make_valid(geometry)
    if isinstance(geometry, (Polygon, MultiPolygon)):
        return geometry
    parts = [part for part in getattr(geometry, "geoms", [])
             if isinstance(part, (Polygon, MultiPolygon))]
    return unary_union(parts) if parts else None


def element_polygon(element: dict[str, Any]):
    """Build closed ways or multipolygon outer rings minus inner rings.

    Incomplete or unclosed way coordinates are rejected instead of inventing a
    closing edge. Relation members may be open segments joined by polygonize.
    """
    if element["type"] == "way":
        coords = [(p["lon"], p["lat"]) for p in element.get("geometry", [])]
        if len(coords) < 4 or coords[0] != coords[-1]:
            return None
        return polygonal(Polygon(coords))
    if element["type"] != "relation":
        return None
    groups = {"outer": [], "inner": []}
    for member in element.get("members", []):
        role = member.get("role") or "outer"
        coords = [(p["lon"], p["lat"]) for p in member.get("geometry", [])]
        if member.get("type") == "way" and role in groups and len(coords) < 2:
            return None  # missing outer/inner members cannot establish a surface
        if member.get("type") == "way" and role in groups and len(coords) >= 2:
            groups[role].append(LineString(coords))
    if not groups["outer"]:
        return None
    outer = unary_union(list(polygonize(unary_union(groups["outer"]))))
    if groups["inner"]:
        inner = unary_union(list(polygonize(unary_union(groups["inner"]))))
        outer = outer.difference(inner)
    return polygonal(outer)


def query_for_bounds(bounds) -> str:
    """Request buildings and explicitly mapped road areas, with metadata."""
    west, south, east, north = bounds
    bbox = f"({south:.8f},{west:.8f},{north:.8f},{east:.8f})"
    return ("[out:json][timeout:180];("
            f'way["building"]{bbox};relation["building"]{bbox};'
            f'way["area:highway"]{bbox};relation["area:highway"]{bbox};'
            f'way["highway"]["area"="yes"]{bbox};'
            f'relation["highway"]["area"="yes"]{bbox};);out meta geom;')


def convert_elements(document: dict, aoi: gpd.GeoDataFrame, crs: str):
    """Convert and clip independently sourced polygons, retaining OSM IDs."""
    rows = []
    excluded = []
    for element in document.get("elements", []):
        tags = element.get("tags", {})
        kind = "building" if "building" in tags else "road"
        source_id = f'osm:{element["type"]}:{element["id"]}'
        geometry = element_polygon(element)
        if geometry is None or geometry.is_empty:
            excluded.append({"source_id": source_id, "reason": "no_closed_polygon"})
            continue
        rows.append({"source_id": source_id, "source": "osm", "type": kind,
                     "osm_type": element["type"], "osm_id": element["id"],
                     "osm_version": element.get("version"),
                     "osm_timestamp": element.get("timestamp"),
                     "osm_tags": json.dumps(tags, sort_keys=True),
                     "geometry": geometry})
    frame = (gpd.GeoDataFrame(rows, crs="EPSG:4326") if rows else
             gpd.GeoDataFrame({"source_id": [], "source": [], "type": []},
                              geometry=[], crs="EPSG:4326"))
    frame = frame.to_crs(crs)
    extent = unary_union(aoi.to_crs(crs).geometry)
    frame = frame[frame.intersects(extent)].copy()
    frame.geometry = [polygonal(geom.intersection(extent)) for geom in frame.geometry]
    frame = frame[frame.geometry.notna() & ~frame.geometry.is_empty].copy()
    return frame, excluded


def download_map_tiles(bounds, output: Path) -> dict:
    """Read small OSM map-API tiles sequentially and retain raw XML snapshots.

    This is an explicit alternative acquisition service when public Overpass is
    unavailable. Full member ways/nodes are resolved from the combined responses;
    incomplete relations are excluded, never treated as complete surfaces.
    """
    west, south, east, north = bounds
    nx = math.ceil((east - west) / 0.02)
    ny = math.ceil((north - south) / 0.02)
    nodes, ways, relations = {}, {}, {}
    requests = []
    for iy in range(ny):
        for ix in range(nx):
            bbox = [west + (east-west)*ix/nx, south+(north-south)*iy/ny,
                    west+(east-west)*(ix+1)/nx, south+(north-south)*(iy+1)/ny]
            url = "https://api.openstreetmap.org/api/0.6/map?bbox=" + ",".join(f"{v:.8f}" for v in bbox)
            path = output / f"map_tile_{iy:02d}_{ix:02d}.osm"
            if path.is_file():
                raw = path.read_bytes()
            else:
                LOG.info("Map API tile %d/%d", iy*nx+ix+1, nx*ny)
                request = urllib.request.Request(url, headers={"User-Agent": "bucharest-chmv2-audit-independent-controls/1.0"})
                with urllib.request.urlopen(request, timeout=60) as response:
                    raw = response.read()
                path.write_bytes(raw)
            tree = ET.fromstring(raw)
            requests.append({"url": url, "path": str(path), "sha256": hashlib.sha256(raw).hexdigest()})
            for item in tree:
                if item.tag in {"node", "way", "relation"}:
                    {"node": nodes, "way": ways, "relation": relations}[item.tag][int(item.attrib["id"])] = item
    elements = []
    incomplete = []
    def way_coords(way):
        ids = [int(node.attrib["ref"]) for node in way.findall("nd")]
        if any(node_id not in nodes for node_id in ids):
            return []
        return [{"lat": float(nodes[node_id].attrib["lat"]), "lon": float(nodes[node_id].attrib["lon"])} for node_id in ids]
    for kind, items in [("way", ways), ("relation", relations)]:
        for osm_id, item in items.items():
            tags = {tag.attrib["k"]: tag.attrib["v"] for tag in item.findall("tag")}
            if not ("building" in tags or "area:highway" in tags or
                    ("highway" in tags and tags.get("area") == "yes")):
                continue
            element = {"type": kind, "id": osm_id, "tags": tags,
                       "version": item.attrib.get("version"), "timestamp": item.attrib.get("timestamp")}
            if kind == "way":
                element["geometry"] = way_coords(item)
            else:
                members = item.findall("member")
                if any(member.attrib["type"] != "way" or int(member.attrib["ref"]) not in ways for member in members):
                    incomplete.append(f"osm:relation:{osm_id}")
                    continue
                element["members"] = [{"type": "way", "role": member.attrib.get("role", ""),
                    "geometry": way_coords(ways[int(member.attrib["ref"])])} for member in members]
            elements.append(element)
    return {"elements": elements, "map_api_requests": requests, "incomplete_relations_excluded": incomplete}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/paths_and_constants.yaml")
    parser.add_argument("--aoi", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--download", action="store_true", help="explicitly contact Overpass")
    parser.add_argument("--map-api", action="store_true", help="with --download: use small main-API tiles instead of Overpass")
    parser.add_argument("--exclude-picf-roofs", type=Path, help="exclude all intersecting radiometric-fit roofs from separate evaluation export")
    parser.add_argument("--raw-response", type=Path, help="reuse previously downloaded Overpass JSON")
    parser.add_argument("--endpoint", action="append", help="Overpass interpreter URL; repeat for fallback")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = yaml.safe_load(args.config.read_text())
    aoi_path = args.aoi or ROOT / config["aoi"]["east_overlap"]
    output = args.output_dir or ROOT / config["paths"]["vectors"] / "role3_rq3"
    if not aoi_path.is_absolute():
        aoi_path = ROOT / aoi_path
    if not output.is_absolute():
        output = ROOT / output
    output.mkdir(parents=True, exist_ok=True)
    if (output / "osm_acquisition.json").exists() and not args.overwrite:
        raise FileExistsError(f"Acquisition exists under {output}; use a new directory or --overwrite")
    aoi = gpd.read_file(aoi_path)
    if aoi.crs is None or aoi.empty or not aoi.geometry.is_valid.all():
        raise ValueError("AOI must have CRS and valid nonempty geometries")
    query = query_for_bounds(aoi.to_crs(4326).total_bounds)
    (output / "overpass_query.ql").write_text(query)
    endpoint = None
    if args.raw_response:
        raw = args.raw_response.read_bytes()
    elif args.download and args.map_api:
        endpoint = "https://api.openstreetmap.org/api/0.6/map"
        raw = json.dumps(download_map_tiles(aoi.to_crs(4326).total_bounds, output)).encode()
    elif args.download:
        errors = []
        for endpoint in args.endpoint or ["https://overpass-api.de/api/interpreter",
                                         "https://overpass.private.coffee/api/interpreter"]:
            LOG.info("Acquiring independent OSM candidates from %s", endpoint)
            request = urllib.request.Request(endpoint,
                data=urllib.parse.urlencode({"data": query}).encode(),
                headers={"User-Agent": "bucharest-chmv2-audit-independent-controls/1.0"})
            try:
                with urllib.request.urlopen(request, timeout=210) as response:
                    raw = response.read()
                document = json.loads(raw)
                if document.get("remark"):
                    raise ValueError(f"Overpass returned incomplete query: {document['remark']}")
                break
            except (OSError, urllib.error.URLError, ValueError) as exc:
                errors.append(f"{endpoint}: {exc}")
                LOG.warning("Acquisition failed: %s", errors[-1])
        else:
            raise RuntimeError("All acquisition endpoints failed: " + "; ".join(errors))
    else:
        parser.error("choose --download or --raw-response; acquisition is never implicit")
    (output / "overpass_response.json").write_bytes(raw)
    document = json.loads(raw)
    if document.get("remark"):
        raise ValueError(f"Overpass response may be incomplete: {document['remark']}")
    frame, excluded = convert_elements(document, aoi, config["crs"])
    counts = {}
    for kind, name in [("building", "osm_buildings_east.geojson"),
                       ("road", "osm_road_surfaces_east.geojson")]:
        subset = frame[frame["type"] == kind]
        subset.to_file(output / name, driver="GeoJSON")
        counts[kind] = len(subset)
    picf_exclusions = []
    if args.exclude_picf_roofs:
        roofs = gpd.read_file(args.exclude_picf_roofs)
        if roofs.crs is None or not roofs.geometry.is_valid.all():
            raise ValueError("PICF roofs need valid geometry and CRS")
        footprint_mask = unary_union(roofs.to_crs(config["crs"]).geometry)
        candidates = frame[frame["type"] == "building"]
        used_for_fit = candidates.intersects(footprint_mask)
        picf_exclusions = candidates.loc[used_for_fit, "source_id"].tolist()
        candidates.loc[~used_for_fit].to_file(output / "osm_buildings_evaluation.geojson", driver="GeoJSON")
        counts["building_evaluation_excluding_picf"] = int((~used_for_fit).sum())
        (output / "picf_building_exclusions.json").write_text(json.dumps({
            "picf_roofs": str(args.exclude_picf_roofs.resolve()),
            "rule": "exclude entire OSM building intersecting any radiometric-fit roof",
            "excluded_source_ids": picf_exclusions}, indent=2))
    provenance = {"acquired_utc": datetime.now(timezone.utc).isoformat(),
        "endpoint": endpoint, "raw_response_input": str(args.raw_response) if args.raw_response else None,
        "raw_sha256": hashlib.sha256(raw).hexdigest(), "query": query,
        "osm_database": document.get("osm3s"), "aoi": str(aoi_path),
        "map_api_requests": document.get("map_api_requests"),
        "incomplete_relations_excluded": document.get("incomplete_relations_excluded"),
        "picf_fit_buildings_excluded_from_evaluation": picf_exclusions,
        "aoi_sha256": hashlib.sha256(aoi_path.read_bytes()).hexdigest(),
        "crs": config["crs"], "counts": counts, "excluded": excluded,
        "licence": "ODbL 1.0; © OpenStreetMap contributors",
        "source": "https://www.openstreetmap.org/copyright",
        "independence": "No CHMv2 output used in acquisition or selection",
        "geometry": "WGS84 source polygons reprojected and clipped to AOI; invalid polygons repaired using make_valid",
        "limitations": ["Current mapping is not contemporaneous with 2021/2022 imagery",
            "Buildings are candidates; existence, canopy overhang and registration require optical review",
            "Only explicitly mapped road polygons; centerlines are not buffered",
            "No claim of exhaustive mapping or independently measured zero canopy height"]}
    (output / "osm_acquisition.json").write_text(json.dumps(provenance, indent=2))
    LOG.info("Independent candidates: %s; outputs %s", counts, output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
