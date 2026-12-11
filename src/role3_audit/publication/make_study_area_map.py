"""Study-area map for the paper (Fig. 1): East corridor zones E01-E07, Grozavesti, Carol I.

Vector-only (no satellite or web basemap), so it carries no imagery licence restrictions.
Usage: python make_study_area_map.py <vectors_dir> <out_stem>
Writes <out_stem>.pdf and <out_stem>.png (300 dpi).
"""
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

vec = Path(sys.argv[1])
out = Path(sys.argv[2])

overlap = gpd.read_file(vec / "east_overlap_aoi.geojson")
zones = gpd.read_file(vec / "east_trees_aoi.geojson").sort_values("area_id")
groz = gpd.read_file(vec / "grozavesti_park_aoi.geojson")
carol = gpd.read_file(vec / "carol_park_aoi.geojson")
for g in (overlap, zones, groz, carol):
    assert g.crs.to_epsg() == 32635

plt.rcParams.update({"font.family": "serif", "font.size": 7})
GREEN, ORANGE, GREY = "#2e7d32", "#ef6c00", "#616161"
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.45, 4.6),
                               gridspec_kw={"height_ratios": [1, 1.25]})


def km_axes(ax, step):
    ax.set_aspect("equal")
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    ax.set_xticks([t for t in range(int(x0 // step + 1) * step, int(x1), step)])
    ax.set_yticks([t for t in range(int(y0 // step + 1) * step, int(y1), step)])
    ax.set_xticklabels([f"{t/1000:.0f}" for t in ax.get_xticks()])
    ax.set_yticklabels([f"{t/1000:.0f}" for t in ax.get_yticks()])
    ax.tick_params(length=2, pad=1, labelsize=6)


def scalebar(ax, length_m, label, right=False):
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    x = (x1 - 0.05 * (x1 - x0) - length_m) if right else (x0 + 0.05 * (x1 - x0))
    y = y0 + 0.07 * (y1 - y0)
    ax.plot([x, x + length_m], [y, y], color="k", lw=2, solid_capstyle="butt")
    ax.text(x + length_m / 2, y + 0.025 * (y1 - y0), label, ha="center", va="bottom", fontsize=6)


def north(ax, x=0.95, y=0.93):
    ax.annotate("N", xy=(x, y), xytext=(x, y - 0.15), xycoords="axes fraction",
                ha="center", va="center", fontsize=7, fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", lw=0.8, color="k"))


# (a) overview
overlap.boundary.plot(ax=ax1, color=GREY, lw=0.8, ls="--")
overlap.plot(ax=ax1, color="#eeeeee", zorder=0)
zones.plot(ax=ax1, color=GREEN, lw=0)
for g, name, col, off, va in ((groz, "Grozăvești\n(RQ1, 661 crowns)", GREEN, (0, 8), "bottom"),
                              (carol, "Carol I\n(delivery checks)", ORANGE, (0, -9), "top")):
    g.plot(ax=ax1, color=col, edgecolor="k", lw=0.4)
    c = g.geometry.iloc[0].centroid
    ax1.annotate(name, (c.x, c.y), xytext=off, textcoords="offset points",
                 ha="center", va=va, fontsize=6)
zb = zones.total_bounds
pad = 400
ax1.add_patch(Rectangle((zb[0] - pad, zb[1] - pad), zb[2] - zb[0] + 2 * pad, zb[3] - zb[1] + 2 * pad,
                        fill=False, ec="k", lw=0.6))
ax1.text(zb[2] + pad + 150, zb[3] + pad, "(b)", fontsize=6, va="top")
ob = overlap.total_bounds
ax1.text(443500, 4918200, "East KOMPSAT-3A\noverlap (RQ2, RQ3)",
         ha="center", va="center", fontsize=6, color=GREY)
xs = [ob[0], ob[2], groz.total_bounds[0], carol.total_bounds[0]]
ys = [ob[1], ob[3]]
ax1.set_xlim(min(xs) - 1000, max(xs) + 600)
ax1.set_ylim(min(ys) - 600, max(ys) + 1800)
km_axes(ax1, 5000)
scalebar(ax1, 5000, "5 km")
north(ax1)
ax1.set_title("(a) Study areas", fontsize=7, loc="left", pad=2)

# (b) East zones
overlap.boundary.plot(ax=ax2, color=GREY, lw=0.8, ls="--")
zones.plot(ax=ax2, color=GREEN, alpha=0.55, edgecolor=GREEN, lw=0.6)
offsets = {"E01": (6, 6), "E02": (-8, 6), "E03": (-12, -4), "E04": (8, -6),
           "E05": (0, 8), "E06": (-10, 6), "E07": (0, 9)}
for _, r in zones.iterrows():
    c = r.geometry.representative_point()
    dx, dy = offsets.get(r.area_id, (0, 6))
    ax2.annotate(r.area_id, (c.x, c.y), xytext=(dx, dy), textcoords="offset points",
                 ha="center", va="center", fontsize=6.5, fontweight="bold",
                 arrowprops=dict(arrowstyle="-", lw=0.4, color="k"))
ax2.set_xlim(zb[0] - pad, zb[2] + pad)
ax2.set_ylim(zb[1] - pad, zb[3] + pad)
km_axes(ax2, 1000)
scalebar(ax2, 1000, "1 km", right=True)
north(ax2, 0.95, 0.55)
ax2.set_title("(b) East zones E01–E07", fontsize=7, loc="left", pad=2)
for ax in (ax1, ax2):
    ax.set_xlabel("Easting (km, UTM 35N)", fontsize=6, labelpad=1)
    ax.set_ylabel("Northing (km)", fontsize=6, labelpad=1)

fig.tight_layout(pad=0.4, h_pad=0.6)
fig.savefig(out.with_suffix(".pdf"))
fig.savefig(out.with_suffix(".png"), dpi=300)
print("wrote", out.with_suffix(".pdf"), out.with_suffix(".png"))
