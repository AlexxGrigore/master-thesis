"""Field map (run from the repo root): where the 30 heliostats of the simulated results and the
10 unblockable controls sit in the Juelich field, with the solar tower and the multi-focus tower.

Positions: PAINT properties JSONs -> local ENU metres with ARTIST's own WGS84 conversion
(blocking_study.blockers.load_field, the same numbers as the scenario files). Equal axis aspect,
so the map is at scale. The scale is checked against an independent geodesic distance (haversine
on the WGS84 ellipsoid's mean radius) for several heliostat pairs and printed.

Writes outputs/daic_v3_sim/report/field_map.{png,pdf}.
"""

import json
import math
import pathlib
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, "src")
from blocking_study.blockers import TOWER_FILE, _to_enu, load_field  # noqa: E402

HDIR = pathlib.Path("datasets/paint/heliostats")
OUT = "outputs/daic_v3_sim/report/field_map"
H30 = ("AP33 AP35 AP37 AP60 AP61 AY55 AY56 AY57 AY60 AY68 AY72 AZ47 BA62 BA63 BA70 BA71 BA72 BA73 "
       "BB71 BB72 BC32 BC60 BC61 BC62 BD34 BE29 BE59 BG56 BG60 BG65").split()
CTRL = "AE36 AO32 AW38 AW41 AW44 BA39 BA61 BC71 BF54 BG38".split()
plt.rcParams.update({"font.size": 13, "axes.labelsize": 14, "xtick.labelsize": 12, "ytick.labelsize": 12,
                     "axes.titlesize": 16})

field = load_field(HDIR)
P = {h: field.positions[h].numpy() for h in field.positions}
tower = json.loads((HDIR / TOWER_FILE).read_text())
plant = __import__("torch").tensor(tower["power_plant_properties"]["coordinates"], dtype=__import__("torch").float64)


def plate(name):
    """ENU [east, north] of a target plate's left and right edge (true width)."""
    c = tower[name]["coordinates"]
    keys = [k for k in c if k.endswith("left")][:1] + [k for k in c if k.endswith("right")][:1]
    return np.array([_to_enu(c[k], plant, plant.device).numpy()[:2] for k in keys])


# ---- independent scale check: haversine on raw WGS84 vs ARTIST ENU ----
def haversine(a, b, r=6371008.8):
    p1, p2 = math.radians(a[0]), math.radians(b[0])
    dp, dl = p2 - p1, math.radians(b[1] - a[1])
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(h))


def wgs(h):
    f = next((HDIR / h / "Properties").glob("*-heliostat-properties.json"))
    return json.loads(f.read_text())["heliostat_position"]


tc = tower["solar_tower_juelich_upper"]["coordinates"]["center"]
tw = _to_enu(tc, plant, plant.device).numpy()
print("pair            ENU [m]   haversine [m]   diff [m]")
for a, b in (("BA72", "AP33"), ("BG65", "AE36"), ("AA23", "BG38"), ("BC32", "BC62")):
    d_enu = float(np.linalg.norm(P[a][:2] - P[b][:2]))
    d_hav = haversine(wgs(a), wgs(b))
    print(f"{a}-{b}   {d_enu:9.2f}   {d_hav:9.2f}   {d_enu - d_hav:+.3f}")
for h in ("BA72", "BG65", "AE36"):
    d_enu = float(np.linalg.norm(P[h][:2] - tw[:2]))
    print(f"{h}-tower     {d_enu:9.2f}   {haversine(wgs(h), tc):9.2f}")
mf = tower["multi_focus_tower"]["coordinates"]["center"]
print(f"tower-multifocus  {np.linalg.norm(tw[:2] - _to_enu(mf, plant, plant.device).numpy()[:2]):.2f}"
      f"   {haversine(tc, mf):.2f}")
up = plate("solar_tower_juelich_upper")
print(f"upper target width {np.linalg.norm(up[1] - up[0]):.2f} m (Juelich target is about 8 m wide)")

# ---- map ----
fig, ax = plt.subplots(figsize=(9.6, 9.4))
allp = np.array([P[h][:2] for h in P])
# markers drawn in metres, smaller than the closest heliostat spacing (4.0 m): they never overlap
from matplotlib.collections import PatchCollection  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

others = [h for h in P if h not in H30 and h not in CTRL]
ax.add_collection(PatchCollection([Circle(P[h][:2], 1.1) for h in others], color="#bdbdbd", lw=0, zorder=1))
ax.add_collection(PatchCollection([Circle(P[h][:2], 1.9) for h in H30], color="#e07b39", lw=0, zorder=3))
ax.add_collection(PatchCollection([Circle(P[h][:2], 1.9) for h in CTRL], color="#2ca02c", lw=0, zorder=3))
handles = [Line2D([], [], ls="", marker="o", ms=5, color="#bdbdbd", label=f"Other PAINT heliostats ({len(others)})"),
           Line2D([], [], ls="", marker="o", ms=10, color="#e07b39", label="Blocked set (30)"),
           Line2D([], [], ls="", marker="o", ms=10, color="#2ca02c", label="Unblockable controls (10)")]
# towers: a square as wide as the tower's target plate, centred on the plate
from matplotlib.patches import Rectangle  # noqa: E402

for name, lab, c in (("solar_tower_juelich_upper", "Solar tower", "#6a3d9a"),
                     ("multi_focus_tower", "Multi-focus tower", "#1f78b4")):
    pl = plate(name)
    ctr = pl.mean(0)
    w = float(np.linalg.norm(pl[1] - pl[0]))
    ax.add_patch(Rectangle(ctr - w / 2, w, w, color=c, zorder=4))
    handles.append(Line2D([], [], ls="", marker="s", ms=11, color=c, label=lab))
ax.set_aspect("equal")
ax.set_xlabel("East [m]")
ax.set_ylabel("North [m]")
ax.set_title("Jülich field")
ax.set_ylim(-12, max(allp[:, 1].max() + 6, 252))
ax.set_xlim(allp[:, 0].min() - 6, allp[:, 0].max() + 6)
ax.grid(alpha=0.2)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(handles=handles, loc="upper center", frameon=False, bbox_to_anchor=(0.5, -0.085), ncol=3, columnspacing=1.2, labelspacing=0.8, handletextpad=0.3)
fig.tight_layout()
fig.savefig(OUT + ".png", dpi=200)
fig.savefig(OUT + ".pdf")
print("wrote", OUT + ".png")
