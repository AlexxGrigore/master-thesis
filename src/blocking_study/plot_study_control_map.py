"""Field map of the 30 calibration heliostats and the 10 proposed controls (full-field screen).

Writes new_outputs/blocker_rule_compare_full/study_control_map.png. Run from src/.
"""

import json
import pathlib

import matplotlib.pyplot as plt
import numpy as np
import torch

from blocking_study.blockers import TOWER_FILE, _to_enu, load_field

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "new_outputs" / "blocker_rule_compare_full"
S = json.loads((OUT / "summary.json").read_text())
F = load_field(ROOT / "datasets" / "paint" / "heliostats")
P = {h: F.positions[h].numpy()[:2] for h in F.positions}

STUDY = ("AP33 AP35 AP37 AP60 AP61 AY55 AY56 AY57 AY60 AY68 AY72 AZ47 BA62 BA63 BA70 BA71 BA72 "
         "BA73 BB71 BB72 BC32 BC60 BC61 BC62 BD34 BE29 BE59 BG56 BG60 BG65").split()
CTRL = "AG24 AE23 AD29 AF32 AB38 AC39 AA44 AB46 AC47 AF46".split()
assert all(S[h]["set"] for h in STUDY) and not any(S[h]["set"] for h in CTRL)

HD = ROOT / "datasets" / "paint" / "heliostats"
TW = json.loads((HD / TOWER_FILE).read_text())
PLANT = torch.tensor(TW["power_plant_properties"]["coordinates"], dtype=torch.float64)
TOWERS = {n: _to_enu(TW[n]["coordinates"]["center"], PLANT, PLANT.device).numpy()[:2]
          for n in ("solar_tower_juelich_upper", "multi_focus_tower")}

plt.rcParams.update({"font.size": 11, "axes.labelsize": 12, "xtick.labelsize": 10, "ytick.labelsize": 10})
fig, ax = plt.subplots(figsize=(5.6, 6.9))
xy = np.array([P[h] for h in P if h not in STUDY + CTRL])
ax.scatter(xy[:, 0], xy[:, 1], s=7, c="#d9d9d4", lw=0, label="not used", zorder=1)
xy = np.array([P[h] for h in STUDY])
ax.scatter(xy[:, 0], xy[:, 1], s=34, c="#5e3c99", lw=0, label=f"studied ({len(STUDY)})", zorder=3)
xy = np.array([P[h] for h in CTRL])
ax.scatter(xy[:, 0], xy[:, 1], s=34, c="#f4a81d", edgecolors="black", linewidths=0.7,
           label=f"controls, no neighbour can block ({len(CTRL)})", zorder=3)
st, mf = TOWERS["solar_tower_juelich_upper"], TOWERS["multi_focus_tower"]
ax.scatter(*st, marker="s", s=110, c="#4d4d4a", edgecolors="black", linewidths=1.2, label="solar tower", zorder=4)
ax.scatter(*mf, marker="s", s=110, facecolors="white", edgecolors="#4d4d4a", linewidths=1.5,
           label="multi-focus tower", zorder=4)
XY = np.array([P[h] for h in S])
ax.set_xlim(XY[:, 0].min() - 6, XY[:, 0].max() + 6)
ax.set_ylim(min(st[1], mf[1]) - 12, 253)
ax.set_yticks(range(0, 251, 50))
ax.set_aspect("equal")
ax.set_xlabel("east of the solar tower (m)")
ax.set_ylabel("north of the solar tower (m)")
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
for side in ("left", "bottom"):
    ax.spines[side].set_color("#bdbdb5")
ax.tick_params(colors="#4d4d4a")
hd, lb = ax.get_legend_handles_labels()
from matplotlib.lines import Line2D
hd[0] = Line2D([], [], ls="", marker="o", ms=6, color="#d9d9d4")
ax.legend([hd[i] for i in (1, 2, 0, 3, 4)], [lb[i] for i in (1, 2, 0, 3, 4)], loc="upper center",
          bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False, fontsize=10, handletextpad=0.4, columnspacing=2.5)
fig.tight_layout()
fig.savefig(OUT / "study_control_map.png", dpi=200, bbox_inches="tight")
fig.savefig(OUT / "study_control_map.pdf", bbox_inches="tight")
