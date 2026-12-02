"""Field map of the full-field blocker screen: which of the 372 heliostats can be blocked.

Reads new_outputs/blocker_rule_compare_full/summary.json and all 1893 PAINT properties files.
Writes new_outputs/blocker_rule_compare_full/full_field_map.png. Run from src/.
"""

import json
import pathlib

import matplotlib.pyplot as plt
import numpy as np

from blocking_study.blockers import load_field

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "new_outputs" / "blocker_rule_compare_full"
S = json.loads((OUT / "summary.json").read_text())
F = load_field(ROOT / "datasets" / "paint" / "heliostats")
P = {h: F.positions[h].numpy()[:2] for h in F.positions}

blocked = {h: r["max_rec"] for h, r in S.items() if r["set"]}
free = [h for h, r in S.items() if not r["set"]]
new = [h for h, r in S.items() if r["set"] and not r["old_set"]]
ctrl = [h for h in ("AE36", "BA61") if h in free]

fig, ax = plt.subplots(figsize=(11, 8.5))
other = np.array([P[h] for h in P if h not in S])
ax.scatter(other[:, 0], other[:, 1], s=6, c="#d9d9d9", lw=0, label="Other field heliostats (neighbours only)")
xy = np.array([P[h] for h in blocked])
sc = ax.scatter(xy[:, 0], xy[:, 1], s=30, c=list(blocked.values()), cmap="Reds", vmin=0, vmax=50,
                edgecolors="#555555", linewidths=0.4, label=f"Can be blocked ({len(blocked)})")
xy = np.array([P[h] for h in free])
ax.scatter(xy[:, 0], xy[:, 1], s=30, facecolors="white", edgecolors="#1f5fa8", linewidths=1.2,
           label=f"No blocker ({len(free)})")
xy = np.array([P[h] for h in new])
ax.scatter(xy[:, 0], xy[:, 1], s=110, facecolors="none", edgecolors="black", linewidths=1.2,
           label=f"First blocker found with the full field ({len(new)})")
for h in ctrl:
    ax.scatter(*P[h], s=160, marker="*", c="#1f5fa8", zorder=5)
    ax.annotate(h, P[h], xytext=(10, 8), textcoords="offset points", fontsize=10, weight="bold", color="#1f5fa8",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))
ax.scatter([0], [0], marker="s", s=80, c="black", label="Tower")
ax.set_aspect("equal")
ax.set_xlabel("East [m]")
ax.set_ylabel("North [m]")
ax.set_title("Blocker screen with all 1893 field heliostats as neighbours")
cb = fig.colorbar(sc, ax=ax, shrink=0.7)
cb.set_label("Largest blockable share [%]")
ax.legend(loc="lower left", fontsize=9, framealpha=0.95)
ax.grid(alpha=0.2)
fig.tight_layout()
fig.savefig(OUT / "full_field_map.png", dpi=160)
print(len(blocked), len(free), len(new), ctrl, max(blocked.values()))
