"""clean_flat (run from outputs/daic_v3_sim): the clean photos rendered with every neighbour
horizontal (blocking on). Calibrated twice: blocking off (not modelled) and neighbours flat (the
exact model of this world). Bars = mean true pointing error over the 30 heliostats of the simulated
results (per heliostat: median over its clean test photos), error bar = 1 std.
Writes report/clean_flat_bars.{png,pdf}.
"""

import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 15, "axes.labelsize": 15, "xtick.labelsize": 14, "ytick.labelsize": 14,
                     "axes.titlesize": 17})
H = ("AP33 AP35 AP37 AP60 AP61 AY55 AY56 AY57 AY60 AY68 AY72 AZ47 BA62 BA63 BA70 BA71 BA72 BA73 "
     "BB71 BB72 BC32 BC60 BC61 BC62 BD34 BE29 BE59 BG56 BG60 BG65").split()
ARMS = [("off", "Not modelled", "#e07b39"), ("flat", "Neighbours flat", "#999999")]
V = {a: np.array([json.load(open(f"{h}/v3_sp100/clean_flat/{a}/run_meta.json"))["test_after_stage2"]
                  ["true_direction_mrad_median"] for h in H]) for a, *_ in ARMS}

fig, ax = plt.subplots(figsize=(6.2, 5.2))
x = np.arange(len(ARMS))
for i, (a, lab, c) in enumerate(ARMS):
    v = V[a]
    m, sd = v.mean(), v.std(ddof=1)
    ax.bar(i, m, width=0.6, color=c, alpha=0.85, yerr=sd, capsize=8, error_kw=dict(lw=1.8, ecolor="#333333"))
    ax.text(i - 0.15, m / 2, f"{m:.2f}", ha="center", va="center", color="white", fontsize=16, fontweight="bold")
ax.set_xticks(x, [lab for _, lab, _ in ARMS])
ax.set_xlim(-0.6, 1.6)
ax.set_ylim(0, max(V[a].mean() + V[a].std(ddof=1) for a, *_ in ARMS) * 1.15)
ax.set_ylabel("True pointing error [mrad]")
ax.set_title("Neighbours horizontal", pad=12)
ax.grid(alpha=0.2, axis="y")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("report/clean_flat_bars.png", dpi=200)
fig.savefig("report/clean_flat_bars.pdf")
d = V["flat"] - V["off"]
print(f"{len(H)} heliostats; off {V['off'].mean():.3f} +- {V['off'].std(ddof=1):.3f}, "
      f"flat {V['flat'].mean():.3f} +- {V['flat'].std(ddof=1):.3f}; "
      f"flat - off median {np.median(d):+.3f}, flat better on {(d < 0).sum()}")
