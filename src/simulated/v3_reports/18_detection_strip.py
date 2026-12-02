"""Detection with the penalised score d_u - 2 d_b (covm3), presentation style (run from src/).

Rows: simulated unblocked, simulated blocked, real photo, real photo + worst shadow (the
real rows use the same photos). Score scaled per heliostat: 0 = median simulated unblocked
photo, 1 = flag limit (99th percentile of simulated unblocked).
Argument: the score_variants output name (default: the 4 paper heliostats); e.g. score_variants_det30.
Writes outputs/daic_v3_sim/report/detection_strip.{png,pdf}.
"""

import matplotlib
import matplotlib.ticker
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import json  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402

# argument: output name (default the 4 paper heliostats of score_variants); every heliostat folder in it
NAME = sys.argv[1] if len(sys.argv) > 1 else "score_variants"
os.environ["SV_NAME"] = NAME
import blocking_study.twin_shadow_compare as tw  # noqa: E402
from blocking_study.score_variants import OUT  # noqa: E402

HIDS = sorted(d.name for d in OUT.iterdir() if (d / "sim_clean").is_dir())

GROUPS = [("sim_clean", "Simulated unblocked", "#0072B2"),
          ("sim_blocked", "Simulated blocked", "#E69F00"),
          ("real", "Real", "#000000"),
          ("real_worst", "Real + simulated shadow", "#D55E00")]
def pen2(r):
    try:
        return tw.score(r, 2.0)
    except ZeroDivisionError:  # empty model image (no prediction moments): no score
        return float("nan")


v = {g: [] for g, *_ in GROUPS}
skipped = 0
for hid in HIDS:
    recs = {g: [json.loads(p.read_text()) for p in sorted((OUT / hid / g).glob("*.json"))] for g, *_ in GROUPS}
    clean = np.array([pen2(r) for r in recs["sim_clean"]])
    clean = clean[np.isfinite(clean)]
    lim, mid = float(np.quantile(clean, 0.99)), float(np.median(clean))
    paired = {r["k"] for r in recs["real"]} & {r["k"] for r in recs["real_worst"]}
    for g, *_ in GROUPS:
        for r in recs[g]:
            if g.startswith("real") and r["k"] not in paired:
                continue
            sc = pen2(r)
            if not np.isfinite(sc):
                skipped += 1
                continue
            v[g].append((sc - mid) / (lim - mid))
v = {g: np.array(x) for g, x in v.items()}
tw.GROUPS = GROUPS

plt.rcParams.update({"font.size": 15, "axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 15,
                     "axes.titlesize": 17})
rng = np.random.default_rng(0)
LO, HI = tw.LO, tw.HI
fig, ax = plt.subplots(figsize=(11, 4.6))
ax.axvspan(1, HI, color="#EEEEEE", zorder=0)
ax.axvline(1, color="#555555", ls="--", lw=1.4, zorder=1)
ax.axhline(1.5, color="#BBBBBB", lw=1, zorder=1)
for y, (g, label, col) in enumerate(tw.GROUPS):
    x = np.clip(v[g], LO, HI)
    ax.scatter(x, y + rng.uniform(-0.28, 0.28, len(x)), s=14, color=col, alpha=0.5, lw=0, zorder=2)
    ax.plot([np.median(x)] * 2, [y - 0.38, y + 0.38], color=col, lw=4, zorder=3)
    ax.text(1.02, y, f"{np.mean(x > 1) * 100:.0f} %", transform=ax.get_yaxis_transform(), va="center",
            fontsize=16, color=col, fontweight="bold")
ax.text(1.02, -0.85, "flagged", transform=ax.get_yaxis_transform(), fontsize=13, color="#555555", va="center")
ax.text(1.6, -0.85, "flag limit", fontsize=13, color="#555555", va="center")
ax.set_xscale("symlog", linthresh=1)
TICKS = [-1000, -100, -10, -1, 0, 1, 10, 100, 1000]
ax.set_xticks(TICKS, [f"{t:g}".replace("-", "\u2212") for t in TICKS])
ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
ax.set_xlim(LO, HI)
ax.set_yticks(range(len(tw.GROUPS)), [g[1] for g in tw.GROUPS])
ax.set_ylim(len(tw.GROUPS) - 0.5, -1.0)
ax.set_title("Blocking detection", pad=10)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.tick_params(left=False)
fig.tight_layout()
TAG = "" if NAME == "score_variants" else "_" + NAME.replace("score_variants_", "")
fig.savefig(f"../outputs/daic_v3_sim/report/detection_strip{TAG}.png", dpi=200)
fig.savefig(f"../outputs/daic_v3_sim/report/detection_strip{TAG}.pdf")
print("heliostats", len(HIDS), "skipped (no score)", skipped)
print({g: (len(v[g]), f"{np.mean(v[g] > 1) * 100:.0f} %") for g, *_ in GROUPS})
