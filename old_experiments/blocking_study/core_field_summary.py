"""Cross-heliostat summary of the core-cut test (reads each RESULTS.md, no new computation).

Applies the rule fixed on BA72: drop cuts losing >10 points of synthetic detection vs the full image
(random or worst case), then pick the best real-shadow rise / spread.
"""
import pathlib
import re

import matplotlib.pyplot as plt

GAIN = pathlib.Path(__file__).resolve().parents[3] / "new_outputs/realdata_controls/core_edge/gain"
OUT = GAIN / "core_field"
HIDS = ["BF39", "AX39", "AM38", "BE35"]
CUTS = ["Full image", "Core >= 10% peak", "Core >= 25% peak", "Core >= 50% peak"]
LABELS = ["Full", "10 %", "25 %", "50 %"]
COLORS = {"BA72": "#000000", "BF39": "#0072B2", "AX39": "#E69F00", "AM38": "#009E73", "BE35": "#CC79A7"}


def tables(path):
    out, cur = [], None
    for line in path.read_text().splitlines():
        if line.startswith("| Pixels") or line.startswith("| Core |"):
            cur = []
            out.append(cur)
        elif line.startswith("|---"):
            continue
        elif line.startswith("|") and cur is not None:
            cur.append([c.strip() for c in line.strip("|").split("|")])
        else:
            cur = None
    return out


def num(x):
    return float(re.sub(r"[%a-z=()\s]", "", x.split("(")[0]))


data = {}
for h in HIDS:
    main, shadow = tables(OUT / h / "RESULTS.md")
    data[h] = {"rand": [num(r[7]) for r in main], "worst": [num(r[8]) for r in main], "real": [num(r[9]) for r in main],
               "low": [num(r[10]) for r in main], "rise": [num(r[2]) for r in shadow], "up": [num(r[1]) for r in shadow]}
ba_main = tables(GAIN / "core_one_draw/RESULTS.md")[0]
ba_sh = tables(GAIN / "core_injected_draws/RESULTS.md")[0]
data["BA72"] = {"real": [num(r[7]) for r in ba_main], "rise": [num(r[3]) for r in ba_sh], "up": [num(r[1]) for r in ba_sh]}

rows = []
for h in ["BA72"] + HIDS:
    d = data[h]
    if "rand" in d:
        keep = [d["rand"][0] - d["rand"][i] <= 10 and d["worst"][0] - d["worst"][i] <= 10 for i in range(4)]
    else:
        keep = [True] * 4  # BA72: all cuts passed test 1 (draw 0)
    best = max((i for i in range(4) if keep[i]), key=lambda i: d["rise"][i])
    rows.append((h, keep, best))

fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
for h in ["BA72"] + HIDS:
    d, c = data[h], COLORS[h]
    if "rand" in d:
        det = [-max(d["rand"][0] - d["rand"][i], d["worst"][0] - d["worst"][i]) for i in range(4)]
        axes[0].plot(range(4), det, "o-", color=c, lw=2, ms=8, label=h)
    axes[1].plot(range(4), d["rise"], "o-", color=c, lw=2, ms=8, label=h)
    axes[2].plot(range(4), d["low"] if "low" in d else d["real"], "o--" if "low" not in d else "o-", color=c, lw=2,
                 ms=8, label=h + ("" if "low" in d else " (all real)"))
axes[0].axhline(-10, color="grey", ls=":", lw=1)
axes[0].set(title="1. Synthetic detection vs full image", ylabel="largest drop, random or worst (points)")
axes[1].set(title="2. Added shadow: median rise / real spread", ylabel="rise / spread")
axes[2].set(title="3. Real photos under 4 % possible blocking", ylabel="over limit (%)", ylim=(0, 105))
for ax in axes:
    ax.set_xticks(range(4), LABELS)
    ax.set_xlabel("pixels used")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", lw=0.4, alpha=0.5)
axes[1].legend(frameon=False)
axes[2].legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "core_field_summary.png", dpi=150)

lines = ["# Core cut across heliostats", "",
         "Rule fixed on BA72: drop cuts that lose more than 10 points of synthetic detection (random or worst case) "
         "vs the full image; among the rest pick the largest real-shadow rise / spread.", "",
         "| Heliostat | Kept by test 1 | Rise / spread (full, 10, 25, 50 %) | Score up (full, 10, 25, 50 %) | "
         "Real low-blocking over limit (full, 10, 25, 50 %) | Pick |", "|---|---|---|---|---|---|"]
for h, keep, best in rows:
    d = data[h]
    low = ", ".join(f"{x:.0f}" for x in d["low"]) if "low" in d else "n/a (all real: " + ", ".join(
        f"{x:.0f}" for x in d["real"]) + ")"
    lines.append(f"| {h} | {', '.join(LABELS[i] for i in range(4) if keep[i])} | "
                 f"{', '.join(f'{x:.2f}' for x in d['rise'])} | {', '.join(f'{x:.0f}' for x in d['up'])} | "
                 f"{low} | {LABELS[best]} |")
(OUT / "SUMMARY.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
