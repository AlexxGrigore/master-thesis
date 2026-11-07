"""Final results figure: pointing error per heliostat, 50 % blocked and maximum blocking.

Bars = mean over draws for kept / removal / modelling, dots = single draws, dashed line = clean training
(the reference). Output: new_outputs/final_results.png
"""

from __future__ import annotations

import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]
OUT = ROOT / "new_outputs" / "final_results.png"
HELIOSTATS = (("BA72", "243 m"), ("BF39", "228 m"), ("AX39", "157 m"), ("AM38", "94 m"))
ARMS = (("kept", "#eb6834"), ("removal", "#1baf7a"), ("modelling", "#2a78d6"))
PANELS = (("50 % of training photos blocked", {"kept": "hB50", "removal": "hD50", "modelling": "hF50"}, None),
          ("90 % of training photos at maximum blocking", {"kept": "hBM", "removal": "hDM", "modelling": "hFM"}, 0.8))
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def load(hid: str) -> dict[str, dict[int, float]]:
    res: dict[str, dict[int, float]] = {}
    for p in (ROOT / "outputs" / "new_mapping_function" / f"{hid.lower()}_hr_v3").glob("s*/*/results.json"):
        r = json.loads(p.read_text())
        res.setdefault(r["arm"], {})[r["draw"]] = float(np.median(r["methods"]["stage2"]["axis_hit_mrad"]))
    return res


def main() -> None:
    data = {h: load(h) for h, _ in HELIOSTATS}
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    fig, axes = plt.subplots(2, 1, figsize=(10, 8.6), facecolor=SURFACE)
    width, gap = 0.26, 0.02
    for ax, (title, arms, ymax) in zip(axes, PANELS):
        ax.set_facecolor(SURFACE)
        top = 0.0
        for g, (hid, dist) in enumerate(HELIOSTATS):
            res = data[hid]
            clean = np.mean(list(res["hA"].values()))
            ax.plot([g - 0.45, g + 0.45], [clean, clean], ls=(0, (4, 3)), lw=1.6, color=MUTED, zorder=4)
            for j, (name, col) in enumerate(ARMS):
                v = np.array(list(res[arms[name]].values()))
                x = g + (j - 1) * (width + gap)
                ax.bar(x, v.mean(), width, color=col, zorder=2)
                shown = v if ymax is None else np.minimum(v, ymax * 0.97)
                ax.scatter(x + np.linspace(-0.07, 0.07, len(v)), shown, s=12, color=INK, alpha=0.5, lw=0, zorder=3)
                for xi, vi in zip(x + np.linspace(-0.07, 0.07, len(v)), v):
                    if ymax is not None and vi > ymax:  # off-scale draw: pinned at the top, value written next to it
                        ax.annotate(f"{vi:.2f}", (xi, ymax * 0.97), xytext=(5, -3), textcoords="offset points",
                                    fontsize=8.5, color=MUTED, va="top")
                ax.text(x, v.mean() + (ymax or top or 0.4) * 0.012, f"{v.mean():.2f}", ha="center", va="bottom",
                        fontsize=9, color=INK, zorder=5,
                        bbox=dict(boxstyle="square,pad=0.1", fc=SURFACE, ec="none", alpha=0.8))
                top = max(top, v.max())
        ax.set_xticks(range(len(HELIOSTATS)),
                      [f"{h}\n{d}, {len(data[h]['hA'])} draws" for h, d in HELIOSTATS], color=INK)
        ax.set_ylabel("pointing error [mrad]")
        ax.set_xlim(-0.6, len(HELIOSTATS) - 0.4)
        ax.set_ylim(0, ymax or top * 1.08)
        ax.set_title(title, loc="left", fontsize=12, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c in ARMS]
    handles += [plt.Line2D([], [], ls=(0, (4, 3)), lw=1.6, color=MUTED),
                plt.Line2D([], [], marker="o", ls="", markersize=4, color=INK, alpha=0.55)]
    labels = ["blocked photos kept", "flagged photos removed", "fitted neighbours modelled",
              "clean training", "one draw"]
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, fontsize=10,
               bbox_to_anchor=(0.5, 1.0), handlelength=1.6, columnspacing=1.4)
    fig.tight_layout(rect=(0, 0, 1, 0.955), h_pad=2.2)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=170, facecolor=SURFACE)
    print(OUT)


if __name__ == "__main__":
    main()
