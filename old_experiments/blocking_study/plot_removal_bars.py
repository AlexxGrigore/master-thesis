"""Slide figure: BA72 true pointing error, clean vs blocked as-is vs detected blocked photos removed.

1-tilt world (blockmix_ba72.py), centroid loss, blocking not modelled in training. Shares with removal results:
20 % (draws 0-2) and 50 % (draws 0-7). Per draw: median true pointing error over the 20 held-out clean
test photos; bar = mean over the draws of that share (clean arm A averaged over the same draws).
Output: new_outputs/BA72/blockmix/presentation/fig11_removal.png
"""

import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_here))
import blockmix_train as bt  # noqa: E402

GROUPS = (("20 %", ("A", "B20", "D20")), ("50 %", ("A", "B", "D")))
BARS = (("clean", "#3D7AA6"), ("blocked, kept", "#D55E00"), ("blocked, removed", "#009E73"))


def main() -> None:
    res = {}
    for path in bt.OUT_ROOT.glob("s*/*/results.json"):
        r = json.loads(path.read_text())
        res.setdefault(r["arm"], {})[r["draw"]] = float(np.median(r["methods"]["stage2"]["axis_hit_mrad"]))
    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    for g, (label, arms) in enumerate(GROUPS):
        draws = sorted(set.intersection(*(set(res[a]) for a in arms)))
        for j, (arm, (name, col)) in enumerate(zip(arms, BARS)):
            v = np.mean([res[arm][d] for d in draws])
            x = 4 * g + j
            ax.bar(x, v, width=0.9, color=col, label=name if g == 0 else None)
            ax.text(x, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=13, fontweight="bold", color="0.2")
        print(label, draws, {a: round(float(np.mean([res[a][d] for d in draws])), 3) for a in arms})
    ax.set_xticks([4 * g + 1 for g in range(len(GROUPS))], [f"{lab} of training photos blocked" for lab, _ in GROUPS],
                  fontsize=12)
    ax.set_ylabel("true pointing error [mrad]", fontsize=12)
    ax.set_title("BA72, simulated dataset, centroid loss", fontsize=13, pad=12)
    ax.set_ylim(0, 0.45)
    ax.legend(frameon=False, fontsize=11, loc="upper left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out = bt.RESULTS / "presentation" / "fig11_removal.png"
    fig.savefig(out, dpi=160, facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
