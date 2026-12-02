"""Slide figure: BA72 true pointing error with 90 % of training photos blocked (1-tilt world, dose-response),
8 draws. Removal is not possible here (about 5 of 49 photos would remain, too few for Stage 1).

Bars = mean over draws of the median pointing error on the 20 held-out clean test photos.
Output: new_outputs/BA72/blockmix/presentation/fig14_90pct.png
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

BARS = (("A", "clean", "#3D7AA6"), ("S90", "blocking\nignored", "#D55E00"),
        (None, "blocked photos\nremoved", "#009E73"), ("F90", "fitted neighbour\ntilts modelled", "#8667A8"))


def main() -> None:
    res = {}
    for path in bt.OUT_ROOT.glob("s*/*/results.json"):
        r = json.loads(path.read_text())
        res.setdefault(r["arm"], {})[r["draw"]] = float(np.median(r["methods"]["stage2"]["axis_hit_mrad"]))
    fig, ax = plt.subplots(figsize=(7.8, 5.0))
    for k, (arm, name, col) in enumerate(BARS):
        if arm is None:
            ax.text(k, 0.02, "not possible:\nonly ~5 photos\nwould remain", ha="center", va="bottom", fontsize=11,
                    color="0.45")
            continue
        v = np.mean([res[arm][d] for d in range(8)])
        ax.bar(k, v, width=0.65, color=col)
        ax.text(k, v + 0.007, f"{v:.2f}", ha="center", va="bottom", fontsize=14, fontweight="bold", color="0.2")
    ax.set_xticks(range(len(BARS)), [n for _, n, _ in BARS], fontsize=12)
    ax.set_ylabel("true pointing error [mrad]", fontsize=12)
    ax.set_title("BA72, simulated, 90 % of training photos blocked", fontsize=13, pad=12)
    ax.set_ylim(0, 0.45)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out = bt.RESULTS / "presentation" / "fig14_90pct.png"
    fig.savefig(out, dpi=160, facecolor="white")
    print(out, {a: round(float(np.mean([res[a][d] for d in range(8)])), 3) for a, _, _ in BARS if a})


if __name__ == "__main__":
    main()
