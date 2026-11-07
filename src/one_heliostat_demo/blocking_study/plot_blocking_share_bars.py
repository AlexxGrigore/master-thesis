"""Clean bar plot: true pointing error (centroid loss) vs share of blocked training photos, BA72, simulated.

Arms of the dose-response experiment (blockmix_dose_response.py): A = 0 %, S10..S90, B = 50 %; blocked photos
used as-is (blocking not modelled in training). Per draw: median true pointing error over the 20 held-out
clean test photos; bar = mean over the 8 draws, dots = draws.
Output: new_outputs/BA72/blockmix/presentation/fig6_blocking_share.png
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

LEVELS = ((0, "A"), (10, "S10"), (20, "S20"), (30, "S30"), (50, "B"), (70, "S70"), (90, "S90"))


def main() -> None:
    res = {}
    for path in bt.OUT_ROOT.glob("s*/*/results.json"):
        r = json.loads(path.read_text())
        res.setdefault(r["arm"], {})[r["draw"]] = float(np.median(r["methods"]["stage2"]["axis_hit_mrad"]))
    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    cmap = plt.get_cmap("Oranges")
    for k, (pct, arm) in enumerate(LEVELS):
        v = np.array([res[arm][d] for d in range(8)])
        col = "#3D7AA6" if pct == 0 else cmap(0.35 + 0.6 * pct / 90)
        ax.bar(k, v.mean(), width=0.65, color=col)
        ax.text(k, v.mean() + 0.01, f"{v.mean():.2f}", ha="center", va="bottom", fontsize=13, fontweight="bold",
                color="0.2")
    ax.set_xticks(range(len(LEVELS)), [f"{p} %" for p, _ in LEVELS], fontsize=12)
    ax.set_xlabel("share of training photos with blocking", fontsize=12)
    ax.set_ylabel("true pointing error [mrad]", fontsize=12)
    ax.set_title("Centroid loss, simulated BA72 dataset\n(blocking not modelled during training)", fontsize=13, pad=12)
    ax.set_ylim(0, 0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out = bt.RESULTS / "presentation" / "fig6_blocking_share.png"
    fig.savefig(out, dpi=160, facecolor="white")
    print(out, {p: round(float(np.mean([res[a][d] for d in range(8)])), 3) for p, a in LEVELS})


if __name__ == "__main__":
    main()
