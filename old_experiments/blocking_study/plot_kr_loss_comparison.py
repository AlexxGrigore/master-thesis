"""Presentation plots for the Stage-2 loss comparison, one figure per simulator-fidelity case.

Each figure answers one question: if the calibration simulator is wrong in THIS particular way,
which image loss recovers the true reflection axis best? Every heliostat contributes one paired
line, so the reader sees both the spread and the aggregate. The conditions are named by what is
wrong with the model, not by their internal M0-M4 labels.

Usage
-----
    python plot_kr_loss_comparison.py                 # five case figures + one overview
"""
from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]
RES = ROOT / "new_outputs" / "kr_loss_study" / "true_axis_results.json"
OUT = ROOT / "new_outputs" / "kr_loss_study" / "figures"

# condition -> (short title, what the simulator gets wrong)
CASES = {
    "M0": ("Perfect simulator", "measured mirror shape, neighbour blocking modelled"),
    "M1": ("Mirror shape unknown", "simulator assumes ideal mirrors, reality is deflectometry"),
    "M2": ("Blocking ignored", "neighbours block the beam, the simulator does not model it"),
    "M3": ("No blocking anywhere", "isolated heliostat, measured mirror shape"),
    "M4": ("Fully idealised world", "ideal mirrors and no blocking, in reality and in the model"),
}
LOSSES = ("focal_spot", "contour", "pixel", "projection")
LABELS = {"stage1": "no image\nloss", "focal_spot": "centroid", "contour": "upper\ncontour",
          "pixel": "pixel", "projection": "projection"}
COLOURS = {"stage1": "#9e9e9e", "focal_spot": "#1f77b4", "contour": "#d62728",
           "pixel": "#9467bd", "projection": "#2ca02c"}
METRICS = [("axis_dir_mrad", "s1_axis_dir_mrad", "Pointing error of the true beam axis [mrad]"),
           ("axis_hit_mrad", "s1_axis_hit_mrad", "Spot position error on the target [mrad]")]

plt.rcParams.update({
    "font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13,
    "xtick.labelsize": 13, "ytick.labelsize": 12, "figure.dpi": 140,
    "axes.spines.top": False, "axes.spines.right": False,
})


def load() -> dict:
    rows = json.loads(RES.read_text())
    by: dict = {}
    for r in rows:
        by.setdefault(r["condition"], {}).setdefault(r["heliostat"], {})[r["loss"]] = r
    # keep only heliostats that ran every loss in that condition, so the pairing is complete
    return {c: {h: v for h, v in d.items() if all(l in v for l in LOSSES)} for c, d in by.items()}


def boot_ci(v: np.ndarray, n: int = 20000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    m = np.median(rng.choice(v, size=(n, v.size), replace=True), axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def panel(ax, data: dict, key: str, s1key: str, ylabel: str) -> None:
    hels = sorted(data)
    cols = ["stage1"] + list(LOSSES)
    x = np.arange(len(cols), dtype=float)
    series = {h: [data[h][LOSSES[0]][s1key]] + [data[h][l][key] for l in LOSSES] for h in hels}

    for h in hels:                                   # paired line, one per heliostat
        ax.plot(x, series[h], color="0.75", lw=0.9, zorder=1)
        ax.scatter(x, series[h], s=14, color="0.6", zorder=2, linewidths=0)

    for i, c in enumerate(cols):                     # median with bootstrap CI
        v = np.array([series[h][i] for h in hels])
        lo, hi = boot_ci(v)
        med = float(np.median(v))
        ax.errorbar(i, med, yerr=[[med - lo], [hi - med]], fmt="o", ms=11, color=COLOURS[c],
                    ecolor=COLOURS[c], elinewidth=2.5, capsize=6, capthick=2.5, zorder=4)
        ax.annotate(f"{med:.2f}", (i, med), textcoords="offset points", xytext=(13, 4),
                    color=COLOURS[c], fontweight="bold", fontsize=12)

    base = float(np.median([series[h][0] for h in hels]))
    ax.axhline(base, color="0.55", ls="--", lw=1.2, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[c] for c in cols])
    for t, c in zip(ax.get_xticklabels(), cols):
        t.set_color(COLOURS[c])
        if c != "stage1":
            t.set_fontweight("bold")
    ax.set_ylabel(ylabel)
    ax.set_xlim(-0.55, len(cols) - 0.25)
    ax.margins(y=0.16)


def case_figure(cond: str, data: dict) -> pathlib.Path:
    title, subtitle = CASES[cond]
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.3))
    for ax, (key, s1key, ylabel) in zip(axes, METRICS):
        panel(ax, data, key, s1key, ylabel)
    n = len(data)
    fig.suptitle(f"{title}", fontsize=17, fontweight="bold", y=0.99)
    fig.text(0.5, 0.925, f"{subtitle}   |   {n} heliostats, lower is better", ha="center",
             fontsize=12, color="0.35")
    fig.tight_layout(rect=(0, 0.02, 1, 0.9))
    p = OUT / f"case_{cond}_{title.lower().replace(' ', '_')}.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def overview(by: dict) -> pathlib.Path:
    """The comparison slide: every loss against the centroid, paired, one group per case.

    Absolute errors are dominated by how hard each heliostat is, which hides differences of a few
    hundredths of a mrad. The paired difference is what the statistics test, so that is what is
    plotted: zero is the centroid loss, positive means the loss points worse than the centroid.
    """
    conds = [c for c in CASES if by.get(c)]
    others = [l for l in LOSSES if l != "focal_spot"]
    fig, ax = plt.subplots(figsize=(12.4, 5.6))
    width = 0.24
    for j, loss in enumerate(others):
        xs, meds, los, his, stars = [], [], [], [], []
        for i, c in enumerate(conds):
            data = by[c]
            d = np.array([data[h][loss]["axis_dir_mrad"] - data[h]["focal_spot"]["axis_dir_mrad"]
                          for h in sorted(data)])
            med = float(np.median(d))
            lo, hi = boot_ci(d)
            p_val = float(stats.wilcoxon(d).pvalue)
            xs.append(i + (j - 1) * width)
            meds.append(med); los.append(med - lo); his.append(hi - med)
            stars.append("*" if p_val < 0.05 else "")
        ax.bar(xs, meds, width=width * 0.9, color=COLOURS[loss], alpha=0.9,
               label=LABELS[loss].replace("\n", " "))
        ax.errorbar(xs, meds, yerr=[los, his], fmt="none", ecolor="0.2", elinewidth=1.6, capsize=4)
        for x, m, st in zip(xs, meds, stars):
            if st:
                ax.text(x, m + (0.012 if m > 0 else -0.028), st, ha="center", fontsize=17,
                        fontweight="bold", color=COLOURS[loss])

    ax.axhline(0, color="#1f77b4", lw=2.2)
    ax.text(-0.70, -0.008, "centroid loss (reference)", color="#1f77b4",
            fontsize=12, fontweight="bold", va="top", ha="left")
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels([CASES[c][0].replace(" ", "\n") for c in conds], fontweight="bold")
    ax.set_ylabel("Pointing error minus centroid loss [mrad]\nabove the line = worse than the centroid")
    ax.set_title("Every loss compared against the centroid, heliostat by heliostat",
                 fontsize=16, fontweight="bold", pad=14)
    ax.legend(frameon=False, ncol=3, loc="upper right", fontsize=12)
    ax.set_xlim(-0.75, len(conds) - 0.3)
    fig.text(0.5, -0.01, f"* paired difference significant at p < 0.05 (Wilcoxon, "
                         f"{len(by[conds[0]])} heliostats)", ha="center", fontsize=11, color="0.35")
    fig.tight_layout()
    q = OUT / "overview_vs_centroid.png"
    fig.savefig(q, bbox_inches="tight")
    plt.close(fig)
    return q


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    by = load()
    for cond in CASES:
        if by.get(cond):
            print("wrote", case_figure(cond, by[cond]).name, f"({len(by[cond])} heliostats)")
    print("wrote", overview(by).name)


if __name__ == "__main__":
    main()
