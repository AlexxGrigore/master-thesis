"""Analysis and presentation figures for the real-data Stage-2 loss comparison.

Real data has no theta*, so the primary metric is the DIRECTION error: the angle between the beam
the trained kinematics reflects at the recorded motor position and the direction to the observed
centroid. It uses the kinematic normal only, with no image comparison, so it does not favour the
loss that is trained on image agreement. The ray-traced centroid error is reported beside it.

The unit of analysis is the heliostat, so each contributes one number per condition and the
conditions cannot pseudo-replicate.

Usage
-----
    python realdata_loss_analysis.py
"""
from __future__ import annotations

import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))
from run_realdata_loss_study import CONDITIONS, HELIOSTATS, LOSSES, stage2_dir  # noqa: E402

_ROOT = _here.parents[2]
OUT = _ROOT / "new_outputs" / "kr_realdata_loss_study"
FIGS = OUT / "figures"
CASES = {
    "R0": ("Ideal mirrors assumed", "simulator uses perfect mirrors and ignores the neighbours"),
    "R1": ("Measured mirrors", "deflectometry surface, neighbours still ignored"),
    "R2": ("Measured mirrors and blocking", "deflectometry surface, blocking neighbours modelled"),
}
LABELS = {"stage1": "no image\nloss", "focal_spot": "centroid", "contour": "upper\ncontour",
          "pixel": "pixel", "projection": "projection"}
COLOURS = {"stage1": "#9e9e9e", "focal_spot": "#1f77b4", "contour": "#d62728",
           "pixel": "#9467bd", "projection": "#2ca02c"}
METRICS = [("direction_mrad_median", "Pointing error at the recorded motors [mrad]"),
           ("centroid_mrad_median", "Ray-traced spot error on the target [mrad]")]

plt.rcParams.update({"font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13,
                     "xtick.labelsize": 13, "ytick.labelsize": 12, "figure.dpi": 140,
                     "axes.spines.top": False, "axes.spines.right": False})


def load() -> dict:
    """Every finished run, dropping heliostats that are missing a loss in that condition.

    A run whose metrics came out NaN is reported loudly rather than silently averaged away: it
    means the optimisation diverged, and dropping it quietly would remove exactly the hard cases
    that distinguish the losses.
    """
    by: dict = {}
    nan_runs = []
    for hid in HELIOSTATS:
        for cond in CONDITIONS:
            for loss in LOSSES:
                p = stage2_dir(hid, cond, loss) / "stage2_summary.json"
                if not p.exists():
                    continue
                d = json.loads(p.read_text())
                v = d.get("after_stage2", {}).get("direction_mrad_median")
                if v is None or not np.isfinite(v):
                    nan_runs.append(f"{hid}/{cond}/{loss}")
                    continue
                by.setdefault(cond, {}).setdefault(hid, {})[loss] = d
    if nan_runs:
        print(f"WARNING: {len(nan_runs)} run(s) diverged to NaN and are excluded: "
              + ", ".join(nan_runs) + "\n")
    return {c: {h: v for h, v in d.items() if all(l in v for l in LOSSES)} for c, d in by.items()}


def boot_ci(v: np.ndarray, n: int = 20000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    m = np.median(rng.choice(v, size=(n, v.size), replace=True), axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def series(data: dict, hid: str, key: str) -> list[float]:
    """Stage-1 baseline followed by each loss, for one heliostat."""
    s1 = data[hid][LOSSES[0]]["after_stage1"][key]
    return [s1] + [data[hid][l]["after_stage2"][key] for l in LOSSES]


def panel(ax, data: dict, key: str, ylabel: str) -> None:
    hels = sorted(data)
    cols = ["stage1"] + list(LOSSES)
    x = np.arange(len(cols), dtype=float)
    vals = {h: series(data, h, key) for h in hels}
    for h in hels:
        ax.plot(x, vals[h], color="0.75", lw=0.9, zorder=1)
        ax.scatter(x, vals[h], s=14, color="0.6", zorder=2, linewidths=0)
    for i, c in enumerate(cols):
        v = np.array([vals[h][i] for h in hels])
        lo, hi = boot_ci(v)
        med = float(np.median(v))
        ax.errorbar(i, med, yerr=[[med - lo], [hi - med]], fmt="o", ms=11, color=COLOURS[c],
                    ecolor=COLOURS[c], elinewidth=2.5, capsize=6, capthick=2.5, zorder=4)
        ax.annotate(f"{med:.2f}", (i, med), textcoords="offset points", xytext=(13, 4),
                    color=COLOURS[c], fontweight="bold", fontsize=12)
    ax.axhline(float(np.median([vals[h][0] for h in hels])), color="0.55", ls="--", lw=1.2, zorder=0)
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
    for ax, (key, ylabel) in zip(axes, METRICS):
        panel(ax, data, key, ylabel)
    fig.suptitle(title, fontsize=17, fontweight="bold", y=0.99)
    fig.text(0.5, 0.925, f"{subtitle}   |   real PAINT data, {len(data)} heliostats, lower is better",
             ha="center", fontsize=12, color="0.35")
    fig.tight_layout(rect=(0, 0.02, 1, 0.9))
    p = FIGS / f"case_{cond}_{title.lower().replace(' ', '_')}.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def overview(by: dict) -> pathlib.Path:
    conds = [c for c in CASES if by.get(c)]
    others = [l for l in LOSSES if l != "focal_spot"]
    fig, ax = plt.subplots(figsize=(11.5, 5.6))
    width = 0.24
    for j, loss in enumerate(others):
        xs, meds, los, his, stars = [], [], [], [], []
        for i, c in enumerate(conds):
            data = by[c]
            d = np.array([data[h][loss]["after_stage2"]["direction_mrad_median"]
                          - data[h]["focal_spot"]["after_stage2"]["direction_mrad_median"]
                          for h in sorted(data)])
            med = float(np.median(d))
            lo, hi = boot_ci(d)
            xs.append(i + (j - 1) * width)
            meds.append(med); los.append(med - lo); his.append(hi - med)
            stars.append("*" if float(stats.wilcoxon(d).pvalue) < 0.05 else "")
        ax.bar(xs, meds, width=width * 0.9, color=COLOURS[loss], alpha=0.9,
               label=LABELS[loss].replace("\n", " "))
        ax.errorbar(xs, meds, yerr=[los, his], fmt="none", ecolor="0.2", elinewidth=1.6, capsize=4)
        for x, m, st in zip(xs, meds, stars):
            if st:
                ax.text(x, m + (0.02 if m > 0 else -0.05), st, ha="center", fontsize=17,
                        fontweight="bold", color=COLOURS[loss])
    ax.axhline(0, color="#1f77b4", lw=2.2)
    ax.text(-0.72, -0.01, "centroid loss (reference)", color="#1f77b4", fontsize=12,
            fontweight="bold", va="top", ha="left")
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels([CASES[c][0].replace(" ", "\n") for c in conds], fontweight="bold")
    ax.set_ylabel("Pointing error minus centroid loss [mrad]\nabove the line = worse than the centroid")
    ax.set_title("Real data: every loss against the centroid, heliostat by heliostat",
                 fontsize=16, fontweight="bold", pad=14)
    ax.legend(frameon=False, ncol=3, loc="upper right", fontsize=12)
    ax.set_xlim(-0.75, len(conds) - 0.3)
    fig.text(0.5, -0.01, f"* paired difference significant at p < 0.05 (Wilcoxon, "
                         f"{len(by[conds[0]])} heliostats)", ha="center", fontsize=11, color="0.35")
    fig.tight_layout()
    p = FIGS / "overview_vs_centroid.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def stage2_gain(by: dict) -> pathlib.Path:
    """What Stage 2 actually buys over Stage 1, per loss and condition, paired per heliostat."""
    conds = [c for c in CASES if by.get(c)]
    fig, ax = plt.subplots(figsize=(11.5, 5.6))
    width = 0.2
    for j, loss in enumerate(LOSSES):
        xs, meds, los, his = [], [], [], []
        for i, c in enumerate(conds):
            data = by[c]
            d = np.array([data[h][loss]["after_stage2"]["direction_mrad_median"]
                          - data[h][loss]["after_stage1"]["direction_mrad_median"]
                          for h in sorted(data)])
            med = float(np.median(d))
            lo, hi = boot_ci(d)
            xs.append(i + (j - 1.5) * width)
            meds.append(med); los.append(med - lo); his.append(hi - med)
        ax.bar(xs, meds, width=width * 0.9, color=COLOURS[loss], alpha=0.9,
               label=LABELS[loss].replace("\n", " "))
        ax.errorbar(xs, meds, yerr=[los, his], fmt="none", ecolor="0.2", elinewidth=1.6, capsize=4)
    ax.axhline(0, color="0.3", lw=2.2)
    ax.text(-0.75, -0.02, "no image loss at all (Stage 1)", color="0.3", fontsize=12,
            fontweight="bold", va="top", ha="left")
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels([CASES[c][0].replace(" ", "\n") for c in conds], fontweight="bold")
    ax.set_ylabel("Change in pointing error from Stage 2 [mrad]\nbelow the line = Stage 2 helped")
    ax.set_title("On real data, training on the images does not improve pointing",
                 fontsize=16, fontweight="bold", pad=14)
    ax.legend(frameon=False, ncol=4, loc="upper right", fontsize=12)
    ax.set_xlim(-0.8, len(conds) - 0.25)
    fig.tight_layout()
    q = FIGS / "stage2_gain.png"
    fig.savefig(q, bbox_inches="tight")
    plt.close(fig)
    return q


def synthetic_vs_real(by: dict) -> pathlib.Path:
    """The scale slide: the same pipeline and heliostats, simulated truth against real measurements."""
    synth_path = _ROOT / "new_outputs" / "kr_loss_study" / "true_axis_results.json"
    if not synth_path.exists():
        return None
    rows = json.loads(synth_path.read_text())
    pairs = (("M1", "R0", "ideal mirrors"), ("M2", "R1", "measured mirrors"),
             ("M0", "R2", "mirrors and blocking"))
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.2), sharey=False)
    for ax, kind in zip(axes, ("synthetic", "real")):
        for j, loss in enumerate(["stage1"] + list(LOSSES)):
            xs, ys = [], []
            for i, (mc, rc, _lbl) in enumerate(pairs):
                if kind == "synthetic":
                    sel = [r for r in rows if r["condition"] == mc and r["loss"] ==
                           (LOSSES[0] if loss == "stage1" else loss)]
                    v = [r["s1_axis_dir_mrad"] if loss == "stage1" else r["axis_dir_mrad"]
                         for r in sel]
                else:
                    data = by.get(rc, {})
                    key = "after_stage1" if loss == "stage1" else "after_stage2"
                    l = LOSSES[0] if loss == "stage1" else loss
                    v = [data[h][l][key]["direction_mrad_median"] for h in sorted(data)]
                if v:
                    xs.append(i + (j - 2) * 0.16)
                    ys.append(float(np.median(v)))
            ax.bar(xs, ys, width=0.14, color=COLOURS[loss], alpha=0.9,
                   label=LABELS[loss].replace("\n", " ") if kind == "synthetic" else None)
        ax.set_xticks(range(len(pairs)))
        ax.set_xticklabels([lbl.replace(" ", "\n") for _m, _r, lbl in pairs], fontweight="bold")
        ax.set_title("Simulated data, error against the true axis" if kind == "synthetic"
                     else "Real data, error against the measured spot", fontsize=13)
        ax.set_ylabel("Pointing error [mrad]")
    axes[0].set_ylim(0, 2.8)
    axes[1].set_ylim(0, 2.8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOURS[k]) for k in ["stage1"] + list(LOSSES)]
    fig.legend(handles, [LABELS[k].replace("\n", " ") for k in ["stage1"] + list(LOSSES)],
               frameon=False, ncol=5, loc="lower center", fontsize=12,
               bbox_to_anchor=(0.5, -0.09))
    fig.suptitle("The same 10 heliostats and the same pipeline, simulated and real",
                 fontsize=16, fontweight="bold")
    fig.text(0.5, -0.145, "Simulated: the losses differ by 0.1 to 0.2 mrad against a 0.75 mrad "
                         "floor. Real: the floor is 2.5 mrad and the losses are indistinguishable.",
             ha="center", fontsize=11, color="0.35")
    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    q = FIGS / "synthetic_vs_real.png"
    fig.savefig(q, bbox_inches="tight")
    plt.close(fig)
    return q


def tables(by: dict) -> dict:
    report: dict = {}
    for key, name in (("direction_mrad_median", "direction"), ("centroid_mrad_median", "centroid")):
        print(f"\n=== {name} error, median over heliostats (mrad) ===")
        print(f"{'condition':30s} {'stage1':>7s} " + " ".join(f"{l:>11s}" for l in LOSSES))
        for cond in CASES:
            data = by.get(cond)
            if not data:
                continue
            hels = sorted(data)
            s1 = np.median([series(data, h, key)[0] for h in hels])
            cells = []
            for l in LOSSES:
                cells.append(np.median([data[h][l]["after_stage2"][key] for h in hels]))
            print(f"{CASES[cond][0]:30s} {s1:7.2f} " + " ".join(f"{c:11.2f}" for c in cells))
            report.setdefault(name, {})[cond] = {
                "n": len(hels), "stage1": float(s1),
                **{l: float(c) for l, c in zip(LOSSES, cells)}}
        print(f"\npaired against the centroid loss ({name}):")
        for cond in CASES:
            data = by.get(cond)
            if not data:
                continue
            hels = sorted(data)
            out = []
            for l in LOSSES:
                if l == "focal_spot":
                    continue
                d = np.array([data[h][l]["after_stage2"][key]
                              - data[h]["focal_spot"]["after_stage2"][key] for h in hels])
                p = float(stats.wilcoxon(d).pvalue)
                verdict = "worse" if (np.median(d) > 0 and p < 0.05) else (
                    "better" if (np.median(d) < 0 and p < 0.05) else "tie")
                out.append(f"{l} {verdict} {np.median(d):+.3f} (p {p:.3f})")
                report[name].setdefault(cond, {}).setdefault("paired", {})[l] = {
                    "median_diff": float(np.median(d)), "p": p, "verdict": verdict}
            print(f"  {CASES[cond][0]:30s} " + " | ".join(out))
    return report


def main() -> None:
    by = load()
    if not by:
        print("no results yet")
        return
    FIGS.mkdir(parents=True, exist_ok=True)
    report = tables(by)
    for cond in CASES:
        if by.get(cond):
            print("wrote", case_figure(cond, by[cond]).name)
    print("wrote", overview(by).name)
    print("wrote", stage2_gain(by).name)
    q = synthetic_vs_real(by)
    if q is not None:
        print("wrote", q.name)
    (OUT / "summary.json").write_text(json.dumps(report, indent=1))
    print("wrote", OUT / "summary.json")


if __name__ == "__main__":
    main()
