"""Train and validation loss per epoch for the no-blocking loss study (Stage 1 + five Stage-2 runs).

One panel per run, log scale, read from each run's `stage*_epoch_history.csv`. "Validation" is the
selection split (the dataset's `test` folder under SWAP_VAL_TEST = True), i.e. the curve the
scheduler and best-epoch selection follow. The marked epoch is the one that was kept.

Usage
-----
    python plot_noblocking_loss_curves.py AA23   # -> new_outputs/AA23/noblocking_loss_study/loss_curves.png
    python plot_noblocking_loss_curves.py AA30 --final   # overnight run: each loss at the budget
                                                         # it converged at (CONVERGENCE_RESULTS)
"""
from __future__ import annotations

import csv
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]
HELIOSTAT = sys.argv[1] if len(sys.argv) > 1 else "AA23"
_SFX = f"_{sys.argv[2]}" if len(sys.argv) > 2 else ""      # dataset tag, e.g. centre
FINAL = "--final" in sys.argv
if FINAL:
    _SFX = "_lr_act_pc"
RUNS = ROOT / "outputs" / "new_mapping_function" / f"{HELIOSTAT.lower()}_noblocking_study{_SFX}"
OUT = ROOT / "new_outputs" / HELIOSTAT / f"noblocking_loss_study{_SFX}" / "loss_curves.png"


def final_dirs() -> dict[str, pathlib.Path]:
    """Overnight run: the budget each loss was taken at, from CONVERGENCE_RESULTS.md."""
    md = ROOT / "new_outputs" / HELIOSTAT / "noblocking_loss_study_lr_act_pc" / "CONVERGENCE_RESULTS.md"
    names = {"centroid": "stage2_centroid", "upper contour": "stage2_contour",
             "pixel": "stage2_pixel", "projection": "stage2_projection",
             "projection + pixel": "stage2_projection_pixel"}
    out = {"stage1": RUNS / "stage1"}
    for line in md.read_text().splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if cells and cells[0] in names and cells[1].isdigit():
            out[names[cells[0]]] = RUNS.with_name(f"{RUNS.name}_e{cells[1]}") / names[cells[0]]
    return out
PANELS = [("stage1", "Stage 1: forward aim"), ("stage2_centroid", "Stage 2: centroid"),
          ("stage2_contour", "Stage 2: upper contour"), ("stage2_pixel", "Stage 2: pixel"),
          ("stage2_projection", "Stage 2: projection"),
          ("stage2_projection_pixel", "Stage 2: projection + pixel")]
TRAIN, VAL, INK, MUTED, GRID = "#3E7CA6", "#D98E4A", "#2E3440", "#7A8190", "#E6E9ED"


def read(run: str) -> dict[str, np.ndarray] | None:
    d = final_dirs()[run] if FINAL else RUNS / run
    if run == "stage1" and not d.exists():
        # Stage-2-only variants reuse another run's Stage 1: <..>_<exp> -> <..>, and the
        # epoch-budget folders <..>_lr_act_pc_e<N> -> <..>_lr_act_pc
        import re
        name = RUNS.name
        m = re.search(r"_e\d+$", name)
        if m:
            d = RUNS.with_name(name[: m.start()]) / run
        for exp in ("_lr_quarter", "_lr_act_300", "_lr_act"):
            if name.endswith(exp):
                d = RUNS.with_name(name[: -len(exp)]) / run
    if run == "stage1" and not d.exists():       # blocking-modelled runs share the blockdata one
        d = pathlib.Path(str(d).replace("_blockmodel", "_blockdata"))
    f = next(d.glob("stage*_epoch_history.csv"), None)
    if f is None:
        return None                      # this budget folder did not rerun that loss
    rows = list(csv.DictReader(f.open()))
    return {k: np.array([float(r[k]) if r[k] not in ("", "nan") else np.nan for r in rows])
            for k in ("epoch", "train_loss", "val_loss", "lr")}


def main() -> None:
    plt.rcParams.update({
        "font.size": 11, "axes.titlesize": 12.5, "figure.dpi": 150,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#C8CDD4",
        "text.color": INK, "axes.labelcolor": "#4A5260", "xtick.color": MUTED,
        "ytick.color": MUTED,
    })
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2))
    for ax, (run, title) in zip(axes.flat, PANELS):
        h = read(run)
        if h is None:
            ax.axis("off")
            ax.text(0.5, 0.5, f"{title}\nnot rerun at this budget", ha="center", va="center",
                    color=MUTED, fontsize=11, transform=ax.transAxes)
            continue
        if FINAL and run != "stage1":
            title = f"{title}  ({len(h['epoch'])} epochs)"
        ax.plot(h["epoch"], h["train_loss"], color=TRAIN, lw=1.6, label="train")
        ax.plot(h["epoch"], h["val_loss"], color=VAL, lw=1.6, label="validation")
        best = int(np.nanargmin(h["val_loss"]))
        ax.plot(h["epoch"][best], h["val_loss"][best], "o", color=VAL, ms=7, mec="white",
                zorder=5)
        ax.annotate(f"kept: epoch {int(h['epoch'][best])}", (h["epoch"][best], h["val_loss"][best]),
                    xytext=(6, 8), textcoords="offset points", fontsize=9, color=VAL)
        # LR drops, as faint verticals
        for e in h["epoch"][1:][np.diff(h["lr"]) < 0]:
            ax.axvline(e, color="#C8CDD4", lw=0.8, ls=(0, (2, 3)), zorder=0)
        ax.set_yscale("log")
        ax.set_title(title, fontweight="semibold", pad=8)
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss")
        ax.grid(color=GRID, lw=0.8, which="major")
        ax.set_axisbelow(True)
    axes.flat[0].legend(frameon=False, loc="upper right")
    what = ("blocking in data and model" if "_blockmodel" in RUNS.name else
            "blocking in data, not in model" if "_blockdata" in RUNS.name else "no blocking")
    fig.suptitle(f"{HELIOSTAT}, {what}, real mirror: training curves", fontsize=15,
                 fontweight="semibold", y=1.0)
    fig.text(0.5, -0.01, "log scale; each loss has its own units, so compare shapes, not levels "
             "across panels.  validation = selection split.  dotted lines = learning-rate drops",
             ha="center", fontsize=10, color=MUTED, style="italic")
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
