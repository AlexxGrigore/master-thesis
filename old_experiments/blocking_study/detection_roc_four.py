"""Detection without a limit: ROC curves and score distributions, 25 % core score, the paper's four heliostats.

Scores come from gain_core_field.py / gain_core_one_draw.py (no new rendering). Per heliostat:

  unblocked   simulated, all draws, all splits
  blocked     simulated with random neighbour tilts (BA72: p90, others: p50), blocked photos only, all draws
  worst       simulated worst case (pmax90), blocked train photos, all draws
  real        real photos, all splits

ROC = how well the score separates two groups over every possible limit (AUC 1 = perfect, 0.5 = chance).

Usage::  python detection_roc_four.py
"""
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "datasets" / "synthetic").is_dir())
SRC = ROOT / "new_outputs" / "realdata_controls" / "core_edge" / "gain" / "core_field"
OUT = SRC / "roc"
HIDS = ("BA72", "BF39", "AX39", "AM38")
LEVEL = "0.25"
GROUPS = (("unblocked", "Simulated unblocked", "#1f9bd1"), ("blocked", "Simulated blocked, random tilts", "#c8102e"),
          ("worst", "Simulated blocked, worst case", "#7a0019"), ("real", "Real photos", "#7b4fbf"))


def load(hid: str) -> dict[str, np.ndarray]:
    seen = {}
    for p in sorted((SRC / hid).glob("*.json")):
        d = json.loads(p.read_text())
        if not isinstance(d, list):
            continue
        for x in d:
            kind = x.get("kind") or x.get("variant")
            if kind is None or "scores" not in x:
                continue
            seen[(kind, int(x.get("draw", 0)), x.get("split", "train"), int(x["k"]))] = x["scores"][LEVEL]["gain"]
    rand = "p90" if hid == "BA72" else "p50"
    pick = {"unblocked": "clean", "blocked": rand, "worst": "pmax90", "real": "real_photos"}
    return {g: np.array([v for (k, *_), v in seen.items() if k == kind]) for g, kind in pick.items()}


def roc(pos: np.ndarray, neg: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    thr = np.unique(np.concatenate([pos, neg, [np.inf, -np.inf]]))[::-1]
    tpr = np.array([(pos >= t).mean() for t in thr])
    fpr = np.array([(neg >= t).mean() for t in thr])
    auc = float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())
    return fpr, tpr, auc


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = {h: load(h) for h in HIDS}
    fig, axes = plt.subplots(2, len(HIDS), figsize=(4.2 * len(HIDS), 8.2))
    md = ["# Detection without a limit: 25 % core score, four heliostats", "",
          "AUC = probability that a photo of the first group scores higher than one of the second (1 = perfect "
          "separation, 0.5 = none). No limit is chosen anywhere.", "",
          "| Heliostat | n unblocked / blocked / worst / real | blocked vs unblocked | worst vs unblocked | "
          "real vs unblocked | blocked vs real | worst vs real | real median below blocked median |",
          "|---|---|---:|---:|---:|---:|---:|---|"]
    allv = np.concatenate([v for d in data.values() for v in d.values()])
    lo, hi = min(-1e-4, np.quantile(allv, .002) * 1.2), np.quantile(allv, .998) * 1.2
    edges = np.unique(np.concatenate([-np.geomspace(1e-6, -lo, 18), np.linspace(-1e-6, 1e-6, 5),
                                      np.geomspace(1e-6, hi, 30)]))
    for j, hid in enumerate(HIDS):
        d = data[hid]
        ax = axes[0, j]
        for g, lab, col in GROUPS:
            v = np.clip(d[g], edges[0], edges[-1])
            ax.hist(v, bins=edges, weights=np.full(len(v), 100 / len(v)), histtype="step", lw=1.8, color=col,
                    label=f"{lab} (n={len(v)})")
        ax.set_xscale("symlog", linthresh=1e-6, linscale=0.5)
        ax.set_xlim(edges[0], edges[-1])
        ticks = [t for t in (-1e-3, -1e-5, 0, 1e-5, 1e-3) if edges[0] <= t <= edges[-1]]
        ax.set_xticks(ticks, ["0" if t == 0 else f"{'-' if t < 0 else ''}1e{int(np.log10(abs(t)))}" for t in ticks])
        ax.set_title(hid)
        ax.set_xlabel("score (25 % core)")
        ax.spines[["top", "right"]].set_visible(False)
        if j == 0:
            ax.set_ylabel("photos (%)")
        ax = axes[1, j]
        pairs = (("blocked", "unblocked", "#c8102e", "-", "blocked vs unblocked"),
                 ("worst", "unblocked", "#7a0019", "-", "worst vs unblocked"),
                 ("real", "unblocked", "#7b4fbf", "-", "real vs unblocked"),
                 ("blocked", "real", "#c8102e", "--", "blocked vs real"))
        aucs = {}
        for a, b, col, ls, lab in pairs:
            fpr, tpr, auc = roc(d[a], d[b])
            aucs[(a, b)] = auc
            ax.plot(fpr, tpr, color=col, ls=ls, lw=1.8, label=f"{lab}, AUC {auc:.2f}")
        aucs[("worst", "real")] = roc(d["worst"], d["real"])[2]
        ax.plot([0, 1], [0, 1], color="0.7", lw=1, ls=":")
        ax.set_xlabel("share of the second group above the limit")
        if j == 0:
            ax.set_ylabel("share of the first group above the limit")
        ax.set_aspect("equal")
        ax.legend(frameon=False, fontsize=7.5, loc="lower right")
        ax.spines[["top", "right"]].set_visible(False)
        md.append(f"| {hid} | {len(d['unblocked'])} / {len(d['blocked'])} / {len(d['worst'])} / {len(d['real'])} | "
                  f"{aucs[('blocked', 'unblocked')]:.3f} | {aucs[('worst', 'unblocked')]:.3f} | "
                  f"{aucs[('real', 'unblocked')]:.3f} | {aucs[('blocked', 'real')]:.3f} | "
                  f"{aucs[('worst', 'real')]:.3f} | "
                  f"{'yes' if np.median(d['real']) < np.median(d['blocked']) else 'no'} "
                  f"({np.median(d['real']):.2e} vs {np.median(d['blocked']):.2e}) |")
    axes[0, 0].legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.suptitle("25 % core score: distributions (top) and ROC curves over every possible limit (bottom)")
    fig.tight_layout()
    fig.savefig(OUT / "detection_roc_four.png", dpi=160)
    (OUT / "RESULTS.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
