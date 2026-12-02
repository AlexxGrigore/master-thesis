"""Detection against a partner photo from the same session: real unblocked pairs versus what a shadow adds.

Score = |off-diagonal of a photo - off-diagonal of the same heliostat's photo taken within the hour|. On real unblocked
pairs this is the real-photo floor. A shadowed photo's score is the same pair plus the shadow's measured off-diagonal
shift on real photos (the shift adds: real and simulated shifts agree, -0.036 and -0.040). Limit = 95th percentile of
the real unblocked same-hour pairs, each heliostat's pairs used as they are.

Output: new_outputs/realdata_controls/core_edge/local_reference/session_pairs.{md,png}
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats as st  # noqa: E402

import covariance_pattern as cp  # noqa: E402
import injected_real_check as ic  # noqa: E402

OUT = ic.RAW.parent / "local_reference"
Q = 0.95


def offd(variant: str) -> np.ndarray:
    return np.array([cp.frame(p)["d"][2] for p in ic.load_group("BA72", variant, "train", None)])[:49]


def main() -> None:
    log = json.loads((ic.BASE / "real_injected" / "injected.json").read_text())
    bl = np.array([x["blocked"] for x in log])
    pct = np.array([x["true_pct"] for x in log])[bl]
    pairs = dict(np.load(cp.OUT / "pair_differences.npz"))
    hour, other = pairs["same_hour"], pairs["other_day"]
    real_shift = (offd("real_injected") - offd("real_photos"))[bl]
    sim_shift = (offd("p50") - offd("clean"))[bl]
    lim = float(np.quantile(np.abs(hour), Q))
    rng = np.random.default_rng(0)
    # every same-hour pair with every shadow, both signs of pair order
    shadowed = np.abs(np.add.outer(np.r_[hour, -hour], real_shift))
    idx = rng.integers(0, len(hour), (2000,))
    boot = [np.quantile(np.abs(hour[rng.integers(0, len(hour), len(hour))]), Q) for _ in range(2000)]
    lo, hi = np.quantile(boot, [0.025, 0.975])
    caught = lambda sel: 100 * (shadowed[:, sel] > lim).mean()  # noqa: E731
    heavy = pct >= 20
    auc = float(st.mannwhitneyu(shadowed.ravel(), np.abs(hour)).statistic / (shadowed.size * len(hour)))
    L = ["# Detection against a same-session partner photo", "",
         f"Off-diagonal difference. {len(hour)} real unblocked same-hour pairs, 6 heliostats. Limit (95th percentile of "
         f"those pairs) {lim:.3f} (range from resampling the pairs {lo:.3f}-{hi:.3f}).", "",
         "| photos | median | over the limit |", "|---|---|---|",
         f"| real unblocked, same hour | {np.median(np.abs(hour)):.3f} | {100 * (np.abs(hour) > lim).mean():.0f} % |",
         f"| real unblocked, other day | {np.median(np.abs(other)):.3f} | {100 * (np.abs(other) > lim).mean():.0f} % |",
         f"| simulated blocked vs its clean twin | {np.median(np.abs(sim_shift)):.3f} | {100 * (np.abs(sim_shift) > lim).mean():.0f} % |",
         f"| real shadow vs same photo | {np.median(np.abs(real_shift)):.3f} | {100 * (np.abs(real_shift) > lim).mean():.0f} % |",
         f"| real pair with one shadowed photo | {np.median(shadowed):.3f} | {caught(np.ones(len(pct), bool)):.0f} % (>= 20 % blocked: {caught(heavy):.0f} %; 8-20 %: {caught(~heavy):.0f} %) |",
         "", f"AUC, real pair with a shadow vs real pair without: {auc:.2f}."]
    (OUT / "session_pairs.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))

    lanes = [("simulated blocked", np.abs(sim_shift), "#C8102E"), ("real, one photo shadowed", shadowed.ravel(), "#7A4FBF"),
             ("real unblocked, same hour", np.abs(hour), "#E8A317"), ("real unblocked, other day", np.abs(other), "#B9B7AE")]
    fig, axes = plt.subplots(len(lanes), 1, figsize=(9, 5), sharex=True)
    edges = np.linspace(0, 0.16, 41)
    for ax, (name, v, color) in zip(axes, lanes):
        ax.hist(np.clip(v, 0, 0.1599), bins=edges, color=color, weights=np.full(len(v), 1 / len(v)))
        ax.axvline(lim, color="#52514e", ls=(0, (4, 3)), lw=1.3)
        ax.axvspan(lim, 0.16, color="#C8102E", alpha=0.06, lw=0)
        ax.set_yticks([])
        ax.set_ylabel(name, rotation=0, ha="right", va="center")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.text(1.01, 0.5, f"{100 * (v > lim).mean():.0f} % flagged", transform=ax.transAxes, va="center")
    axes[0].text(lim, 1.04, "limit", transform=axes[0].get_xaxis_transform(), ha="center", color="#52514e")
    axes[-1].set_xlabel("difference in spot rotation against a reference photo")
    fig.tight_layout()
    fig.savefig(OUT / "session_pairs.png", dpi=170)


if __name__ == "__main__":
    main()
