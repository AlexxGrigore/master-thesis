"""Simulated unblocked, all simulated blocked and the real BA72 photos on the paper's original score.

Score: z of covariance_sun_proj (bm.score). Limit: 99th percentile of the simulated unblocked photos, draws 1-7.
Blocked (draws 0-7, only photos blocked according to the truth files):
    random tilts: set p90, neighbours at random tilts (training and test photos)
    worst case: set pmax90, each photo blocked at its maximum (training photos)
Real: all BA72 benchmark photos, from real_on_paper_score.py.

Output: new_outputs/realdata_controls/core_edge/paper_score_sim_lanes.png
"""

from __future__ import annotations

import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]
SYN = ROOT / "datasets" / "synthetic"
OUT = ROOT / "new_outputs" / "realdata_controls" / "core_edge"
DRAWS = range(8)


def blocked(variant: str, splits: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Scores and blocked shares of the photos that the truth files mark as blocked."""
    z, pct = [], []
    for d in DRAWS:
        base = SYN / f"ba72_hr_s{d}" / variant
        for s in splits:
            truth = {x["train_index"]: x for x in json.loads((base / f"truth_{s}.json").read_text())}
            rows = json.loads((base / f"scores_{s}.json").read_text())
            assert len(truth) == len(rows)
            for x in rows:
                t = truth[x["train_index"]]
                if t["blocked"]:
                    z.append(x["z_max"])
                    pct.append(t["blocked_pct"])
    return np.array(z), np.array(pct)


def main() -> None:
    sim = np.array([x["z_max"] for d in range(1, 8) for x in
                    json.loads((SYN / f"ba72_hr_s{d}" / "clean" / "scores_train.json").read_text())])
    lim = float(np.quantile(sim, 0.99))
    rnd, rnd_pct = blocked("p90", ("train", "test"))
    worst, worst_pct = blocked("pmax90", ("train",))
    real = np.array([x["z_max"] for s in ("train", "test", "val") for x in
                     json.loads((SYN / "ba72_hr_s0" / "real_photos" / f"scores_{s}.json").read_text())])
    print(f"limit {lim:.3f}")
    print(f"real n={len(real)} min/med/max={real.min():.2f}/{np.median(real):.2f}/{real.max():.2f} "
          f"over={100 * (real > lim).mean():.1f}%")
    print(f"unblocked n={len(sim)} median={np.median(sim):.2f} max={sim.max():.2f} over={100 * (sim > lim).mean():.1f}%")
    for name, v, p in (("random tilts", rnd, rnd_pct), ("worst case", worst, worst_pct)):
        print(f"{name} n={len(v)} score min/med/max={v.min():.2f}/{np.median(v):.2f}/{v.max():.2f} "
              f"blocked% min/med/max={p.min():.1f}/{np.median(p):.1f}/{p.max():.1f} "
              f"over={100 * (v > lim).mean():.1f}% missed={(v <= lim).sum()} "
              f"missed blocked% max={p[v <= lim].max() if (v <= lim).any() else 0:.1f}")
    top = max(rnd.max(), worst.max(), real.max()) * 1.1
    edges = np.concatenate([np.arange(-3, 10, 0.5), np.geomspace(10, top, 30)])
    fig, axes = plt.subplots(4, 1, figsize=(9, 7.6), sharex=True)
    lanes = [(axes[0], sim, "#00A6D6", f"Simulated unblocked ({len(sim)} photos)"),
             (axes[1], rnd, "#C8102E", f"Simulated blocked, random tilts ({len(rnd)} photos)"),
             (axes[2], worst, "#7A1020", f"Simulated blocked, worst case ({len(worst)} photos)"),
             (axes[3], real, "#7A4FBF", f"Real BA72 ({len(real)} photos)")]
    for ax, v, color, title in lanes:
        assert v.min() >= edges[0] and v.max() <= edges[-1]
        ax.hist(v, bins=edges, color=color)
        ax.set_xscale("symlog", linthresh=10, linscale=1)
        ax.axvline(lim, color="#52514e", ls=(0, (4, 3)), lw=1.3)
        med = float(np.median(v))
        ax.axvline(med, color="#1a1a1a", lw=1.6)
        ax.set_title(f"{title}: median {med:.1f}, {100 * (v > lim).mean():.0f} % over the limit", loc="left", fontsize=11)
        ax.set_ylabel("photos")
        ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].annotate(f"limit {lim:.2f}", xy=(lim, 0.8), xycoords=axes[0].get_xaxis_transform(), xytext=(6, 0),
                     textcoords="offset points", color="#52514e")
    axes[3].set_xlim(edges[0], edges[-1])
    ticks = [t for t in (0, 5, 10, 100, 1000) if t < edges[-1]]
    axes[3].set_xticks(ticks, [str(t) for t in ticks])
    axes[3].set_xlabel("score (linear to 10, logarithmic above); solid line = median, dashed line = limit")
    fig.tight_layout()
    fig.savefig(OUT / "paper_score_sim_lanes.png", dpi=170)


if __name__ == "__main__":
    main()
