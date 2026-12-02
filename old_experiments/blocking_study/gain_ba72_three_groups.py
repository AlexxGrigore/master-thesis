"""Simulated unblocked, simulated blocked, real far unblocked and real BA72 photos on the gain score.

score = distance^2 to the unblocked spot - smallest distance^2 to a blocked spot. Above 0: closer to a blocked spot.
Limit: 99th percentile of the simulated unblocked photos of draws 1-7. Reads the scores saved by gain_score.py.

Output: new_outputs/realdata_controls/core_edge/gain/gain_ba72_three_groups.png
"""

from __future__ import annotations

import json
import pathlib

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import injected_real_check as ic  # noqa: E402

GAIN = pathlib.Path(__file__).resolve().parents[3] / "new_outputs" / "realdata_controls" / "core_edge" / "gain"
SCALE = 1e3  # shown in units of 1e-3


def scores(name: str) -> np.ndarray:
    return np.array([x["gain"] for x in json.loads((GAIN / f"{name}.json").read_text())]) * SCALE


def main() -> None:
    sim = np.concatenate([scores(f"limit_draw{d}") for d in range(1, 8)])
    real = scores("BA72_real_photos")
    log = json.loads((ic.BASE / "real_injected" / "injected.json").read_text())
    p50 = scores("BA72_p50")
    assert len(p50) == len(log)
    blocked = p50[np.array([x["blocked"] for x in log])]
    worst_files = [GAIN / f"worst_draw{d}.json" for d in range(8)]
    worst = np.concatenate([scores(f"worst_draw{d}") for d in range(8)]) if all(p.exists() for p in worst_files) else None
    far = np.concatenate([scores(f"{h}_real_photos") for h in ("BA28", "BE35", "BE25")])
    lim = float(np.quantile(sim, 0.99))
    print(f"far n={len(far)} median={np.median(far):.4f} over={100 * (far > lim).mean():.1f}%")
    print(f"sim n={len(sim)} min={sim.min():.4f} median={np.median(sim):.4f} max={sim.max():.4f} limit={lim:.5f}")
    print(f"real n={len(real)} min={real.min():.4f} q10,50,90={np.quantile(real, [.1, .5, .9]).round(3)} "
          f"max={real.max():.4f} over={100 * (real > lim).mean():.1f}% over-sim={100 * (sim > lim).mean():.1f}%")
    print(f"blocked n={len(blocked)} min={blocked.min():.4f} q10,50,90={np.quantile(blocked, [.1, .5, .9]).round(3)} "
          f"max={blocked.max():.4f} over={100 * (blocked > lim).mean():.1f}%")
    hi = float(np.ceil(max(real.max(), blocked.max(), worst.max() if worst is not None else 0)))
    lo = min(-0.5, float(np.floor(min(sim.min(), real.min(), blocked.min(), far.min()))))
    edges = np.concatenate([np.arange(lo, 1, 0.05), np.geomspace(1, hi, 30)])
    fig, axes = plt.subplots(4 if worst is not None else 3, 1, figsize=(10, 8.5 if worst is not None else 6.8), sharex=True)
    lanes = [(axes[0], sim, "#00A6D6", f"Simulated unblocked ({len(sim)} photos)"),
             (axes[1], blocked, "#C8102E", f"Simulated blocked ({len(blocked)} photos)"),
             (axes[2], real, "#7A4FBF", f"Real BA72 ({len(real)} photos)")]
    if worst is not None:
        lanes[-1] = (axes[3], real, "#7A4FBF", f"Real BA72 ({len(real)} photos)")
        lanes.insert(2, (axes[2], worst, "#7A1020", f"Simulated blocked, worst case ({len(worst)} photos)"))
    for ax, v, color, title in lanes:
        assert v.min() >= edges[0] and v.max() <= edges[-1]
        ax.hist(v, bins=edges, color=color)
        ax.set_xscale("symlog", linthresh=1, linscale=1)
        med = float(np.median(v))
        ax.axvline(med, color="#1a1a1a", lw=1.6)
        ax.axvline(lim, color="#52514e", ls=(0, (4, 3)), lw=1.3)
        ax.set_title(f"{title}: median {med / SCALE:.6f}, {100 * (v > lim).mean():.0f} % over the limit", loc="left", fontsize=11)
        ax.set_ylabel("photos")
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].annotate("limit", xy=(lim, 0.8), xycoords=axes[0].get_xaxis_transform(), xytext=(6, 0),
                     textcoords="offset points", color="#52514e")
    axes[-1].set_xlim(edges[0], edges[-1])
    axes[-1].set_xticks([0, 1, 5, 10, 20], ["0", "0.001", "0.005", "0.010", "0.020"])
    axes[-1].set_xlabel("Difference score (linear to 0.001, logarithmic above)\nSolid line: median; dashed line: simulated 99th percentile")
    fig.tight_layout()
    fig.savefig(GAIN / "gain_ba72_three_groups.png", dpi=170)


if __name__ == "__main__":
    main()
