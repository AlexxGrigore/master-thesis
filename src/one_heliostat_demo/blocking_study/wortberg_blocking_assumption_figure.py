"""Explainer figure: Wortberg's assumption that blocking eats the LOWER part of the spot.

This is a schematic, not a render. The flux is an analytic Gaussian and the
attenuation is a smooth step below a cut line, which is exactly the modelling
assumption being illustrated: neighbours standing in front of the heliostat take
a bite out of the bottom of the beam, so the measured spot is the true spot times
a lower-region attenuation. The consequence is drawn too: the centre of mass is
pulled upwards, while the upper rim of the spot is left where it was.

Usage
-----
    python wortberg_blocking_assumption_figure.py
    python wortberg_blocking_assumption_figure.py --kappa 0.9 --cut -0.15
"""
from __future__ import annotations

import argparse
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_ROOT = pathlib.Path(__file__).resolve().parents[3]
OUT = _ROOT / "new_outputs" / "illustrations"


def spot(n: int = 400, sx: float = 0.42, sy: float = 0.34) -> tuple:
    x = np.linspace(-1.0, 1.0, n)
    y = np.linspace(-1.0, 1.0, n)
    xx, yy = np.meshgrid(x, y)
    return x, y, np.exp(-(xx ** 2) / (2 * sx ** 2) - (yy ** 2) / (2 * sy ** 2))


def attenuation(y: np.ndarray, n: int, cut: float, kappa: float, soft: float) -> np.ndarray:
    """Smooth step: full strength well below `cut`, no effect well above it."""
    yy = np.repeat(y[:, None], n, axis=1)
    return 1.0 - kappa / (1.0 + np.exp((yy - cut) / soft))


def centroid(x: np.ndarray, y: np.ndarray, f: np.ndarray) -> tuple:
    w = f / f.sum()
    return float((w.sum(0) * x).sum()), float((w.sum(1) * y).sum())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cut", type=float, default=-0.10, help="height of the attenuation boundary")
    p.add_argument("--kappa", type=float, default=0.85, help="how much of the lower part is removed")
    p.add_argument("--soft", type=float, default=0.06, help="softness of the boundary")
    p.add_argument("--color", default="#00e5ff", help="colour of the centroid markers")
    args = p.parse_args()

    x, y, clean = spot()
    n = clean.shape[0]
    blocked = clean * attenuation(y, n, args.cut, args.kappa, args.soft)
    ext = [x[0], x[-1], y[0], y[-1]]
    cy_clean = centroid(x, y, clean)[1]
    cx, cy = centroid(x, y, blocked)
    col = args.color

    fig, ax = plt.subplots(figsize=(7.6, 7.2))
    ax.imshow(blocked / clean.max(), cmap="inferno", origin="lower", extent=ext,
              aspect="equal", vmin=0, vmax=1)
    # iso-lines of the UNBLOCKED spot: below the cut they sit in attenuated ground,
    # above it they still hug the spot, which is the point being made
    ax.contour(x, y, clean / clean.max(), levels=[0.3, 0.6, 0.9], colors="white",
               linewidths=0.9, alpha=0.8, linestyles="dashed", zorder=3)

    ax.axhspan(-1, args.cut, color="red", alpha=0.16, zorder=2)
    ax.axhline(args.cut, color="red", lw=2.2, zorder=4)
    ax.text(0.0, -0.93, "attenuated", color="red", fontsize=15, fontweight="bold",
            ha="center", va="bottom", zorder=7)

    ax.axhline(cy_clean, color=col, lw=1.4, ls=":", alpha=0.9, zorder=5)
    ax.annotate("", xy=(-0.78, cy), xytext=(-0.78, cy_clean),
                arrowprops=dict(arrowstyle="-|>", color=col, lw=2.6), zorder=7)
    ax.text(-0.73, (cy_clean + cy) / 2, "centroid\nmoves up", color=col,
            fontsize=14, fontweight="bold", va="center", zorder=7)
    ax.scatter([cx], [cy], marker="x", s=340, c=col, linewidths=3.2, zorder=6,
               label="flux centroid")

    proxy = plt.Line2D([], [], color="white", lw=1.2, ls="--")
    h, l = ax.get_legend_handles_labels()
    ax.legend(h + [proxy], l + ["unblocked spot"], loc="upper right",
              framealpha=0.85, fontsize=12)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_title("Wortberg's assumption: the neighbours eat the lower part of the spot,\n"
                 "so the centroid is pulled up while the upper rim stays put", fontsize=14)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        path = OUT / f"wortberg_blocking_assumption.{suffix}"
        fig.savefig(path, dpi=200)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
