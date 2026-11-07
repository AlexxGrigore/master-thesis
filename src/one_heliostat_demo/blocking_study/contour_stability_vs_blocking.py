"""When does the extracted upper contour actually stay put under blocking?

`ba72_preprocessed_contour_comparison.py` shows one extreme case: two neighbours
stood bolt upright, 34 % of the rays gone, and the contour visibly drops. That
figure answers "is the contour always stable" with a no. This script answers the
follow-up: is there a regime where it IS stable, and does it beat the centroid
there.

Method: one fixed BA72 pose, same two blockers, tilt swept from upright (maximum
blocking) to laid flat (none). At each step both observables are compared against
the unblocked render:
  - contour: median vertical displacement of the extracted upper contour ridge,
    over the columns valid in both images
  - centroid: displacement of the flux centre of mass
Both are reported in metres on the plate and in mrad of pointing error, so they
can be put side by side.

Usage
-----
    python contour_stability_vs_blocking.py              # sweep + curves
    python contour_stability_vs_blocking.py --panels     # also the two-panel figure
                                                         # at the most stable useful tilt
"""
from __future__ import annotations

import argparse
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import loss_axis_bias as lab
from artist_extensions.contour_loss import ContourExtractor
from be25_centroid_scatter_no_blocking import calibrated_sunshape_std_mrad
from blocking_utils import aimed_neighbour_surfaces
from heliostat_context import target_plate_dimensions

OUT = pathlib.Path(__file__).resolve().parents[3] / "new_outputs/BA72/contour_stability"
SUN = [0.037787847220897675, 0.4960194528102875, -0.8674888014793396, 0.0]
BLOCKERS = ["AZ70", "AZ71"]


def contour_curve(extractor, pp: torch.Tensor, height: float) -> np.ndarray:
    """Height in metres of the contour ridge per column, NaN where there is no edge."""
    c = extractor(pp[None])[0].numpy()
    peak = c.max(axis=0)
    ridge = c.argmax(axis=0).astype(float)
    ridge[peak < 0.1 * c.max()] = np.nan
    return height - (ridge + 0.5) * height / c.shape[0]


def centroid_m(pp: torch.Tensor, width: float, height: float) -> np.ndarray:
    f = pp.numpy()
    yy, xx = np.indices(f.shape)
    n = f.shape[0]
    return np.array([float(((xx + 0.5) * width / n * f).sum() / f.sum()),
                     float(((n - yy - 0.5) * height / n * f).sum() / f.sum())])


def build(device):
    lab.SURFACE_POINTS = 25
    lab.PREPROC, lab.PREPROC_ROUNDS, lab.PREPROC_SIGMA = "denoise", 2, 4.5
    sun = torch.tensor(SUN)
    w = lab.World("BA72", "real", False, calibrated_sunshape_std_mrad("BA72"), 10, 7, device)
    w.load_theta()
    motors = w.motors_for(sun)
    width, height = target_plate_dimensions(w.scenario, w.target_index)
    rows = [w.hg.names.index(h) for h in BLOCKERS]
    extractor = ContourExtractor(tau=0.58, eta=70, smoothing_rounds=2,
                                 gaussian_sigma=3, gaussian_kernel_size=13)
    with torch.no_grad():
        _, hit = w.reflection_axis(sun[None], motors)
        slant = float((hit[0] - w.kin.active_heliostat_positions[0, :3]).norm())
    return w, sun, motors, width, height, rows, extractor, slant


def render(w, sun, motors, rows, tilt, blocked: bool):
    if blocked:
        w._surfaces[0] = aimed_neighbour_surfaces(
            w.hg, w.scenario, sun, w.target_index, w.device,
            fixed_tilt_rows=rows, fixed_tilt=tilt)
    w.blocking = blocked
    with torch.no_grad():
        raw, fraction = w.render(0, sun, motors)
        return lab.preprocess(raw), fraction


def sweep(device, n_steps: int) -> list[dict]:
    w, sun, motors, width, height, rows, extractor, slant = build(device)
    pp0, _ = render(w, sun, motors, rows, 1.0, blocked=False)
    ref_curve = contour_curve(extractor, pp0, height)
    ref_cen = centroid_m(pp0, width, height)

    recs = []
    for tilt in np.linspace(0.0, 1.0, n_steps):
        pp, fraction = render(w, sun, motors, rows, float(tilt), blocked=True)
        curve = contour_curve(extractor, pp, height)
        ok = ~np.isnan(curve) & ~np.isnan(ref_curve)
        d_contour = float(np.median(np.abs(curve[ok] - ref_curve[ok]))) if ok.sum() else float("nan")
        d_centroid = float(np.linalg.norm(centroid_m(pp, width, height) - ref_cen))
        recs.append({"tilt": float(tilt), "blocked": fraction,
                     "contour_m": d_contour, "centroid_m": d_centroid,
                     "contour_mrad": d_contour / slant * 1000.0,
                     "centroid_mrad": d_centroid / slant * 1000.0,
                     "columns": int(ok.sum())})
        print(f"tilt={tilt:4.2f}  blocked={fraction*100:5.1f}%  "
              f"contour={d_contour*100:5.1f} cm ({recs[-1]['contour_mrad']:.2f} mrad)  "
              f"centroid={d_centroid*100:5.1f} cm ({recs[-1]['centroid_mrad']:.2f} mrad)")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sweep.json").write_text(json.dumps({"slant_m": slant, "records": recs}, indent=1))
    return recs


def plot_curves(recs: list[dict]) -> None:
    b = np.array([r["blocked"] for r in recs]) * 100
    fig, ax = plt.subplots(figsize=(8.0, 5.6))
    ax.plot(b, [r["contour_mrad"] for r in recs], "o-", c="#00a0c0", lw=2.0,
            label="upper contour")
    ax.plot(b, [r["centroid_mrad"] for r in recs], "s-", c="#d1495b", lw=2.0,
            label="flux centroid")
    ax.set_xlabel("rays blocked [%]")
    ax.set_ylabel("displacement from the unblocked render [mrad]")
    ax.set_title("BA72, one pose: how far each observable moves as blocking grows")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        path = OUT / f"contour_vs_centroid_stability.{suffix}"
        fig.savefig(path, dpi=200)
        print(f"wrote {path}")


def panels(device, tilt: float) -> None:
    """Two-panel figure, same style as the 34 % one, at a tilt where the contour holds."""
    w, sun, motors, width, height, rows, extractor, slant = build(device)
    pp0, _ = render(w, sun, motors, rows, 1.0, blocked=False)
    pp1, fraction = render(w, sun, motors, rows, tilt, blocked=True)
    ref_curve = contour_curve(extractor, pp0, height)
    curve = contour_curve(extractor, pp1, height)
    ok = ~np.isnan(curve) & ~np.isnan(ref_curve)
    d = float(np.median(np.abs(curve[ok] - ref_curve[ok])))
    cen0 = centroid_m(pp0, width, height)
    cen1 = centroid_m(pp1, width, height)
    dc = float(np.linalg.norm(cen1 - cen0))
    x = (np.arange(pp0.shape[1]) + 0.5) * width / pp0.shape[1]

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.8))
    for ax, pp, cur, cen, title in (
            (axes[0], pp0, ref_curve, cen0, "unblocked, 0.0 % of rays blocked"),
            (axes[1], pp1, curve, cen1, f"blocked, {fraction*100:.1f} % of rays blocked")):
        ax.imshow(pp.numpy(), cmap="inferno", origin="upper",
                  extent=[0, width, 0, height], aspect="equal", vmin=0, vmax=1)
        ax.plot(x, cur, "-", c="#00e5ff", lw=2.2, zorder=5, label="extracted upper contour")
        if ax is axes[1]:
            ax.plot(x, ref_curve, "--", c="white", lw=1.6, zorder=4, label="unblocked reference")
        ax.scatter([cen[0]], [cen[1]], marker="o", s=110, c="#00e5ff", edgecolor="black",
                   linewidths=1.2, zorder=6, label="flux centroid")
        ax.set_title(title, fontsize=13)
        ax.set_xlabel("east on target plate [m]")
    axes[0].set_ylabel("up on target plate [m]")
    axes[1].legend(loc="lower left", fontsize=11, framealpha=0.85)
    fig.suptitle(f"BA72, one pose: at {fraction*100:.0f} % blocking the contour holds to "
                 f"{d*100:.0f} cm ({d/slant*1000:.2f} mrad) while the centroid moves "
                 f"{dc*100:.0f} cm ({dc/slant*1000:.2f} mrad)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        path = OUT / f"contour_stable_case_tilt{tilt:.2f}.{suffix}"
        fig.savefig(path, dpi=200)
        print(f"wrote {path}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=9)
    p.add_argument("--panels", action="store_true")
    p.add_argument("--tilt", type=float, default=None, help="tilt for the two-panel figure")
    args = p.parse_args()
    torch.set_num_threads(2)
    device = torch.device("cpu")
    recs = sweep(device, args.steps)
    plot_curves(recs)
    if args.panels:
        tilt = args.tilt
        if tilt is None:  # most blocking that still keeps the contour under 5 cm
            stable = [r for r in recs if r["contour_m"] < 0.05]
            tilt = max(stable, key=lambda r: r["blocked"])["tilt"] if stable else recs[-1]["tilt"]
        panels(device, float(tilt))


if __name__ == "__main__":
    main()
