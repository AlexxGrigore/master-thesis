"""Slide figures: the covariance matrix of the unblocked and the blocked photo (fig8), and what each entry means.

Covariance as in the detector: raw photo (8-bit PNG, flipped to physical up), each pixel weighted by its
intensity, positions in metres on the target plate, around the flux centroid.
Outputs (new_outputs/BA72/blockmix/presentation/):
  fig9a_cov_unblocked.png, fig9b_cov_blocked.png, fig9c_cov_meaning.png
"""

import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_here))
import blockmix_ba72 as bm  # noqa: E402
from blocking_detection_features import ShapeDescriptor  # noqa: E402

DRAW, PHOTO = 0, 25
OUT = bm.gen._ROOT / "new_outputs" / "BA72" / "blockmix" / "presentation"
DIAG, OFF = "#3D7AA6", "#D98C4A"


def plate_size() -> tuple[float, float]:
    from blocking_detection_flux_ladder import LadderRenderer
    from heliostat_context import target_plate_dimensions
    import gen_study_dataset as gsd
    cal = json.loads((bm.root(DRAW) / "sunvar" / "dataset" / "train" / bm.HID / f"{PHOTO:04d}" /
                      "calibration_properties.json").read_text())
    r = LadderRenderer(rays=gsd.N_RAYS, surface_points=2, stage1_kinematics=False)
    return target_plate_dimensions(r.scenario, int(cal["target_area_index"]))


def cov(variant: str, w: float, h: float) -> np.ndarray:
    img = np.asarray(Image.open(bm.root(DRAW) / variant / "dataset" / "train" / bm.HID / f"{PHOTO:04d}" /
                                "flux_image.png"), dtype=np.float32) / 255.0
    return ShapeDescriptor(np.flipud(img).copy(), w, h).cov


def draw_matrix(ax, cells: list[list[str]], fontsize: float) -> None:
    """2x2 matrix with brackets; diagonal cells blue, off-diagonal orange."""
    for i in range(2):
        for j in range(2):
            col = DIAG if i == j else OFF
            ax.add_patch(FancyBboxPatch((j * 1.1 + 0.05, (1 - i) * 1.1 + 0.05), 0.9, 0.9,
                                        boxstyle="round,pad=0.02,rounding_size=0.08", fc=col, ec="none", alpha=0.18))
            ax.text(j * 1.1 + 0.5, (1 - i) * 1.1 + 0.5, cells[i][j], ha="center", va="center", fontsize=fontsize,
                    color=col, fontweight="bold")
    for x, sgn in ((-0.08, 1), (2.28, -1)):  # square brackets
        ax.plot([x + sgn * 0.12, x, x, x + sgn * 0.12], [-0.05, -0.05, 2.25, 2.25], color="0.2", lw=3)
    ax.set_xlim(-0.35, 2.55)
    ax.set_ylim(-0.3, 2.5)
    ax.set_aspect("equal")
    ax.set_axis_off()


def matrix_figure(c: np.ndarray, label: str, name: str) -> None:
    fig, ax = plt.subplots(figsize=(4.4, 4.9))
    draw_matrix(ax, [[f"{c[0, 0]:.3f}", f"{c[0, 1]:.3f}"], [f"{c[1, 0]:.3f}", f"{c[1, 1]:.3f}"]], 20)
    ax.text(1.1, -0.3, label, ha="center", va="top", fontsize=15)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.1)
    fig.savefig(OUT / name, dpi=150, facecolor="white")
    plt.close(fig)


def draw_vector(ax, x0: float, cells: list[str], cols: list[str], fontsize: float, cw: float = 1.3) -> None:
    """3x1 column vector with brackets, cells top to bottom, left edge at x0."""
    for k, (txt, col) in enumerate(zip(cells, cols)):
        y = (2 - k) * 1.1
        ax.add_patch(FancyBboxPatch((x0 + 0.05, y + 0.05), cw, 0.9, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=col, ec="none", alpha=0.18))
        ax.text(x0 + 0.05 + cw / 2, y + 0.5, txt, ha="center", va="center", fontsize=fontsize, color=col, fontweight="bold")
    for x, sgn in ((x0 - 0.08, 1), (x0 + cw + 0.18, -1)):
        ax.plot([x + sgn * 0.12, x, x, x + sgn * 0.12], [-0.05, -0.05, 3.35, 3.35], color="0.2", lw=3)


def vector_figure(c_clean: np.ndarray, c_block: np.ndarray) -> None:
    """v = (d width², d height², sqrt(2) d cross) of blocked minus unblocked, with what each entry means."""
    d = c_block - c_clean
    v = [d[0, 0], d[1, 1], np.sqrt(2.0) * d[0, 1]]
    fig, ax = plt.subplots(figsize=(6.4, 4.9))
    draw_vector(ax, 0.0, [f"{x:+.3f}" for x in v], [DIAG, DIAG, OFF], 20)
    for k, lab in enumerate(["change in width²", "change in height²", "change in tilt (cross)  x √2"]):
        ax.text(1.75, (2 - k) * 1.1 + 0.5, lab, ha="left", va="center", fontsize=14, color="0.25")
    ax.text(-0.35, 1.65, "v =", ha="right", va="center", fontsize=22, fontweight="bold", color="0.2")
    ax.text(1.9, -0.35, "blocked − unblocked  [m²]", ha="center", va="top", fontsize=15)
    ax.set_xlim(-1.3, 5.3)
    ax.set_ylim(-0.7, 3.5)
    ax.set_aspect("equal")
    ax.set_axis_off()
    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    fig.savefig(OUT / "fig9d_v_vector.png", dpi=150, facecolor="white")
    plt.close(fig)
    print("v =", np.round(v, 4), "|v| =", round(float(np.linalg.norm(v)), 4))


def vector_named_figure() -> None:
    """Same vector without numbers: only what each entry is."""
    fig, ax = plt.subplots(figsize=(5.2, 4.9))
    draw_vector(ax, 0.0, ["Δ width²", "Δ height²", "√2 · Δ cross"], [DIAG, DIAG, OFF], 17, cw=1.7)
    ax.text(-0.35, 1.65, "v =", ha="right", va="center", fontsize=22, fontweight="bold", color="0.2")
    ax.text(0.9, -0.35, "Δ = blocked − unblocked", ha="center", va="top", fontsize=15)
    ax.set_xlim(-1.3, 2.7)
    ax.set_ylim(-0.7, 3.5)
    ax.set_aspect("equal")
    ax.set_axis_off()
    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    fig.savefig(OUT / "fig9e_v_vector_named.png", dpi=150, facecolor="white")
    plt.close(fig)


def vector_unbiased_figure() -> None:
    """v_unbiased = v - v_sun_change, named entries only (v_sun_change = (v . s) s)."""
    sun = "#C9A227"
    fig, ax = plt.subplots(figsize=(10.5, 4.9))
    ax.text(-0.35, 1.65, r"$\mathbf{v}_{\mathrm{unbiased}}$ =", ha="right", va="center", fontsize=22, color="0.2")
    draw_vector(ax, 0.0, ["Δ width²", "Δ height²", "√2 · Δ cross"], [DIAG, DIAG, OFF], 17, cw=1.7)
    ax.text(0.95, -0.35, r"$\mathbf{v}$", ha="center", va="top", fontsize=18, color="0.2")
    ax.text(2.55, 1.65, "−", ha="center", va="center", fontsize=34, color="0.2")
    draw_vector(ax, 3.2, ["Δ width²\nfrom sun", "Δ height²\nfrom sun", "√2 · Δ cross\nfrom sun"],
                [sun, sun, sun], 15, cw=1.7)
    ax.text(4.15, -0.35, r"$\mathbf{v}_{\mathrm{sun\ change}}$", ha="center", va="top", fontsize=18, color="0.2")
    ax.text(5.6, 1.65, "the part of v that a\ndifferent sun size\nwould also cause", ha="left", va="center",
            fontsize=13, color=sun)
    ax.set_xlim(-3.4, 7.6)
    ax.set_ylim(-0.9, 3.5)
    ax.set_aspect("equal")
    ax.set_axis_off()
    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    fig.savefig(OUT / "fig9f_v_unbiased.png", dpi=150, facecolor="white")
    plt.close(fig)


def score_figure() -> None:
    """score = |v_unbiased| / |C_pred| as a named fraction."""
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    ax.text(0.0, 0.0, "score =", ha="right", va="center", fontsize=26, color="0.2")
    ax.text(1.9, 0.55, r"$\|\,\mathbf{v}_{\mathrm{unbiased}}\,\|$", ha="center", va="center", fontsize=28,
            color=DIAG)
    ax.plot([0.35, 3.45], [0, 0], color="0.2", lw=2.5)
    ax.text(1.9, -0.55, r"$\|\,\mathbf{C}_{\mathrm{pred}}\,\|$", ha="center", va="center", fontsize=28, color="0.35")
    ax.text(3.9, 0.55, "shape change,\nsun part removed", ha="left", va="center", fontsize=14, color=DIAG)
    ax.text(3.9, -0.55, "size of the\npredicted spot", ha="left", va="center", fontsize=14, color="0.35")
    ax.text(1.4, -1.45, "relative shape change, no units", ha="center", va="center", fontsize=15, color="0.2")
    ax.set_xlim(-2.6, 6.2)
    ax.set_ylim(-1.8, 1.2)
    ax.set_aspect("equal")
    ax.set_axis_off()
    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    fig.savefig(OUT / "fig9g_score.png", dpi=150, facecolor="white")
    plt.close(fig)


def zscore_figure() -> None:
    """z = (score - mean of clean scores) / spread of clean scores, named fraction."""
    clean = "#4C9A6A"
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    ax.text(0.0, 0.0, "z =", ha="right", va="center", fontsize=26, color="0.2")
    ax.text(0.75, 0.55, "score", ha="center", va="center", fontsize=28, color=DIAG)
    ax.text(1.6, 0.55, "−", ha="center", va="center", fontsize=28, color="0.2")
    ax.text(2.65, 0.55, r"mean$_{\mathrm{clean}}$", ha="center", va="center", fontsize=28, color=clean)
    ax.plot([0.2, 3.7], [0, 0], color="0.2", lw=2.5)
    ax.text(1.95, -0.55, r"spread$_{\mathrm{clean}}$", ha="center", va="center", fontsize=28, color=clean)
    ax.text(4.1, 0.55, "this photo's score,\nminus the average of\n20 clean renders", ha="left", va="center",
            fontsize=13.5, color="0.3")
    ax.text(4.1, -0.55, "spread (std) of the\n20 clean scores", ha="left", va="center", fontsize=13.5, color=clean)
    ax.text(1.95, -1.45, "how many spreads this photo sits above clean photos", ha="center", va="center",
            fontsize=15, color="0.2")
    ax.set_xlim(-1.6, 6.6)
    ax.set_ylim(-1.8, 1.2)
    ax.set_aspect("equal")
    ax.set_axis_off()
    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    fig.savefig(OUT / "fig9h_zscore.png", dpi=150, facecolor="white")
    plt.close(fig)


def main() -> None:
    w, h = plate_size()
    pct = json.loads((bm.root(DRAW) / "sunvar" / "truth.json").read_text())[PHOTO]["blocked_pct"]
    c_clean, c_block = cov("sunvar_clean", w, h), cov("sunvar", w, h)
    print("unblocked\n", np.round(c_clean, 3), "\nblocked\n", np.round(c_block, 3))
    matrix_figure(c_clean, "unblocked  [m²]", "fig9a_cov_unblocked.png")
    matrix_figure(c_block, f"blocked ({pct:.0f} %)  [m²]", "fig9b_cov_blocked.png")
    vector_figure(c_clean, c_block)
    vector_named_figure()
    vector_unbiased_figure()
    score_figure()
    zscore_figure()

    fig, ax = plt.subplots(figsize=(4.4, 4.9))
    draw_matrix(ax, [["width²", "cross"], ["cross", "height²"]], 17)
    ax.text(1.1, -0.3, "spread left-right (width²), up-down (height²)\nand how the spot is tilted (cross)",
            ha="center", va="top", fontsize=11.5)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.14)
    fig.savefig(OUT / "fig9c_cov_meaning.png", dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
