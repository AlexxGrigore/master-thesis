"""Figures that explain the detection score step by step (``new_outputs/score_variants/explainer/``).

1. ``moments.png``      what the covariance and third moments measure, on toy spots (a shadow makes a
                        spot narrower and lopsided; a bigger sun makes it wider)
2. ``example.png``      one BA72 photo geometry (train photo 11), simulated blocked and real: photo, core
                        mask, unblocked model, best blocked model, residuals, covariance ellipses
3. ``projection.png``   the distance as a vector: difference in moment space, sun-size direction removed
4. ``du_db.png``        every photo as (d_unblocked, d_best blocked); the lines of the score forms

Run from ``src``: ``python -m blocking_study.score_explainer``
"""

from __future__ import annotations

import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402

from blocking_study import score_variants as sv  # noqa: E402
from blocking_study.score_variants_report import COLOURS, LABELS, load  # noqa: E402

OUT = sv.OUT / "explainer"
HID, K = "BA72", 11
INK, GREY = "#222222", "#888888"
C_PHOTO, C_UNB, C_BLK = "#000000", "#0072B2", "#E69F00"


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)


# ------------------------------------------------------------------------------------------- 1
def toy_moments() -> None:
    n = 201
    x, y = np.meshgrid(np.linspace(-3, 3, n), np.linspace(-3, 3, n))

    def gauss(sx, sy, rho=0.0):
        z = (x / sx) ** 2 - 2 * rho * x * y / (sx * sy) + (y / sy) ** 2
        return np.exp(-z / (2 * (1 - rho ** 2)))

    base = gauss(0.8, 0.8)
    edge = (x + 0.6 * y + 0.3) / 0.35  # a blocker's soft shadow edge (blurred by the sun) over the lower left
    shadow = base * (1 - 0.95 / (1 + np.exp(edge)))
    spots = [("Model spot", base), ("Bigger sun:\nwider, same shape", gauss(1.0, 1.0)),
             ("Flatter top (like real photos):\nsame spread, symmetric", np.exp(-((x ** 2 + y ** 2) / 1.5 ** 2) ** 2)), ("Shadow (37 % blocked): one side dimmed,\nnarrower, tilted, lopsided", shadow)]

    def moments(img):
        a = img / img.sum()
        mx, my = (a * x).sum(), (a * y).sum()
        dx, dy = x - mx, y - my
        cov = np.array([[(a * dx * dx).sum(), (a * dx * dy).sum()], [(a * dx * dy).sum(), (a * dy * dy).sum()]])
        m3 = np.array([(a * dx ** 3).sum(), (a * dx * dx * dy).sum(), (a * dx * dy * dy).sum(), (a * dy ** 3).sum()])
        return (mx, my), cov, m3

    fig, axes = plt.subplots(1, 4, figsize=(12, 3.6))
    for ax, (title, img) in zip(axes, spots):
        ax.imshow(img, extent=(-3, 3, -3, 3), origin="lower", cmap="inferno")
        (mx, my), cov, m3 = moments(img)
        w, v = np.linalg.eigh(cov)
        ang = np.degrees(np.arctan2(v[1, 1], v[0, 1]))
        ax.add_patch(Ellipse((mx, my), 4 * np.sqrt(w[1]), 4 * np.sqrt(w[0]), angle=ang, fill=False, color="white", lw=1.5))
        skew = np.linalg.norm(m3) / np.trace(cov) ** 1.5
        ax.set_title(title, fontsize=9)
        ax.text(-2.8, -2.85, f"Sxx {cov[0, 0]:.2f}  Syy {cov[1, 1]:.2f}\nSxy {cov[0, 1]:+.2f}  skew {skew:.2f}",
                color="white", fontsize=8, va="bottom")
        ax.set_xticks([]), ax.set_yticks([])
    fig.suptitle("What the score measures: spread (white 2-sigma ellipse = covariance) and lopsidedness (third moments)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "moments.png", dpi=170)
    plt.close(fig)


# ------------------------------------------------------------------------------------------- 2
def _render_example(kind: str, name: str) -> dict:
    """Photo, unblocked model and best blocked model (by the covm3 distance) of one photo."""
    from blocking_study import score as sc
    from blocking_study.score_variants_report import distances
    rec = json.loads((sv.OUT / HID / kind / f"{name}.json").read_text())
    world, real_rows, split_index = _WORLD
    p = next(q for q in sv.photo_list(HID, kind) if q["name"] == name)
    i = split_index[(p["split"], p["k"])]
    photo_up, spot = sv._load(p, world, i)
    rows = [r for r in real_rows if r in world.blockers(i)]
    w, h = world.plate_size(i)
    aim = spot.view(1, 4).float()
    photo = sc.Shape(sc.blur_image(photo_up), w, h)
    render_set = sc._renderer(world, i, aim)
    world.set_sun(p["sun"])
    pred = sc._shifted_mean(render_set(None, 4, sc.FIT_SEED0), photo, w, h)
    # best candidate by covm3, as the recommended score
    from blocking_study.score_variants_report import _vec  # noqa: F401
    ph, pr = rec["photo"], rec["pred"]
    one = dict(rec, candidates=[])
    best, bestd = None, np.inf
    for c in rec["candidates"]:
        one["candidates"] = [c]
        d = distances(one)["covm3"][1]
        if d < bestd:
            best, bestd = c, d
    surf = world.neighbour_surfaces(i, dict(zip(rows, best["tilts"])), aim)
    blk = sc._shifted_mean(render_set(None, 4, sc.FIT_SEED0, surfaces=surf), photo, w, h)
    d = distances(rec)
    return dict(photo=photo.img, pred=pred, blk=blk, x=photo.x, y=photo.y, rec=rec, best=best, d=d,
                blockers=[world.hg.names[r] for r in rows])


def example() -> None:
    from scipy.ndimage import gaussian_filter

    from blocking_study.score import CORE_LEVEL, MASK_SMOOTH_PX
    real_name = next(json.loads(f.read_text())["name"] for f in (sv.OUT / HID / "real").glob("*.json")
                     if json.loads(f.read_text())["k"] == K)
    cases = [("Simulated, blocked", _render_example("sim_blocked", f"rand_train_{K:04d}")),
             ("Real photo", _render_example("real", real_name))]
    fig, axes = plt.subplots(2, 5, figsize=(15, 6.6))
    for row, (label, c) in enumerate(cases):
        sm = gaussian_filter(c["pred"], MASK_SMOOTH_PX)
        core = sm >= CORE_LEVEL * sm.max()
        ys, xs = np.where(core)
        pad = 12
        r0, r1 = max(ys.min() - pad, 0), ys.max() + pad
        c0, c1 = max(xs.min() - pad, 0), xs.max() + pad
        crop = (slice(r0, r1), slice(c0, c1))

        def unit(img):
            a = np.clip(img, 0, None) * core
            return a / a.sum()

        imgs = [("Photo + core mask (25 % of peak)", c["photo"]), ("Model, no blocking", c["pred"]),
                (f"Model, best shadow ({c['best']['blocked_pct']:.0f} % blocked)", c["blk"])]
        vmax = max(np.nanmax(i[crop]) for _, i in imgs)
        for j, (t, img) in enumerate(imgs):
            ax = axes[row, j]
            ax.imshow(img[crop], origin="lower", cmap="inferno", vmin=0, vmax=vmax)
            if j == 0:
                ax.contour(core[crop], levels=[0.5], colors="cyan", linewidths=1)
                for col, im in ((C_PHOTO, c["photo"]), (C_UNB, c["pred"]), (C_BLK, c["blk"])):
                    a = unit(im)[crop]
                    yy, xx = np.mgrid[0:a.shape[0], 0:a.shape[1]]
                    mx, my = (a * xx).sum(), (a * yy).sum()
                    cov = np.array([[(a * (xx - mx) ** 2).sum(), (a * (xx - mx) * (yy - my)).sum()],
                                    [(a * (xx - mx) * (yy - my)).sum(), (a * (yy - my) ** 2).sum()]])
                    w, v = np.linalg.eigh(cov)
                    ang = np.degrees(np.arctan2(v[1, 1], v[0, 1]))
                    ax.add_patch(Ellipse((mx, my), 4 * np.sqrt(w[1]), 4 * np.sqrt(w[0]), angle=ang, fill=False,
                                         color="white" if col == C_PHOTO else col, lw=1.6))
            ax.set_title(t, fontsize=9)
            ax.set_xticks([]), ax.set_yticks([])
        ru, rb = unit(c["photo"]) - unit(c["pred"]), unit(c["photo"]) - unit(c["blk"])
        lim = np.abs(ru[crop]).max()
        du, db = c["d"]["covm3"]
        for j, (t, r) in enumerate(((f"Photo - no blocking\nd_u = {du:.2e}", ru),
                                    (f"Photo - best shadow\nd_b = {db:.2e}", rb))):
            ax = axes[row, 3 + j]
            ax.imshow(r[crop], origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim)
            ax.set_title(t, fontsize=9)
            ax.set_xticks([]), ax.set_yticks([])
        axes[row, 0].set_ylabel(label, fontsize=11)
        share = 1 - db / du
        axes[row, 4].text(1.02, 0.5, f"explained {share * 100:.0f} %\n\nd_u - 2 d_b\n= {du - 2 * db:+.2e}",
                          transform=axes[row, 4].transAxes, fontsize=9, va="center")
    fig.text(0.01, 0.01, "Ellipses on the photo (2 sigma, inside the core): white = photo, blue = model without "
             "blocking, orange = model with the best shadow. Residual colour: red = photo brighter, blue = model brighter.",
             fontsize=8, color=GREY)
    fig.suptitle(f"{HID}, train photo {K}: the same sun and aim, simulated with blocking vs the real photo", fontsize=11)
    fig.tight_layout(rect=(0, 0.03, 0.93, 0.96))
    fig.savefig(OUT / "example.png", dpi=160)
    plt.close(fig)
    info = {lab: dict(du=c["d"]["covm3"][0], db=c["d"]["covm3"][1], cov=c["d"]["cov"], m3=c["d"]["m3"],
                      blocked=c["best"]["blocked_pct"], tilts=dict(zip(c["blockers"], c["best"]["tilts"])),
                      true_pct=c["rec"]["true_pct"]) for lab, c in cases}
    (OUT / "example.json").write_text(json.dumps(info, indent=1))


# ------------------------------------------------------------------------------------------- 3
def projection() -> None:
    fig, ax = plt.subplots(figsize=(6.2, 5))
    P = np.array([0.0, 0.0])
    U = np.array([3.2, 1.6])
    s = np.array([1.0, 0.25]) / np.linalg.norm([1.0, 0.25])
    cand = [np.array([1.2, 0.9]), np.array([0.9, 0.35]), np.array([2.2, 1.5]), np.array([0.4, 0.15])]
    ax.plot(*P, "o", color=C_PHOTO, ms=9)
    ax.annotate("photo", P, xytext=(-40, -18), textcoords="offset points")
    ax.plot(*U, "o", color=C_UNB, ms=9)
    ax.annotate("model, no blocking", U, xytext=(-60, 12), textcoords="offset points", color=C_UNB)
    for c_ in cand:
        ax.plot(*c_, "o", color=C_BLK, ms=6, alpha=0.6)
    ax.annotate("models with different\nneighbour tilts", cand[2], xytext=(-150, 18), textcoords="offset points",
                color=C_BLK, fontsize=9)
    for t in (-1.5, 4.5):
        pass
    line = np.array([P - 1.2 * s, P + 4.2 * s])
    ax.plot(line[:, 0], line[:, 1], ls="--", color=GREY)
    ax.annotate("sun-size direction (ignored)", P + 2.2 * s, xytext=(0, -26), textcoords="offset points",
                color=GREY, fontsize=9)
    v = U - P
    along = (v @ s) * s
    ax.annotate("", U, P, arrowprops=dict(arrowstyle="->", color=C_UNB, lw=1.5))
    ax.plot([along[0], U[0]], [along[1], U[1]], color=C_UNB, lw=3, alpha=0.5)
    ax.annotate("counted part of the\ndifference: d_u", (along + U) / 2, xytext=(10, -14), textcoords="offset points",
                color=C_UNB, fontsize=9)
    b = cand[3]
    along_b = (b @ s) * s
    ax.plot([along_b[0], b[0]], [along_b[1], b[1]], color=C_BLK, lw=3, alpha=0.6)
    ax.annotate("d_b: best tilts, almost\non the sun line", b, xytext=(-20, -42), textcoords="offset points", color=C_BLK,
                fontsize=9, arrowprops=dict(arrowstyle="-", color=C_BLK, lw=0.8))
    ax.set_xlabel("moment difference, component 1 (e.g. Sxx)")
    ax.set_ylabel("component 2 (e.g. Sxy)")
    ax.set_xlim(-1.5, 4.8), ax.set_ylim(-1.0, 2.6)
    ax.set_aspect("equal")
    _style(ax)
    ax.set_title("The distance in moment space (2 of 7 dimensions drawn)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "projection.png", dpi=170)
    plt.close(fig)


# ------------------------------------------------------------------------------------------- 4
def du_db() -> None:
    rows = load()
    fig, ax = plt.subplots(figsize=(6.6, 6))
    for kind in ("sim_clean", "sim_blocked", "real", "real_shadow"):
        pts = np.array([r["d"]["covm3"] for r in rows if r["kind"] == kind and r["n_blockers"] > 0])
        ax.scatter(pts[:, 0], pts[:, 1], s=8, alpha=0.55, color=COLOURS[kind], label=LABELS[kind], lw=0)
    lo, hi = 1e-9, 1e-1
    xs = np.array([lo, hi])
    ax.plot(xs, xs, color=INK, lw=1)
    ax.plot(xs, xs / 2, color=INK, lw=1, ls="--")
    ax.text(3e-9, 1.5e-9 * 4, "solid: d_b = d_u (shadow helps nothing)\ndashed: d_b = d_u / 2 (penalised score = 0)",
            fontsize=8, va="bottom")
    ax.text(1e-3, 3e-8, "below the dashed line:\nthe shadow explains\nmore than half", fontsize=8, color=INK)
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_xlim(lo, hi), ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("d_u: distance photo to model without blocking")
    ax.set_ylabel("d_b: distance photo to model with the best shadow")
    _style(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper left", markerscale=2)
    ax.set_title("Every photo with at least one blocker (covm3 distance, 4 heliostats)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "du_db.png", dpi=170)
    plt.close(fig)


_WORLD = None

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    toy_moments()
    projection()
    du_db()
    import sys
    if "--no-example" not in sys.argv:
        _WORLD = sv._world(HID)
        example()
    print("written", OUT)
