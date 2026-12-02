"""Do BA72's facet images overlap differently on the target than the model predicts? Fit a tilt per facet.

On real photos the prediction often shows separate bright lobes (one per facet group) where the real
spot is one smooth blob. If the facets are canted slightly differently from the model (deflectometry
surface + canting), each facet's image lands in a slightly different place. This script gives every
facet an extra small tilt of its normal (2 angles, heliostat frame, rotated about the facet centre),
on top of the measured surface. The common tilt of all four facets is fixed to zero (it only moves the
whole spot, which the comparison removes by lining images up on their centres): 6 free numbers.

Objective: noise-corrected chi-square between the photo and the mean of 4 renders, both lined up on
the photo's centroid (as in sunblock_pipeline_ba72.py); no blocking. Sun size per photo (one Gaussian).

  sim   known facet tilts (random, +-1.5 mrad, zero mean) and per-photo sun sizes on 6 real sun positions;
        per-photo fit and joint fit (shared tilts, per-photo sun): are the tilts recovered?
  real  the 12 real BA72 photos least likely to be blocked: per-photo fits (do photos agree?) and a joint
        fit; misplaced flux before / after vs the perfect-model floor.

Outputs: new_outputs/BA72/facet_lobes/

Usage
-----
    python facet_lobes_ba72.py sim|real|plots
"""

from __future__ import annotations

import argparse
import json
import logging
import pathlib
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402
from scipy.optimize import minimize, minimize_scalar  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

from artist.util import set_logger_config  # noqa: E402

import gen_kr_dataset as gen  # noqa: E402
import gen_study_dataset as gsd  # noqa: E402
from blocking_amount_fit import _register, chi2, model_image  # noqa: E402
from blocking_detection_features import ShapeDescriptor  # noqa: E402
from blocking_detection_flux_ladder import LadderRenderer  # noqa: E402
from blocking_realdata_ba72 import load_real_samples, sun_angles  # noqa: E402
from heliostat_context import target_plate_dimensions  # noqa: E402

log = logging.getLogger("facet_lobes")

OUT = gen._ROOT / "new_outputs" / "BA72" / "facet_lobes"
REAL_RECORDS = gen._ROOT / "new_outputs" / "BA72" / "sunblock_real" / "records.json"
N_FACETS = 4
FIT_SEEDS = 4
FIT_SEED0 = 1000
PHOTO_SEED = 7777
FLOOR_SEED = 5000
TILT_BOUND = 4.0          # mrad
SUN_BOUNDS = (1.5, 5.5)
SIM_TILT = 1.5            # mrad, uniform +-, then zero-mean
SIM_SUN = (2.6, 3.4)
SIM_SEED = 11
MAXFEV_PHOTO = 220
MAXFEV_JOINT = 260
JOINT_ROUNDS = 2


def full_tilts(x6: np.ndarray) -> np.ndarray:
    """6 free numbers -> (4 facets, 2 angles) with the facet-mean tilt fixed to zero."""
    t = np.zeros((N_FACETS, 2))
    t[:3] = np.clip(np.asarray(x6, dtype=float).reshape(3, 2), -TILT_BOUND, TILT_BOUND)
    t[3] = -t[:3].sum(axis=0)
    return t


class FacetModel:
    """Renderer whose BA72 facets can be tilted (normal tilt in mrad, heliostat frame x / y)."""

    def __init__(self, r: LadderRenderer) -> None:
        self.r, self.hg, self.i = r, r.hg, r.hel_idx
        self.p0 = self.hg.surface_points[self.i].clone()
        self.n0 = self.hg.surface_normals[self.i].clone()
        self.per = self.p0.shape[0] // N_FACETS
        self.centres = [self.p0[f * self.per:(f + 1) * self.per, :3].mean(0) for f in range(N_FACETS)]

    def set_tilts(self, tilts: np.ndarray) -> None:
        pts, nrm = self.p0.clone(), self.n0.clone()
        for f in range(N_FACETS):
            ax, ay = (float(v) / 1000.0 for v in tilts[f])
            ry = torch.tensor([[np.cos(ax), 0, np.sin(ax)], [0, 1, 0], [-np.sin(ax), 0, np.cos(ax)]], dtype=torch.float)
            rx = torch.tensor([[1, 0, 0], [0, np.cos(-ay), -np.sin(-ay)], [0, np.sin(-ay), np.cos(-ay)]],
                              dtype=torch.float)
            rot = (ry @ rx).to(pts.device)  # normal (0, 0, 1) -> (+ax, +ay, ~1)
            sl = slice(f * self.per, (f + 1) * self.per)
            c = self.centres[f]
            pts[sl, :3] = (pts[sl, :3] - c) @ rot.T + c
            nrm[sl, :3] = nrm[sl, :3] @ rot.T
        self.hg.surface_points[self.i] = pts
        self.hg.surface_normals[self.i] = nrm

    def reset(self) -> None:
        self.hg.surface_points[self.i] = self.p0
        self.hg.surface_normals[self.i] = self.n0


class Photo:
    """One photo (real or simulated) with its geometry; renders the model's blocking-free prediction."""

    def __init__(self, r: LadderRenderer, smp: dict, img: np.ndarray, label: str) -> None:
        self.r, self.smp, self.label = r, smp, label
        self.sun, self.tt = smp["sun"].to(r.device).view(1, 4), smp["target"]
        self.aim = smp["centroid"].to(r.device).view(1, 4).float()
        self.w, self.h = target_plate_dimensions(r.scenario, self.tt)
        self.set_image(img)

    def desc(self, f: np.ndarray) -> ShapeDescriptor:
        return ShapeDescriptor(f, self.w, self.h)

    def set_image(self, img: np.ndarray) -> None:
        self.gd = self.desc(img)
        self.g = _register(self.gd, self.gd.mu)
        self.weight = None

    def renders(self, sun_mrad: float, seeds) -> list[tuple[np.ndarray, float]]:
        self.r.set_sunshape(float(np.clip(sun_mrad, *SUN_BOUNDS)))
        out = []
        for s in seeds:
            f, bf = self.r.render(self.sun, [], None, False, seed=s, aim_point=self.aim, target_index=self.tt)
            m = f.max()
            out.append((np.round(f / m * 255) / 255 if m > 0 else f, bf))
        return out

    def model(self, sun_mrad: float) -> tuple[np.ndarray, np.ndarray]:
        return model_image(self.renders(sun_mrad, range(FIT_SEED0, FIT_SEED0 + FIT_SEEDS)), self.gd.mu, self.desc)

    def chi2(self, sun_mrad: float) -> float:
        m = self.model(sun_mrad)
        if self.weight is None:  # fixed per photo: from the first (untilted) model
            self.weight = 1.0 / np.maximum(m[0], 0.05 * m[0].max())
        return chi2(self.g, m, self.weight)

    def misplaced(self, sun_mrad: float) -> float:
        return 0.5 * float(np.abs(self.g - self.model(sun_mrad)[0]).sum())

    def floor(self, sun_mrad: float) -> float:
        one = _register(self.desc(self.renders(sun_mrad, [FLOOR_SEED])[0][0]), self.gd.mu)
        return 0.5 * float(np.abs(one - self.model(sun_mrad)[0]).sum())


def best_sun(p: Photo, start: float) -> float:
    res = minimize_scalar(p.chi2, bounds=(max(SUN_BOUNDS[0], start - 0.8), min(SUN_BOUNDS[1], start + 0.8)),
                          method="bounded", options={"xatol": 0.02})
    return float(res.x)


def fit_photo(fm: FacetModel, p: Photo, sun0: float) -> dict:
    """Per-photo: 6 facet numbers + sun size."""
    fm.reset()
    s_flat = best_sun(p, sun0)
    chi_flat = p.chi2(s_flat)

    def obj(x):
        fm.set_tilts(full_tilts(x[:6]))
        return p.chi2(x[6])

    x0 = np.r_[np.zeros(6), s_flat]
    simplex = [x0] + [x0 + np.eye(7)[j] * (0.6 if j < 6 else 0.2) for j in range(7)]
    res = minimize(obj, x0, method="Nelder-Mead",
                   options={"initial_simplex": simplex, "maxfev": MAXFEV_PHOTO, "xatol": 1e-2, "fatol": 1e-9})
    fm.set_tilts(full_tilts(res.x[:6]))
    out = {"tilts": full_tilts(res.x[:6]).tolist(), "sun": float(res.x[6]), "chi2": float(res.fun),
           "chi2_flat": chi_flat, "sun_flat": s_flat, "misplaced": p.misplaced(res.x[6])}
    fm.reset()
    out["misplaced_flat"] = p.misplaced(s_flat)
    return out


def fit_joint(fm: FacetModel, photos: list[Photo], suns: list[float]) -> tuple[np.ndarray, list[float]]:
    """Shared facet tilts, per-photo sun: alternate (tilts | suns) and (suns | tilts)."""
    x = np.zeros(6)
    suns = list(suns)
    for rnd in range(JOINT_ROUNDS):
        def obj(v):
            fm.set_tilts(full_tilts(v))
            return float(sum(p.chi2(s) for p, s in zip(photos, suns)))

        simplex = [x] + [x + np.eye(6)[j] * (0.6 if rnd == 0 else 0.25) for j in range(6)]
        res = minimize(obj, x, method="Nelder-Mead",
                       options={"initial_simplex": simplex, "maxfev": MAXFEV_JOINT, "xatol": 1e-2, "fatol": 1e-9})
        x = res.x
        fm.set_tilts(full_tilts(x))
        suns = [best_sun(p, s) for p, s in zip(photos, suns)]
        log.info(f"  joint round {rnd}: sum chi2 {res.fun:.4f}, tilts {np.round(full_tilts(x), 2).tolist()}")
    return full_tilts(x), suns


def pick_real(records: list[dict], n0: int = 6, n12: int = 6) -> list[int]:
    idx = sorted(range(len(records)), key=lambda i: records[i]["max_possible_pct"])[:n0]
    return idx + sorted([i for i in range(len(records)) if records[i]["target"] != 0 and i not in idx],
                        key=lambda i: records[i]["fit_pct"])[:n12]


def run(mode: str) -> None:
    r = LadderRenderer(rays=gsd.N_RAYS, surface_points=gen.SURFACE_POINTS_PER_FACET, stage1_kinematics=True)
    fm = FacetModel(r)
    samples = load_real_samples(r)
    recs = json.loads(REAL_RECORDS.read_text())
    idx = pick_real(recs)
    t0 = time.time()
    out: dict = {"mode": mode, "photos": []}
    if mode == "sim":
        rng = np.random.default_rng(SIM_SEED)
        truth = rng.uniform(-SIM_TILT, SIM_TILT, (N_FACETS, 2))
        truth -= truth.mean(axis=0)
        idx = idx[::2]  # 6 sun positions (3 multi-focus, 3 receiver)
        suns_true = rng.uniform(*SIM_SUN, len(idx)).tolist()
        photos = []
        fm.set_tilts(truth)
        for i, s in zip(idx, suns_true):
            p = Photo(r, samples[i], np.zeros((256, 256)) + 1e-9, f"sim #{i}")
            f = p.renders(s, [PHOTO_SEED])[0][0]  # one render with other rays = the "photo"
            p.set_image(f)
            photos.append(p)
        fm.reset()
        out["truth_tilts"] = truth.tolist()
        out["truth_suns"] = suns_true
    else:
        photos = [Photo(r, samples[i], samples[i]["flux"].astype(np.float64),
                        f"{samples[i]['split']} #{samples[i]['index']}") for i in idx]
    suns0 = [recs[i]["sun_fit"] for i in idx]
    for k, (p, i) in enumerate(zip(photos, idx)):
        res = fit_photo(fm, p, suns0[k])
        az, el = sun_angles(p.sun)
        res.update(label=p.label, record_index=i, target=p.tt, sun_azimuth_deg=az, sun_elevation_deg=el)
        out["photos"].append(res)
        log.info(f"  {p.label:14} t{p.tt} photo fit: misplaced {res['misplaced_flat'] * 100:.1f}% -> "
                 f"{res['misplaced'] * 100:.1f}% sun {res['sun_flat']:.2f}->{res['sun']:.2f} tilts "
                 f"{np.round(res['tilts'], 2).tolist()} ({time.time() - t0:.0f}s)")
    tilts, suns = fit_joint(fm, photos, [x["sun_flat"] for x in out["photos"]])
    out["joint_tilts"] = tilts.tolist()
    fm.set_tilts(tilts)
    arrays = {}
    for k, (p, s) in enumerate(zip(photos, suns)):
        x = out["photos"][k]
        x["joint_sun"] = s
        x["misplaced_joint"] = p.misplaced(s)
        x["floor"] = p.floor(s)
        arrays[f"{k}_photo"], arrays[f"{k}_joint"] = p.g, p.model(s)[0]
    fm.reset()
    for k, p in enumerate(photos):
        arrays[f"{k}_flat"] = p.model(out["photos"][k]["sun_flat"])[0]
    for x in out["photos"]:
        log.info(f"  {x['label']:14} misplaced flat {x['misplaced_flat'] * 100:.1f}% | per-photo "
                 f"{x['misplaced'] * 100:.1f}% | joint {x['misplaced_joint'] * 100:.1f}% | floor {x['floor'] * 100:.1f}%")
    (OUT / f"{mode}.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(OUT / f"{mode}_images.npz", **{k: v.astype(np.float32) for k, v in arrays.items()})


# --------------------------------------------------------------------------------------------- #
# Plots                                                                                          #
# --------------------------------------------------------------------------------------------- #
FACET_POS = np.array([[-0.81, 0.64], [0.81, 0.64], [-0.81, -0.64], [0.81, -0.64]])  # heliostat frame [m]


def plot_tilts(mode: str) -> None:
    d = json.loads((OUT / f"{mode}.json").read_text())
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    scale = 0.25  # m of plot per mrad
    for f, (x, y) in enumerate(FACET_POS):
        ax.add_patch(plt.Rectangle((x - 0.78, y - 0.6), 1.56, 1.2, fill=False, color="#999999"))
        ax.text(x, y + 0.66, f"facet {f}", ha="center", fontsize=9, color="#666666")
        for p in d["photos"]:
            t = np.array(p["tilts"][f])
            ax.annotate("", xy=(x + t[0] * scale, y + t[1] * scale), xytext=(x, y),
                        arrowprops=dict(arrowstyle="-", color="#56B4E9", lw=1, alpha=0.7))
        t = np.array(d["joint_tilts"][f])
        ax.annotate("", xy=(x + t[0] * scale, y + t[1] * scale), xytext=(x, y),
                    arrowprops=dict(arrowstyle="-|>", color="#E69F00", lw=3))
        if "truth_tilts" in d:
            t = np.array(d["truth_tilts"][f])
            ax.plot(x + t[0] * scale, y + t[1] * scale, "o", ms=12, mfc="none", mec="#009E73", mew=2.5)
    ax.plot([], [], color="#56B4E9", label="fit per photo")
    ax.plot([], [], color="#E69F00", lw=3, label="joint fit (all photos)")
    if "truth_tilts" in d:
        ax.plot([], [], "o", mfc="none", mec="#009E73", mew=2.5, label="true tilt")
    ax.plot([-1.6, -1.6 + scale], [-1.45, -1.45], color="black", lw=2)
    ax.text(-1.6 + scale / 2, -1.4, "1 mrad", ha="center", fontsize=9)
    ax.set_xlim(-1.9, 1.9)
    ax.set_ylim(-1.6, 1.6)
    ax.set_aspect("equal")
    ax.set_xlabel("heliostat x [m]")
    ax.set_ylabel("heliostat y [m]")
    ax.legend(loc="upper center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, -0.1))
    title = "simulated, known tilts" if mode == "sim" else f"{len(d['photos'])} real photos"
    ax.set_title(f"BA72 extra facet tilt (direction the facet normal leans), {title}", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / f"{mode}_facet_tilts.png", dpi=150)
    plt.close(fig)


def plot_match(mode: str) -> None:
    d = json.loads((OUT / f"{mode}.json").read_text())
    arrays = np.load(OUT / f"{mode}_images.npz")
    ph = d["photos"]
    picks = list(range(len(ph)))[:: max(1, len(ph) // 5)][:5]
    labels = ("photo", "model:\nmeasured canting", "model:\nfitted facet tilts", "photo - fitted")
    fig, axes = plt.subplots(4, len(picks), figsize=(2.9 * len(picks), 13), squeeze=False)
    for j, k in enumerate(picks):
        g, p0, pj = arrays[f"{k}_photo"], arrays[f"{k}_flat"], arrays[f"{k}_joint"]
        vmax = g.max()
        mu = np.array(np.unravel_index(np.argmax(gaussian_filter(g, 4)), g.shape))
        sl = (slice(max(mu[0] - 60, 0), mu[0] + 60), slice(max(mu[1] - 60, 0), mu[1] + 60))
        for row, (img, cmap, lo, hi) in enumerate(((g, "inferno", 0, vmax), (p0, "inferno", 0, vmax),
                                                   (pj, "inferno", 0, vmax),
                                                   (g - pj, "RdBu_r", -0.35 * vmax, 0.35 * vmax))):
            ax = axes[row, j]
            ax.imshow(img[sl], cmap=cmap, origin="lower", vmin=lo, vmax=hi)
            ax.set_xticks([]), ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(labels[row], fontsize=10)
        x = ph[k]
        axes[0, j].set_title(f"{x['label']} (t{x['target']})\naz {x['sun_azimuth_deg']:.0f}, el "
                             f"{x['sun_elevation_deg']:.0f} deg", fontsize=9)
        axes[1, j].set_xlabel(f"misplaced flux {x['misplaced_flat'] * 100:.1f} %", fontsize=9)
        axes[2, j].set_xlabel(f"misplaced flux {x['misplaced_joint'] * 100:.1f} % (floor {x['floor'] * 100:.1f} %)",
                              fontsize=9)
    fig.suptitle(f"BA72 {'simulated' if mode == 'sim' else 'real'} photos: does a tilt per facet fix the spot "
                 "shape? (joint fit, images lined up on their centres)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT / f"{mode}_match.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("sim", "real", "plots"))
    args = ap.parse_args()
    set_logger_config()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    for noisy in ("artist", "PIL", "matplotlib", "gen_study"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.mode != "plots":
        run(args.mode)
    for m in ("sim", "real"):
        if (OUT / f"{m}.json").exists():
            plot_tilts(m)
            plot_match(m)


if __name__ == "__main__":
    main()
