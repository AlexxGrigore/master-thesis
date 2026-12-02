"""Blocking score and per-photo tilt fit of one calibration photo (25 % core covariance score).

One function, ``fit_photo``, does everything the experiments need from a photo:

1. **Sun size** (``sun_curve``). The spot's variance grows linearly with the square of the
   sun's width. Unblocked renders at 1, 2, ..., 10 mrad (steps of 1) give that line; the photo's own
   variance read off it is its per-photo estimate (1-10 mrad). A width whose spot runs off the
   target plate (far heliostats, wide sun: under 98 % of the narrowest width's light left on
   the plate) bends the line and is left out. The experiments use a width SHARED by every photo of a 30-minute window
   (``shared_width``, from all the window's curves; ``data/sun_windows.py``), passed to
   ``fit_photo`` as ``sun_mrad``. Blocking removes light inside the spot and barely changes the
   variance, so the estimate is not fooled by blocking.
2. **Distance to a candidate.** Inside the core of the unblocked prediction (smoothed flux at
   least 25 % of its peak) the photo's covariance minus the candidate's covariance, with the
   direction a sun-size error would move the covariance removed, relative to the prediction:
   ``dist = |P (cov_photo - cov_candidate)|^2 / |cov_prediction|^2``.
3. **Tilt fit.** Each real blocker of the photo gets its own tilt (0 = upright facing the beam,
   1 = horizontal). A grid over the tilts, then Nelder-Mead, minimises ``dist``.
4. **Score.** ``dist(unblocked) - dist(best tilts)``: how much better the photo is explained
   with blocking than without. The same number serves detection (ROC, flag limit), and the
   best tilts serve the modelling arms, so detection and modelling use one criterion.

Renders use the NOMINAL kinematics (the fit does not know the true ones), aim at the photo's
measured centroid and are moved onto it before comparing, quantised to 8 bit like the photos.
Every candidate uses the same ray seeds, so differences between candidates are not ray noise.

Ported from ``old_experiments/blocking_study/modelall_ba72.py`` (``fit_two``, objective
"score") and ``blockmix_ba72.score`` (sun estimate).
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from scipy.ndimage import shift as nd_shift
from scipy.optimize import minimize

CORE_LEVEL = 0.25          # core mask: smoothed prediction >= this x its peak
MASK_SMOOTH_PX = 2.0
IMAGE_BLUR_PX = 1.0          # Gaussian blur (px) on every photo and render before comparing (2026-11-22: 1 px = 0.14-0.37 mrad on the target; smooths camera noise, keeps shadow edges)
SUN_CURVE_MRAD = tuple(float(w) for w in range(1, 11))  # trial widths of the variance curve, spanning the search range
SUN_RANGE_MRAD = (1.0, 10.0)     # where estimates and shared widths may land
SUN_SEEDS = 4
ON_PLATE_MIN = 0.98        # a curve width is used only if its spot keeps >= 98 % of the 1 mrad light on the plate
MIN_CURVE_POINTS = 3  # the three narrowest widths are always kept
SUN_SEED0 = 2000
FIT_SEEDS = 4              # renders averaged per candidate
FIT_SEED0 = 1000
TILT_GRID = (1.0, 0.66, 0.33, 0.0)
MAXFEV_TILTS = 40


@dataclass
class FitSettings:
    """Knobs of one fit (defaults = the settings of the BA72 study)."""

    fit_seeds: int = FIT_SEEDS
    sun_seeds: int = SUN_SEEDS
    tilt_grid: tuple = TILT_GRID
    maxfev: int = MAXFEV_TILTS

    @classmethod
    def smoke(cls) -> "FitSettings":
        return cls(fit_seeds=1, sun_seeds=1, tilt_grid=(1.0, 0.0), maxfev=3)


class Shape:
    """Centroid and covariance of a unit-sum image in plate metres (row 0 = physical bottom)."""

    def __init__(self, img: np.ndarray, width_m: float, height_m: float) -> None:
        a = np.clip(np.asarray(img, dtype=float), 0.0, None)
        self.img = a / max(a.sum(), 1e-30)
        h, w = a.shape
        self.px_m = np.array([width_m / (w - 1), height_m / (h - 1)])
        cols, rows = np.meshgrid(np.arange(w), np.arange(h))
        self.x = (cols / (w - 1) - 0.5) * width_m
        self.y = (rows / (h - 1) - 0.5) * height_m
        self.mu = np.array([(self.img * self.x).sum(), (self.img * self.y).sum()])
        dx, dy = self.x - self.mu[0], self.y - self.mu[1]
        self.cov = np.array([[(self.img * dx * dx).sum(), (self.img * dx * dy).sum()],
                             [(self.img * dx * dy).sum(), (self.img * dy * dy).sum()]])


def _vec(cov: np.ndarray) -> np.ndarray:
    return np.array([cov[0, 0], cov[1, 1], np.sqrt(2.0) * cov[0, 1]])


def physical_up(flux_raw: np.ndarray) -> np.ndarray:
    """``trace_rays`` / dataset PNG orientation (row 0 = top) -> row 0 = physical bottom."""
    return np.flipud(flux_raw).copy()


def blur_image(img: np.ndarray) -> np.ndarray:
    """The same light blur on every photo and render: Gaussian, sigma IMAGE_BLUR_PX, 5x5 kernel.
    Removes the ray grain of renders and simulated photos; keeps the centroid."""
    if IMAGE_BLUR_PX <= 0:
        return img
    return gaussian_filter(np.asarray(img, dtype=float), IMAGE_BLUR_PX, truncate=2.0, mode="constant")


def _renderer(world, i: int, aim: torch.Tensor):
    """render_set(tilts, n, seed0, surfaces) -> [(8-bit unit-peak image, blocked %, raw light on plate)]."""
    def render_set(tilts, n, seed0, surfaces=None):
        out = []
        for k in range(n):
            f, b, _, _ = world.render(i, tilts=tilts, aim=aim, seed=seed0 + k, surfaces=surfaces)
            f = physical_up(f)
            m = f.max()
            out.append((blur_image(np.round(f / m * 255) / 255) if m > 0 else f, b, float(f.sum())))
        return out
    return render_set


def _shifted_mean(rr, photo: Shape, w: float, h: float) -> np.ndarray:
    """Mean of renders, each moved onto the photo's centroid."""
    acc = []
    for f, *_ in rr:
        d = Shape(f, w, h)
        px = (photo.mu - d.mu) / d.px_m
        acc.append(nd_shift(d.img, (px[1], px[0]), order=1, mode="constant"))
    return np.mean(acc, axis=0)


def sun_curve(world, i: int, photo_up: np.ndarray, focal_spot: torch.Tensor, seeds: int = SUN_SEEDS,
              widths: tuple = SUN_CURVE_MRAD, keep_means: bool = False) -> dict:
    """Variance of the unblocked spot at each trial width, the line through the usable widths,
    and the photo's own variance and per-photo estimate. The world's sun is left changed."""
    w, h = world.plate_size(i)
    aim = focal_spot.view(1, 4).float()
    photo_up = blur_image(photo_up)
    photo = Shape(photo_up, w, h)
    render_set = _renderer(world, i, aim)
    var, light, means = [], [], {}
    for sun in widths:
        world.set_sun(sun)
        rr = render_set(None, seeds, SUN_SEED0)
        var.append(float(np.mean([np.trace(Shape(f, w, h).cov) for f, *_ in rr])))
        light.append(float(np.mean([t for *_, t in rr])))
        if keep_means:
            means[sun] = _shifted_mean(rr, photo, w, h)
    on_plate = [x / max(light[0], 1e-30) for x in light]  # relative to the narrowest width
    used = [j for j, r in enumerate(on_plate) if r >= ON_PLATE_MIN]
    if len(used) < MIN_CURVE_POINTS:
        used = list(range(MIN_CURVE_POINTS))
    s2 = np.square(np.array(widths)[used])
    slope, icept = np.polyfit(s2, np.array(var)[used], 1)
    photo_var = float(np.trace(photo.cov))
    est = float(np.sqrt(np.clip((photo_var - icept) / slope, SUN_RANGE_MRAD[0] ** 2, SUN_RANGE_MRAD[1] ** 2)))
    rec = {"widths": list(widths), "var": var, "on_plate": on_plate, "used": [widths[j] for j in used],
           "slope": float(slope), "intercept": float(icept), "photo_var": photo_var, "sun_estimate_mrad": est}
    if keep_means:
        rec["_means"] = means
    return rec


def shared_width(curves: list[dict], grid: np.ndarray | None = None) -> float:
    """One width for a group of photos: minimises the mean squared relative variance residual
    ((slope s^2 + intercept) / photo variance - 1)^2 over 1-10 mrad in steps of 0.001 (the sun-study rule)."""
    grid = np.arange(SUN_RANGE_MRAD[0], SUN_RANGE_MRAD[1] + 1e-9, 0.001) if grid is None else grid
    # an empty photo (variance 0, e.g. its spot misses the target) or a flat curve carries no
    # width information and would make every cost infinite (argmin -> the 1 mrad bound)
    curves = [c for c in curves if np.isfinite(c["photo_var"]) and c["photo_var"] > 0
              and np.isfinite(c["slope"]) and c["slope"] > 0 and np.isfinite(c["intercept"])]
    if not curves:
        return float("nan")
    a = np.array([c["slope"] for c in curves])[:, None]
    b = np.array([c["intercept"] for c in curves])[:, None]
    v = np.array([c["photo_var"] for c in curves])[:, None]
    cost = np.mean(((a * grid[None, :] ** 2 + b) / v - 1.0) ** 2, axis=0)
    return round(float(grid[int(np.argmin(cost))]), 3)


def fit_photo(world, i: int, photo_up: np.ndarray, focal_spot: torch.Tensor, blocker_rows: list[int],
              settings: FitSettings | None = None, sun_mrad: float | None = None,
              sun_dir_widths: tuple[float, float] | None = None) -> dict:
    """Blocking score and fitted tilts of one photo.

    ``world``        a ``PhotoWorld`` with NOMINAL kinematics (renders the model)
    ``i``            photo index in ``world`` (gives sun direction and target)
    ``photo_up``     the photo, physical-up orientation, any scale
    ``focal_spot``   [4] measured centroid (ENU) the renders aim at
    ``blocker_rows`` rows of the real blockers that can reach this photo (may be empty)
    ``sun_mrad``     the sun width to model with (the window's shared width); None = estimate
                     it from this photo alone
    ``sun_dir_widths`` the two widths whose covariance difference gives the sun-size direction
                     (lowest and highest usable width of the photo's curve; default 1 and 10)
    """
    s = settings or FitSettings()
    t0 = time.monotonic()
    w, h = world.plate_size(i)
    aim = focal_spot.view(1, 4).float()
    photo_raw, photo_up = photo_up, blur_image(photo_up)
    photo = Shape(photo_up, w, h)
    render_set = _renderer(world, i, aim)

    def shifted_mean(rr):
        return _shifted_mean(rr, photo, w, h)

    # 1. sun width, and the covariance direction a sun-size error moves the spot in
    if sun_mrad is None:
        curve = sun_curve(world, i, photo_raw, focal_spot, s.sun_seeds, keep_means=True)
        s_est = s_hat = curve["sun_estimate_mrad"]
        lo, hi = curve["used"][0], curve["used"][-1]
        means = [curve["_means"][lo], curve["_means"][hi]]
    else:
        s_hat, s_est = float(sun_mrad), None
        lo, hi = sun_dir_widths or (SUN_CURVE_MRAD[0], SUN_CURVE_MRAD[-1])
        means = []
        for sun in (lo, hi):
            world.set_sun(sun)
            means.append(shifted_mean(render_set(None, s.sun_seeds, SUN_SEED0)))

    # 2. core mask and distance, from the unblocked prediction at the estimated sun
    world.set_sun(s_hat)
    pred = shifted_mean(render_set(None, s.fit_seeds, FIT_SEED0))
    sm = gaussian_filter(pred, MASK_SMOOTH_PX)
    core = sm >= CORE_LEVEL * sm.max()
    x, y = photo.x, photo.y

    def cov(img):
        a = np.clip(img.astype(float), 0, None) * core
        a = a / max(a.sum(), 1e-30)
        dx, dy = x - (a * x).sum(), y - (a * y).sum()
        return np.array([[(a * dx * dx).sum(), (a * dx * dy).sum()], [(a * dx * dy).sum(), (a * dy * dy).sum()]])

    photo_cov = cov(photo.img)
    scale = np.linalg.norm(cov(pred))
    sun_dir = _vec(cov(means[-1]) - cov(means[0]))
    sun_dir /= max(np.linalg.norm(sun_dir), 1e-30)

    def dist(img):
        v = _vec(photo_cov - cov(img))
        v = v - (v @ sun_dir) * sun_dir
        return float(v @ v / scale ** 2)

    d_none = dist(pred)
    rec = {"sun_mrad": s_hat, "sun_estimate_mrad": s_est, "core_pixels": int(core.sum()), "dist_unblocked": d_none,
           "blockers": [world.hg.names[r] for r in blocker_rows]}
    if not blocker_rows:
        rec.update(score=0.0, dist_best=d_none, tilts={}, blocked_pct=0.0, n_renders=0)
        rec["seconds"] = time.monotonic() - t0
        return rec

    # 3. tilt fit: grid, then Nelder-Mead from the best grid point
    base = world.neighbour_surfaces(i, {}, aim)
    los = aim.view(-1)[:3].cpu() - world.hel_pos
    from blocking_study.blocking_utils import blocker_rotation_facing_direction, manually_rotated_surfaces

    cache: dict[tuple, tuple[float, float]] = {}  # tilts -> (dist, blocked %)

    def rnd(tilts):
        return tuple(round(float(np.clip(t, 0.0, 1.0)), 4) for t in tilts)

    def evaluate(tilts):
        key = rnd(tilts)
        if key not in cache:
            surf = base.clone()
            for row, t in zip(blocker_rows, key):
                surf[row] = manually_rotated_surfaces(
                    world.hg, row, blocker_rotation_facing_direction(los, t)).to(world.device)
            rr = render_set(None, s.fit_seeds, FIT_SEED0, surfaces=surf)
            cache[key] = (dist(shifted_mean(rr)), float(np.mean([b for _, b, _ in rr])))
        return cache[key][0]

    for key in itertools.product(s.tilt_grid, repeat=len(blocker_rows)):
        evaluate(key)
    start = min(cache, key=lambda k: cache[k][0])
    n = len(blocker_rows)
    simplex = [list(start)] + [list(np.clip(np.array(start) + np.eye(n)[j] * (-0.15 if start[j] > 0.5 else 0.15),
                                            0, 1)) for j in range(n)]
    minimize(evaluate, list(start), method="Nelder-Mead",
             options={"initial_simplex": simplex, "maxfev": s.maxfev, "xatol": 1e-2, "fatol": 1e-12})
    best = min(cache, key=lambda k: cache[k][0])
    rec.update(score=d_none - cache[best][0], dist_best=cache[best][0],
               tilts={world.hg.names[r]: t for r, t in zip(blocker_rows, best)},
               blocked_pct=cache[best][1], n_renders=len(cache) * s.fit_seeds)
    rec["seconds"] = time.monotonic() - t0
    return rec
