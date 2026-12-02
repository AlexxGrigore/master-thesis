"""Which parts of the flux image carry pointing information that model errors don't corrupt?

Linearized version of the `loss_axis_bias.py` start-at-truth experiment, cheap enough to score
hundreds of candidate features. It reuses that script's worlds and truth datasets.

For a feature f of the flux image (a region of pixels, the positions of an iso-intensity edge, a
projection quantile, ...), on each train pose and in each model world:

    J     = d f / d theta        central finite differences over all 26 continuous kinematic
                                 parameters the full pipeline optimizes (same seed, so the
                                 ray noise cancels)
    Delta = f(model image at theta*) - f(data image)
                                 what the model error alone changes, with the parameters right

Summing over the 8 train poses gives the normal equations of a least-squares fit of that feature
with shared parameters. One damped Gauss-Newton step from theta* gives the parameter shift

    dtheta = -(sum J^T J + lambda I)^-1 sum J^T Delta

and its effect on the true reflection axis is evaluated on the 30 held-out poses with the forward
kinematics (hit-point and direction drift, mrad). M0 (exact model, other ray seed) gives the noise
floor, M1-M3 the bias under surface / blocking / sunshape error. `--report` checks this proxy
against the full `loss_axis_bias` runs for the implemented losses.

Feature families
----------------
region_*   sum-normalized pixels inside a region fixed from the DATA image
           (halves split at the data centroid, cores above a level, rings between two levels,
           and ring x half combinations), plus the full image (= pixel loss).
edge_*     subpixel position of the iso-level L crossing per column (upper / lower edge) or per
           row (left / right edge), on a peak-normalized image smoothed like the contour loss.
mid_*      midpoints of opposite edges at level L (upper-lower per column, left-right per row):
           symmetric, so a pure width change cancels.
stat_*     centroid, projection medians, quantile-pair midpoints, full e/u projection CDFs.

Usage
-----
    python feature_region_scan.py BA72            # one heliostat -> scan_<ID>_seed0.json
    python feature_region_scan.py --report        # tables, maps, proxy check
Selection heliostats (used to rank) and validation heliostats (used only to check the ranking)
are set by --select / --validate in --report.
"""
from __future__ import annotations

import argparse
import json
import logging
import pathlib
import sys
import time

import numpy as np
import warnings
warnings.filterwarnings("ignore", message="invalid value encountered", category=RuntimeWarning)
import torch
import torch.nn.functional as F

_here = pathlib.Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

import loss_axis_bias as lab  # noqa: E402
from artist.util import get_device, set_logger_config  # noqa: E402

log = logging.getLogger(__name__)

OUT = lab._ROOT / "new_outputs" / "feature_region_scan"
CONDITIONS = lab.CONDITIONS
DAMPING = 1e-3                 # Levenberg damping (fraction of mean curvature); keeps unidentifiable directions still
EDGE_SMOOTH_SIGMA = 3.0        # extra smoothing before level-set extraction (as in contour loss)
EDGE_LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.58, 0.7, 0.8, 0.9)
CORE_LEVELS = (0.3, 0.5, 0.7, 0.9)
RINGS = ((0.05, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01))
QUANTILES = (0.05, 0.1, 0.25)
MAP_SMOOTH = 3.0               # px, smoothing of the per-pixel maps before the ratio (ray noise)
CROP = 70                      # half-size of the centroid-centred crop for pixel maps


# --------------------------------------------------------------------------- #
# Image features                                                               #
# --------------------------------------------------------------------------- #
def _edge_positions(p: np.ndarray, level: float, side: str) -> np.ndarray:
    """Subpixel crossing of `level` per column (upper/lower) or per row (left/right). NaN if none."""
    if side in ("left", "right"):
        p = p.T
    h = p.shape[0]
    mask = p >= level
    has = mask.any(axis=0)
    cols = np.arange(p.shape[1])
    if side in ("upper", "left"):
        r0 = mask.argmax(axis=0)
        prev = np.clip(r0 - 1, 0, h - 1)
        a, b = p[prev, cols], p[r0, cols]
        frac = np.where(r0 > 0, (level - a) / np.where(np.abs(b - a) > 1e-9, b - a, 1e-9), 0.0)
        pos = prev + frac
    else:
        r1 = h - 1 - mask[::-1].argmax(axis=0)
        nxt = np.clip(r1 + 1, 0, h - 1)
        a, b = p[r1, cols], p[nxt, cols]
        frac = np.where(r1 < h - 1, (a - level) / np.where(np.abs(a - b) > 1e-9, a - b, 1e-9), 0.0)
        pos = r1 + frac
    # require a clear crossing: the profile must exceed the level with some margin
    strong = p.max(axis=0) >= level * 1.1 + 0.01
    return np.where(has & strong, pos, np.nan)


def _quantile(cdf: np.ndarray, q: float) -> float:
    i = int(np.searchsorted(cdf, q))
    i = min(max(i, 1), len(cdf) - 1)
    c0, c1 = cdf[i - 1], cdf[i]
    return (i - 1) + (q - c0) / max(c1 - c0, 1e-12) + 0.5


class Ctx:
    """Per-image derived arrays."""

    def __init__(self, img: torch.Tensor):
        x = img.detach().clamp_min(0).cpu()
        self.sum = (x / x.sum().clamp_min(1e-12)).numpy()
        self.peak = (x / x.max().clamp_min(1e-12)).numpy()
        sm = lab.gaussian_blur(x, EDGE_SMOOTH_SIGMA)
        self.smooth = (sm / sm.max().clamp_min(1e-12)).numpy()
        h, w = self.sum.shape
        rows, cols = np.arange(h), np.arange(w)
        self.cen_row = float((self.sum.sum(1) * rows).sum())
        self.cen_col = float((self.sum.sum(0) * cols).sum())
        self.cdf_u = np.cumsum(self.sum.sum(1))  # rows (top -> bottom)
        self.cdf_e = np.cumsum(self.sum.sum(0))  # columns


def build_regions(data: Ctx) -> dict[str, np.ndarray]:
    """Boolean pixel masks, all fixed from the data image."""
    h, w = data.sum.shape
    rr, cc = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    halves = {
        "upper": rr < data.cen_row, "lower": rr >= data.cen_row,
        "left": cc < data.cen_col, "right": cc >= data.cen_col,
    }
    support = data.peak >= 0.02
    regions = {"region_full": np.ones_like(support)}
    for name, m in halves.items():
        regions[f"region_half_{name}"] = m & support
    for lv in CORE_LEVELS:
        regions[f"region_core_{lv:.1f}"] = data.peak >= lv
    for lo, hi in RINGS:
        ring = (data.peak >= lo) & (data.peak < hi)
        regions[f"region_ring_{lo:.2f}-{min(hi, 1.0):.2f}"] = ring
        for name, m in halves.items():
            regions[f"region_ring_{lo:.2f}-{min(hi, 1.0):.2f}_{name}"] = ring & m
    return {k: v for k, v in regions.items() if v.sum() >= 20}


def features(ctx: Ctx, regions: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for name, m in regions.items():
        out[name] = ctx.sum[m]
        out[name.replace("region_", "regionpk_")] = ctx.peak[m]
    for lv in EDGE_LEVELS:
        e = {s: _edge_positions(ctx.smooth, lv, s) for s in ("upper", "lower", "left", "right")}
        for s, v in e.items():
            out[f"edge_{s}_L{lv:.2f}"] = v
        out[f"edge_all_L{lv:.2f}"] = np.concatenate([e["upper"], e["lower"], e["left"], e["right"]])
        out[f"mid_updown_L{lv:.2f}"] = 0.5 * (e["upper"] + e["lower"])
        out[f"mid_leftright_L{lv:.2f}"] = 0.5 * (e["left"] + e["right"])
        out[f"mid_both_L{lv:.2f}"] = np.concatenate([out[f"mid_updown_L{lv:.2f}"],
                                                      out[f"mid_leftright_L{lv:.2f}"]])
    out["stat_centroid"] = np.array([ctx.cen_col, ctx.cen_row])
    out["stat_median"] = np.array([_quantile(ctx.cdf_e, 0.5), _quantile(ctx.cdf_u, 0.5)])
    for q in QUANTILES:
        out[f"stat_qmid_{q:.2f}"] = np.array([
            0.5 * (_quantile(ctx.cdf_e, q) + _quantile(ctx.cdf_e, 1 - q)),
            0.5 * (_quantile(ctx.cdf_u, q) + _quantile(ctx.cdf_u, 1 - q)),
        ])
    out["stat_cdf_eu"] = np.concatenate([ctx.cdf_e[:-1], ctx.cdf_u[:-1]])
    return out


# --------------------------------------------------------------------------- #
# Scan                                                                         #
# --------------------------------------------------------------------------- #
def target_axes(w: lab.World):
    n = w.target_normal
    up = torch.tensor([0.0, 0.0, 1.0], device=n.device)
    e = F.normalize(torch.linalg.cross(up, n), dim=0)
    u = F.normalize(torch.linalg.cross(n, e), dim=0)
    return e, u


def param_list(w: lab.World) -> list[tuple[str, callable, float]]:
    """Every continuous parameter the full pipeline optimizes, for the studied row.

    Each entry: (name, accessor returning (tensor, index), finite-difference step)."""
    k, r = w.kin, w.hel_idx
    act_opt = k.actuators.optimizable_parameters
    act_non = k.actuators.non_optimizable_parameters
    out = []
    for i in range(k.translation_deviation_parameters.shape[1]):
        out.append((f"translation_{i}", lambda i=i: (k.translation_deviation_parameters, (r, i)), 2e-3))
    for i in range(k.rotation_deviation_parameters.shape[1]):
        out.append((f"rotation_{i}", lambda i=i: (k.rotation_deviation_parameters, (r, i)), 1e-4))
    for a in range(act_opt.shape[2]):
        out.append((f"act_angle_{a}", lambda a=a: (act_opt, (r, lab.indices.actuator_initial_angle, a)), 1e-4))
        out.append((f"act_stroke_{a}", lambda a=a: (act_opt, (r, lab.indices.actuator_initial_stroke_length, a)), 1e-4))
        out.append((f"act_offset_{a}", lambda a=a: (act_non, (r, lab.indices.actuator_offset, a)), 1e-4))
        out.append((f"act_pivot_{a}", lambda a=a: (act_non, (r, lab.indices.actuator_pivot_radius, a)), 1e-4))
    for i in range(3):
        out.append((f"base_{i}", lambda i=i: (w.base_dev, (r, i)), 2e-3))
    return out


class Perturb:
    """Context manager: add `delta` to one parameter entry, restore afterwards."""

    def __init__(self, accessor, delta):
        self.t, self.idx = accessor()
        self.delta = delta

    def __enter__(self):
        self.old = float(self.t.data[self.idx])
        self.t.data[self.idx] = self.old + self.delta

    def __exit__(self, *exc):
        self.t.data[self.idx] = self.old


@torch.no_grad()
def pointing(w: lab.World, suns, motors, axes):
    """(e, u) hit point [m] and ray direction [N,3] for all given poses."""
    r, hit = w.reflection_axis(suns, motors)
    return torch.stack([hit @ axes[0], hit @ axes[1]], dim=-1), r


def scan(hid: str, device, max_poses: int | None = None) -> None:
    """Joint linearization over all parameters and all train poses (Gauss-Newton step from theta*)."""
    data = torch.load(lab.data_path(hid), map_location=device)
    train = data["train"][:max_poses]
    test = data["test"]
    worlds = {c: lab.make_world(hid, c, "model", device) for c in CONDITIONS}
    for w in worlds.values():
        w.load_theta()
    w0 = worlds["M0"]
    axes = target_axes(w0)
    params = param_list(w0)
    world_params = {c: param_list(w) for c, w in worlds.items()}
    P = len(params)

    # held-out pointing sensitivity G: d(hit e,u)/d(param) and d(direction)/d(param), per test pose
    suns = torch.stack([p["sun"] for p in test]).to(device)
    motors = torch.stack([p["motors"] for p in test]).to(device)
    hit0, r0 = pointing(w0, suns, motors, axes)
    origins = w0.kin.active_heliostat_positions[:, :3]
    dist = (w0.reflection_axis(suns, motors)[1] - origins).norm(dim=-1).detach()
    G_hit = torch.zeros(len(test), 2, P, device=device)
    G_dir = torch.zeros(len(test), 3, P, device=device)
    for j, (_, acc, step) in enumerate(params):
        with Perturb(acc, step):
            hp, rp = pointing(w0, suns, motors, axes)
        with Perturb(acc, -step):
            hm, rm = pointing(w0, suns, motors, axes)
        G_hit[:, :, j] = (hp - hm) / (2 * step) / dist[:, None] * 1000.0   # mrad per unit
        G_dir[:, :, j] = (rp - rm) / (2 * step) * 1000.0                  # mrad per unit
    G_hit, G_dir = G_hit.cpu().numpy(), G_dir.cpu().numpy()
    steps = np.array([s for _, _, s in params])

    # accumulate normal equations per condition and feature (in step-scaled parameter units)
    acc = {c: {} for c in CONDITIONS}
    crop_acc = {"n": 0, "data": 0.0, "J": 0.0, **{c: 0.0 for c in CONDITIONS}}
    t0 = time.time()
    for k, p in enumerate(train):
        sun, m = p["sun"].to(device), p["motors"].to(device)
        dctx = Ctx(p["flux"])
        regions = build_regions(dctx)
        fdata = features(dctx, regions)
        r0_, c0_ = int(round(dctx.cen_row)), int(round(dctx.cen_col))
        H, W = dctx.sum.shape
        in_crop = CROP <= r0_ < H - CROP and CROP <= c0_ < W - CROP
        sl = (slice(r0_ - CROP, r0_ + CROP + 1), slice(c0_ - CROP, c0_ + CROP + 1))
        if in_crop:
            crop_acc["data"] = crop_acc["data"] + dctx.sum[sl]
            crop_acc["n"] += 1
        for c, w in worlds.items():
            with torch.no_grad():
                base = lab.gaussian_blur(w.render(p["key"], sun, m)[0])
                bctx = Ctx(base)
                fbase = features(bctx, regions)
                fp, fm, pix_p, pix_m = [], [], [], []
                for _, accessor, step in world_params[c]:
                    with Perturb(accessor, step):
                        cp = Ctx(lab.gaussian_blur(w.render(p["key"], sun, m)[0]))
                    with Perturb(accessor, -step):
                        cm = Ctx(lab.gaussian_blur(w.render(p["key"], sun, m)[0]))
                    fp.append(features(cp, regions))
                    fm.append(features(cm, regions))
                    if c == "M0" and in_crop:
                        pix_p.append(cp.sum)
                        pix_m.append(cm.sum)
            for name, fd in fdata.items():
                J = np.stack([(fp[j][name] - fm[j][name]) / 2.0 for j in range(P)], axis=1)  # per step unit
                delta = fbase[name] - fd
                ok = np.isfinite(J).all(axis=1) & np.isfinite(delta)
                Jo, do = J[ok], delta[ok]
                a = acc[c].setdefault(name, {"JtJ": np.zeros((P, P)), "Jtd": np.zeros(P), "n": 0, "poses": 0})
                a["JtJ"] += Jo.T @ Jo
                a["Jtd"] += Jo.T @ do
                a["n"] += int(ok.sum())
                a["poses"] += int(ok.sum() > 0)
            if in_crop:
                if c == "M0":
                    # per-pixel sensitivity to pointing: project the parameter Jacobian onto the
                    # two held-out-average pointing directions (least-squares map param -> pointing)
                    Jpix = np.stack([(pix_p[j] - pix_m[j]) / 2.0 / steps[j] for j in range(P)], -1)
                    Gm = G_hit.mean(axis=0)                     # [2, P] mrad per unit
                    to_pt = np.linalg.pinv(Gm)                  # [P, 2] unit per mrad
                    crop_acc["J"] = crop_acc["J"] + np.linalg.norm(Jpix @ to_pt, axis=-1)[sl]
                crop_acc[c] = crop_acc[c] + np.abs(bctx.sum - dctx.sum)[sl]
        log.info(f"{hid} train pose {k + 1}/{len(train)} blocked={p['blocked'] * 100:.0f}% "
                 f"({time.time() - t0:.0f}s)")

    # damped Gauss-Newton step from theta*, then held-out pointing drift
    results = {c: {} for c in CONDITIONS}
    for c in CONDITIONS:
        for name, a in acc[c].items():
            if a["poses"] < 0.8 * len(train):
                continue
            JtJ = a["JtJ"]
            if not np.isfinite(JtJ).all() or np.trace(JtJ) <= 0:
                continue
            lam = DAMPING * np.trace(JtJ) / P
            x = -np.linalg.lstsq(JtJ + lam * np.eye(P), a["Jtd"], rcond=None)[0]   # step units
            theta = x * steps                                          # parameter units
            hit = np.linalg.norm(np.einsum("npk,k->np", G_hit, theta), axis=-1)
            dirr = np.linalg.norm(np.einsum("npk,k->np", G_dir, theta), axis=-1)
            results[c][name] = {"hit": float(np.median(hit)), "dir": float(np.median(dirr)),
                                "n": a["n"], "poses": a["poses"]}

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"scan_{hid}_seed{lab.SEED}.json").write_text(json.dumps(
        {"heliostat": hid, "n_train": len(train), "n_test": len(test), "damping": DAMPING,
         "params": [n for n, _, _ in params], "results": results}))
    n = max(crop_acc["n"], 1)
    np.savez(OUT / f"maps_{hid}_seed{lab.SEED}.npz", data=crop_acc["data"] / n, J=crop_acc["J"] / n,
             **{c: crop_acc[c] / n for c in CONDITIONS}, n=crop_acc["n"])
    log.info(f"wrote scan_{hid}_seed{lab.SEED}.json ({time.time() - t0:.0f}s)")


# --------------------------------------------------------------------------- #
# Report                                                                       #
# --------------------------------------------------------------------------- #
PROXY_OF_LOSS = {  # full-pipeline loss -> closest scanned feature
    "centroid": "stat_centroid", "pixel": "region_full",
    "projection": "stat_cdf_eu", "contour": "edge_upper_L0.58",
}
MISMATCH = ("M1", "M2", "M3")


def family(name: str) -> str:
    if name.startswith("regionpk_"):
        return "region (peak-norm)"
    return {"region": "region (sum-norm)", "edge": "edge", "mid": "midpoint", "stat": "statistic"}[name.split("_")[0]]


def load_scores(hids, seed, metric="hit"):
    """{hid: {cond: {feature: held-out pointing drift [mrad]}}}"""
    out = {}
    for h in hids:
        path = OUT / f"scan_{h}_seed{seed}.json"
        if not path.exists():
            log.warning(f"missing {path}")
            continue
        res = json.loads(path.read_text())["results"]
        out[h] = {c: {f: v[metric] for f, v in res[c].items()} for c in CONDITIONS}
    return out


def pooled(scores, hids, c, f):
    v = [scores[h][c].get(f) for h in hids if h in scores]
    v = [x for x in v if x is not None]
    return float(np.median(v)) if len(v) == len([h for h in hids if h in scores]) and v else None


def report(select, validate, seed) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import spearmanr

    scores = load_scores(list(select) + list(validate), seed)
    feats = sorted(set().union(*(scores[h]["M1"].keys() for h in scores)))

    def row(hids, f):
        vals = {c: pooled(scores, hids, c, f) for c in CONDITIONS}
        mis = [vals[c] for c in MISMATCH]
        worst = max(mis) if all(x is not None for x in mis) else None
        return vals, worst

    table = []
    for f in feats:
        sv, sw = row(select, f)
        vv, vw = row(validate, f)
        if sw is None:
            continue
        table.append({"feature": f, "family": family(f), "sel": sv, "sel_worst": sw, "val": vv, "val_worst": vw})
    table.sort(key=lambda r: r["sel_worst"])
    val_sorted = sorted([r for r in table if r["val_worst"] is not None], key=lambda r: r["val_worst"])
    val_rank = {r["feature"]: i + 1 for i, r in enumerate(val_sorted)}
    paired = [(r["sel_worst"], r["val_worst"]) for r in table if r["val_worst"] is not None]
    rho = spearmanr(*zip(*paired)).correlation if len(paired) > 2 else float("nan")

    def fmt(x):
        return "-" if x is None else f"{x:.2f}"

    L = [f"# Feature / region scan (seed {seed})", "",
         f"Selection heliostats: {', '.join(select)}. Validation heliostats: {', '.join(validate)}.",
         "Value = median over heliostats of the held-out hit-point drift [mrad] after one damped "
         "Gauss-Newton step from the true parameters, fitting only that feature.",
         "worst = max over M1-M3 (a feature has to hold up under every model error).", "",
         f"Spearman rank correlation of 'worst' between selection and validation: {rho:.2f} "
         f"over {len(paired)} features.", "",
         "## Top 30 on the selection heliostats", "",
         "| # | feature | family | M0 | M1 | M2 | M3 | worst | val M1 | val M2 | val M3 | val worst | val rank |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(table[:30]):
        s, v = r["sel"], r["val"]
        L.append(f"| {i + 1} | {r['feature']} | {r['family']} | {fmt(s['M0'])} | {fmt(s['M1'])} | "
                 f"{fmt(s['M2'])} | {fmt(s['M3'])} | **{fmt(r['sel_worst'])}** | {fmt(v['M1'])} | "
                 f"{fmt(v['M2'])} | {fmt(v['M3'])} | {fmt(r['val_worst'])} | {val_rank.get(r['feature'], '-')} |")
    L += ["", "## Reference features (the implemented losses)", "",
          "| loss | feature | sel rank | sel M1 | sel M2 | sel M3 | val M1 | val M2 | val M3 |",
          "|---|---|---|---|---|---|---|---|---|"]
    sel_rank = {r["feature"]: i + 1 for i, r in enumerate(table)}
    for loss, f in PROXY_OF_LOSS.items():
        r = next((x for x in table if x["feature"] == f), None)
        if r:
            L.append(f"| {loss} | {f} | {sel_rank[f]} | {fmt(r['sel']['M1'])} | {fmt(r['sel']['M2'])} | "
                     f"{fmt(r['sel']['M3'])} | {fmt(r['val']['M1'])} | {fmt(r['val']['M2'])} | {fmt(r['val']['M3'])} |")
    L += ["", "## Best per family (selection)", "", "| family | feature | worst | val worst |", "|---|---|---|---|"]
    for fam in sorted({r["family"] for r in table}):
        r = next(x for x in table if x["family"] == fam)
        L.append(f"| {fam} | {r['feature']} | {fmt(r['sel_worst'])} | {fmt(r['val_worst'])} |")

    # edge level x side grid, pooled over all heliostats
    allh = list(select) + list(validate)
    L += ["", "## Edges and midpoints by level (all heliostats, worst over M1-M3)", "",
          "| level | " + " | ".join(["upper", "lower", "left", "right", "all", "mid up-down", "mid left-right", "mid both"]) + " |",
          "|---|" + "---|" * 8]
    for lv in EDGE_LEVELS:
        cells = []
        for f in (f"edge_upper_L{lv:.2f}", f"edge_lower_L{lv:.2f}", f"edge_left_L{lv:.2f}",
                  f"edge_right_L{lv:.2f}", f"edge_all_L{lv:.2f}", f"mid_updown_L{lv:.2f}",
                  f"mid_leftright_L{lv:.2f}", f"mid_both_L{lv:.2f}"):
            _, wv = row(allh, f)
            cells.append(fmt(wv))
        L.append(f"| {lv:.2f} | " + " | ".join(cells) + " |")

    # proxy check against the full pipeline
    L += ["", "## Proxy check against the full `loss_axis_bias` runs (start at truth)", ""]
    px, fl = [], []
    lines = ["| heliostat | model | loss | proxy drift | full-pipeline drift |", "|---|---|---|---|---|"]
    for h in scores:
        for loss, f in PROXY_OF_LOSS.items():
            for c in CONDITIONS:
                run = lab.out_dir_for(h) / "runs" / f"seed{seed}" / f"{c}_{loss}_truth.json"
                pv = scores[h][c].get(f)
                if not run.exists() or pv is None:
                    continue
                full = json.loads(run.read_text())["final"]["axis_hit_mrad_median"]
                px.append(pv)
                fl.append(full)
                lines.append(f"| {h} | {c} | {loss} | {pv:.2f} | {full:.2f} |")
    if len(px) > 2:
        L.append(f"Spearman between proxy and full-pipeline hit-point drift: "
                 f"{spearmanr(px, fl).correlation:.2f} over {len(px)} cells.")
        L.append("")
    L += lines
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"SCAN_REPORT_seed{seed}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:50]))

    # heatmap: top 25 selection + references, all heliostats x conditions
    show = [r["feature"] for r in table[:25]] + [f for f in PROXY_OF_LOSS.values() if f not in
                                                 [r["feature"] for r in table[:25]]]
    cols = [(h, c) for h in allh if h in scores for c in CONDITIONS]
    M = np.array([[scores[h][c].get(f, np.nan) for h, c in cols] for f in show])
    fig, ax = plt.subplots(figsize=(1.0 + 0.45 * len(cols), 0.3 * len(show) + 2))
    im = ax.imshow(M, aspect="auto", cmap="viridis", vmin=0, vmax=np.nanpercentile(M, 95))
    ax.set_yticks(range(len(show)))
    ax.set_yticklabels([f + ("  (ref)" if f in PROXY_OF_LOSS.values() else "") for f in show], fontsize=7)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([f"{h}\n{c}" for h, c in cols], fontsize=6)
    for i, (h, _) in enumerate(cols):
        if h in validate and (i == 0 or cols[i - 1][0] != h):
            ax.axvline(i - 0.5, color="white", lw=2)
    fig.colorbar(im, ax=ax, label="held-out hit-point drift [mrad]")
    ax.set_title("Linearized bias at the truth - top 25 features on the selection heliostats")
    fig.tight_layout()
    fig.savefig(OUT / f"scan_heatmap_seed{seed}.png", dpi=150)
    plt.close(fig)

    # pixel maps: signal and nuisance per condition, centroid-centred average
    hs = [h for h in dict.fromkeys(allh) if (OUT / f"maps_{h}_seed{seed}.npz").exists()]
    fig, axs = plt.subplots(len(hs), 5, figsize=(14, 2.8 * len(hs)), squeeze=False)
    for i, h in enumerate(hs):
        mp = np.load(OUT / f"maps_{h}_seed{seed}.npz")
        from scipy.ndimage import gaussian_filter
        sm = {key: gaussian_filter(mp[key], MAP_SMOOTH) for key in ("J", *CONDITIONS)}
        J = sm["J"]
        panels = [("data (mean)", mp["data"], "magma", None)]
        panels.append(("signal |dI/dpointing|", J, "magma", None))
        for c in MISMATCH:
            ratio = np.where(J > 0.1 * J.max(), sm[c] / np.maximum(J, 1e-12), np.nan)
            panels.append((f"{c}: nuisance / signal [mrad]", ratio, "coolwarm", (0, 2.0)))
        for j, (title, img, cmap, lim) in enumerate(panels):
            a = axs[i, j]
            kw = {} if lim is None else {"vmin": lim[0], "vmax": lim[1]}
            imh = a.imshow(img, cmap=cmap, **kw)
            a.set_title(f"{h} {title}" if j == 0 else title, fontsize=8)
            a.set_xticks([])
            a.set_yticks([])
            if j >= 2:
                fig.colorbar(imh, ax=a, fraction=0.046)
    fig.suptitle("Where the pointing information is and where the model errors corrupt it "
                 "(crop centred on the data centroid, row 0 = top)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / f"pixel_maps_seed{seed}.png", dpi=130)
    plt.close(fig)
    log.info(f"wrote report to {OUT}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("heliostat", nargs="?")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--max-poses", type=int, default=None, help="smoke tests only")
    ap.add_argument("--select", default="BA72,BE25")
    ap.add_argument("--validate", default="AY37,AA23")
    args = ap.parse_args()
    set_logger_config()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    lab.SEED = args.seed
    if args.report:
        report(args.select.split(","), args.validate.split(","), args.seed)
    else:
        if not args.heliostat:
            ap.error("heliostat required")
        scan(args.heliostat, get_device(), args.max_poses)


if __name__ == "__main__":
    main()
