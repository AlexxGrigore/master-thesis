"""Blocker-pose fit: full image vs 25 % core, BA72 simulated photos (rendering and fitting only, no training).

The fit is ``sunblock_pipeline_ba72.fit`` unchanged (sun size fixed to the pipeline's estimate, debiased
noise-weighted chi-square on the registered, smoothed, unit-sum images, tilt grid then Nelder-Mead,
4 renders per candidate with fixed seeds). The ONLY difference between the two arms is which pixels enter
the chi-square sum:

  full   every pixel (the pipeline as it is)
  core   pixels >= 25 % of the peak of the unblocked prediction smoothed by 2 px (the detection mask)

Both arms share the same render cache, so a candidate pose is rendered once and scored twice.
No renormalisation inside the mask (the chi-square never renormalised).

Photos: the 50 % set (p50) of draws 0-3, train split: every blocked photo (truth known) and
N_CLEAN unblocked photos per draw (does the fit invent blocking?).

Usage (from this directory)::

    python fit_core_compare.py run          # 3 worker processes, resumable
    python fit_core_compare.py smoke        # one blocked photo, prints both arms vs the pipeline record
    python fit_core_compare.py report
"""
from concurrent.futures import ThreadPoolExecutor
import itertools
import json
import os
import pathlib
import subprocess
import sys
import time

os.environ.setdefault("BLOCKMIX_HID", "BA72")
os.environ.setdefault("BLOCKMIX_TAG", "ba72_hr")
os.environ.setdefault("BLOCKMIX_SCREEN", "")
os.environ.setdefault("HR_N_DRAWS", "8")
os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/thesis-mpl")

import numpy as np  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

HID = "BA72"
_ROOT = pathlib.Path(__file__).resolve().parents[3]
SYN = _ROOT / "datasets" / "synthetic"
OUT = _ROOT / "new_outputs" / "realdata_controls" / "core_edge" / "fit_core" / "synthetic"
DRAWS = (0, 1, 2, 3)
N_CLEAN = 6
CORE_LEVEL = 0.25
MASK_SMOOTH_PX = 2.0
ARMS = ("full", "core")
N_WORKERS = 3


def jobs():
    """(draw, k, blocked) for the p50 train photos used: all blocked + the first N_CLEAN unblocked."""
    out = []
    for d in DRAWS:
        truth = json.loads((SYN / f"ba72_hr_s{d}" / "p50" / "truth_train.json").read_text())
        out += [(d, t["train_index"], True) for t in truth if t["blocked"]]
        out += [(d, t["train_index"], False) for t in truth if not t["blocked"]][:N_CLEAN]
    return out


def fit_photo(r, d, k):
    """Both arms on one simulated photo; returns a record."""
    from PIL import Image

    base = SYN / f"ba72_hr_s{d}"
    truth = {t["train_index"]: t for t in json.loads((base / "p50" / "truth_train.json").read_text())}[k]
    src = "p90" if truth["blocked"] else "clean"  # nested share: the pipeline's sun estimate lives there
    s_hat = {x["train_index"]: x for x in json.loads((base / src / "scores_train.json").read_text())}[k]["sun_fit_mrad"]
    folder = base / "p50" / "dataset" / "train" / HID / f"{k:04d}"
    cal = json.loads((folder / "calibration_properties.json").read_text())
    raw = np.flipud(np.asarray(Image.open(folder / "flux_image.png"), dtype=np.float64) / 255.0).copy()
    meta = dict(draw=d, k=k, blocked=truth["blocked"], true_pct=truth["blocked_pct"], true_tilts=truth["tilts"],
                sun_fit=s_hat)
    return fit_image(r, cal, raw, s_hat, meta)


def fit_image(r, cal, raw, s_hat, meta):
    """Both arms on one image (row 0 = physical bottom); returns meta plus the fit record."""
    import torch
    from scipy.optimize import minimize

    import blockmix_ba72 as bm
    import gen_kr_dataset as gen
    import sunblock_pipeline_ba72 as sp
    from blocking_amount_fit import _register, model_image
    from blocking_detection_features import ShapeDescriptor
    from blocking_utils import aimed_neighbour_surfaces, blocker_rotation_facing_direction, manually_rotated_surfaces
    from heliostat_context import target_plate_dimensions
    from validate_blocking_flux import identify_blockers

    hg, dev = r.hg, r.device
    receiver = r.scenario.solar_tower.target_name_to_index[gen.BLOCKER_TARGET]
    hel_pos = hg.positions[r.hel_idx, :3].detach().cpu()
    tt = int(cal["target_area_index"])
    sun = torch.tensor(cal["incident_ray_direction"], dtype=torch.float, device=dev).view(1, 4)
    aim = torch.tensor(cal["focal_spot_enu"], dtype=torch.float, device=dev).view(1, 4)
    w, h = target_plate_dimensions(r.scenario, tt)
    desc = lambda f: ShapeDescriptor(f, w, h)  # noqa: E731
    r.set_sunshape(s_hat)
    rows = [b for b in identify_blockers(r.scenario, hg, r.hel_idx, sun[0], tt, aim, dev)
            if hg.names[b] in bm.REAL_BLOCKERS]
    los = aim[0, :3].detach().cpu() - hel_pos
    with torch.no_grad():
        base_surf = aimed_neighbour_surfaces(hg, r.scenario, sun[0], tt, dev, target_index_override=receiver)

    def renders(tilts, n=sp.FIT_SEEDS):
        surf = None
        if tilts is not None and rows:
            surf = base_surf.clone()
            for row, t in zip(rows, tilts):
                surf[row] = manually_rotated_surfaces(
                    hg, row, blocker_rotation_facing_direction(los, float(np.clip(t, 0.0, 1.0)))).to(dev)
        out = []
        for s in range(n):
            f, bf = r.render(sun, [], None, surf is not None, seed=sp.FIT_SEED0 + s, blur_sigma=0, aim_point=aim,
                             target_index=tt, surfaces=surf)
            m = f.max()
            out.append((np.round(f / m * 255) / 255 if m > 0 else f, bf))
        return out

    gd = desc(raw)
    g = _register(gd, gd.mu)
    p0 = model_image(renders(None), gd.mu, desc)
    weight = 1.0 / np.maximum(p0[0], 0.05 * p0[0].max())
    sm = gaussian_filter(p0[0], MASK_SMOOTH_PX)
    masks = {"full": np.ones_like(g), "core": (sm >= CORE_LEVEL * sm.max()).astype(float)}

    def chi2(model, arm):
        mean, var = model
        return float((((g - mean) ** 2 - var) * weight * masks[arm]).sum())

    models = {}  # tilts -> (model, blocked %)  shared by both arms

    def model_at(key):
        if key not in models:
            rr = renders(list(key))
            models[key] = (model_image(rr, gd.mu, desc), float(np.mean([b for _, b in rr])) * 100)
        return models[key]

    rec = dict(meta, blockers=[hg.names[b] for b in rows], core_pixels=int(masks["core"].sum()),
               core_flux_photo=float((g * masks["core"]).sum()))
    t0 = time.monotonic()
    grid = list(itertools.product(sp.TILT_GRID, repeat=len(rows))) if rows else []
    for combo in grid:
        model_at(tuple(round(float(np.clip(t, 0.0, 1.0)), 4) for t in combo))
    for arm in ARMS:
        chi_none = chi2(p0, arm)
        cache = {}

        def evaluate(tilts):
            key = tuple(round(float(np.clip(t, 0.0, 1.0)), 4) for t in tilts)
            if key not in cache:
                cache[key] = chi2(model_at(key)[0], arm)
            return cache[key]

        if rows:
            for combo in grid:
                evaluate(combo)
            start = min(cache, key=cache.get)
            simplex = [list(start)] + [list(np.clip(np.array(start) + np.eye(len(rows))[j] *
                                                    (-0.15 if start[j] > 0.5 else 0.15), 0, 1))
                                       for j in range(len(rows))]
            minimize(evaluate, list(start), method="Nelder-Mead",
                     options={"initial_simplex": simplex, "maxfev": sp.MAXFEV_TILTS, "xatol": 1e-2, "fatol": 1e-9})
            best = min(cache, key=cache.get)
            use = cache[best] < chi_none
            rec[arm] = dict(chi2_noblock=chi_none, chi2_fit=min(cache[best], chi_none),
                            fit_pct=models[best][1] if use else 0.0,
                            fit_tilts={hg.names[row]: t for row, t in zip(rows, best)} if use else {},
                            n_evals=len(cache))
        else:
            rec[arm] = dict(chi2_noblock=chi_none, chi2_fit=chi_none, fit_pct=0.0, fit_tilts={}, n_evals=0)
    rec["n_renders"] = len(models)
    rec["seconds"] = time.monotonic() - t0
    return rec


# ------------------------------------------------------------------------------------- real photos
REAL_BASE = SYN / "ba72_hr_s0"
REAL_OUT = OUT.parent / "real"


def real_jobs():
    """(kind, k): every real train photo as it is, and draw 0's shadowed copies (injected_real_check.make)."""
    inj = json.loads((REAL_BASE / "real_injected" / "injected.json").read_text())
    plain = [("real", int(p.name)) for p in sorted((REAL_BASE / "real_photos" / "dataset" / "train" / HID).iterdir())]
    return [j for pair in itertools.zip_longest(plain, [("shadow", x["k"]) for x in inj if x["blocked"]])
            for j in pair if j]


SUN_DIR = REAL_BASE / "real_injected_sun"  # shadows re-rendered at each real photo's own fitted sun size
SUN_SEEDS = 16


def make_sun_shadows():
    """Draw 0's shadows again, but rendered at the REAL photo's fitted sun size, sun direction and aim.

    Same recipe as injected_real_check.shadow otherwise: unblocked and blocked (the draw's true tilts) renders,
    each smoothed by SMOOTH_PX, blocked scaled to (1 - share) of the unblocked flux, transmission
    clip((blocked + eps) / (clean + eps), 0, 1) moved onto the real spot's centroid, multiplied onto the photo.
    """
    import logging

    import torch
    from PIL import Image
    from scipy.ndimage import shift

    import blockmix_ba72 as bm
    import gen_kr_dataset as gen
    import hr_draft_ba72 as hd
    import injected_real_check as ic
    from blocking_utils import aimed_neighbour_surfaces, blocker_rotation_facing_direction, manually_rotated_surfaces

    logging.disable(logging.INFO)
    truth = {t["train_index"]: t for t in json.loads((REAL_BASE / "p50" / "truth_train.json").read_text())}
    sun_real = {x["train_index"]: float(x["sun_fit_mrad"]) for x in
                json.loads((REAL_BASE / "real_photos" / "scores_train.json").read_text())}
    r = hd.renderer()
    hg, dev = r.hg, r.device
    receiver = r.scenario.solar_tower.target_name_to_index[gen.BLOCKER_TARGET]
    hel_pos = hg.positions[r.hel_idx, :3].detach().cpu()
    log = []
    for k, t in sorted(truth.items()):
        if not t["blocked"]:
            continue
        src = REAL_BASE / "real_photos" / "dataset" / "train" / HID / f"{k:04d}"
        cal = json.loads((src / "calibration_properties.json").read_text())
        tt = int(cal["target_area_index"])
        sun = torch.tensor(cal["incident_ray_direction"], dtype=torch.float, device=dev).view(1, 4)
        aim = torch.tensor(cal["focal_spot_enu"], dtype=torch.float, device=dev).view(1, 4)
        los = aim[0, :3].detach().cpu() - hel_pos
        with torch.no_grad():
            surf = aimed_neighbour_surfaces(hg, r.scenario, sun[0], tt, dev, target_index_override=receiver)
            for name, tilt in t["tilts"].items():
                row = hg.names.index(name)
                surf[row] = manually_rotated_surfaces(hg, row, blocker_rotation_facing_direction(los, tilt)).to(dev)
        r.set_sunshape(sun_real[k])
        cl, bl, frac = [], [], []
        for seed in range(SUN_SEEDS):
            cl.append(r.render(sun, [], None, False, seed=500000 + seed, blur_sigma=0, aim_point=aim,
                               target_index=tt)[0])
            f, b = r.render(sun, [], None, True, seed=500000 + seed, blur_sigma=0, aim_point=aim, target_index=tt,
                            surfaces=surf)
            bl.append(f)
            frac.append(b)
        pct = float(np.mean(frac)) * 100
        clean = gaussian_filter(np.flipud(np.mean(cl, 0)), ic.SMOOTH_PX)  # render row 0 = bottom, PNG row 0 = top
        blk = gaussian_filter(np.flipud(np.mean(bl, 0)), ic.SMOOTH_PX)
        blk = blk * (1 - pct / 100) * clean.sum() / blk.sum()
        eps = ic.FLOOR * clean.max()
        real = ic.load("real_photos", k)
        trans = shift(np.clip((blk + eps) / (clean + eps), 0, 1), ic.centroid(real) - ic.centroid(clean),
                      order=1, mode="nearest")
        f = real * trans
        dst = SUN_DIR / "dataset" / "train" / HID / f"{k:04d}"
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "calibration_properties.json").write_text((src / "calibration_properties.json").read_text())
        Image.fromarray((f / f.max() * 255).clip(0, 255).astype(np.uint8), mode="L").save(dst / "flux_image.png")
        np.save(dst / "transmission.npy", trans)
        log.append(dict(k=k, blocked=True, sun_real=sun_real[k], sun_dataset=t["sun_mrad"], tilts=t["tilts"],
                        true_pct=pct, true_pct_dataset=t["blocked_pct"],
                        removed_from_real_pct=100 * (1 - f.sum() / real.sum())))
        print(k, "sun %.2f (dataset %.2f)" % (sun_real[k], t["sun_mrad"]), "blocked %.1f (dataset %.1f)" % (
            pct, t["blocked_pct"]), "removed %.1f" % log[-1]["removed_from_real_pct"], flush=True)
    (SUN_DIR / "injected.json").write_text(json.dumps(log, indent=1))


def real_worker(shard, n_shards, smoke=False):
    """Fit real photos; sun size: the pipeline's saved fit (plain) or the same variance fit on the shadowed copy."""
    import logging

    from PIL import Image

    import gain_core_one_draw as one
    import gain_score as gs
    import hr_draft_ba72 as hd

    gs._imports()
    logging.disable(logging.INFO)
    REAL_OUT.mkdir(parents=True, exist_ok=True)
    sun_set = os.environ.get("FIT_SUN_SHADOWS") == "1"
    if sun_set:
        todo = [("shadow_sun", x["k"]) for x in json.loads((SUN_DIR / "injected.json").read_text())][shard::n_shards]
    else:
        todo = real_jobs()[shard::n_shards]
    if smoke:
        todo = [j for j in todo if j[0].startswith("shadow")][:1]
    dest = REAL_OUT / ("smoke.json" if smoke else f"{'sun_' if sun_set else ''}shard{shard}.json")
    results = json.loads(dest.read_text()) if dest.exists() and not smoke else []
    done = {(x["kind"], x["k"]) for x in results}
    saved_sun = {x["train_index"]: x["sun_fit_mrad"] for x in
                 json.loads((REAL_BASE / "real_photos" / "scores_train.json").read_text())}
    inj = {x["k"]: x for x in json.loads(((SUN_DIR if sun_set else REAL_BASE / "real_injected") /
                                           "injected.json").read_text())}
    r = hd.renderer()
    for kind, k in todo:
        if (kind, k) in done:
            continue
        variant = {"real": "real_photos", "shadow": "real_injected", "shadow_sun": SUN_DIR.name}[kind]
        folder = REAL_BASE / variant / "dataset" / "train" / HID / f"{k:04d}"
        cal = json.loads((folder / "calibration_properties.json").read_text())
        img = np.asarray(Image.open(folder / "flux_image.png"), dtype=np.float64) / 255.0
        s_hat = float(saved_sun[k]) if kind == "real" else float(one.estimate_sun(r, cal, img.astype(np.float32)))
        meta = dict(kind=kind, k=k, sun_fit=s_hat, sun_plain=float(saved_sun[k]),
                    added_pct=inj[k]["removed_from_real_pct"] if kind != "real" else 0.0,
                    sim_pct=inj[k]["true_pct"] if kind != "real" else 0.0)
        results.append(fit_image(r, cal, np.flipud(img).copy(), s_hat, meta))
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(results))
        tmp.replace(dest)
        x = results[-1]
        print(kind, k, "added %.1f" % x["added_pct"], "sun %.2f" % s_hat, "full %.1f" % x["full"]["fit_pct"],
              "core %.1f" % x["core"]["fit_pct"], "%.0f s" % x["seconds"], f"{len(results)}/{len(todo)}", flush=True)
    return results


def worker(shard, n_shards, smoke=False):
    import logging

    import hr_draft_ba72 as hd

    logging.disable(logging.INFO)
    OUT.mkdir(parents=True, exist_ok=True)
    todo = jobs()[shard::n_shards]
    if smoke:
        todo = [j for j in todo if j[2]][:1]
    dest = OUT / ("smoke.json" if smoke else f"shard{shard}.json")
    results = json.loads(dest.read_text()) if dest.exists() and not smoke else []
    done = {(x["draw"], x["k"]) for x in results}
    r = hd.renderer()
    for d, k, _ in todo:
        if (d, k) in done:
            continue
        results.append(fit_photo(r, d, k))
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(results))
        tmp.replace(dest)
        x = results[-1]
        print(d, k, "true %.1f" % x["true_pct"], "full %.1f" % x["full"]["fit_pct"], "core %.1f" % x["core"]["fit_pct"],
              "%.0f s" % x["seconds"], f"{len(results)}/{len(todo)}", flush=True)
    return results


def run(real=False):
    out = REAL_OUT if real else OUT
    out.mkdir(parents=True, exist_ok=True)

    def launch(shard):
        pre = "sun_" if os.environ.get("FIT_SUN_SHADOWS") == "1" else ""
        with (out / f"{pre}shard{shard}.log").open("a") as fh:
            return subprocess.call([sys.executable, __file__, "real-shard" if real else "shard", str(shard)],
                                   stdout=fh, stderr=subprocess.STDOUT)

    t0 = time.time()
    with ThreadPoolExecutor(N_WORKERS) as pool:
        codes = list(pool.map(launch, range(N_WORKERS)))
    print("exit codes", codes, f"{(time.time() - t0) / 60:.1f} min", flush=True)


def report():
    """RESULTS.md + fit_core_compare.png: fitted vs true blocked %, tilt error, invented blocking on clean photos."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import wilcoxon

    recs = sum((json.loads((OUT / f"shard{i}.json").read_text()) for i in range(N_WORKERS)), [])
    blk = [x for x in recs if x["blocked"]]
    cln = [x for x in recs if not x["blocked"]]
    t = np.array([x["true_pct"] for x in blk])
    fit = {a: np.array([x[a]["fit_pct"] for x in blk]) for a in ARMS}
    err = {a: fit[a] - t for a in ARMS}
    tilt = {a: np.array([np.mean([abs(x[a]["fit_tilts"].get(n, 0.0) - v) for n, v in x["true_tilts"].items()])
                         for x in blk]) for a in ARMS}
    cfit = {a: np.array([x[a]["fit_pct"] for x in cln]) for a in ARMS}
    d = np.abs(err["core"]) - np.abs(err["full"])
    p = wilcoxon(d).pvalue
    md = ["# Blocker-pose fit: full image vs 25 % core (BA72, simulated)", "",
          f"50 % set, train split, draws {DRAWS[0]}-{DRAWS[-1]}: {len(blk)} blocked photos "
          f"(true blocked {t.min():.0f}-{t.max():.0f} %) and {len(cln)} unblocked photos. Same fit, same renders; "
          "the only change is which pixels enter the chi-square.", "",
          "| | Full image | 25 % core |", "|---|---|---|"]
    rows = [("Blocked % error, median abs (points)", lambda a: f"{np.median(np.abs(err[a])):.2f}"),
            ("Blocked % error, mean abs (points)", lambda a: f"{np.mean(np.abs(err[a])):.2f}"),
            ("Blocked % bias (points)", lambda a: f"{np.mean(err[a]):+.2f}"),
            ("Worst error (points)", lambda a: f"{np.max(np.abs(err[a])):.1f}"),
            ("Photos within 2 points", lambda a: f"{int(np.sum(np.abs(err[a]) <= 2))}/{len(blk)}"),
            ("Tilt error, mean abs (0-1 scale)", lambda a: f"{np.mean(tilt[a]):.3f}"),
            ("Unblocked photos fitted > 1 % blocked", lambda a: f"{int(np.sum(cfit[a] > 1))}/{len(cln)}"),
            ("Unblocked photos, largest fitted %", lambda a: f"{cfit[a].max():.1f}")]
    md += [f"| {name} | {f('full')} | {f('core')} |" for name, f in rows]
    md += ["", f"Per photo, core closer to the truth on {int(np.sum(d < 0))}/{len(blk)}, further on "
           f"{int(np.sum(d > 0))}/{len(blk)} (Wilcoxon p = {p:.2f})."]
    worst = sorted(blk, key=lambda x: -abs(x["full"]["fit_pct"] - x["true_pct"]))[:5]
    md += ["", "Largest full-image misses:", "", "| Draw | Photo | True % | Full % | Core % |", "|---|---|---|---|---|"]
    md += [f"| {x['draw']} | {x['k']} | {x['true_pct']:.1f} | {x['full']['fit_pct']:.1f} | {x['core']['fit_pct']:.1f} |"
           for x in worst]

    col = {"full": "#0072B2", "core": "#D55E00"}
    lab = {"full": "full image", "core": "25 % core"}
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    lim = [0, max(t.max(), max(f.max() for f in fit.values())) + 3]
    ax[0].plot(lim, lim, color="grey", lw=1, ls=":")
    for a in ARMS:
        ax[0].scatter(t, fit[a], s=22, color=col[a], alpha=0.8, label=lab[a], edgecolor="white", lw=0.5)
    ax[0].set(xlim=lim, ylim=lim, xlabel="true blocked (%)", ylabel="fitted blocked (%)",
              title="Fitted vs true, blocked photos")
    ax[0].legend(frameon=False)
    m = max(np.abs(err["full"]).max(), np.abs(err["core"]).max()) + 1
    ax[1].plot([0, m], [0, m], color="grey", lw=1, ls=":")
    ax[1].scatter(np.abs(err["full"]), np.abs(err["core"]), s=22, color="#555555", alpha=0.8, edgecolor="white", lw=0.5)
    ax[1].set(xlim=[0, m], ylim=[0, m], xlabel="full image: abs error (points)", ylabel="25 % core: abs error (points)",
              title="Per photo (below line: core better)")
    for a_ in ax:
        a_.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "fit_core_compare.png", dpi=150)
    (OUT / "RESULTS.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def real_report():
    """real/RESULTS.md + fit_core_real.png: shadowed real photos (known added share) and plain real photos."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    recs = sum((json.loads(f.read_text()) for f in sorted(REAL_OUT.glob("shard*.json"))), [])
    plain = {x["k"]: x for x in recs if x["kind"] == "real"}
    shad = [x for x in recs if x["kind"] == "shadow" and x["k"] in plain]
    add = np.array([x["added_pct"] for x in shad])
    md = ["# Blocker-pose fit on real BA72 photos: full image vs 25 % core", "",
          f"{len(plain)} real train photos as they are, and {len(shad)} of them with a simulated shadow added "
          f"(draw 0, {add.min():.0f}-{add.max():.0f} % of the flux removed). The real photos may hold some real "
          "blocking of their own, so the added share is checked two ways: the fit on the shadowed photo, and the "
          "increase over the fit on the same photo without the shadow.", "",
          "| | Full image | 25 % core |", "|---|---|---|"]
    m = {}
    for a in ARMS:
        fs = np.array([x[a]["fit_pct"] for x in shad])
        fp = np.array([plain[x["k"]][a]["fit_pct"] for x in shad])
        allp = np.array([x[a]["fit_pct"] for x in plain.values()])
        m[a] = dict(fs=fs, fp=fp, allp=allp)
    rows = [
        ("Shadowed: fitted minus added, median abs (points)", lambda v: f"{np.median(np.abs(v['fs'] - add)):.1f}"),
        ("Shadowed: fitted minus added, mean (points)", lambda v: f"{np.mean(v['fs'] - add):+.1f}"),
        ("Shadowed: within 3 points of added", lambda v: f"{int(np.sum(np.abs(v['fs'] - add) <= 3))}/{len(shad)}"),
        ("Increase over the plain photo minus added, median abs (points)",
         lambda v: f"{np.median(np.abs(v['fs'] - v['fp'] - add)):.1f}"),
        ("Increase over the plain photo minus added, mean (points)",
         lambda v: f"{np.mean(v['fs'] - v['fp'] - add):+.1f}"),
        ("Correlation fitted vs added (shadowed)", lambda v: f"{np.corrcoef(v['fs'], add)[0, 1]:.2f}"),
        ("Plain real photos: median fitted blocked %", lambda v: f"{np.median(v['allp']):.1f}"),
        ("Plain real photos: fitted > 5 % blocked", lambda v: f"{int(np.sum(v['allp'] > 5))}/{len(v['allp'])}"),
        ("Plain real photos: largest fitted %", lambda v: f"{v['allp'].max():.1f}")]
    md += [f"| {name} | {f(m['full'])} | {f(m['core'])} |" for name, f in rows]
    md += ["", "Reference, simulated photos (synthetic/RESULTS.md): median abs error 1.4 (full) and 1.8 (core) "
           "points; unblocked photos fitted at most 2 %."]
    md += ["", "| Photo | Added % | Full: plain / shadowed | Core: plain / shadowed |", "|---|---|---|---|"]
    md += [f"| {x['k']} | {x['added_pct']:.1f} | {plain[x['k']]['full']['fit_pct']:.1f} / {x['full']['fit_pct']:.1f} | "
           f"{plain[x['k']]['core']['fit_pct']:.1f} / {x['core']['fit_pct']:.1f} |" for x in sorted(shad, key=lambda y: y["added_pct"])]

    col = {"full": "#0072B2", "core": "#D55E00"}
    lab = {"full": "full image", "core": "25 % core"}
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    top = max(add.max(), max(v["fs"].max() for v in m.values())) + 3
    ax[0].plot([0, top], [0, top], color="grey", lw=1, ls=":")
    for a in ARMS:
        ax[0].scatter(add, m[a]["fs"], s=24, color=col[a], alpha=0.85, label=lab[a], edgecolor="white", lw=0.5)
    ax[0].set(xlim=[0, top], ylim=[0, top], xlabel="added shadow (% of flux)", ylabel="fitted blocked (%)",
              title="Real photos with an added shadow")
    ax[0].legend(frameon=False)
    bins = np.linspace(0, max(v["allp"].max() for v in m.values()) + 2, 25)
    for a in ARMS:
        ax[1].hist(m[a]["allp"], bins=bins, histtype="step", lw=1.8, color=col[a], label=lab[a])
    ax[1].set(xlabel="fitted blocked (%)", ylabel="photos", title=f"Real photos as they are (n={len(plain)})")
    ax[1].legend(frameon=False)
    for a_ in ax:
        a_.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(REAL_OUT / "fit_core_real.png", dpi=150)
    (REAL_OUT / "RESULTS.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "shard":
        worker(int(sys.argv[2]), N_WORKERS)
    elif cmd == "smoke":
        x = worker(0, 1, smoke=True)[0]
        base = SYN / f"ba72_hr_s{x['draw']}" / "p90" / "pipeline" / "records_train.json"
        old = {r["train_index"]: r for r in json.loads(base.read_text())}.get(x["k"])
        print(json.dumps({a: x[a] for a in ("draw", "k", "true_pct", "true_tilts", "full", "core", "core_pixels",
                                            "core_flux_photo", "n_renders", "seconds")}, indent=1))
        if old:
            print("pipeline record: fit_pct %.3f tilts %s chi2 %.6g -> %.6g" % (
                old["fit_pct"], old["fit_tilts"], old["chi2_noblock"], old["chi2_fit"]))
    elif cmd == "run":
        run()
    elif cmd == "report":
        report()
    elif cmd == "real-shard":
        real_worker(int(sys.argv[2]), N_WORKERS)
    elif cmd == "real-smoke":
        print(json.dumps(real_worker(0, 1, smoke=True)[0], indent=1))
    elif cmd == "make-sun-shadows":
        make_sun_shadows()
    elif cmd == "real-report":
        real_report()
    elif cmd == "real-run":
        run(real=True)
