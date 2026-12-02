"""BA72, simulated: does modelling blocking help, and which tilt fit works best? (4 draws, p50 and pmax90)

Datasets (existing, draws 0-3): p50 = 24 of 49 train photos blocked, each neighbour at its own random tilt;
pmax90 = 44 of 49 train photos blocked at maximum. Selection and evaluation photos are clean (v3 setup).

Arms (Stage 1 shared with the as-is arm; Stage 2 as in ba72_hr_v3: 500 epochs, cosine, batch 1):
  hB   no blocking modelled                                   (existing ba72_hr_v3 runs, not retrained)
  hG   25 % core detection, then 25 % core chi2 fit on the flagged photos only (fit used if it beats no-blocking)
  hH   every train photo modelled, tilts from the 25 % core chi2 fit (always applied)
  hS   every train photo modelled, tilts that minimise the 25 % core detection distance (always applied)

Every fit gives each real blocker (AZ70, AZ71, BA71) its own tilt (0 = upright facing BA72's beam path,
1 = horizontal). Both objectives share one render cache per photo (tilt grid, then Nelder-Mead each):
  chi2   sunblock_pipeline_ba72.fit's debiased noise-weighted chi-square on the 25 % core pixels
  score  the detection distance: covariance of the photo minus covariance of the candidate inside the 25 % core
         mask, sun-size direction removed, relative to the unblocked prediction (gain_core_pilot.masked_scores)

Usage (from this directory)::

    python modelall_ba72.py smoke            # one photo, both objectives
    python modelall_ba72.py fit              # 3 worker processes, resumable
    python modelall_ba72.py prep             # detection, specs, arm registry
    python modelall_ba72.py train            # 24 runs, 3 in parallel
    python modelall_ba72.py report
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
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
from scipy.ndimage import shift as nd_shift  # noqa: E402

HID = "BA72"
_here = pathlib.Path(__file__).resolve().parent
_ROOT = next(p for p in _here.parents if (p / "datasets" / "synthetic").is_dir())
SYN = _ROOT / "datasets" / "synthetic"
FITS = _ROOT / "new_outputs" / "BA72" / "modelall" / "fits"
RESULTS = _ROOT / "new_outputs" / "BA72" / "modelall"
OUT_TAG = "ba72_hr_v3_modelall"
OUT_ROOT = _ROOT / "outputs" / "new_mapping_function" / OUT_TAG
V3 = _ROOT / "outputs" / "new_mapping_function" / "ba72_hr_v3"
CORE_FIELD = _ROOT / "new_outputs" / "realdata_controls" / "core_edge" / "gain" / "core_field" / "BA72"
DRAWS = (0, 1, 2, 3)
DATASETS = {"p50": ("p90", "50"), "pmax90": ("pmax90", "M")}  # variant -> (source of its blocked photos, arm suffix)
CORE_LEVEL = 0.25
MASK_SMOOTH_PX = 2.0
OBJECTIVES = ("chi2", "score")
N_WORKERS = 3
SPECS = {"hG": "blocker_spec_core_detected.json", "hH": "blocker_spec_core_chi2_all.json",
         "hS": "blocker_spec_core_score_all.json", "hT": "blocker_spec_core_detected_score.json"}
LABELS = {"hB": "no blocking modelled", "hG": "core detection + core chi2 fit",
          "hH": "all photos, core chi2 fit", "hS": "all photos, core score fit",
          "hT": "core detection + core score fit"}


def root(d: int) -> pathlib.Path:
    return SYN / f"ba72_hr_s{d}"


def _key(cal: dict) -> str:
    d = cal["incident_ray_direction"][:3]
    return "_".join(f"{v:.5f}" for v in d)


def source_of(d: int, variant: str) -> dict[int, str]:
    """Train index -> the folder holding the identical image (each unique photo is fitted once)."""
    truth = json.loads((root(d) / variant / "truth_train.json").read_text())
    return {t["train_index"]: (DATASETS[variant][0] if t["blocked"] else "clean") for t in truth}


def jobs() -> list[tuple[int, str, int]]:
    """Unique (draw, source folder, k) over both datasets, interleaved over draws."""
    seen, out = set(), []
    for d in DRAWS:
        for variant in DATASETS:
            for k, src in source_of(d, variant).items():
                if (d, src, k) not in seen:
                    seen.add((d, src, k))
                    out.append((d, src, k))
    return sorted(out, key=lambda j: (j[2], j[0], j[1]))


def check_identity() -> None:
    """Every dataset photo is byte-identical to its source photo, and both sun tables agree on it."""
    for d in DRAWS:
        for variant in DATASETS:
            sun_v = json.loads((root(d) / variant / "sun_table.json").read_text())
            for k, src in source_of(d, variant).items():
                a = root(d) / variant / "dataset" / "train" / HID / f"{k:04d}"
                b = root(d) / src / "dataset" / "train" / HID / f"{k:04d}"
                for name in ("flux_image.png", "calibration_properties.json"):
                    assert (a / name).read_bytes() == (b / name).read_bytes(), (d, variant, k, name)
                key = _key(json.loads((a / "calibration_properties.json").read_text()))
                assert key in sun_v, (d, variant, k)
    print("identity ok", flush=True)


def sun_of(d: int, src: str, k: int) -> float:
    """The variant's own per-photo sun estimate (the same value Stage 2 trains with)."""
    variant = "p50" if src in ("p90", "clean") else "pmax90"
    cal = json.loads((root(d) / src / "dataset" / "train" / HID / f"{k:04d}" / "calibration_properties.json")
                     .read_text())
    return float(json.loads((root(d) / variant / "sun_table.json").read_text())[_key(cal)])


# --------------------------------------------------------------------------------------------- fitting
def fit_two(r, cal, raw, s_hat, meta):
    """Both objectives on one image (row 0 = physical bottom), one shared render cache."""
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

    def shifted_mean(rr):
        """Unsmoothed quantised mean, each render moved onto the photo's centroid (for the covariance score)."""
        acc = []
        for f, _ in rr:
            d = desc(f)
            px = (gd.mu - d.mu) / d.px_m
            acc.append(nd_shift(d.img, (px[1], px[0]), order=1, mode="constant"))
        return np.mean(acc, axis=0)

    # chi2 (sunblock_pipeline_ba72.fit, core pixels)
    g = _register(gd, gd.mu)
    r.set_sunshape(bm.DET_CURVE_SUNS[0])
    lo = shifted_mean(renders(None))
    r.set_sunshape(bm.DET_CURVE_SUNS[-1])
    hi = shifted_mean(renders(None))
    r.set_sunshape(s_hat)
    rr0 = renders(None)
    p0 = model_image(rr0, gd.mu, desc)
    weight = 1.0 / np.maximum(p0[0], 0.05 * p0[0].max())
    sm = gaussian_filter(p0[0], MASK_SMOOTH_PX)
    core = sm >= CORE_LEVEL * sm.max()

    # score (gain_core_pilot.masked_scores, 25 % core): mask from the smoothed unblocked prediction
    pred = shifted_mean(rr0)
    smp = gaussian_filter(pred, 2)
    smask = smp >= CORE_LEVEL * smp.max()
    yy, xx = np.indices(pred.shape)
    x = (xx / (pred.shape[1] - 1) - .5) * w
    y = (yy / (pred.shape[0] - 1) - .5) * h

    def cov(img):
        a = np.clip(img.astype(float), 0, None) * smask
        a = a / a.sum()
        dx, dy = x - (a * x).sum(), y - (a * y).sum()
        return np.array([[(a * dx * dx).sum(), (a * dx * dy).sum()], [(a * dx * dy).sum(), (a * dy * dy).sum()]])

    photo_img = np.clip(np.asarray(gd.img, dtype=float), 0, None)
    gcov = cov(photo_img)
    scale = np.linalg.norm(cov(pred))
    sd = bm._vec(cov(hi) - cov(lo))
    sd /= np.linalg.norm(sd)

    def dist(c):
        v = bm._vec(gcov - c)
        v = v - (v @ sd) * sd
        return float(v @ v / scale ** 2)

    def value(obj, key):
        if obj == "chi2":
            mean, var = models[key][0] if key is not None else p0
            return float((((g - mean) ** 2 - var) * weight * core).sum())
        return dist(cov(models[key][2] if key is not None else pred))

    models = {}  # tilts -> (registered model, blocked %, shifted unsmoothed mean)

    def model_at(key):
        if key not in models:
            rr = renders(list(key))
            models[key] = (model_image(rr, gd.mu, desc), float(np.mean([b for _, b in rr])) * 100, shifted_mean(rr))
        return models[key]

    rec = dict(meta, blockers=[hg.names[b] for b in rows], core_pixels=int(core.sum()))
    t0 = time.monotonic()
    rnd = lambda tilts: tuple(round(float(np.clip(t, 0.0, 1.0)), 4) for t in tilts)  # noqa: E731
    grid = [rnd(c) for c in itertools.product(sp.TILT_GRID, repeat=len(rows))] if rows else []
    for key in grid:
        model_at(key)
    for obj in OBJECTIVES:
        none = value(obj, None)
        if not rows:
            rec[obj] = dict(noblock=none, best=none, best_pct=0.0, best_tilts={}, beats_noblock=False, n_evals=0)
            continue
        cache = {}

        def evaluate(tilts):
            key = rnd(tilts)
            if key not in cache:
                model_at(key)
                cache[key] = value(obj, key)
            return cache[key]

        for key in grid:
            evaluate(key)
        start = min(cache, key=cache.get)
        simplex = [list(start)] + [list(np.clip(np.array(start) + np.eye(len(rows))[j] *
                                                (-0.15 if start[j] > 0.5 else 0.15), 0, 1)) for j in range(len(rows))]
        minimize(evaluate, list(start), method="Nelder-Mead",
                 options={"initial_simplex": simplex, "maxfev": sp.MAXFEV_TILTS, "xatol": 1e-2, "fatol": 1e-12})
        best = min(cache, key=cache.get)
        rec[obj] = dict(noblock=none, best=cache[best], best_pct=models[best][1],
                        best_tilts={hg.names[row]: t for row, t in zip(rows, best)},
                        beats_noblock=bool(cache[best] < none), n_evals=len(cache))
    rec["n_renders"] = len(models)
    rec["seconds"] = time.monotonic() - t0
    return rec


def fit_job(r, d, src, k):
    from PIL import Image

    folder = root(d) / src / "dataset" / "train" / HID / f"{k:04d}"
    cal = json.loads((folder / "calibration_properties.json").read_text())
    raw = np.flipud(np.asarray(Image.open(folder / "flux_image.png"), dtype=np.float64) / 255.0).copy()
    truth = {t["train_index"]: t for t in json.loads((root(d) / ("pmax90" if src == "pmax90" else "p50") /
                                                       "truth_train.json").read_text())}[k]
    blocked = src != "clean"
    meta = dict(draw=d, src=src, k=k, key=_key(cal), blocked=blocked,
                true_pct=truth["blocked_pct"] if blocked else 0.0, true_tilts=truth["tilts"] if blocked else {},
                sun_mrad=sun_of(d, src, k),
                image_md5=hashlib.md5((folder / "flux_image.png").read_bytes()).hexdigest())
    return fit_two(r, cal, raw, meta["sun_mrad"], meta)


def worker(shard: int, n: int, smoke: bool = False) -> None:
    import logging

    import hr_draft_ba72 as hd

    logging.disable(logging.INFO)
    FITS.mkdir(parents=True, exist_ok=True)
    dest = FITS / ("smoke.json" if smoke else f"shard{shard}.json")
    done = json.loads(dest.read_text()) if dest.exists() and not smoke else []
    have = {(x["draw"], x["src"], x["k"]) for x in done}
    todo = [j for j in jobs()[shard::n] if j not in have]
    if smoke:
        todo = [j for j in jobs() if j[1] == "p90"][:1]
    r = hd.renderer()
    for i, (d, src, k) in enumerate(todo):
        rec = fit_job(r, d, src, k)
        done.append(rec)
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(done))
        tmp.replace(dest)
        print(f"{d} {src} {k} true {rec['true_pct']:.1f} chi2 {rec['chi2']['best_pct']:.1f} "
              f"score {rec['score']['best_pct']:.1f} {rec['seconds']:.0f} s {len(done)} ({i + 1}/{len(todo)})",
              flush=True)
    if smoke:
        print(json.dumps(done[0], indent=1))


def fit_all() -> None:
    check_identity()
    env = dict(os.environ)

    def launch(i):
        with (FITS / f"shard{i}.log").open("a") as fh:
            return subprocess.call([sys.executable, __file__, "shard", str(i), str(N_WORKERS)], stdout=fh,
                                   stderr=subprocess.STDOUT, cwd=str(_here), env=env)
    FITS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with ThreadPoolExecutor(N_WORKERS) as pool:
        codes = list(pool.map(launch, range(N_WORKERS)))
    print("exit codes", codes, f"{(time.time() - t0) / 60:.1f} min", flush=True)


def load_fits() -> dict[tuple[int, str, int], dict]:
    out = {}
    for p in sorted(FITS.glob("shard*.json")):
        for x in json.loads(p.read_text()):
            out[(x["draw"], x["src"], x["k"])] = x
    return out


# --------------------------------------------------------------------------------------------- detection
def core_scores() -> dict[tuple[int, str, int], float]:
    """25 % core detection score per (draw, kind, k), train split (gain_core_field / gain_core_one_draw runs)."""
    out = {}
    for p in sorted(CORE_FIELD.glob("*.json")):
        recs = json.loads(p.read_text())
        for x in recs if isinstance(recs, list) else []:
            if x.get("split", "train") == "train" and "scores" in x:
                kind = x.get("kind") or x.get("variant")
                out[(int(x.get("draw", 0)), kind, int(x["k"]))] = float(x["scores"]["0.25"]["gain"])
    return out


def detection() -> dict:
    sc = core_scores()
    det = {}
    for d in DRAWS:
        clean_other = [sc[(o, "clean", k)] for o in DRAWS if o != d for k in range(49)]
        lim = float(np.quantile(clean_other, 0.99))
        det[d] = {"limit": lim, "n_limit_photos": len(clean_other)}
        for variant in DATASETS:
            src = source_of(d, variant)
            flags = sorted(k for k, s in src.items() if sc[(d, s, k)] > lim)
            truth = {k for k, s in src.items() if s != "clean"}
            det[d][variant] = {"flags": flags, "caught": len(set(flags) & truth), "blocked": len(truth),
                               "false_alarms": len(set(flags) - truth)}
    return det


# --------------------------------------------------------------------------------------------- specs + arms
def prep() -> None:
    import logging

    import torch

    import hr_draft_ba72 as hd
    from blocking_utils import blocker_rotation_facing_direction

    logging.disable(logging.INFO)
    fits = load_fits()
    need = set(jobs())
    if need - set(fits):
        raise SystemExit(f"{len(need - set(fits))} fits missing")
    det = detection()
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "detection.json").write_text(json.dumps(det, indent=1))
    r = hd.renderer()
    hel_pos = r.hg.positions[r.hel_idx, :3].detach().cpu()
    name_row = {n: j for j, n in enumerate(r.hg.names)}
    for d in DRAWS:
        for variant in DATASETS:
            src = source_of(d, variant)
            flags = set(det[d][variant]["flags"])
            specs = {a: {} for a in SPECS}
            rows_out = {a: [] for a in SPECS}
            for k, s in sorted(src.items()):
                f = fits[(d, s, k)]
                cal = json.loads((root(d) / variant / "dataset" / "train" / HID / f"{k:04d}" /
                                  "calibration_properties.json").read_text())
                assert _key(cal) == f["key"]
                los = torch.tensor(cal["focal_spot_enu"][:3], dtype=torch.float) - hel_pos
                choice = {"hG": f["chi2"] if (k in flags and f["chi2"]["beats_noblock"]) else None,
                          "hH": f["chi2"], "hS": f["score"],
                          "hT": f["score"] if (k in flags and f["score"]["beats_noblock"]) else None}
                for arm, c in choice.items():
                    if c is None or not c["best_tilts"]:
                        continue
                    specs[arm][f["key"]] = {str(name_row[n]): blocker_rotation_facing_direction(los, t).tolist()
                                            for n, t in c["best_tilts"].items()}
                    rows_out[arm].append({"index": k, "tilts": c["best_tilts"], "fit_pct": c["best_pct"],
                                          "true_pct": f["true_pct"], "true_tilts": f["true_tilts"]})
            dst = root(d) / f"{variant}cs"
            for arm, fname in SPECS.items():
                (dst / fname).write_text(json.dumps({"per_sample": specs[arm], "samples": rows_out[arm]}, indent=1))
                print(f"s{d} {variant}cs/{fname}: {len(specs[arm])} photos modelled", flush=True)
    # arm registry + Stage 1 of the as-is arms (linked, not recomputed)
    arms = {}
    for variant, (_, suf) in DATASETS.items():
        arms[f"hB{suf}"] = {"variant": f"{variant}cs", "label": LABELS["hB"], "per_photo_sun": True}
        for arm, fname in SPECS.items():
            arms[f"{arm}{suf}"] = {"variant": f"{variant}cs", "label": LABELS[arm], "spec": fname,
                                   "stage1_from": f"hB{suf}", "per_photo_sun": True}
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "arms.json").write_text(json.dumps(arms, indent=1))
    (OUT_ROOT / "training.json").write_text((V3 / "training.json").read_text())
    for d in DRAWS:
        for suf in ("50", "M"):
            link = OUT_ROOT / f"s{d}" / f"hB{suf}" / "stage1"
            link.parent.mkdir(parents=True, exist_ok=True)
            if not link.exists():
                link.symlink_to(V3 / f"s{d}" / f"hB{suf}" / "stage1")
    print(f"arms: {sorted(arms)}", flush=True)


def train() -> None:
    env = dict(os.environ, BLOCKMIX_OUT_TAG=OUT_TAG)
    jobs_ = [(f"{a}{suf}", d) for d in DRAWS for a in SPECS for suf in ("50", "M")]

    def run_arm(job):
        arm, d = job
        lp = OUT_ROOT / f"s{d}" / f"{arm}.log"
        if (OUT_ROOT / f"s{d}" / arm / "results.json").exists():
            return 0
        t0 = time.time()
        with lp.open("a") as fh:
            code = subprocess.call([sys.executable, str(_here / "blockmix_train.py"), "run", arm, str(d)],
                                   stdout=fh, stderr=subprocess.STDOUT, cwd=str(_here), env=env)
        print(f"{arm} s{d} exit {code} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        return code
    with ThreadPoolExecutor(N_WORKERS) as pool:
        codes = list(pool.map(run_arm, jobs_))
    print("failed:", [j for j, c in zip(jobs_, codes) if c] or "none", flush=True)


# --------------------------------------------------------------------------------------------- report
def report() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import stats as st

    def med(path):
        return float(np.median(json.loads(path.read_text())["methods"]["stage2"]["axis_hit_mrad"])) \
            if path.exists() else np.nan

    def med1(path):
        return float(np.median(json.loads(path.read_text())["methods"]["stage1"]["axis_hit_mrad"])) \
            if path.exists() else np.nan

    res = {}
    for d in DRAWS:
        for suf in ("50", "M"):
            res[("S1", suf, d)] = med1(V3 / f"s{d}" / f"hB{suf}" / "results.json")
            res[("hB", suf, d)] = med(V3 / f"s{d}" / f"hB{suf}" / "results.json")
            for a in SPECS:
                res[(a, suf, d)] = med(OUT_ROOT / f"s{d}" / f"{a}{suf}" / "results.json")
        res[("hA", "", d)] = med(V3 / f"s{d}" / "hA" / "results.json")
    det = json.loads((RESULTS / "detection.json").read_text())
    fits = load_fits()
    names = {"50": "p50 (50 % of train photos blocked, random tilts)",
             "M": "pmax90 (90 % of train photos blocked, maximum blocking)"}
    arms = [("S1", "Stage 1 only"), ("hB", "1. no blocking modelled"), ("hG", "2. core detection + core chi2 fit"),
            ("hH", "3. all photos, core chi2 fit"), ("hS", "4. all photos, core score fit"),
            ("hT", "5. core detection + core score fit")]
    L = ["# BA72 simulated: modelling blocking, four ways", "",
         "Median true-axis hit error over the 20 evaluation photos [mrad], per draw (draws 0-3). "
         "Split 50/20/20; only the train photos are blocked. Stage 1 is shared by all arms of a dataset. "
         f"Clean-data reference (no blocked photos at all): {np.nanmean([res[('hA', '', d)] for d in DRAWS]):.3f} mrad.", ""]
    for suf in ("50", "M"):
        L += [f"## {names[suf]}", "", "| Arm | " + " | ".join(f"draw {d}" for d in DRAWS) + " | mean | vs arm 1 (paired t, p) |",
              "|---|" + "---:|" * (len(DRAWS) + 2)]
        for a, lab in arms:
            v = [res[(a, suf, d)] for d in DRAWS]
            cmp = ""
            if a in SPECS:
                b = [res[("hB", suf, d)] for d in DRAWS]
                ok = [(x, y) for x, y in zip(v, b) if np.isfinite(x) and np.isfinite(y)]
                if len(ok) >= 3:
                    diff = np.array([x - y for x, y in ok])
                    cmp = f"{diff.mean():+.3f}, p {st.ttest_rel(*zip(*ok)).pvalue:.3f}"
            L.append(f"| {lab} | " + " | ".join(f"{x:.3f}" for x in v) + f" | {np.nanmean(v):.3f} | {cmp} |")
        L.append("")
        # detection + fit accuracy
        variant = "p50" if suf == "50" else "pmax90"
        c = sum(det[str(d)][variant]["caught"] for d in DRAWS)
        b = sum(det[str(d)][variant]["blocked"] for d in DRAWS)
        fa = sum(det[str(d)][variant]["false_alarms"] for d in DRAWS)
        L += [f"Detection (25 % core, limit = 99th percentile of the other draws' clean train photos): caught {c}/{b}, "
              f"false alarms {fa}/{49 * len(DRAWS) - b}.", ""]
        L += ["| Fit | blocked photos: abs error of blocked % (median) | tilt error per blocker (median) | "
              "unblocked photos: fitted blocked % (median, max) |", "|---|---:|---:|---:|"]
        for obj in OBJECTIVES:
            eb, et, ec = [], [], []
            for d in DRAWS:
                for k, s in source_of(d, variant).items():
                    f = fits[(d, s, k)]
                    if s == "clean":
                        ec.append(f[obj]["best_pct"])
                    else:
                        eb.append(abs(f[obj]["best_pct"] - f["true_pct"]))
                        et += [abs(f[obj]["best_tilts"][n] - t) for n, t in f["true_tilts"].items()
                               if n in f[obj]["best_tilts"]]
            L.append(f"| core {obj} | {np.median(eb):.2f} | {np.median(et):.2f} | "
                     f"{np.median(ec):.2f}, {np.max(ec):.2f} |" if ec else
                     f"| core {obj} | {np.median(eb):.2f} | {np.median(et):.2f} | none |")
        L.append("")
    (RESULTS / "RESULTS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    cols = ["#999999", "#D55E00", "#CC79A7", "#0072B2", "#009E73", "#E69F00"]
    for ax, suf in zip(axes, ("50", "M")):
        for i, ((a, lab), col) in enumerate(zip(arms, cols)):
            v = np.array([res[(a, suf, d)] for d in DRAWS])
            ax.scatter(np.full(len(v), i) + np.linspace(-.12, .12, len(v)), v, color=col, s=22, zorder=3)
            ax.hlines(np.nanmean(v), i - .25, i + .25, color=col, lw=2.5)
        ax.axhline(np.nanmean([res[("hA", "", d)] for d in DRAWS]), color="0.5", ls="--", lw=1)
        ax.set_xticks(range(len(arms)), ["Stage 1", "1. none", "2. detect\n+ chi2", "3. all\nchi2", "4. all\nscore", "5. detect\n+ score"])
        ax.set_title("p50: 50 % blocked, random tilts" if suf == "50" else "pmax90: 90 % blocked, maximum")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("true-axis hit error, median [mrad]")
    axes[0].text(-.45, np.nanmean([res[("hA", "", d)] for d in DRAWS]) + .006, "clean data", ha="left",
                 va="bottom", fontsize=8, color="0.4")
    fig.suptitle("BA72 simulated, 4 draws (dots), mean (bar)")
    fig.tight_layout()
    fig.savefig(RESULTS / "modelall.png", dpi=160)


def main() -> None:
    a = sys.argv[1]
    if a == "smoke":
        worker(0, 1, smoke=True)
    elif a == "shard":
        worker(int(sys.argv[2]), int(sys.argv[3]))
    elif a == "fit":
        fit_all()
    elif a == "identity":
        check_identity()
        print(len(jobs()), "unique photos")
    elif a == "prep":
        prep()
    elif a == "train":
        train()
    elif a == "report":
        report()
    else:
        raise SystemExit(f"unknown action {a}")


if __name__ == "__main__":
    main()
