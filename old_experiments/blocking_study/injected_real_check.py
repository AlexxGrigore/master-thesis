"""Real photos with a known blocking shadow: can a score find blocking on a real spot?

No real photo has a known blocked amount. Here each of BA72's real train photos that is blocked in the simulated p50
dataset gets that photo's simulated shadow: T = simulated blocked / simulated clean (same sun, smoothed, scaled to the
true blocked share), moved onto the real spot's centroid. photo * T keeps the real spot shape and has a known blocked
share. Same photo without the shadow is its pair. Stored as variant "real_injected", scored by the unchanged bm.score.

Scores compared on those labelled photos (limit = 99th percentile of the other heliostats' real unblocked photos,
each scored leave-one-heliostat-out, so nothing is tuned on BA72):
  paper     covariance, sun direction removed, z against the null renders
  skew      third moments of the photo minus the prediction, z against the null renders
  profile   paper score after correcting the prediction's flux profile with the real/predicted ratio per flux level
            learnt on the other heliostats
  pca<k>    residual photo - prediction in spot-scaled coordinates, what remains after removing the k main residual
            patterns of the other heliostats' real unblocked photos
  odd<k>    the same on the residual's point-asymmetric part only

Output: new_outputs/realdata_controls/core_edge/injected/ (RESULTS.md, injected_scores.png).

Usage
-----
    python injected_real_check.py make
    python injected_real_check.py report
    python injected_real_check.py own
    python injected_real_check.py subtract
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates, shift

ROOT = pathlib.Path(__file__).resolve().parents[3]
BASE = ROOT / "datasets" / "synthetic" / "ba72_hr_s0"
SMOOTH_PX, FLOOR = 3.0, 0.01
RAW = ROOT / "new_outputs" / "realdata_controls" / "core_edge" / "raw"
OUT = RAW.parent / "injected"
CONTROLS = ("AA49", "AE32", "AO32", "BA28", "BE35", "BE25")
FAR = {"BA28", "BE35", "BE25"}
FOLDER = {"train": "train", "validation": "test", "test": "val"}
PROFILE_EDGES = (0.01, 0.03, 0.1, 0.2, 0.35, 0.5, 0.7, 0.85)
GRID, GRID_SIGMAS = 41, 3.0
PCA_K = (3, 10, 30)
OWN_K = (3, 5)
OWN_PCA = (2, 4, 8)


def load(variant: str, k: int) -> np.ndarray:
    return np.asarray(Image.open(BASE / variant / "dataset" / "train" / "BA72" / f"{k:04d}" / "flux_image.png"), dtype=float)


def centroid(f: np.ndarray) -> np.ndarray:
    rows, cols = np.indices(f.shape)
    return np.array([(rows * f).sum(), (cols * f).sum()]) / f.sum()


def shadow(k: int, pct: float, real: np.ndarray) -> np.ndarray:
    """Transmission of the simulated shadow, on the real spot's position."""
    clean, blocked = gaussian_filter(load("clean", k), SMOOTH_PX), gaussian_filter(load("p50", k), SMOOTH_PX)
    blocked = blocked * (1 - pct / 100) * clean.sum() / blocked.sum()  # images are scaled to their own peak
    eps = FLOOR * clean.max()
    t = np.clip((blocked + eps) / (clean + eps), 0, 1)
    return shift(t, centroid(real) - centroid(clean), order=1, mode="nearest")


def make() -> None:
    truth = json.loads((BASE / "p50" / "truth_train.json").read_text())
    out = BASE / "real_injected"
    log = []
    for t in truth:
        k = t["train_index"]
        src = BASE / "real_photos" / "dataset" / "train" / "BA72" / f"{k:04d}"
        dst = out / "dataset" / "train" / "BA72" / f"{k:04d}"
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "calibration_properties.json").write_text((src / "calibration_properties.json").read_text())
        real = load("real_photos", k)
        f, got = real, 0.0
        if t["blocked"]:
            f = real * shadow(k, t["blocked_pct"], real)
            got = 100 * (1 - f.sum() / real.sum())
        Image.fromarray((f / f.max() * 255).clip(0, 255).astype(np.uint8), mode="L").save(dst / "flux_image.png")
        log.append({"k": k, "blocked": t["blocked"], "true_pct": t["blocked_pct"], "removed_from_real_pct": got})
    (out / "injected.json").write_text(json.dumps(log, indent=1))
    b = [x for x in log if x["blocked"]]
    print("injected", len(b), "true vs removed", [(round(x["true_pct"], 1), round(x["removed_from_real_pct"], 1)) for x in b])


def load_group(hid: str, variant: str, split: str, keep: np.ndarray | None) -> list[dict]:
    a = dict(np.load(RAW / f"{hid}_{variant}_{split}.npz"))
    tg = "ba72_hr" if hid == "BA72" else f"{hid.lower()}_real"
    photos = sorted((ROOT / "datasets" / "synthetic" / f"{tg}_s0" / variant / "dataset" / split / hid).iterdir())
    plates = json.loads((RAW.parent / "plate_sizes.json").read_text())
    n, w = a["gt"].shape[:2]
    cols, rows = np.meshgrid(np.arange(w), np.arange(w))
    out = []
    for i in range(n):
        if keep is not None and not keep[i]:
            continue
        pw, ph = plates[str(json.loads((photos[i] / "calibration_properties.json").read_text())["target_area_index"])]
        x, y = (cols / (w - 1) - 0.5) * pw, (rows / (w - 1) - 0.5) * ph
        out.append({"hid": hid, "k": i, "x": x, "y": y, "paper": float(a["z"][i]), "gt": a["gt"][i].astype(float),
                    "pred": a["pred"][i].astype(float), "null": a["null"][i].astype(float),
                    "lo": a["lo"][i].astype(float), "hi": a["hi"][i].astype(float), "size": (pw, ph)})
    return out


def moments(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w = img / img.sum() if img.sum() > 0 else img * np.nan
    m = np.array([(w * x).sum(), (w * y).sum()])
    dx, dy = x - m[0], y - m[1]
    c = np.array([(w * dx * dx).sum(), (w * dy * dy).sum(), np.sqrt(2) * (w * dx * dy).sum()])
    sx, sy = np.sqrt(c[0]), np.sqrt(c[1])
    third = np.array([(w * dx ** 3).sum() / sx ** 3, (w * dx ** 2 * dy).sum() / (sx ** 2 * sy),
                      (w * dx * dy ** 2).sum() / (sx * sy ** 2), (w * dy ** 3).sum() / sy ** 3])
    return m, c, third


def z_of(v0: float, null: list[float]) -> float:
    return float((v0 - np.nanmean(null)) / max(np.nanstd(null), 1e-12))  # a null render can miss the plate


def skew_score(p: dict) -> float:
    t = moments(p["pred"], p["x"], p["y"])[2]
    return z_of(np.linalg.norm(moments(p["gt"], p["x"], p["y"])[2] - t),
                [np.linalg.norm(moments(n, p["x"], p["y"])[2] - t) for n in p["null"]])


def level_bins(pred: np.ndarray) -> np.ndarray:
    lev = gaussian_filter(pred, 2.0)
    return np.digitize(lev / lev.max(), PROFILE_EDGES)


def profile_ratio(p: dict) -> np.ndarray:
    b = level_bins(p["pred"])
    return np.array([p["gt"][b == i].sum() / max(p["pred"][b == i].sum(), 1e-30) for i in range(len(PROFILE_EDGES) + 1)])


def profile_score(p: dict, g: np.ndarray) -> float:
    x, y = p["x"], p["y"]
    gain = g[level_bins(p["pred"])]
    pc = moments(p["pred"] * gain, x, y)[1]
    sd = moments(p["hi"] * gain, x, y)[1] - moments(p["lo"] * gain, x, y)[1]
    sd /= np.linalg.norm(sd)

    def f(img: np.ndarray) -> float:
        v = moments(img, x, y)[1] - pc
        return float(np.linalg.norm(v - (v @ sd) * sd) / np.linalg.norm(pc))

    return z_of(f(p["gt"]), [f(n * gain) for n in p["null"]])


def residual(p: dict) -> np.ndarray:
    """Photo minus prediction on a grid scaled by the prediction's spot size, each centred on its own centroid."""
    x, y, (pw, ph) = p["x"], p["y"], p["size"]
    n = p["gt"].shape[0]
    m_p, c, _ = moments(p["pred"], x, y)
    m_g = moments(p["gt"], x, y)[0]
    L = np.linalg.cholesky(np.array([[c[0], c[2] / np.sqrt(2)], [c[2] / np.sqrt(2), c[1]]]))
    u = np.linspace(-GRID_SIGMAS, GRID_SIGMAS, GRID)
    uu, vv = np.meshgrid(u, u)
    d = L @ np.stack([uu.ravel(), vv.ravel()])

    def sample(img: np.ndarray, m: np.ndarray) -> np.ndarray:
        col = ((d[0] + m[0]) / pw + 0.5) * (n - 1)
        row = ((d[1] + m[1]) / ph + 0.5) * (n - 1)
        return map_coordinates(gaussian_filter(img, 1.0), [row, col], order=1).reshape(GRID, GRID)

    peak = sample(p["pred"], m_p).max()
    return ((sample(p["gt"], m_g) - sample(p["pred"], m_p)) / peak).ravel()


def odd_part(r: np.ndarray) -> np.ndarray:
    im = r.reshape(GRID, GRID)
    return ((im - im[::-1, ::-1]) / 2).ravel()


def after_pca(train: np.ndarray, test: np.ndarray, k: int) -> np.ndarray:
    mean = train.mean(0)
    basis = np.linalg.svd(train - mean, full_matrices=False)[2][:k]
    t = test - mean
    return np.linalg.norm(t - t @ basis.T @ basis, axis=1)


def own_scores(g: list[dict], key: str) -> dict[str, np.ndarray]:
    """Each photo against the SAME heliostat's other photos: nearest suns, or the heliostat's own residual patterns."""
    R = np.array([p[key] for p in g])
    sun = np.array([p["sun"] for p in g])
    out = {}
    n = len(g)
    for K in OWN_K:
        v = np.zeros(n)
        for i in range(n):
            ang = np.arccos(np.clip(sun[i] @ sun.T, -1, 1))
            ang[i] = np.inf
            v[i] = np.linalg.norm(R[i] - np.median(R[np.argsort(ang)[:K]], 0))
        out[f"sun{K}_{key}"] = v
    for k in OWN_PCA:
        v = np.zeros(n)
        for i in range(n):
            m = np.arange(n) != i
            v[i] = after_pca(R[m], R[[i]], min(k, m.sum() - 2))[0]
        out[f"own{k}_{key}"] = v
    return out


def robust(v: np.ndarray) -> np.ndarray:
    return (v - np.median(v)) / (1.4826 * np.median(np.abs(v - np.median(v))))


def own() -> None:
    """Own-heliostat scores. Half of BA72's 49 photos carry a shadow, so the reference itself contains blocking."""
    from scipy import stats as st

    log = json.loads((BASE / "real_injected" / "injected.json").read_text())
    blocked = np.array([x["blocked"] for x in log])
    pct = np.array([x["true_pct"] for x in log])
    inj = load_group("BA72", "real_injected", "train", None)
    base = load_group("BA72", "real_photos", "train", None)[:len(log)]
    groups = {"inj": inj, "base": base}
    for h in CONTROLS:
        c = json.loads((ROOT / "new_outputs" / "realdata_controls" / f"{h}.json").read_text())
        g = []
        for f in ("train", "test", "val"):
            keep = None
            if h in FAR:
                keep = np.array([x["max_possible_pct"] < 4 for x in c if FOLDER[x["split"]] == f])
            g += load_group(h, "real_photos", f, keep)
        groups[h] = g
    for name, g in groups.items():
        hid = g[0]["hid"]
        tg = "ba72_hr" if hid == "BA72" else f"{hid.lower()}_real"
        for p in g:
            p["R"], p["sun"] = residual(p), None
            p["O"] = odd_part(p["R"])
        sun = sun_directions(tg, hid, "real_injected" if name == "inj" else "real_photos", name, g)
        for p, v in zip(g, sun):
            p["sun"] = v
    L = ["# Each photo against its own heliostat's other photos", "",
         "Score = robust z within the heliostat (median, MAD), each photo left out of its own reference. Limit = 99th "
         "percentile over the 6 control heliostats' photos. BA72 population: 49 real photos, 24 with a shadow.", "",
         "| score | limit | caught | caught >= 20 % | false alarms, unshadowed in same set | false alarms, no shadow at all | "
         "paired rise | AUC | AUC >= 20 % | rho(score, blocked %) |", "|---|---|---|---|---|---|---|---|---|---|"]
    keys = list(own_scores(groups["inj"][:8], "R")) + list(own_scores(groups["inj"][:8], "O"))
    res = {n: {**own_scores(g, "R"), **own_scores(g, "O")} for n, g in groups.items()}
    heavy = pct >= 20
    for s in keys:
        ctrl = np.concatenate([robust(res[h][s]) for h in CONTROLS])
        lim = float(np.quantile(ctrl, 0.99))
        a = robust(res["inj"][s])
        b = robust(res["base"][s])
        pos, neg = a[blocked], a[~blocked]
        auc = float(st.mannwhitneyu(pos, neg).statistic / (len(pos) * len(neg)))
        auch = float(st.mannwhitneyu(a[blocked & heavy], neg).statistic / ((blocked & heavy).sum() * len(neg)))
        rise = float((res["inj"][s][blocked] > res["base"][s][blocked]).mean())
        L.append(f"| {s} | {lim:.2f} | {100 * (pos > lim).mean():.0f} % | {100 * (a[blocked & heavy] > lim).mean():.0f} % | "
                 f"{100 * (neg > lim).mean():.0f} % | {100 * (b > lim).mean():.0f} % | {100 * rise:.0f} % | {auc:.2f} | "
                 f"{auch:.2f} | {st.spearmanr(pct[blocked], pos)[0]:+.2f} |")
    (OUT / "RESULTS_own.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    np.savez(OUT / "own_scores.npz", blocked=blocked, pct=pct, **{f"{n}__{s}": v for n, d in res.items() for s, v in d.items()})


def pixel_pattern(p: dict, pattern: np.ndarray) -> np.ndarray:
    """A residual pattern on the spot-scaled grid, back on this photo's pixels and flux scale."""
    x, y, c = p["x"], p["y"], moments(p["pred"], p["x"], p["y"])
    m_p, cov = c[0], c[1]
    L = np.linalg.cholesky(np.array([[cov[0], cov[2] / np.sqrt(2)], [cov[2] / np.sqrt(2), cov[1]]]))
    m_g = moments(p["gt"], x, y)[0]
    d = np.linalg.solve(L, np.stack([(x - m_g[0]).ravel(), (y - m_g[1]).ravel()]))
    pos = (d + GRID_SIGMAS) / (2 * GRID_SIGMAS) * (GRID - 1)
    out = map_coordinates(pattern.reshape(GRID, GRID), [pos[1], pos[0]], order=1, cval=0.0).reshape(x.shape)
    u = np.linspace(-GRID_SIGMAS, GRID_SIGMAS, GRID)
    uu, vv = np.meshgrid(u, u)
    g = L @ np.stack([uu.ravel(), vv.ravel()])
    n, (pw, ph) = p["gt"].shape[0], p["size"]
    col, row = ((g[0] + m_p[0]) / pw + 0.5) * (n - 1), ((g[1] + m_p[1]) / ph + 0.5) * (n - 1)
    return out * map_coordinates(gaussian_filter(p["pred"], 1.0), [row, col], order=1).max()


def corrected_score(p: dict, pattern: np.ndarray | None) -> float:
    """The paper's score after subtracting the real-minus-simulated pattern from the photo."""
    x, y = p["x"], p["y"]
    gt = p["gt"] if pattern is None else np.clip(p["gt"] - pixel_pattern(p, pattern), 0, None)
    pc = moments(p["pred"], x, y)[1]
    sd = moments(p["hi"], x, y)[1] - moments(p["lo"], x, y)[1]
    sd /= np.linalg.norm(sd)

    def f(img: np.ndarray) -> float:
        v = moments(img, x, y)[1] - pc
        return float(np.linalg.norm(v - (v @ sd) * sd) / np.linalg.norm(pc))

    return z_of(f(gt), [f(n) for n in p["null"]])


def subtract() -> None:
    """Subtract the real-minus-simulated pattern measured on unblocked photos, then run the paper's score."""
    from scipy import stats as st

    log = json.loads((BASE / "real_injected" / "injected.json").read_text())
    blocked = np.array([x["blocked"] for x in log])
    pct = np.array([x["true_pct"] for x in log])
    groups = {"inj": load_group("BA72", "real_injected", "train", None),
              "base": load_group("BA72", "real_photos", "train", None)[:len(log)]}
    for h in CONTROLS:
        c = json.loads((ROOT / "new_outputs" / "realdata_controls" / f"{h}.json").read_text())
        g = []
        for f in ("train", "test", "val"):
            keep = None
            if h in FAR:
                keep = np.array([x["max_possible_pct"] < 4 for x in c if FOLDER[x["split"]] == f])
            g += load_group(h, "real_photos", f, keep)
        groups[h] = g
    for name, g in groups.items():
        hid = g[0]["hid"]
        tg = "ba72_hr" if hid == "BA72" else f"{hid.lower()}_real"
        sun = sun_directions(tg, hid, "real_injected" if name == "inj" else "real_photos", name, g)
        for p, v in zip(g, sun):
            p["R"], p["sun"] = residual(p), v
    p0 = groups["base"][0]  # the mapping must undo itself: subtracting a photo's own residual leaves the prediction
    print("own residual removed: score", round(corrected_score(p0, None), 1), "->", round(corrected_score(p0, p0["R"]), 1))
    ctrl_R = {h: np.array([p["R"] for p in groups[h]]) for h in CONTROLS}

    def run(name: str, kind: str) -> np.ndarray:
        g = groups[name]
        own = np.array([p["R"] for p in g])
        sun = np.array([p["sun"] for p in g])
        v = np.zeros(len(g))
        hid = g[0]["hid"]
        others = np.concatenate([r for h, r in ctrl_R.items() if h != hid])
        for i, p in enumerate(g):
            if kind == "none":
                pat = None
            elif kind == "field":
                pat = others.mean(0)
            else:
                m = np.arange(len(g)) != i
                if kind == "own":
                    pat = np.median(own[m], 0)
                else:
                    ang = np.arccos(np.clip(sun[i] @ sun.T, -1, 1))
                    ang[i] = np.inf
                    pat = np.median(own[np.argsort(ang)[:5]], 0)
            v[i] = corrected_score(p, pat)
        return v

    label = {"none": "nothing subtracted", "field": "mean pattern of the other heliostats",
             "own": "this heliostat's own median pattern", "sun": "own median pattern, 5 nearest suns"}
    L = ["# Subtracting the real-minus-simulated pattern from the photo, then the paper's score", "",
         "Real minus simulated is measured on photos in spot-scaled coordinates, subtracted from each photo (never using "
         "the photo itself), then scored by the unchanged covariance score. BA72: 49 real photos, 24 with a simulated "
         "shadow of 8-35 % blocked. Paper's limit 3.95. Simulated reference: clean 0.9, blocked 49.", "",
         "| subtracted | real unblocked median | spread within a heliostat | real unblocked over 3.95 | BA72 no shadow median | "
         "BA72 shadow median | shadowed photo rises | AUC shadow vs no shadow | AUC >= 20 % |",
         "|---|---|---|---|---|---|---|---|---|"]
    all_res = {}
    for kind in label:
        res = {n: run(n, kind) for n in groups}
        all_res[kind] = res
        ctrl = np.concatenate([res[h] for h in CONTROLS])
        sd = float(np.mean([res[h].std() for h in CONTROLS]))
        a, b = res["inj"], res["base"]
        pos, neg = a[blocked], a[~blocked]
        heavy = blocked & (pct >= 20)
        auc = float(st.mannwhitneyu(pos, neg).statistic / (len(pos) * len(neg)))
        auch = float(st.mannwhitneyu(a[heavy], neg).statistic / (heavy.sum() * len(neg)))
        L.append(f"| {label[kind]} | {np.median(ctrl):.1f} | {sd:.1f} | {100 * (ctrl > 3.95).mean():.0f} % | {np.median(b):.1f} | "
                 f"{np.median(pos):.1f} | {100 * (a[blocked] > b[blocked]).mean():.0f} % | {auc:.2f} | {auch:.2f} |")
    (OUT / "RESULTS_subtract.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    np.savez(OUT / "subtract_scores.npz", blocked=blocked, pct=pct,
             **{f"{k}__{n}": v for k, r in all_res.items() for n, v in r.items()})


def sun_directions(tg: str, hid: str, variant: str, name: str, g: list[dict]) -> np.ndarray:
    root = ROOT / "datasets" / "synthetic" / f"{tg}_s0" / variant / "dataset"
    by_key = {}
    for f in ("train", "test", "val"):
        d = root / f / hid
        if d.exists():
            by_key[f] = sorted(d.iterdir())
    if name in ("inj", "base"):
        return np.array([json.loads((by_key["train"][p["k"]] / "calibration_properties.json").read_text())
                         ["incident_ray_direction"][:3] for p in g])
    out, f_order, last, fi = [], ["train", "test", "val"], -1, 0  # load_group's order: train, test, val, k rising
    for p in g:
        if p["k"] <= last:
            fi += 1
        last = p["k"]
        out.append(json.loads((by_key[f_order[fi]][p["k"]] / "calibration_properties.json").read_text())
                   ["incident_ray_direction"][:3])
    return np.array(out)


def report() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import stats as st

    OUT.mkdir(parents=True, exist_ok=True)
    control = []
    for h in CONTROLS:
        c = json.loads((ROOT / "new_outputs" / "realdata_controls" / f"{h}.json").read_text())
        for f in ("train", "test", "val"):
            keep = None
            if h in FAR:
                keep = np.array([x["max_possible_pct"] < 4 for x in c if FOLDER[x["split"]] == f])
            control += load_group(h, "real_photos", f, keep)
    log = json.loads((BASE / "real_injected" / "injected.json").read_text())
    blocked = np.array([x["blocked"] for x in log])
    pct = np.array([x["true_pct"] for x in log])[blocked]
    base = load_group("BA72", "real_photos", "train", None)[:len(log)]
    inj = load_group("BA72", "real_injected", "train", None)
    sim_clean = load_group("BA72", "clean", "train", None)
    sim_block = [p for p, b in zip(load_group("BA72", "p50", "train", None), blocked) if b]
    sets = {"control": control, "base": base, "inj": inj, "sim_clean": sim_clean, "sim_block": sim_block}
    for g in sets.values():
        for p in g:
            p["R"] = residual(p)
            p["O"] = odd_part(p["R"])
            p["ratio"] = profile_ratio(p)
    hids = np.array([p["hid"] for p in control])
    ratios = np.array([p["ratio"] for p in control])
    res = {n: {} for n in sets}
    for n, g in sets.items():
        res[n]["paper"] = np.array([p["paper"] for p in g])
        res[n]["skew"] = np.array([skew_score(p) for p in g])
        if n == "control":
            res[n]["profile"] = np.array([profile_score(p, np.median(ratios[hids != p["hid"]], 0)) for p in g])
        else:
            g_all = np.median(ratios, 0)
            res[n]["profile"] = np.array([profile_score(p, g_all) for p in g])
    for key, name in (("R", "pca"), ("O", "odd")):
        C = np.array([p[key] for p in control])
        for k in PCA_K:
            v = np.zeros(len(control))
            for h in np.unique(hids):
                v[hids == h] = after_pca(C[hids != h], C[hids == h], k)
            res["control"][f"{name}{k}"] = v
            for n, g in sets.items():
                if n != "control":
                    res[n][f"{name}{k}"] = after_pca(C, np.array([p[key] for p in g]), k)
    L = ["# Real photos with a known shadow: which score finds it?", "",
         f"{int(blocked.sum())} of BA72's {len(log)} real train photos carry a simulated shadow of "
         f"{pct.min():.0f}-{pct.max():.0f} % blocked. Limit = 99th percentile of {len(control)} real unblocked photos of "
         "6 other heliostats, leave-one-heliostat-out. Paired rise = share of shadowed photos scoring above the same "
         "photo without the shadow. AUC = shadowed vs all BA72 photos without a shadow.", "",
         "| score | limit | control median | BA72 no shadow median | BA72 shadow median | caught | caught >= 20 % | "
         "BA72 no shadow flagged | paired rise | AUC | AUC >= 20 % | sim AUC |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    heavy = pct >= 20
    rows = {}
    for s in res["control"]:
        lim = float(np.quantile(res["control"][s], 0.99))
        a0, a1 = res["base"][s], res["inj"][s][blocked]
        auc = float(st.mannwhitneyu(a1, a0).statistic / (len(a1) * len(a0)))
        auch = float(st.mannwhitneyu(a1[heavy], a0).statistic / (heavy.sum() * len(a0)))
        sim = float(st.mannwhitneyu(res["sim_block"][s], res["sim_clean"][s]).statistic
                    / (len(res["sim_block"][s]) * len(res["sim_clean"][s])))
        rows[s] = dict(auc=auc, auch=auch)
        L.append(f"| {s} | {lim:.3g} | {np.median(res['control'][s]):.3g} | {np.median(a0):.3g} | {np.median(a1):.3g} | "
                 f"{100 * (a1 > lim).mean():.0f} % | {100 * (a1[heavy] > lim).mean():.0f} % | {100 * (a0 > lim).mean():.0f} % | "
                 f"{100 * (a1 > a0[blocked]).mean():.0f} % | {auc:.2f} | {auch:.2f} | {sim:.2f} |")
    (OUT / "RESULTS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    np.savez(OUT / "scores.npz", blocked=blocked, pct=pct,
             **{f"{n}__{s}": v for n, d in res.items() for s, v in d.items()})
    print("ok")


if __name__ == "__main__":
    {"make": make, "report": report, "own": own, "subtract": subtract}[sys.argv[1]]()
