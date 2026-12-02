"""Real photos: where in the spot does the detector score's mismatch sit, the core or the edge?

Runs the unchanged bm.score (same seeds, so it must reproduce the saved scores) and captures the images it compares:
the photo, the prediction, the null renders and the sun-size curve ends. Then, in bands of the prediction's relative
flux level (core >= 50 %, shoulder 10-50 %, edge 1-10 %, background < 1 %):
  - flux share of the photo and of the prediction,
  - each band's additive share of the covariance mismatch, with the sun-size direction removed,
  - the same score when only pixels above a level are kept (t = 0 must equal the saved score).
Simulated clean and 50 % blocked BA72 photos are the reference: a useful cut brings real unblocked photos towards
simulated clean while blocked photos stay separated.

Output: new_outputs/realdata_controls/core_edge/ (raw/*.npz, RESULTS.md, core_edge.png).

Usage
-----
    python core_edge_check.py run              # all jobs, 3 in parallel
    python core_edge_check.py report
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

_here = pathlib.Path(__file__).resolve().parent
ROOT = _here.parents[2]
OUT = ROOT / "new_outputs" / "realdata_controls" / "core_edge"
RAW = OUT / "raw"
JOBS = [("BA72", "real_photos", "train,test,val"), ("AA49", "real_photos", "train,test,val"),
        ("AE32", "real_photos", "train,test,val"), ("AO32", "real_photos", "train,test,val"),
        ("BA28", "real_photos", "train,test,val"), ("BE35", "real_photos", "train,test,val"),
        ("BE25", "real_photos", "train,test,val"), ("BA72", "clean", "train"), ("BA72", "p50", "train")]
FAR = {"BA28", "BE35", "BE25"}
CLEAN_PCT = 4.0
SPLIT_FOLDER = {"train": "train", "validation": "test", "test": "val"}
LEVELS = (0.5, 0.1, 0.01, 0.0)  # band lower limits, also the cuts of the kept-pixels score
BANDS = ("core", "shoulder", "edge", "background")
SMOOTH_PX = 2.0


def tag(hid: str) -> str:
    return "ba72_hr" if hid == "BA72" else f"{hid.lower()}_real"


def capture(hid: str, variant: str, splits: list[str]) -> None:
    """Run bm.score per split and store the images it compares."""
    import logging

    sys.path.insert(0, str(_here))
    import hr_draft_ba72 as hd
    bm = hd.bm
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    for noisy in ("artist", "PIL", "matplotlib", "gen_study"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    r = hd.renderer()
    kin_file, suffix = os.environ.get("CORE_EDGE_KINEMATICS"), ""
    if kin_file:  # score with a fitted calibration instead of the nominal kinematics
        import tempfile

        import torch
        from heliostat_context import load_stage1_kinematics
        ck = torch.load(kin_file, map_location=r.device)
        if ck["translation"].shape[0] > 1:  # saved for a trimmed group: the fitted row is the only one with a rotation
            row = int(ck["rotation"].norm(dim=-1).argmax())
            ck = {k: (v[row:row + 1] if hasattr(v, "shape") else v) for k, v in ck.items()}
        with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
            torch.save(ck, tmp.name)
            load_stage1_kinematics(r.hg.kinematics, pathlib.Path(tmp.name), r.device)
        suffix = "_cal"
    RAW.mkdir(parents=True, exist_ok=True)
    orig_desc, orig_feat, orig_sun = bm.ShapeDescriptor, bm.features, r.set_sunshape
    state = {"all": [], "marks": {}, "calls": []}
    rows: list[dict] = []

    def desc(f, w, h):
        d = orig_desc(f, w, h)
        d.size_m = (w, h)
        state["all"].append(d)
        return d

    def sunshape(s):
        orig_sun(s)
        state["marks"][float(s)] = len(state["all"])

    def feats(d, pred, dist):
        state["calls"].append((d, pred))
        if len(state["calls"]) == bm.N_NULL + 1:
            c = state["calls"]
            at = [state["all"][state["marks"][s] + bm.DET_PRED_SEEDS] for s in (bm.DET_CURVE_SUNS[0], bm.DET_CURVE_SUNS[-1])]
            rows.append({"gt": c[0][0].img, "pred": pred.img, "null": np.stack([x[0].img for x in c[1:]]),
                         "lo": at[0].img, "hi": at[1].img, "size": c[0][0].size_m})
            state.update(all=[], marks={}, calls=[])
        return orig_feat(d, pred, dist)

    bm.ShapeDescriptor, bm.features, r.set_sunshape = desc, feats, sunshape
    for split in splits:
        rows.clear()
        name = f"_core_edge_{split}.json"
        recs = bm.score(0, variant, r, out_name=name, split_name=split)
        (bm.root(0) / variant / name).unlink()
        np.savez_compressed(RAW / f"{hid}_{variant}_{split}{suffix}.npz",
                            **{k: np.stack([x[k] for x in rows]).astype(np.float32) for k in ("gt", "pred", "null", "lo", "hi")},
                            size=np.array(rows[0]["size"]), z=np.array([x["z"]["covariance_sun_proj"] for x in recs]),
                            sun=np.array([x["sun_fit_mrad"] for x in recs]))


def run_all() -> None:
    def launch(job: tuple[str, str, str]) -> int:
        hid, variant, splits = job
        env = {**os.environ, "BLOCKMIX_HID": hid, "BLOCKMIX_TAG": tag(hid), "BLOCKMIX_SCREEN": "1" if hid != "BA72" else ""}
        with open(OUT / f"{hid}_{variant}.log", "w") as fh:
            return subprocess.call([sys.executable, __file__, "one", hid, variant, splits], stdout=fh,
                                   stderr=subprocess.STDOUT, cwd=str(_here), env=env)

    OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(3) as pool:
        print(dict(zip([f"{j[0]} {j[1]}" for j in JOBS], pool.map(launch, JOBS))))


def run_calibrated() -> None:
    """Same capture with each heliostat's fitted real-data calibration; BA72 needs train only (shadowed pairs)."""
    runs = ROOT / "outputs" / "new_mapping_function"
    study = runs / "kr_realdata_loss_study"
    ckpt = {"BA72": study / "BA72" / "stage2_R1_focal_spot" / "stage2_checkpoint.pt",
            "BE25": study / "BE25" / "stage2_R1_focal_spot" / "stage2_checkpoint.pt",
            "AA49": runs / "robust_loss_sweep" / "soft_l1_d1.5" / "AA49" / "stage1_checkpoint.pt",
            **{h: runs / "realdata_v3" / h / "stage2_checkpoint.pt" for h in ("AE32", "AO32", "BA28", "BE35")}}
    jobs = [("BA72", "real_photos", "train"), ("BA72", "real_injected", "train"),
            *[(h, "real_photos", "train,test,val") for h in ("AA49", "AE32", "AO32", "BA28", "BE35", "BE25")]]

    def launch(job: tuple[str, str, str]) -> int:
        hid, variant, splits = job
        env = {**os.environ, "BLOCKMIX_HID": hid, "BLOCKMIX_TAG": tag(hid), "BLOCKMIX_SCREEN": "1" if hid != "BA72" else "",
               "CORE_EDGE_KINEMATICS": str(ckpt[hid])}
        with open(OUT / f"{hid}_{variant}_cal.log", "w") as fh:
            return subprocess.call([sys.executable, __file__, "one", hid, variant, splits], stdout=fh,
                                   stderr=subprocess.STDOUT, cwd=str(_here), env=env)

    missing = [str(p) for p in ckpt.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(missing)
    jobs = [j for j in jobs if not (RAW / f"{j[0]}_{j[1]}_train_cal.npz").exists()]
    with ThreadPoolExecutor(3) as pool:
        print(dict(zip([f"{j[0]} {j[1]}" for j in jobs], pool.map(launch, jobs))))


def _mom(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit-sum weights' centroid and covariance vector (bm._vec convention)."""
    w = img / max(img.sum(), 1e-30)
    mx, my = (w * x).sum(), (w * y).sum()
    dx, dy = x - mx, y - my
    return np.array([(w * dx * dx).sum(), (w * dy * dy).sum(), np.sqrt(2.0) * (w * dx * dy).sum()]), np.array([mx, my])


def score_kept(a: dict, i: int, t: float, x: np.ndarray, y: np.ndarray, lev: np.ndarray) -> float:
    """The covariance score with the sun direction removed, on pixels whose prediction level is >= t."""
    m = lev >= t if t > 0 else np.ones_like(lev, bool)
    pc, _ = _mom(a["pred"][i] * m, x, y)
    sd = _mom(a["hi"][i] * m, x, y)[0] - _mom(a["lo"][i] * m, x, y)[0]
    sd /= np.linalg.norm(sd)

    def f(img: np.ndarray) -> float:
        v = _mom(img * m, x, y)[0] - pc
        return float(np.linalg.norm(v - (v @ sd) * sd) / np.linalg.norm(pc))

    null = [f(n) for n in a["null"][i]]
    return (f(a["gt"][i]) - np.mean(null)) / max(np.std(null), 1e-12)


def analyse(hid: str, variant: str, split: str, keep: np.ndarray | None = None) -> list[dict]:
    from scipy.ndimage import gaussian_filter

    a = dict(np.load(RAW / f"{hid}_{variant}_{split}.npz"))
    h, w = a["gt"].shape[1:]
    cols, rows = np.meshgrid(np.arange(w), np.arange(h))
    plates = json.loads((OUT / "plate_sizes.json").read_text())
    photos = sorted((ROOT / "datasets" / "synthetic" / f"{tag(hid)}_s0" / variant / "dataset" / split / hid).iterdir())
    out = []
    for i in range(len(a["gt"])):
        if keep is not None and not keep[i]:
            continue
        cal = json.loads((photos[i] / "calibration_properties.json").read_text())
        width, height = plates[str(cal["target_area_index"])]  # the plate differs per photo
        x, y = (cols / (w - 1) - 0.5) * width, (rows / (h - 1) - 0.5) * height
        gt, pred = a["gt"][i].astype(float), a["pred"][i].astype(float)
        s = gaussian_filter(pred, SMOOTH_PX)
        lev = s / s.max()
        edges = (np.inf, *LEVELS)
        masks = [(lev >= edges[j + 1]) & (lev < edges[j]) for j in range(4)]
        vg, mg = _mom(gt, x, y)
        vp, mp = _mom(pred, x, y)
        sd = _mom(a["hi"][i].astype(float), x, y)[0] - _mom(a["lo"][i].astype(float), x, y)[0]
        sd /= np.linalg.norm(sd)
        total = vg - vp
        total = total - (total @ sd) * sd
        share = []
        for m in masks:  # each pixel's own term, so the bands add up to the total exactly
            def part(img, mu):
                dx, dy = x - mu[0], y - mu[1]
                c = img * m / img.sum()
                return np.array([(c * dx * dx).sum(), (c * dy * dy).sum(), np.sqrt(2.0) * (c * dx * dy).sum()])
            v = part(gt, mg) - part(pred, mp)
            v = v - (v @ sd) * sd
            share.append(float(v @ total / (total @ total)))
        out.append({"hid": hid, "variant": variant, "saved_z": float(a["z"][i]), "sun": float(a["sun"][i]),
                    "flux_gt": [float(gt[m].sum() / gt.sum()) for m in masks],
                    "flux_pred": [float(pred[m].sum() / pred.sum()) for m in masks],
                    "share": share, "mismatch": float(np.linalg.norm(total) / np.linalg.norm(vp)),
                    "z": {str(t): float(score_kept(a, i, t, x, y, lev)) for t in LEVELS},
                    "bg_pedestal": float(np.median(gt[masks[3]]) / gt.max())})
    return out


def plate_sizes() -> None:
    """Plate width and height per target index (the tower is the same in every scenario)."""
    sys.path.insert(0, str(_here))
    import hr_draft_ba72 as hd
    from blocking_detection_flux_ladder import target_plate_dimensions
    sc = hd.renderer().scenario
    sizes = {}
    for name, t in sc.solar_tower.target_name_to_index.items():
        if name != "receiver":  # calibration photos are on the planar plates only
            sizes[str(t)] = [float(v) for v in target_plate_dimensions(sc, t)]
    (OUT / "plate_sizes.json").write_text(json.dumps(sizes))


def report() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def far_keep(h: str, folder: str) -> np.ndarray:
        c = json.loads((ROOT / "new_outputs" / "realdata_controls" / f"{h}.json").read_text())
        return np.array([x["max_possible_pct"] < CLEAN_PCT for x in c if SPLIT_FOLDER[x["split"]] == folder])

    res = []
    for h, v, sp in JOBS:
        for f in sp.split(","):
            res += analyse(h, v, f, far_keep(h, f) if h in FAR else None)
    truth = json.loads((ROOT / "datasets" / "synthetic" / "ba72_hr_s0" / "p50" / "truth_train.json").read_text())
    p50 = [x for x in res if x["variant"] == "p50"]
    for x, t in zip(p50, truth):
        x["blocked"], x["pct"] = t["blocked"], t["blocked_pct"]
    group = {"simulated clean": [x for x in res if x["variant"] == "clean"],
             "simulated blocked": [x for x in p50 if x["blocked"]],
             "real unblocked": [x for x in res if x["variant"] == "real_photos" and x["hid"] != "BA72"],
             "real BA72": [x for x in res if x["variant"] == "real_photos" and x["hid"] == "BA72"]}
    check = max(abs(x["z"]["0.0"] - x["saved_z"]) for x in res)
    L = ["# Real photos: core or edge?", "", f"Check: kept-pixels score at t = 0 vs the saved score, largest difference "
         f"{check:.3f}. Levels are the smoothed prediction's flux relative to its peak: core >= 50 %, shoulder 10-50 %, "
         "edge 1-10 %, background < 1 %.", "", "## Where the mismatch and the flux sit (medians)", "",
         "| photos | n | mismatch | share core | shoulder | edge | background | photo flux core/shoulder/edge/bg % | "
         "prediction flux % |", "|---|---|---|---|---|---|---|---|---|"]
    med = lambda rows, k, j: float(np.median([x[k][j] for x in rows]))
    for n, g in group.items():
        L.append(f"| {n} | {len(g)} | {np.median([x['mismatch'] for x in g]):.3f} | "
                 + " | ".join(f"{med(g, 'share', j):+.2f}" for j in range(4)) + " | "
                 + "/".join(f"{100 * med(g, 'flux_gt', j):.1f}" for j in range(4)) + " | "
                 + "/".join(f"{100 * med(g, 'flux_pred', j):.1f}" for j in range(4)) + " |")
    L += ["", "## The score when only pixels above a level are kept", "",
          "Limit = 99th percentile of simulated clean at that cut. Median (sd within a heliostat for real unblocked).", "",
          "| kept pixels | limit | sim clean median | sim blocked median | sim blocked flagged | real unblocked median | "
          "sd within heliostat | real unblocked flagged | real BA72 median | real BA72 flagged |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    tabs = {}
    for t in LEVELS[::-1]:
        k = str(t)
        z = {n: np.array([x["z"][k] for x in g]) for n, g in group.items()}
        lim = float(np.quantile(z["simulated clean"], 0.99))
        sd = float(np.mean([np.std([x["z"][k] for x in group["real unblocked"] if x["hid"] == h])
                            for h in {y["hid"] for y in group["real unblocked"]}]))
        tabs[t] = (z, lim)
        L.append(f"| >= {t:g} of peak | {lim:.2f} | {np.median(z['simulated clean']):.1f} | "
                 f"{np.median(z['simulated blocked']):.1f} | {100 * (z['simulated blocked'] > lim).mean():.0f} % | "
                 f"{np.median(z['real unblocked']):.1f} | {sd:.1f} | {100 * (z['real unblocked'] > lim).mean():.0f} % | "
                 f"{np.median(z['real BA72']):.1f} | {100 * (z['real BA72'] > lim).mean():.0f} % |")
    L += ["", "## Per heliostat, median shares and scores", "",
          "| heliostat | n | sun [mrad] | share core | shoulder | edge | background | score all | score >= 1 % | "
          ">= 10 % | >= 50 % |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for h in dict.fromkeys(j[0] for j in JOBS):
        g = [x for x in res if x["hid"] == h and x["variant"] == "real_photos"]
        L.append(f"| {h} | {len(g)} | {np.median([x['sun'] for x in g]):.2f} | "
                 + " | ".join(f"{med(g, 'share', j):+.2f}" for j in range(4)) + " | "
                 + " | ".join(f"{np.median([x['z'][str(t)] for x in g]):.0f}" for t in LEVELS[::-1]) + " |")
    (OUT / "RESULTS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))

    colors = {"simulated clean": "#00A6D6", "simulated blocked": "#C8102E", "real unblocked": "#E8A317",
              "real BA72": "#7A4FBF"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    ax = axes[0]
    names = ("real unblocked", "real BA72")
    for i, n in enumerate(names):
        ax.bar(np.arange(4) + (i - 0.5) * 0.36, [med(group[n], "share", j) for j in range(4)], 0.34,
               color=colors[n], label=n)
    ax.set_xticks(range(4), ["core\n>= 50 %", "shoulder\n10-50 %", "edge\n1-10 %", "background\n< 1 %"])
    ax.axhline(0, color="#52514e", lw=0.8)
    ax.set_ylabel("share of the covariance mismatch")
    ax.set_title("Where the mismatch sits")
    ax.legend(frameon=False)
    ax = axes[1]
    cuts = LEVELS[::-1]
    for n in group:
        ax.plot(range(4), [np.median(tabs[t][0][n]) for t in cuts], "o-", lw=2, ms=8, color=colors[n], label=n)
    ax.plot(range(4), [tabs[t][1] for t in cuts], color="#52514e", ls=(0, (4, 3)), lw=1.2, label="limit")
    ax.set_yscale("symlog", linthresh=10)
    ax.set_xticks(range(4), ["all pixels", ">= 1 %", ">= 10 %", ">= 50 %"])
    ax.set_xlabel("pixels kept (level of the prediction's peak)")
    ax.set_ylabel("median score")
    ax.set_title("The score when only the inner spot is kept")
    ax.legend(frameon=False, fontsize=8)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "core_edge.png", dpi=180)


if __name__ == "__main__":
    if sys.argv[1] == "one":
        capture(sys.argv[2], sys.argv[3], sys.argv[4].split(","))
    else:
        {"run": run_all, "calibrated": run_calibrated, "report": report, "plates": plate_sizes}[sys.argv[1]]()
