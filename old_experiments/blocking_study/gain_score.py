"""Is a photo closer to the simulated unblocked spot or to a simulated blocked one?

score = distance^2(photo, unblocked) - min over poses of distance^2(photo, blocked with that pose)
Distance: the paper's covariance difference with the sun-size direction removed, relative to the prediction. The
real-versus-simulated mismatch is in both terms, so most of it cancels. Unblocked and blocked renders share ray seeds.
Poses (fixed list, no free fit): each real blocker alone at each tilt (others horizontal), all together at each tilt,
all aimed at the receiver. Tilt 0 = upright facing the beam path, 1 = horizontal. A pose blocking under MIN_PCT is skipped.

Usage
-----
    python gain_score.py time real_photos,clean 3     # timing on the first photos of each variant
    python gain_score.py all                          # the full set, 3 in parallel
    python gain_score.py limit                        # simulated unblocked draws 1-7, for the limit

Output: new_outputs/realdata_controls/core_edge/gain/<hid>_<variant>.json
"""

from __future__ import annotations

import json
import logging
import os
import pathlib
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image

_here = pathlib.Path(__file__).resolve().parent
ROOT = _here.parents[2]
RAW = ROOT / "new_outputs" / "realdata_controls" / "core_edge" / "raw"
OUT = RAW.parent / "gain"
JOBS = [("BA72", "real_photos", "train,test,val"), ("BA72", "real_injected", "train"), ("BA72", "clean", "train"),
        ("BA72", "p50", "train"), ("BA28", "real_photos", "train,test,val"), ("BE35", "real_photos", "train,test,val"),
        ("BE25", "real_photos", "train,test,val")]
FOLDER = {"train": "train", "validation": "test", "test": "val"}
CLEAN_PCT = 4.0
TILTS = (0.0, 0.33, 0.66)
MIN_PCT = 1.0
SEEDS = 4
SEED0 = 500_000


def _imports():
    global hd, bm, identify_blockers
    import hr_draft_ba72 as hd  # sets 100x100 x 10 rays
    bm = hd.bm
    from validate_blocking_flux import identify_blockers


def poses(hid_rows: list[int]) -> list[tuple[str, dict[int, float] | None]]:
    out: list[tuple[str, dict[int, float] | None]] = [("aimed at receiver", {})]
    for t in TILTS:
        out.append((f"all tilt {t}", {row: t for row in hid_rows}))
        if len(hid_rows) > 1:
            for row in hid_rows:
                out.append((f"{row} alone tilt {t}", {r: (t if r == row else 1.0) for r in hid_rows}))
    return out


def photo_gain(r, cal: dict, img: np.ndarray, s_hat: float, lo: np.ndarray | None, hi: np.ndarray | None,
               rows: list[int] | None, jac: dict[int, np.ndarray]) -> dict:
    dev = r.device
    tt = int(cal["target_area_index"])
    sun = torch.tensor(cal["incident_ray_direction"], dtype=torch.float, device=dev).view(1, 4)
    aim = torch.tensor(cal["focal_spot_enu"], dtype=torch.float, device=dev).view(1, 4)
    w, h = bm.target_plate_dimensions(r.scenario, tt)
    desc = lambda f: bm.ShapeDescriptor(f, w, h)  # noqa: E731
    gt = desc(np.flipud(img).copy())
    r.set_sunshape(s_hat)

    def mean_render(blocking: bool = False, surfaces=None) -> tuple[np.ndarray, float]:
        fs, bf = [], 0.0
        for i in range(SEEDS):
            f, b = r.render(sun, [], None, blocking, seed=SEED0 + i, blur_sigma=0, aim_point=aim, target_index=tt, surfaces=surfaces)
            m = f.max()
            fs.append(np.round(f / m * 255) / 255 if m > 0 else f)
            bf = max(bf, b)
        return np.mean(fs, axis=0), bf

    t0 = time.time()
    if tt not in jac:
        base = desc(mean_render()[0]).mu
        cols = []
        for axis in (0, 2):
            saved = aim.clone()
            aim[0, axis] += bm.AIM_STEP_M
            cols.append((desc(mean_render()[0]).mu - base) / bm.AIM_STEP_M)
            aim = saved
        jac[tt] = np.linalg.inv(np.column_stack(cols))
    for _ in range(bm.AIM_ITERATIONS):
        step = jac[tt] @ (gt.mu - desc(mean_render()[0]).mu)
        aim[0, 0] += float(step[0])
        aim[0, 2] += float(step[1])
    if lo is None:  # not captured for this draw: the same sun-size curve ends as the score
        r.set_sunshape(bm.DET_CURVE_SUNS[0])
        lo = mean_render()[0]
        r.set_sunshape(bm.DET_CURVE_SUNS[-1])
        hi = mean_render()[0]
        r.set_sunshape(s_hat)
    pred = desc(mean_render()[0])
    t_aim = time.time() - t0
    sd = bm._vec(desc(hi).cov - desc(lo).cov)
    sd /= np.linalg.norm(sd)

    scale = np.linalg.norm(pred.cov)

    def dist2(d) -> float:
        v = bm._vec(gt.cov - d.cov)
        v = v - (v @ sd) * sd
        return float(v @ v / scale ** 2)

    lam, V = np.linalg.eigh(pred.cov)
    V = V[:, ::-1]  # prediction's axes, long first; the shared frame for borrowing a pose's change between photos

    def axes(c: np.ndarray) -> list[float]:
        return (V.T @ c @ V / scale)[np.triu_indices(2)].tolist()

    if rows is None:  # no screened list: the geometric candidates of this photo
        rows = identify_blockers(r.scenario, r.hg, r.hel_idx, sun[0], tt, aim, dev)

    d0 = dist2(pred)
    hg, sc = r.hg, r.scenario
    with torch.no_grad():
        base = bm.aimed_neighbour_surfaces(hg, sc, sun[0], tt, dev, target_index_override=r.scenario.solar_tower.target_name_to_index["receiver"])
    los = aim[0, :3].detach().cpu() - hg.positions[r.hel_idx, :3].detach().cpu()
    rows_out, n_full = [], 0
    t1 = time.time()
    for name, tilts in poses(rows):
        surf = base.clone()
        for row, t in tilts.items():
            surf[row] = bm.manually_rotated_surfaces(hg, row, bm.blocker_rotation_facing_direction(los, t)).to(dev)
        _, bf = r.render(sun, [], None, True, seed=SEED0, blur_sigma=0, aim_point=aim, target_index=tt, surfaces=surf)
        if bf * 100 < MIN_PCT:
            rows_out.append({"pose": name, "blocked_pct": bf * 100, "gain": None})
            continue
        f, bf = mean_render(True, surf)
        n_full += 1
        cand = desc(f)
        rows_out.append({"pose": name, "blocked_pct": bf * 100, "gain": d0 - dist2(cand), "shift_axes": axes(cand.cov - pred.cov)})
    gains = [x for x in rows_out if x["gain"] is not None]
    best = max(gains, key=lambda x: x["gain"]) if gains else None
    return {"d0": d0, "gain": best["gain"] if best else 0.0, "best_pose": best["pose"] if best else None,
            "best_pct": best["blocked_pct"] if best else 0.0, "poses": rows_out, "n_full": n_full,
            "mismatch_axes": axes(gt.cov - pred.cov), "sun_axes": axes(desc(hi).cov - desc(lo).cov), "scale": float(scale),
            "t_aim": t_aim, "t_poses": time.time() - t1}


def run(variant: str, ids: list[int], r, rows: list[int]) -> list[dict]:
    root = bm.root(0) / variant / "dataset" / "train" / bm.HID
    a = np.load(RAW / f"{bm.HID}_{variant}_train.npz")
    jac: dict[int, np.ndarray] = {}
    out = []
    for k in ids:
        d = root / f"{k:04d}"
        cal = json.loads((d / "calibration_properties.json").read_text())
        img = np.asarray(Image.open(d / "flux_image.png"), dtype=np.float32) / 255.0
        x = photo_gain(r, cal, img, float(a["sun"][k]), a["lo"][k].astype(float), a["hi"][k].astype(float), rows, jac)
        x.update(variant=variant, k=k)
        out.append(x)
        print(f"{variant} #{k}: gain {x['gain']:+.5f} d0 {x['d0']:.5f} best {x['best_pose']} ({x['best_pct']:.1f} %), "
              f"{x['n_full']} poses rendered, aim {x['t_aim']:.0f} s, poses {x['t_poses']:.0f} s", flush=True)
    return out


def full(hid: str, variant: str, splits: list[str]) -> None:
    logging.disable(logging.INFO)
    r = hd.renderer()
    rows = [r.hg.names.index(n) for n in bm.REAL_BLOCKERS] if hid == "BA72" else None
    tg = bm.root(0) / variant / "dataset"
    keep = None
    if hid != "BA72":
        c = json.loads((ROOT / "new_outputs" / "realdata_controls" / f"{hid}.json").read_text())
        keep = {f: [x["max_possible_pct"] < CLEAN_PCT for x in c if FOLDER[x["split"]] == f] for f in splits}
    out = []
    for f in splits:
        a = np.load(RAW / f"{hid}_{variant}_{f}.npz")
        jac: dict[int, np.ndarray] = {}
        for k, d in enumerate(sorted((tg / f / hid).iterdir())):
            if keep is not None and not keep[f][k]:
                continue
            cal = json.loads((d / "calibration_properties.json").read_text())
            img = np.asarray(Image.open(d / "flux_image.png"), dtype=np.float32) / 255.0
            x = photo_gain(r, cal, img, float(a["sun"][k]), a["lo"][k].astype(float), a["hi"][k].astype(float), rows, jac)
            x.update(heliostat=hid, variant=variant, split=f, k=k)
            out.append(x)
            print(f"{variant} {f} #{k}: gain {x['gain']:+.5f} best {x['best_pose']} ({x['best_pct']:.1f} %) {x['t_aim'] + x['t_poses']:.0f} s", flush=True)
    (OUT / f"{hid}_{variant}.json").write_text(json.dumps(out))


def limit_draw(draw: int) -> None:
    """Gain of one draw's simulated unblocked train photos, for the 99th-percentile limit."""
    logging.disable(logging.INFO)
    r = hd.renderer()
    rows = [r.hg.names.index(n) for n in bm.REAL_BLOCKERS]
    sun = {x["train_index"]: x["sun_fit_mrad"] for x in json.loads((bm.root(draw) / "clean" / "scores_train.json").read_text())}
    jac: dict[int, np.ndarray] = {}
    out = []
    for k, d in enumerate(sorted((bm.root(draw) / "clean" / "dataset" / "train" / bm.HID).iterdir())):
        cal = json.loads((d / "calibration_properties.json").read_text())
        img = np.asarray(Image.open(d / "flux_image.png"), dtype=np.float32) / 255.0
        x = photo_gain(r, cal, img, float(sun[k]), None, None, rows, jac)
        x.update(draw=draw, k=k)
        out.append(x)
        print(f"draw {draw} #{k}: gain {x['gain']:+.6f} {x['t_aim'] + x['t_poses']:.0f} s", flush=True)
    (OUT / f"limit_draw{draw}.json").write_text(json.dumps(out))


def run_limit() -> None:
    def launch(draw: int) -> int:
        env = {**os.environ, "BLOCKMIX_HID": "BA72", "BLOCKMIX_TAG": "ba72_hr", "BLOCKMIX_SCREEN": ""}
        with open(OUT / f"limit_draw{draw}.log", "w") as fh:
            return subprocess.call([sys.executable, __file__, "limit_one", str(draw)], stdout=fh,
                                   stderr=subprocess.STDOUT, cwd=str(_here), env=env)

    with ThreadPoolExecutor(3) as pool:
        print(dict(zip(range(1, 8), pool.map(launch, range(1, 8)))))


def run_all() -> None:
    def launch(job: tuple[str, str, str]) -> int:
        hid, variant, splits = job
        tag = "ba72_hr" if hid == "BA72" else f"{hid.lower()}_real"
        env = {**os.environ, "BLOCKMIX_HID": hid, "BLOCKMIX_TAG": tag, "BLOCKMIX_SCREEN": "1" if hid != "BA72" else ""}
        with open(OUT / f"{hid}_{variant}.log", "w") as fh:
            return subprocess.call([sys.executable, __file__, "one", hid, variant, splits], stdout=fh,
                                   stderr=subprocess.STDOUT, cwd=str(_here), env=env)

    OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(3) as pool:
        print(dict(zip([f"{j[0]} {j[1]}" for j in JOBS], pool.map(launch, JOBS))))


def main() -> None:
    if sys.argv[1] == "all":
        run_all()
        return
    if sys.argv[1] == "limit":
        run_limit()
        return
    _imports()
    if sys.argv[1] == "limit_one":
        limit_draw(int(sys.argv[2]))
        return
    if sys.argv[1] == "one":
        full(sys.argv[2], sys.argv[3], sys.argv[4].split(","))
        return
    logging.disable(logging.INFO)
    r = hd.renderer()
    rows = [r.hg.names.index(n) for n in bm.REAL_BLOCKERS]
    variants, n = sys.argv[2].split(","), int(sys.argv[3])
    truth = json.loads((bm.root(0) / "p50" / "truth_train.json").read_text())
    blocked = [t["train_index"] for t in truth if t["blocked"]]
    for v in variants:
        run(v, blocked[:n], r, rows)


if __name__ == "__main__":
    main()
