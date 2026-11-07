"""Real-data flag limit for the blocking detector, from real photos that certainly contain no blocking.

The detector (step 2 of ``sunblock_real_ba72.py``) compares a photo's spot shape with a blocking-free
prediction. Its limit z = 7.6 was calibrated on SIMULATED clean photos, where the model is perfect; on
real photos the model's own spot-shape mismatch pushes every score far above it (BA72: all 89 flagged).
Here the limit is measured on real photos without blocking instead, so it includes that mismatch.

Controls (same code as for BA72: sun size by variance, then the detector score; nominal kinematics for
every heliostat, BA72 included, so all scores are comparable):
  near   AA49 (81 m), AE32 (64 m), AO32 (103 m): 0 % blocked in the worst case (all neighbours pointing,
         blocking pre-study), every photo is a control
  far    BA28 (182 m), BE35 (217 m), BE25 (221 m): only the photos where the geometry says no blocking is
         possible at that sun position, with the candidate neighbours aimed at the receiver AND upright /
         half-tilted facing the beam path (max < MAX_CLEAN_PCT = 4 %; none reach 0.5 %)
  BA72   all 89 photos, scored the same way, plus the same geometric maximum

Outputs: new_outputs/realdata_controls/ (<HID>.json per heliostat, limit.json, plots).

Usage
-----
    python realdata_controls.py [HID ...]        # default: all controls + BA72
    python realdata_controls.py --plots-only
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

_here = pathlib.Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

from artist.util import set_logger_config  # noqa: E402

import blockmix_ba72 as bm  # noqa: E402
import blocking_realdata_ba72 as rd  # noqa: E402
import gen_kr_dataset as gen  # noqa: E402
import gen_study_dataset as gsd  # noqa: E402
from blocking_detection_features import ShapeDescriptor, features  # noqa: E402
from blocking_detection_flux_ladder import CALIBRATED_SUNSHAPE_STD_MRAD, LadderRenderer  # noqa: E402
from blocking_detection_sunsize import stat_variance  # noqa: E402
from blocking_utils import (  # noqa: E402
    aimed_neighbour_surfaces, blocker_rotation_facing_direction, manually_rotated_surfaces,
)
from heliostat_context import target_plate_dimensions  # noqa: E402
from validate_blocking_flux import identify_blockers  # noqa: E402

log = logging.getLogger("controls")

NEAR = ("AA49", "AE32", "AO32")
FAR = ("BA28", "BE35", "BE25")
STUDY = "BA72"
MAX_CLEAN_PCT = 4.0   # far photos: 0 met a 0.5 % bound (upright neighbours can always block a far heliostat)
CHECK_TILTS = (0.0, 0.5)
CURVE_SUNS = (2.4, 3.4, 4.4)
PRED_SEEDS = 4
N_NULL = 20
AIM_STEP_M = 0.3
AIM_ITERATIONS = 2
SEED0 = 400_000
SIM_LIMIT = 7.576
QUANTILE = 0.99
OUT = gen._ROOT / "new_outputs" / "realdata_controls"
TARGET_NAMES = {0: "multi-focus tower", 1: "lower receiver", 2: "upper receiver"}


def q8(f: np.ndarray) -> np.ndarray:
    m = f.max()
    return np.round(f / m * 255) / 255 if m > 0 else f


def load_samples(hid: str, r: LadderRenderer) -> list[dict]:
    cfg = rd.cfg
    cfg.DATA_MODE = "real"
    cfg.USE_FIXED_SPLIT = True
    cfg.BENCHMARK_NAME = rd.BENCHMARK_NAME
    cfg.BENCHMARK_CSV = cfg.PAINT_DIR / "splits" / f"{rd.BENCHMARK_NAME}.csv"
    cfg.CALIBRATION_DIR = cfg.PAINT_DIR / rd.BENCHMARK_NAME / "calibration_properties"
    cfg.REAL_FLUX_DIR = cfg.PAINT_DIR / rd.BENCHMARK_NAME / "flux_image"
    splits = rd._load_fixed_split_real(hid, cfg, r.hg, r.scenario, r.device,
                                       hel_idx=r.hel_idx, n_hel=r.hg.number_of_heliostats)[:3]
    out = []
    for name, data in zip(("train", "validation", "test"), splits):
        if data is None:
            continue
        flux, centroids, rays, _m, _a, targets = data
        for k in range(flux.shape[0]):
            out.append({"split": name, "index": k, "flux": np.flipud(flux[k].float().cpu().numpy()).copy(),
                        "centroid": centroids[k: k + 1], "sun": rays[k: k + 1], "target": int(targets[k].view(-1)[0])})
    return out


def score_heliostat(hid: str, geometry_check: bool, max_photos: int | None = None) -> list[dict]:
    r = LadderRenderer(heliostat_id=hid, rays=gsd.N_RAYS, surface_points=gen.SURFACE_POINTS_PER_FACET,
                       stage1_kinematics=False)
    hg, dev = r.hg, r.device
    receiver = r.scenario.solar_tower.target_name_to_index[gen.BLOCKER_TARGET]
    hel_pos = hg.positions[r.hel_idx, :3].detach().cpu()
    samples = load_samples(hid, r)[:max_photos]
    rng = np.random.default_rng(bm.NULL_SEED)
    records, jac_by_target, seed, t0 = [], {}, SEED0, time.time()
    log.info(f"{hid}: {len(samples)} photos, tower distance {r.hel_dist_m:.0f} m")
    for n, smp in enumerate(samples):
        sun, tt = smp["sun"].to(dev).view(1, 4), smp["target"]
        aim = smp["centroid"].to(dev).view(1, 4).clone().float()
        w, h = target_plate_dimensions(r.scenario, tt)

        def desc(f: np.ndarray) -> ShapeDescriptor:
            return ShapeDescriptor(f, w, h)

        # ---- geometry: the most blocking the candidate neighbours can cause here ----
        max_pct = None
        if geometry_check:
            rows = identify_blockers(r.scenario, hg, r.hel_idx, sun[0], tt, aim, dev)
            pcts = []
            if rows:
                _, bf = r.render(sun, [], None, True, seed=1, aim_point=aim, target_index=tt)  # aimed at receiver
                pcts.append(bf * 100)
                los = aim[0, :3].detach().cpu() - hel_pos
                with torch.no_grad():
                    base = aimed_neighbour_surfaces(hg, r.scenario, sun[0], tt, dev, target_index_override=receiver)
                for t in CHECK_TILTS:
                    surf = base.clone()
                    rot = blocker_rotation_facing_direction(los, t)
                    for row in rows:
                        surf[row] = manually_rotated_surfaces(hg, row, rot).to(dev)
                    _, bf = r.render(sun, [], None, True, seed=1, aim_point=aim, target_index=tt, surfaces=surf)
                    pcts.append(bf * 100)
            max_pct = float(max(pcts)) if pcts else 0.0

        def renders(k: int, prior_error: bool = False) -> list[np.ndarray]:
            nonlocal seed
            out = []
            for i in range(k):
                if prior_error:
                    with bm._PriorPerturbation(r, rng):
                        f, _ = r.render(sun, [], None, False, seed=seed + i, aim_point=aim, target_index=tt)
                else:
                    f, _ = r.render(sun, [], None, False, seed=seed + i, aim_point=aim, target_index=tt)
                out.append(q8(f))
            seed += k
            return out

        def mean_desc() -> ShapeDescriptor:
            return desc(np.mean(renders(PRED_SEEDS), axis=0))

        gt = desc(smp["flux"].astype(np.float64))

        def refine_aim(iterations: int) -> float:
            nonlocal aim
            if tt not in jac_by_target:
                base_mu = mean_desc().mu
                cols = []
                for axis in (0, 2):
                    saved = aim.clone()
                    aim[0, axis] += AIM_STEP_M
                    cols.append((mean_desc().mu - base_mu) / AIM_STEP_M)
                    aim = saved
                jac_by_target[tt] = np.linalg.inv(np.column_stack(cols))
            miss = 0.0
            for _ in range(iterations):
                delta = gt.mu - mean_desc().mu
                miss = float(np.linalg.norm(delta))
                step = jac_by_target[tt] @ delta
                aim[0, 0] += float(step[0])
                aim[0, 2] += float(step[1])
            return miss

        # ---- step 1: sun size ----
        r.set_sunshape(CALIBRATED_SUNSHAPE_STD_MRAD)
        refine_aim(AIM_ITERATIONS)
        curve, curve_cov = [], []
        for s in CURVE_SUNS:
            r.set_sunshape(s)
            imgs = renders(PRED_SEEDS)
            curve.append(np.mean([stat_variance(desc(f)) for f in imgs]))
            curve_cov.append(desc(np.mean(imgs, axis=0)).cov)
        sun_dir = bm._vec(curve_cov[-1] - curve_cov[0])
        sun_dir /= np.linalg.norm(sun_dir)
        k_fit, a_fit = np.polyfit(np.square(CURVE_SUNS), curve, 1)
        s_hat = float(np.sqrt(max((stat_variance(gt) - a_fit) / k_fit, 1.0)))
        r.set_sunshape(s_hat)
        aim_miss = refine_aim(1)

        # ---- step 2: detector score ----
        pred = mean_desc()

        def feats(d: ShapeDescriptor) -> dict[str, float]:
            f = features(d, pred, r.hel_dist_m)
            v = bm._vec(d.cov - pred.cov)
            f["covariance_sun_proj"] = float(np.linalg.norm(v - (v @ sun_dir) * sun_dir) / np.linalg.norm(pred.cov))
            return f

        f_gt = feats(gt)
        null = [feats(desc(f)) for f in renders(N_NULL, prior_error=True)]
        z = {k: float((f_gt[k] - np.mean([x[k] for x in null])) / max(np.std([x[k] for x in null]), 1e-12))
             for k in bm.DET_FEATURES}
        az, el = rd.sun_angles(sun)
        rec = {"heliostat": hid, "tower_m": r.hel_dist_m, "split": smp["split"], "index": smp["index"],
               "target": tt, "sun_azimuth_deg": az, "sun_elevation_deg": el, "sun_fit": s_hat,
               "aim_miss_m": aim_miss, "z": z, "z_max": max(z.values()), "max_possible_pct": max_pct}
        records.append(rec)
        log.info(f"  {hid} #{n:02d} t{tt} az {az:5.1f} el {el:4.1f} | max possible "
                 f"{'-' if max_pct is None else f'{max_pct:5.1f}%'} | sun {s_hat:.2f} | z {rec['z_max']:6.1f} "
                 f"({time.time() - t0:.0f}s)")
    (OUT / f"{hid}.json").write_text(json.dumps(records, indent=1))
    return records


def controls_of(recs: list[dict], hid: str) -> list[dict]:
    if hid in NEAR:
        return recs
    return [x for x in recs if x["max_possible_pct"] is not None and x["max_possible_pct"] < MAX_CLEAN_PCT]


def analyse() -> dict:
    data = {h: json.loads((OUT / f"{h}.json").read_text()) for h in (*NEAR, *FAR, STUDY)
            if (OUT / f"{h}.json").exists()}
    ctrl = {h: controls_of(v, h) for h, v in data.items() if h != STUDY}
    near = [x["z_max"] for h in NEAR if h in ctrl for x in ctrl[h]]
    far = [x["z_max"] for h in FAR if h in ctrl for x in ctrl[h]]
    lim = {"near": float(np.quantile(near, QUANTILE)) if near else None,
           "far": float(np.quantile(far, QUANTILE)) if len(far) >= 5 else None}
    out = {"per_heliostat": {h: {"tower_m": v[0]["tower_m"], "n_photos": len(v), "n_controls": len(ctrl.get(h, [])),
                                 "z_median_controls": float(np.median([x["z_max"] for x in ctrl[h]])) if ctrl.get(h) else None,
                                 "z_p99_controls": float(np.quantile([x["z_max"] for x in ctrl[h]], QUANTILE)) if ctrl.get(h) else None}
                             for h, v in data.items() if h != STUDY},
           "limit_near": lim["near"], "limit_far": lim["far"], "limit_sim": SIM_LIMIT}
    if STUDY in data:
        z = np.array([x["z_max"] for x in data[STUDY]])
        mp = np.array([x["max_possible_pct"] for x in data[STUDY]])
        out["BA72"] = {"n": len(z), "z_median": float(np.median(z)),
                       **{f"flagged_{k}": int((z > v).sum()) for k, v in (("sim", SIM_LIMIT), ("near", lim["near"]),
                                                                        ("far", lim["far"])) if v is not None}}
        for k, v in (("near", lim["near"]), ("far", lim["far"])):
            if v is None:
                continue
            fl = z > v
            out["BA72"][f"flagged_{k}_by_possible"] = {
                "max_possible<5%": [int(fl[mp < 5].sum()), int((mp < 5).sum())],
                "5-20%": [int(fl[(mp >= 5) & (mp < 20)].sum()), int(((mp >= 5) & (mp < 20)).sum())],
                ">=20%": [int(fl[mp >= 20].sum()), int((mp >= 20).sum())]}
    (OUT / "limit.json").write_text(json.dumps(out, indent=2))
    log.info(json.dumps(out, indent=1))
    plot(data, ctrl, lim)
    return out


def plot(data: dict, ctrl: dict, lim: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    ax = axes[0]
    order = [h for h in (*NEAR, *FAR) if h in ctrl]
    for i, h in enumerate(order):
        v = np.array([x["z_max"] for x in ctrl[h]])
        jit = np.random.default_rng(i).uniform(-0.15, 0.15, len(v))
        ax.scatter(i + jit, np.maximum(v, 0.1), s=16, color="#0072B2" if h in NEAR else "#009E73",
                   edgecolor="black", lw=0.3, zorder=3)
        if len(v):
            ax.hlines(np.median(v), i - 0.3, i + 0.3, color="black", lw=2, zorder=4)
    if STUDY in data:
        v = np.array([x["z_max"] for x in data[STUDY]])
        i = len(order)
        ax.scatter(i + np.random.default_rng(9).uniform(-0.15, 0.15, len(v)), v, s=16, color="#D55E00",
                   edgecolor="black", lw=0.3, zorder=3)
        ax.hlines(np.median(v), i - 0.3, i + 0.3, color="black", lw=2, zorder=4)
        order = order + [STUDY]
    labels = []
    for h in order:
        t = data[h][0]["tower_m"]
        n = len(ctrl[h]) if h in ctrl else len(data[h])
        labels.append(f"{h}\n{t:.0f} m\nn = {n}")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_yscale("log")
    ax.axhline(SIM_LIMIT, color="#999999", ls=":", label=f"limit from simulation ({SIM_LIMIT:.1f})")
    if lim["near"] is not None:
        ax.axhline(lim["near"], color="#0072B2", ls="--", label=f"limit from near controls ({lim['near']:.0f})")
    if lim["far"] is not None:
        ax.axhline(lim["far"], color="#009E73", ls="--", label=f"limit from far controls ({lim['far']:.0f})")
    ax.set_ylabel("detector score z (log)")
    ax.set_title("clean real photos (blue near, green far) vs BA72 (orange)")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3, axis="y")

    ax = axes[1]
    if STUDY in data:
        mp = [x["max_possible_pct"] for x in data[STUDY]]
        ax.scatter(mp, [x["z_max"] for x in data[STUDY]], s=22, color="#D55E00", edgecolor="black", lw=0.3)
        for k, c in (("near", "#0072B2"), ("far", "#009E73")):
            if lim[k] is not None:
                ax.axhline(lim[k], color=c, ls="--", label=f"limit from {k} controls")
        ax.set_yscale("log")
        ax.set_xlabel("most blocking the neighbours can cause at that sun position [%]")
        ax.set_ylabel("detector score z (log)")
        ax.set_title("BA72: score vs what the geometry allows")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle("Real-data flag limit for the blocking detector, from photos without blocking", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / "controls_limit.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("heliostats", nargs="*", default=[*NEAR, *FAR, STUDY])
    ap.add_argument("--plots-only", action="store_true")
    ap.add_argument("--max-photos", type=int, default=None)
    args = ap.parse_args()
    set_logger_config()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    for noisy in ("artist", "PIL", "matplotlib", "gen_study"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    OUT.mkdir(parents=True, exist_ok=True)
    if not args.plots_only:
        for hid in args.heliostats:
            score_heliostat(hid, geometry_check=hid not in NEAR, max_photos=args.max_photos)
    analyse()


if __name__ == "__main__":
    main()
