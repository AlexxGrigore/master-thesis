"""Blocking-detection pilot, step 6: fit the NEIGHBOUR POSES that explain a blocked sample.

PAINT does not record where the neighbours pointed during a calibration
image, but only a handful of neighbours can block, and each one is almost
always in one of a few states: stowed (horizontal) or aimed at one of the
tower's target areas. So for a sample flagged as blocked we search for the
neighbour states that reproduce its flux, and read the blocked fraction off
the best fit.

Per synthetic "real" sample (random true sun nominal +- 0.5 mrad, random
pointing <= 3 mrad, as in steps 4-5):

  GT neighbour poses, per blocker:
    in-list   uniformly one of {stow, aimed at each of the 4 target areas}
    off-list  stow or aimed at a RANDOM point up to +-15 m (horizontal and
              vertical) from a random target centre -- states the fit never
              tries, to test robustness
    unblocked no blocking at all (tests what the gate + fit do on clean data)

  1. Re-aim the prediction at the measured centroid; fit the sun size by
     variance (step 4).
  2. Gate: step-4 checks (covariance change OR registered L1) with the
     thresholds stored in sunsize_summary.json.
  3. Pose fit: coordinate descent over the blockers (per blocker try the 5
     states, keep the best; two sweeps), multi-started from "all stowed" and
     "all aimed at target t" for every t -- a single all-stowed start got stuck
     at sunset, where the large blocking needs several neighbours up at once; noise-weighted
     chi-square between the registered, smoothed sample and each candidate,
     debiased for each candidate's own Monte Carlo noise (``model_image``).
  4. Estimated blocked % = blocked fraction of the best candidate. Also
     reported: chi-square of the TRUE poses (if the fit reaches it, the data
     cannot tell the two apart) and state accuracy for the blockers that
     matter (alone they block > 1 %).

The fit runs on every sample so ungated behaviour is visible too.

Usage
-----
    python blocking_pose_fit.py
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
from scipy.ndimage import shift as nd_shift  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

from artist.util import set_logger_config  # noqa: E402

from blocking_amount_fit import chi2, model_image  # noqa: E402
from blocking_detection_features import ShapeDescriptor, features  # noqa: E402
from blocking_detection_flux_ladder import HELIOSTAT_ID, LadderRenderer  # noqa: E402
from blocking_detection_sunsize import (  # noqa: E402
    CURVE_SUNS, MAX_POINTING, NOMINAL, SUN_SPREAD, estimate, stat_variance,
)
from blocking_utils import aimed_neighbour_surfaces, blocker_rotation_for_sun, manually_rotated_surfaces  # noqa: E402
from heliostat_context import default_out_dir  # noqa: E402
from sun_positions import sunrise_noon_sunset_candidates  # noqa: E402

log = logging.getLogger(__name__)

N_PRED_SEEDS = 4
N_CANDIDATE_SEEDS = 3
N_SAMPLES = {"unblocked": 15, "in-list": 30, "off-list": 20}
OFF_LIST_OFFSET_M = 15.0
SWEEPS = 2
MATTERS_PCT = 1.0
SMOOTH_SIGMA = 2.0
WEIGHT_FLOOR = 0.05
SEED0 = 120_000
KIND_STYLE = {"in-list": dict(marker="o", color="#D55E00"), "off-list": dict(marker="^", color="#0072B2"),
              "unblocked": dict(marker="s", color="#999999")}


def _register(d: ShapeDescriptor, target_mu: np.ndarray) -> np.ndarray:
    shift_px = (target_mu - d.mu) / d.px_m
    out = gaussian_filter(nd_shift(d.img, (shift_px[1], shift_px[0]), order=1, mode="constant"), SMOOTH_SIGMA)
    return out / out.sum()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", type=pathlib.Path, default=default_out_dir(HELIOSTAT_ID, "blocking_detection"))
    parser.add_argument("--poses", nargs="+", default=None)
    parser.add_argument("--scale", type=float, default=1.0, help="multiply the per-kind sample counts")
    args = parser.parse_args()

    set_logger_config()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    for noisy in ("artist", "PIL", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    ladder = json.loads((args.dir / "flux_ladder_summary.json").read_text())
    gate_thr = json.loads((args.dir / "sunsize_summary.json").read_text())["poses"]
    r = LadderRenderer()
    hg, device = r.hg, r.device
    targets = sorted(r.scenario.solar_tower.target_name_to_index.values())
    states = ["stow", *[f"target_{t}" for t in targets]]
    candidates_all = sunrise_noon_sunset_candidates()
    rng = np.random.default_rng(3)
    all_records = {}

    for pose in args.poses or list(ladder):
        info = ladder[pose]
        sun_record = next(c for c in candidates_all[pose] if c["sample_id"] == info["sample_id"])
        sun = r.sun_tensor(sun_record)
        _, _, blockers = r.select_sun(pose, [sun_record])
        blocker_names = [hg.names[b] for b in blockers]
        thr = {k: gate_thr[pose]["detection"]["variance"][k]["threshold"] for k in ("covariance", "registered_l1")}
        seed = SEED0

        # Per-state blocker surfaces for this sun (aimed rows from the group-wide aiming helper).
        with torch.no_grad():
            by_target = {t: aimed_neighbour_surfaces(hg, r.scenario, sun[0], r.target_index, device,
                                                     target_index_override=t) for t in targets}
        stow_rot = blocker_rotation_for_sun(sun[0], 1.0)
        row_surface = {}
        for row in blockers:
            row_surface[(row, "stow")] = manually_rotated_surfaces(hg, row, stow_rot).to(device)
            for t in targets:
                row_surface[(row, f"target_{t}")] = by_target[t][row]
        base = by_target[r.target_index].clone()

        def surfaces_for(state: dict) -> torch.Tensor:
            s = base.clone()
            for row, st in state.items():
                s[row] = st if torch.is_tensor(st) else row_surface[(row, st)]
            return s

        def aimed_at_points(points: dict[int, np.ndarray]) -> dict[int, torch.Tensor]:
            """Blocker rows aimed at arbitrary world points (off-list GT poses)."""
            n = hg.number_of_heliostats
            aims = r.aim_point.view(1, 4).expand(n, -1).clone()
            for row, p in points.items():
                aims[row, :3] = torch.as_tensor(p, dtype=torch.float, device=aims.device)
            mask = torch.ones(n, dtype=torch.long, device=device)
            with torch.no_grad():
                hg.activate_heliostats(active_heliostats_mask=mask, device=device)
                hg.align_surfaces_with_incident_ray_directions(
                    aim_points=aims, incident_ray_directions=sun.view(1, 4).expand(n, -1),
                    active_heliostats_mask=mask, device=device)
                surf = hg.active_surface_points.detach().clone()
            return {row: surf[row] for row in points}

        def render(n: int, **kw) -> list[tuple[np.ndarray, float]]:
            nonlocal seed
            out = [r.render(sun, blockers, tilt=None, seed=seed + i, **kw) for i in range(n)]
            seed += n
            return out

        def desc(flux: np.ndarray) -> ShapeDescriptor:
            return ShapeDescriptor(flux, r.width_m, r.height_m)

        def mean_img(renders):
            return np.mean([f for f, _ in renders], axis=0)

        r.set_sunshape(NOMINAL)
        c_nom = desc(mean_img(render(8, blocking=False))).mu
        jac_inv = np.linalg.inv(np.column_stack([
            desc(mean_img(render(8, blocking=False, aim_point=r.offset_aim_point(1.0, 0.0)))).mu - c_nom,
            desc(mean_img(render(8, blocking=False, aim_point=r.offset_aim_point(0.0, 1.0)))).mu - c_nom,
        ]))
        target_centres = {t: r.scenario.solar_tower.get_centers_of_target_areas(
            target_area_indices=torch.tensor([t], device=device), device=device)[0, :3].cpu().numpy() for t in targets}

        jobs = [k for k, n in N_SAMPLES.items() for _ in range(max(1, int(round(n * args.scale))))]
        records = []
        t0 = time.time()
        for j, kind in enumerate(jobs):
            true_sun = float(rng.uniform(NOMINAL - SUN_SPREAD, NOMINAL + SUN_SPREAD))
            mag, ang = float(rng.uniform(0.0, MAX_POINTING)), float(rng.uniform(0.0, 2 * np.pi))
            gt_aim = r.offset_aim_point(mag * np.cos(ang), mag * np.sin(ang))

            if kind == "in-list":
                true_state = {row: states[rng.integers(len(states))] for row in blockers}
                gt_surfaces = surfaces_for(true_state)
            elif kind == "off-list":
                true_state, points = {}, {}
                for row in blockers:
                    if rng.random() < 0.5:
                        true_state[row] = "stow"
                    else:
                        t = targets[rng.integers(len(targets))]
                        points[row] = target_centres[t] + np.array(
                            [rng.uniform(-OFF_LIST_OFFSET_M, OFF_LIST_OFFSET_M), 0.0,
                             rng.uniform(-OFF_LIST_OFFSET_M, OFF_LIST_OFFSET_M)])
                        true_state[row] = f"near_target_{t}"
                aimed = aimed_at_points(points) if points else {}
                gt_surfaces = surfaces_for({row: aimed.get(row, "stow") for row in blockers})
            else:
                true_state, gt_surfaces = {}, None

            r.set_sunshape(true_sun)
            if gt_surfaces is None:
                gt_flux, bf = r.render(sun, blockers, None, False, seed=seed, aim_point=gt_aim)
            else:
                gt_flux, bf = r.render(sun, blockers, None, True, seed=seed, aim_point=gt_aim, surfaces=gt_surfaces)
            seed += 1
            gt = desc(gt_flux)

            de, du = jac_inv @ (gt.mu - c_nom)
            pred_aim = r.offset_aim_point(float(de), float(du))
            curve = []
            for s in CURVE_SUNS:
                r.set_sunshape(s)
                curve.append(np.mean([stat_variance(desc(f)) for f, _ in
                                      render(N_PRED_SEEDS, blocking=False, aim_point=pred_aim)]))
            s_hat = float(np.clip(estimate(np.array(CURVE_SUNS), np.array(curve), stat_variance(gt)), 1.0, 8.0))
            r.set_sunshape(s_hat)

            unb_renders = render(N_PRED_SEEDS, blocking=False, aim_point=pred_aim)
            unblocked = desc(mean_img(unb_renders))
            f = features(gt, unblocked, r.hel_dist_m)
            gated = bool(f["covariance"] > thr["covariance"] or f["registered_l1"] > thr["registered_l1"])

            g = _register(gt, unblocked.mu)
            p0 = model_image(unb_renders, unblocked.mu, desc)
            weight = 1.0 / np.maximum(p0[0], WEIGHT_FLOOR * p0[0].max())
            cache: dict[tuple, tuple[float, float]] = {}

            def evaluate(state: dict) -> tuple[float, float]:
                key = tuple(state[row] for row in blockers)
                if key not in cache:
                    renders = render(N_CANDIDATE_SEEDS, blocking=True, aim_point=pred_aim, surfaces=surfaces_for(state))
                    cache[key] = (chi2(g, model_image(renders, unblocked.mu, desc), weight),
                                  float(np.mean([b for _, b in renders]) * 100))
                return cache[key]

            chi2_unblocked = chi2(g, p0, weight)
            best_chi2, best_bf, state = np.inf, 0.0, None
            for start in states:  # multi-start: all stowed, all aimed at each target
                cur = {row: start for row in blockers}
                cur_chi2, cur_bf = evaluate(cur)
                for _ in range(SWEEPS):
                    for row in blockers:
                        for st in states:
                            trial = {**cur, row: st}
                            c, b = evaluate(trial)
                            if c < cur_chi2:
                                cur, cur_chi2, cur_bf = trial, c, b
                if cur_chi2 < best_chi2:
                    state, best_chi2, best_bf = cur, cur_chi2, cur_bf
            est = best_bf if best_chi2 < chi2_unblocked else 0.0

            truth_chi2, matters = None, {}
            if gt_surfaces is not None:
                renders = render(N_CANDIDATE_SEEDS, blocking=True, aim_point=pred_aim, surfaces=gt_surfaces)
                truth_chi2 = chi2(g, model_image(renders, unblocked.mu, desc), weight)
                for row in blockers:
                    if true_state[row] == "stow":
                        continue
                    alone = {b: "stow" for b in blockers}
                    alone[row] = (aimed_at_points({row: points[row]})[row]
                                  if kind == "off-list" else true_state[row])
                    _, bf_alone = r.render(sun, blockers, None, True, seed=seed, aim_point=pred_aim,
                                           surfaces=surfaces_for(alone))
                    seed += 1
                    if bf_alone * 100 > MATTERS_PCT:
                        matters[hg.names[row]] = {"true": true_state[row], "fitted": state[row],
                                                  "alone_pct": bf_alone * 100}

            rec = {"kind": kind, "blocked_pct": bf * 100.0, "estimated_pct": est, "gated": gated,
                   "true_sun": true_sun, "sun_fit": s_hat, "pointing_mrad": mag,
                   "true_state": {hg.names[k]: v for k, v in true_state.items()},
                   "fitted_state": {hg.names[k]: v for k, v in state.items()},
                   "chi2_unblocked": chi2_unblocked, "chi2_best": best_chi2, "chi2_truth": truth_chi2,
                   "blockers_that_matter": matters, "n_candidates": len(cache)}
            records.append(rec)
            log.info(f"[{pose}] {j + 1}/{len(jobs)} ({time.time() - t0:.0f}s) {kind:9} true={bf * 100:5.1f}% "
                     f"est={est:5.1f}% gated={gated} chi2 best/truth={best_chi2:.3g}/{truth_chi2 if truth_chi2 is None else f'{truth_chi2:.3g}'} "
                     f"matters={ {k: (v['true'], v['fitted']) for k, v in matters.items()} }")
        r.set_sunshape(NOMINAL)
        all_records[pose] = {"sun_azimuth_deg": info["sun_azimuth_deg"], "sun_elevation_deg": info["sun_elevation_deg"],
                             "blockers": blocker_names, "states": states, "records": records}
        (args.dir / "pose_fit_records.json").write_text(json.dumps(all_records, indent=1))

    summary = summarise(all_records)
    (args.dir / "pose_fit_summary.json").write_text(json.dumps(summary, indent=2))
    _plot(all_records, summary, args.dir / f"{HELIOSTAT_ID.lower()}_blocking_pose_fit.png")
    log.info(f"wrote {args.dir}")


def summarise(all_records: dict) -> dict:
    out = {}
    for pose, data in all_records.items():
        recs = data["records"]
        res = {}
        for kind in N_SAMPLES:
            g = [x for x in recs if x["kind"] == kind]
            if not g:
                continue
            err = np.array([x["estimated_pct"] - x["blocked_pct"] for x in g])
            flagged = [x for x in g if x["gated"]]
            err_f = np.array([x["estimated_pct"] - x["blocked_pct"] for x in flagged]) if flagged else np.array([])
            m = [v for x in g for v in x["blockers_that_matter"].values()]
            res[kind] = {
                "n": len(g), "gated_rate": float(np.mean([x["gated"] for x in g])),
                "abs_error_median": float(np.median(np.abs(err))), "abs_error_p90": float(np.quantile(np.abs(err), 0.9)),
                "flagged_abs_error_median": float(np.median(np.abs(err_f))) if len(err_f) else None,
                "flagged_abs_error_p90": float(np.quantile(np.abs(err_f), 0.9)) if len(err_f) else None,
                "fit_reaches_truth_chi2": float(np.mean([x["chi2_best"] <= 1.05 * x["chi2_truth"] for x in g
                                                          if x["chi2_truth"] is not None])) if kind != "unblocked" else None,
                "state_accuracy_mattering_blockers": float(np.mean([v["true"] == v["fitted"] for v in m]))
                if m and kind == "in-list" else None,
                "n_mattering_blockers": len(m),
            }
            # Gated vs true blocking: detection rate for samples with >= 8 % true blocking.
            big = [x for x in g if x["blocked_pct"] >= 8.0]
            res[kind]["gated_rate_if_ge8pct"] = float(np.mean([x["gated"] for x in big])) if big else None
        out[pose] = res
        log.info(f"[{pose}] " + " | ".join(
            f"{k}: n={v['n']} flagged={v['gated_rate']:.2f} (>=8%: {v['gated_rate_if_ge8pct']}) "
            f"|err| med/p90={v['abs_error_median']:.1f}/{v['abs_error_p90']:.1f} "
            f"flagged |err| med/p90={v['flagged_abs_error_median']}/{v['flagged_abs_error_p90']} "
            f"reach-truth={v['fit_reaches_truth_chi2']} state-acc={v['state_accuracy_mattering_blockers']}"
            for k, v in res.items()))
    return out


def _plot(all_records: dict, summary: dict, out: pathlib.Path) -> None:
    poses = list(all_records)
    fig, axes = plt.subplots(1, len(poses), figsize=(5.2 * len(poses), 5.6), squeeze=False)
    for j, pose in enumerate(poses):
        ax = axes[0, j]
        recs = all_records[pose]["records"]
        lim = max(46.0, max(x["blocked_pct"] for x in recs) + 3, max(x["estimated_pct"] for x in recs) + 3)
        ax.plot([0, lim], [0, lim], color="black", lw=0.8)
        ax.fill_between([0, lim], [-5, lim - 5], [5, lim + 5], color="0.88", zorder=0)
        for kind, style in KIND_STYLE.items():
            g = [x for x in recs if x["kind"] == kind]
            for gated in (True, False):
                h = [x for x in g if x["gated"] == gated]
                if not h:
                    continue
                ax.scatter([x["blocked_pct"] for x in h], [x["estimated_pct"] for x in h], s=26, alpha=0.8,
                           marker=style["marker"], facecolor=style["color"] if gated else "none",
                           edgecolor=style["color"], lw=1.0,
                           label=f"{kind}, {'flagged' if gated else 'not flagged'}")
        s = summary[pose]
        txt = "\n".join(
            f"{k}: |err| median {v['abs_error_median']:.1f}, p90 {v['abs_error_p90']:.1f}"
            + (f"; state acc. {v['state_accuracy_mattering_blockers']:.0%}"
               if v.get("state_accuracy_mattering_blockers") is not None else "")
            for k, v in s.items() if k != "unblocked")
        ax.text(0.98, 0.03, txt, transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5,
                bbox=dict(facecolor="white", alpha=0.85, edgecolor="0.7"))
        ax.set_xlim(-1.5, lim)
        ax.set_ylim(-1.5, lim)
        ax.set_aspect("equal")
        ax.set_xlabel("true blocked rays [%]")
        ax.set_title(f"{pose}: az {all_records[pose]['sun_azimuth_deg']:.0f}, "
                     f"el {all_records[pose]['sun_elevation_deg']:.0f} deg\nblockers "
                     + ", ".join(all_records[pose]["blockers"]), fontsize=10)
        ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel("estimated blocked rays [%] (best-fitting neighbour poses)")
    axes[0, 0].legend(fontsize=7, loc="upper left")
    fig.suptitle(f"{HELIOSTAT_ID}: fitting neighbour poses (stow / aimed at one of 4 targets) to the blocked flux "
                 f"(grey band = +-5 %; filled = flagged by the detection gate)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=140)
    plt.close(fig)
    log.info(f"wrote {out}")


if __name__ == "__main__":
    main()
