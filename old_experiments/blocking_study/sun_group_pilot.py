"""Recover four known sun widths from real-session synthetic geometries.

Generate seeded, perturbed truth images with deflectometry, with and without
maximum blocking over the existing seven-tilt grid. Compare independent and
shared variance fits using the same cached curves. No model training.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import copy
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import time
import types

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "new_outputs/realdata_controls/sun_group_pilot"
HELIOSTATS = ("BA72", "BE35", "BE25")
TRIALS = (1.0, 2.0, 2.4, 3.0, 3.4, 4.0, 4.4, 5.0)
FIT_BOUNDS = (1.0, 5.0)
TILTS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6)
SEEDS = 4
NONLINEAR_TOL = 0.02


def atomic_json(path: Path, value: object) -> None:
    """Replace a result file atomically."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def key_for(group: int, photo: dict) -> str:
    """Return the stable identity of one observation geometry."""
    return f"g{group}_{photo['heliostat']}_{photo['split']}_{photo['index']:02d}"


def quantize(image: np.ndarray) -> np.ndarray:
    """Normalize and quantize a synthetic exposure like a calibration PNG."""
    maximum = image.max()
    if maximum <= 0 or not np.isfinite(maximum):
        raise ValueError("Synthetic spot misses the target or contains invalid pixels")
    return np.round(np.clip(image / maximum, 0, 1) * 255) / 255


def build_truth(nominal_renderer, hd, hid: str):
    """Create a separately loaded renderer and perturb it before generation."""
    import torch

    r = hd.renderer()
    gen = hd.gen
    path = OUT / "perturbations" / f"{hid}.json"
    if path.exists():
        perturbation = json.loads(path.read_text())
    else:
        # Stable, process-independent extension of the existing seed-42 scheme.
        name_seed = int.from_bytes(hashlib.sha256(hid.encode()).digest()[:4], "little")
        rng = np.random.default_rng(np.random.SeedSequence([42, name_seed]))
        perturbation = {
            key: rng.uniform(-gen.PERTURB_BOUNDS[key], gen.PERTURB_BOUNDS[key], shape).tolist()
            for key, shape in gen._PERT_SHAPES.items()
        }
        atomic_json(path, perturbation)
    base = gen.apply_perturbation(r.hg.kinematics, perturbation, r.hel_idx, r.device)

    def align(self, sun, aim_point=None):
        self.hg.activate_heliostats(active_heliostats_mask=self.mask, device=self.device)
        kin = self.hg.kinematics
        kin.active_heliostat_positions = kin.active_heliostat_positions + torch.cat(
            [base[self.hel_idx:self.hel_idx + 1], torch.zeros(1, 1, device=self.device)], dim=1
        )
        self.hg.align_surfaces_with_incident_ray_directions(
            aim_points=(self.aim_point if aim_point is None else aim_point).view(1, 4),
            incident_ray_directions=sun,
            active_heliostats_mask=self.mask,
            device=self.device,
        )

    r._align = types.MethodType(align, r)
    # Verify that the fitting model remains unperturbed and separate.
    assert r.hg is not nominal_renderer.hg
    assert not torch.equal(r.hg.kinematics.rotation_deviation_parameters,
                           nominal_renderer.hg.kinematics.rotation_deviation_parameters)
    return r, base


def generate(r, base_offset, cal: dict, width: float, seed: int, bm, identify):
    """Render a clean exposure and its maximum-blocked twin with paired seeds."""
    import torch

    tt = int(cal["target_area_index"])
    sun = torch.tensor(cal["incident_ray_direction"], dtype=torch.float, device=r.device).view(1, 4)
    aim = torch.tensor(cal["focal_spot_enu"], dtype=torch.float, device=r.device).view(1, 4)
    r.set_sunshape(width)

    def renders(surfaces=None):
        images, fractions = [], []
        for j in range(SEEDS):
            image, blocked = r.render(sun, [], None, surfaces is not None,
                                      seed=seed+j, blur_sigma=0, aim_point=aim,
                                      target_index=tt, surfaces=surfaces)
            images.append(image)
            fractions.append(blocked)
        # Normalize once after accumulating equal exposures, then quantize.
        return quantize(np.mean(images, axis=0)), float(np.mean(fractions))

    clean, _ = renders()
    rows = identify(r.scenario, r.hg, r.hel_idx, sun[0], tt, aim, r.device)
    receiver = r.scenario.solar_tower.target_name_to_index["receiver"]
    with torch.no_grad():
        baseline = bm.aimed_neighbour_surfaces(
            r.hg, r.scenario, sun[0], tt, r.device,
            target_index_override=receiver,
        )
    los = aim[0, :3].detach().cpu() - r.hg.positions[r.hel_idx, :3].detach().cpu() - base_offset[r.hel_idx].cpu()
    best = None
    fractions = []
    for tilt in TILTS:
        surfaces = baseline.clone()
        for row in rows:
            surfaces[row] = bm.manually_rotated_surfaces(
                r.hg, row, bm.blocker_rotation_facing_direction(los, tilt)
            ).to(r.device)
        flux, fraction = renders(surfaces)
        fractions.append(dict(tilt=tilt, blocked_pct=100*fraction))
        if best is None or fraction > best[0]:
            best = (fraction, tilt, flux)
    if best is None or best[0] <= 0:
        raise ValueError("Selected geometry has no blocking on the prescribed tilt grid")
    return clean, best[2], dict(
        blocked_pct=100*best[0], best_tilt=best[1], candidates=fractions,
        neighbour_names=[r.hg.names[row] for row in rows],
    )


def variance_curve(r, cal: dict, observation: np.ndarray, bm) -> dict:
    """Fit centroid per observation, then measure variance versus trial sun width."""
    import torch

    tt = int(cal["target_area_index"])
    w, h = bm.target_plate_dimensions(r.scenario, tt)
    desc = lambda image: bm.ShapeDescriptor(image, w, h)
    gt = desc(observation)
    sun = torch.tensor(cal["incident_ray_direction"], dtype=torch.float, device=r.device).view(1, 4)
    aim = torch.tensor(cal["focal_spot_enu"], dtype=torch.float, device=r.device).view(1, 4)

    def renders():
        frames = []
        for j in range(SEEDS):
            f, _ = r.render(sun, [], None, False, seed=int(os.environ.get("SUN_GROUP_FIT_SEED", "920000"))+j,
                            blur_sigma=0, aim_point=aim, target_index=tt)
            frames.append(quantize(f))
        return frames

    # The same nominal-model centroid-refinement rule is used for both fit methods.
    # Truth width is never supplied to this function.
    r.set_sunshape(bm.CALIBRATED_SUNSHAPE_STD_MRAD)
    centre = desc(np.mean(renders(), axis=0)).mu
    cols = []
    for axis in (0, 2):
        saved = aim.clone()
        aim[0, axis] += bm.AIM_STEP_M
        cols.append((desc(np.mean(renders(), axis=0)).mu-centre)/bm.AIM_STEP_M)
        aim = saved
    jac = np.linalg.inv(np.column_stack(cols))
    for _ in range(bm.AIM_ITERATIONS):
        delta = jac @ (gt.mu-desc(np.mean(renders(), axis=0)).mu)
        aim[0, 0] += float(delta[0])
        aim[0, 2] += float(delta[1])
    remaining = float(np.linalg.norm(gt.mu-desc(np.mean(renders(), axis=0)).mu))
    values = []
    for width in TRIALS:
        r.set_sunshape(width)
        values.append(float(np.mean([bm.stat_variance(desc(f)) for f in renders()])))
    # Match the existing 2.4/3.4/4.4 mrad variance-versus-squared-width fit,
    # then check its adequacy across the wider requested 1-5 mrad domain.
    ix = [TRIALS.index(x) for x in bm.DET_CURVE_SUNS]
    slope, intercept = np.polyfit(np.square(np.array(TRIALS)[ix]), np.array(values)[ix], 1)
    linear = slope*np.square(TRIALS)+intercept
    relative_residual = float(np.max(np.abs(linear-values)/np.maximum(values, 1e-12)))
    mode = "linear_squared_width" if slope > 0 and relative_residual <= NONLINEAR_TOL else "interpolated_variance_curve"
    edge = float(max(observation[0].max(), observation[-1].max(), observation[:, 0].max(), observation[:, -1].max())/observation.max())
    return dict(
        observed_variance=float(bm.stat_variance(gt)), trial_widths=list(TRIALS),
        trial_variances=values, slope=float(slope), intercept=float(intercept),
        linear_max_relative_residual=relative_residual, mode=mode,
        remaining_centroid_m=remaining, edge_peak_fraction=edge,
    )


def prediction(curve: dict, width):
    """Evaluate the same variance response for the independent and shared fit."""
    if curve["mode"] == "linear_squared_width":
        return curve["slope"]*np.square(width)+curve["intercept"]
    from scipy.interpolate import PchipInterpolator
    return PchipInterpolator(np.square(curve["trial_widths"]), curve["trial_variances"])(np.square(width))


def estimate(curves: list[dict]) -> dict:
    """Minimize relative variance residuals over one or several observations."""
    from scipy.optimize import minimize_scalar

    def loss(width):
        return sum(((prediction(c, width)-c["observed_variance"])/c["observed_variance"])**2 for c in curves)/len(curves)
    grid = np.linspace(*FIT_BOUNDS, 1001)
    losses = loss(grid)
    j = int(np.argmin(losses))
    if j in (0, len(grid)-1):
        width = float(grid[j])
    else:
        fit = minimize_scalar(loss, bounds=(grid[j-1], grid[j+1]), method="bounded")
        assert fit.success
        width = float(fit.x)
    return dict(width_mrad=width, loss=float(loss(width)), at_bound=abs(width-FIT_BOUNDS[0])<1e-4 or abs(width-FIT_BOUNDS[1])<1e-4)


def worker(hid: str) -> None:
    """Generate and fit every selected observation for one heliostat."""
    import gain_score as gs

    gs._imports()
    logging.disable(logging.INFO)
    model = gs.hd.renderer()
    truth, base = build_truth(model, gs.hd, hid)
    groups = json.loads((OUT/"groups.json").read_text())
    for group in groups:
        for photo in group["photos"]:
            if photo["heliostat"] != hid:
                continue
            key = key_for(group["group"], photo)
            dest = OUT/"records"/f"{key}.json"
            if dest.exists():
                print(key, "reused", flush=True)
                continue
            start = time.monotonic()
            source = gs.bm.root(0)/"real_photos/dataset"/photo["split"]/hid/f"{photo['index']:04d}"
            cal = json.loads((source/"calibration_properties.json").read_text())
            seed = 910000+int.from_bytes(hashlib.sha256(key.encode()).digest()[:3], "little")
            clean, blocked, details = generate(truth, base, cal, group["true_sun_mrad"], seed, gs.bm, gs.identify_blockers)
            np.savez_compressed(OUT/"images"/f"{key}.npz", clean=clean, blocked=blocked)
            for name, image in (("clean", clean), ("blocked", blocked)):
                Image.fromarray(np.round(np.flipud(image)*255).astype(np.uint8)).save(OUT/"images"/f"{key}_{name}.png")
            curves = {"clean": variance_curve(model, cal, clean, gs.bm),
                      "blocked": variance_curve(model, cal, blocked, gs.bm)}
            fits = {name: estimate([curve]) for name, curve in curves.items()}
            record = dict(key=key, group=group["group"], heliostat=hid, photo=photo,
                          true_sun_mrad=group["true_sun_mrad"], blocking=details,
                          curves=curves, independent=fits, seconds=time.monotonic()-start,
                          generation_seed=seed)
            atomic_json(dest, record)
            print(key, f"blocked {details['blocked_pct']:.2f}%", "individual", fits,
                  f"{record['seconds']:.0f}s", flush=True)


def report() -> None:
    """Create the recovery, bias and blocking-level plots and markdown report."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = json.loads((OUT/"groups.json").read_text())
    records = {p.stem: json.loads(p.read_text()) for p in (OUT/"records").glob("*.json")}
    assert len(records) == 13, len(records)
    # Primary comparison must retain the user's current three-point variance
    # estimator. Keep the interpolation safeguard only as a sensitivity check.
    checked_records = copy.deepcopy(records)
    for record in records.values():
        for kind, curve in record["curves"].items():
            curve["diagnostic_mode"] = curve["mode"]
            curve["mode"] = "linear_squared_width"
            record["independent"][kind] = estimate([curve])
    conditions = ("none", "one", "two", "all")
    summaries = []
    for group in groups:
        photos = group["photos"]
        first = group["blocked_photo"]
        ordered = sorted(photos, key=lambda p: (not(p["heliostat"]==first["heliostat"] and p["split"]==first["split"] and p["index"]==first["index"]), p["timestamp"]))
        for condition in conditions:
            n = {"none": 0, "one": 1, "two": 2, "all": len(photos)}[condition]
            affected = {key_for(group["group"], p) for p in ordered[:n]}
            selected = []
            for photo in photos:
                key = key_for(group["group"], photo)
                row = records[key]
                kind = "blocked" if key in affected else "clean"
                selected.append(dict(key=key, heliostat=photo["heliostat"], kind=kind,
                                     curve=row["curves"][kind], independent=row["independent"][kind]["width_mrad"]))
            fit = estimate([s["curve"] for s in selected])
            truth = group["true_sun_mrad"]
            for item in selected:
                item["shared_relative_variance_residual"] = float((prediction(item["curve"],fit["width_mrad"])-item["curve"]["observed_variance"])/item["curve"]["observed_variance"])
            summaries.append(dict(group=group["group"], condition=condition, blocked_photos=n,
                                  photos=len(photos), true_sun_mrad=truth, shared=fit,
                                  independent_mae=float(np.mean([abs(s["independent"]-truth) for s in selected])),
                                  shared_absolute_error=abs(fit["width_mrad"]-truth), observations=selected))
    atomic_json(OUT/"fits.json", summaries)
    checked_summaries = []
    for row in summaries:
        curves = [checked_records[x["key"]]["curves"][x["kind"]] for x in row["observations"]]
        fit = estimate(curves)
        checked_summaries.append(dict(group=row["group"], condition=row["condition"],
                                      true_sun_mrad=row["true_sun_mrad"],
                                      original_shared=row["shared"]["width_mrad"],
                                      curve_checked_shared=fit["width_mrad"]))
    atomic_json(OUT/"curve_sensitivity.json", checked_summaries)
    colors = {"BA72": "#7A4FBF", "BE35": "#00A6D6", "BE25": "#E8A317"}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=False)
    for ax, group in zip(axes.ravel(), groups):
        rows = [s for s in summaries if s["group"]==group["group"]]
        ax.axhline(group["true_sun_mrad"], color="#777", ls="--", lw=1.4, label="known true width")
        for j, row in enumerate(rows):
            for i, observation in enumerate(row["observations"]):
                offset = (i-(len(row["observations"])-1)/2)*.065
                ax.scatter(j+offset, observation["independent"], color=colors[observation["heliostat"]],
                           marker="x" if observation["kind"]=="blocked" else "o", s=55,
                           label=observation["heliostat"] if j==0 else None)
        ax.plot(range(4), [r["shared"]["width_mrad"] for r in rows], color="#222", marker="D", lw=1.8, label="shared fit")
        ax.set_title(f"Group {group['group']}: {len(group['photos'])} photos, true width {group['true_sun_mrad']:.2f} mrad")
        ax.set_xticks(range(4), ["none", "one", "two", "all"])
        ax.set_xlabel("Photos replaced by maximum-blocked twins")
        ax.set_ylabel("Estimated Gaussian sun width (mrad)")
        shown = [group["true_sun_mrad"]] + [r["shared"]["width_mrad"] for r in rows] + [o["independent"] for r in rows for o in r["observations"]]
        midpoint = (max(shown)+min(shown))/2
        halfspan = max(.15, (max(shown)-min(shown))*.7)
        ax.set_ylim(midpoint-halfspan, midpoint+halfspan)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(.5, 0))
    fig.suptitle("Sun-width recovery: per-photo versus shared variance fits\nDots: clean; crosses: blocked; each twin is reused unchanged; panels have separate vertical scales", fontsize=13)
    fig.tight_layout(rect=(0,.06,1,.92))
    fig.savefig(OUT/"sun_width_recovery.png", dpi=170)

    fig2, ax = plt.subplots(figsize=(11, 4.5))
    items = sorted(records.values(), key=lambda r:(r["group"],r["photo"]["timestamp"]))
    labels = [f"G{r['group']} {r['heliostat']}\n{r['photo']['split']} #{r['photo']['index']}" for r in items]
    values = [r["blocking"]["blocked_pct"] for r in items]
    bars = ax.bar(range(len(items)), values, color=[colors[r["heliostat"]] for r in items])
    for bar, value in zip(bars, values):
        ax.text(bar.get_x()+bar.get_width()/2,value+.6,f"{value:.1f}%",ha="center",fontsize=9)
    ax.set_xticks(range(len(items)), labels, fontsize=8)
    ax.set_ylabel("Rays blocked (%)");ax.set_ylim(0,max(values)*1.18)
    ax.set_title("Actual blocking selected from the seven-tilt worst-case pose grid")
    ax.spines[["top","right"]].set_visible(False)
    fig2.tight_layout();fig2.savefig(OUT/"blocking_levels.png",dpi=170)

    lines = ["# Shared sun-width fitting under maximum blocking", "",
             "Four actual 30-minute acquisition groups define 13 geometries across BA72, BE35 and BE25. Known Gaussian angular widths are 2, 8/3, 10/3 and 4 mrad. These are assigned synthetic truths, not measurements of the sun at those real acquisition times.",
             "26 unique images: 13 clean and 13 maximum-blocked twins, reused across four nested conditions (52 observation entries). Deflectometry surfaces are used. Seeded kinematic perturbations are applied before generation; fitting starts from a separate nominal model and refines centroids. No reconstruction training. All renders use 100x100 surface points per facet and 10 rays; four ray seeds are averaged per image and candidate.",
             "The same generated clean/blocked pair shares ray seeds, truth geometry and sun width. Candidate neighbours are selected geometrically; the maximum is over common tilts 0.0-0.6 in 0.1 steps, not all physically possible neighbour configurations.",
             "Both primary fit methods use the current full-image variance estimator: the three-point linear variance-versus-squared-width model at 2.4, 3.4 and 4.4 mrad, bounded at 1-5 mrad. Additional trial widths check this approximation across the wider domain. A separate sensitivity analysis replaces inaccurate curves (maximum relative error >2%) with interpolation in BOTH methods; that analysis does not replace the primary results.", "",
             "| Group | Condition | Blocked / photos | True width | Shared estimate | Independent mean absolute error | Shared absolute error |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for r in summaries:
        lines.append(f"| {r['group']} | {r['condition']} | {r['blocked_photos']}/{r['photos']} | {r['true_sun_mrad']:.3f} | {r['shared']['width_mrad']:.3f} | {r['independent_mae']:.3f} | {r['shared_absolute_error']:.3f} |")
    lines += ["", "## Change relative to the clean fit", "",
              "| Group | Condition | Shared shift | Mean absolute per-photo shift |",
              "|---|---|---:|---:|"]
    for g in groups:
        rr=[r for r in summaries if r["group"]==g["group"]]
        clean=rr[0];individual={x["key"]:x["independent"] for x in clean["observations"]}
        for r in rr[1:]:
            shift=np.mean([abs(x["independent"]-individual[x["key"]]) for x in r["observations"]])
            lines.append(f"| {g['group']} | {r['condition']} | {r['shared']['width_mrad']-clean['shared']['width_mrad']:+.3f} | {shift:.3f} |")
    lines += ["", "## Actual blocking levels", "", "| Group | Heliostat | Split / index | Selected tilt | Rays blocked |", "|---|---|---|---:|---:|"]
    for r in items:
        lines.append(f"| {r['group']} | {r['heliostat']} | {r['photo']['split']} / {r['photo']['index']} | {r['blocking']['best_tilt']:.1f} | {r['blocking']['blocked_pct']:.2f}% |")
    curves=[c for r in items for c in r["curves"].values()]
    lines += ["", "## Diagnostics", "",
              f"Curves flagged for the separate interpolation sensitivity check: {sum(c['diagnostic_mode']=='interpolated_variance_curve' for c in curves)} of {len(curves)}.",
              f"Largest remaining centroid mismatch: {max(c['remaining_centroid_m'] for c in curves):.4f} m.",
              f"Number of independent fits at a search bound: {sum(f['at_bound'] for r in items for f in r['independent'].values())}.",
              "A shared fit is not guaranteed robust when several observations are blocked. These small groups test recovery under controlled synthetic assumptions; camera and other real-data discrepancies are not included. Per-observation residuals are saved in fits.json.",
              f"Sum of per-photo worker times (including paired generation and fits): {sum(r['seconds'] for r in items)/60:.1f} minutes; wall time is recorded separately in run_status.json."]
    lines += ["", "## Separate sensitivity check: interpolation where the wider curve is nonlinear", "",
              "Primary results above always use the original estimator. This secondary comparison checks whether its linear-response approximation affects the shared estimates.", "",
              "| Group | Condition | Original shared estimate | Curve-checked shared estimate |",
              "|---|---|---:|---:|"]
    for row in checked_summaries:
        lines.append(f"| {row['group']} | {row['condition']} | {row['original_shared']:.3f} | {row['curve_checked_shared']:.3f} |")
    (OUT/"RESULTS.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines), flush=True)


def launch(hid: str) -> str:
    """Launch one heliostat worker in the three-process pool."""
    env = dict(os.environ, BLOCKMIX_HID=hid,
               BLOCKMIX_TAG="ba72_hr" if hid=="BA72" else f"{hid.lower()}_real",
               BLOCKMIX_SCREEN="1", MPLCONFIGDIR="/private/tmp/thesis-mpl")
    with (OUT/f"{hid}.log").open("a") as log:
        subprocess.run([sys.executable, __file__, "worker", hid], env=env,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    return hid


def main() -> None:
    """Queue after the one-draw detector experiment, then run and report."""
    for folder in ("images", "records", "perturbations"):
        (OUT/folder).mkdir(parents=True, exist_ok=True)
    if len(sys.argv)>1:
        if sys.argv[1]=="worker":worker(sys.argv[2])
        elif sys.argv[1]=="report":report()
        return
    previous=ROOT/"new_outputs/realdata_controls/core_edge/gain/core_one_draw"
    while not (previous/"RESULTS.md").exists():
        atomic_json(OUT/"run_status.json", dict(state="queued_after_BA72_core_comparison"))
        time.sleep(5)
    start=time.monotonic()
    atomic_json(OUT/"run_status.json",dict(state="running",heliostats=list(HELIOSTATS)))
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            for hid in pool.map(launch, HELIOSTATS):print(hid,"complete",flush=True)
        report()
    except Exception as exc:
        atomic_json(OUT/"run_status.json",dict(state="failed",error=str(exc),wall_minutes=(time.monotonic()-start)/60))
        raise
    atomic_json(OUT/"run_status.json",dict(state="complete",unique_images=26,observations_compared=52,wall_minutes=(time.monotonic()-start)/60))


if __name__=="__main__":main()
