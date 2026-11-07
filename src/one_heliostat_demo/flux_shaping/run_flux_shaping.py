"""Two heliostats, one desired flux distribution: which loss gets closest?

Question
--------
Given a desired flux distribution on the target, optimize the MOTOR POSITIONS of two heliostats so
that their combined flux matches it. The centroid loss (ARTIST's FocalSpotLoss) can only ask for a
single point, so this is a task the state-of-the-art calibration objective cannot express; the
comparison makes that concrete instead of asserting it.

Losses under test (the data term; the peak-flux, spillage and power constraints are identical for
all of them, see `artist_extensions/flux_aim_optimizer.py`):
    projection  MultiScaleProjectionLoss, projections only (our loss)
    pixel       sum-normalized squared error (as in the calibration experiments)
    centroid    squared distance between the combined flux's centre of mass and the target's

Evaluation, none of which is one of the training losses except where noted:
    peak flux          highest achieved flux density, and the % over the limit (the overheating
                       criterion), plus the area fraction above the limit
    spillage           1 - intercept factor, the share of reflected power missing the target
    power on target    kW, against the desired total
    total variation    0.5 * sum |p - q| of the normalized images: the fraction of flux that sits
                       in the wrong place (close in spirit to the pixel loss)
    W1 east / up       how far the flux would have to move to match, in cm, per axis
                       (close in spirit to the projection loss)

Usage
-----
    python run_flux_shaping.py --scenario be25_be37 --target flat_top
    python run_flux_shaping.py --scenario be25_be37 --target two_lobe --losses projection,pixel
"""
from __future__ import annotations

import argparse
import json
import logging
import pathlib
import sys

import numpy as np
import torch

_here = pathlib.Path(__file__).resolve().parent
_src = _here.parents[1]
_blocking = _src / "one_heliostat_demo" / "blocking_study"
for _p in (str(_src), str(_blocking), str(_here)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import h5py  # noqa: E402
from artist.flux import get_center_of_mass  # noqa: E402
from artist.optim.loss import KLDivergenceLoss  # noqa: E402  (ARTIST's own aiming loss)
from artist.scenario.scenario import Scenario  # noqa: E402
from artist.util import indices  # noqa: E402
from artist.util import get_device, set_logger_config  # noqa: E402

from artist_extensions.flux_aim_optimizer import FluxAimOptimizer  # noqa: E402
from artist_extensions.projection_loss import MultiScaleProjectionLoss  # noqa: E402
from be25_centroid_scatter_no_blocking import (  # noqa: E402
    apply_sunshape, calibrated_sunshape_std_mrad,
)
from validate_blocking_flux import load_train_sun_positions  # noqa: E402
import loss_axis_bias as lab  # noqa: E402  (shared image preprocessing)

log = logging.getLogger(__name__)

_ROOT = _here.parents[2]
SCENARIO_ROOT = _ROOT / "scenarios" / "flux_shaping"
OUT_ROOT = _ROOT / "new_outputs" / "flux_shaping"
TARGET_NAME = "solar_tower_juelich_lower"
RESOLUTION = 256
SURFACE_POINTS = 25
RAYS = 10
DNI = 1000.0
# Local flux limit (the overheating constraint), as a fraction of the peak the two heliostats
# produce when both aim at the target centre: that concentrated case is what spreading must avoid.
MAX_FLUX_FRACTION = 0.5
EPOCHS = 150
LR = 0.05
LOSSES = ("projection", "pixel", "kl", "centroid")
# Shared image preprocessing before every loss, identical for the desired and the achieved image:
# min-max normalize, 2 bilinear up/down rounds, Gaussian sigma 4.5, min-max again
# (`loss_axis_bias.preprocess`, sigma set by matching real PAINT images). The physical constraints
# (peak flux, spillage, power) always use the RAW flux, since preprocessing discards the W/m2 scale.
PREPROC_SIGMA = 4.5
# "rendered_*" targets are built by RENDERING the same heliostats with the same sun at chosen
# offsets, so the desired distribution has the same spot size as anything the optimizer can produce
# and is achievable by construction. The analytic targets are wishes that may not be reachable.
TARGETS = ("rendered_pair", "rendered_spread", "rendered_random", "flat_top", "two_lobe")
# Half-extent of the region the random aim points are drawn from [m], east and up. Kept inside
# the plate by about a spot radius so the desired distribution does not spill by construction.
RANDOM_AIM_HALF_SPAN = (2.5, 2.0)
def rendered_offsets(kind: str, n: int, seed: int = 0) -> list[tuple[float, float]]:
    """Aim offsets from the target centre [m], for n heliostats.

    rendered_pair   : the heliostats split into two groups 3 m apart (two lobes)
    rendered_spread : aim points on an ellipse, one per heliostat (a ring of flux)
    rendered_random : an independent random aim point per heliostat, the unstructured case
    """
    if kind == "rendered_pair":
        half = (n + 1) // 2
        return [(-1.5, 0.0)] * half + [(1.5, 0.0)] * (n - half)
    if kind == "rendered_spread":
        out = []
        for i in range(n):
            angle = 2 * np.pi * i / n + np.pi / 4
            out.append((1.5 * float(np.cos(angle)), 1.1 * float(np.sin(angle))))
        return out
    if kind == "rendered_random":
        rng = np.random.default_rng(seed)
        span_e, span_u = RANDOM_AIM_HALF_SPAN
        draw = rng.uniform(-1.0, 1.0, size=(n, 2))
        return [(float(span_e * a), float(span_u * b)) for a, b in draw]
    raise ValueError(kind)


# --------------------------------------------------------------------------- #
# Desired distributions                                                        #
# --------------------------------------------------------------------------- #
def trapezoid(width: int, plateau: int, slope: int, device) -> torch.Tensor:
    x = torch.arange(width, device=device, dtype=torch.float32) - (width - 1) / 2
    half = plateau / 2
    return ((half + slope - x.abs()) / slope).clamp(0.0, 1.0)


def make_rendered_target(kind: str, probe, device, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Desired distribution built by rendering the heliostats at fixed offsets from the centre.

    Same sun, same surfaces, same ray tracer as the prediction, so the desired image cannot differ
    in spot size, and the offsets used are returned as the ground-truth aiming to compare against.
    """
    offsets = rendered_offsets(kind, probe.n_active, seed)
    motors = probe.motors_for_offsets(offsets)
    with torch.no_grad():
        flux, _ = probe.render(motors)
    return flux.detach(), motors


def make_target(kind: str, power_w: float, plate_dims, device) -> torch.Tensor:
    """Desired flux density [H, W] in W/m^2, carrying `power_w` watts in total."""
    h = w = RESOLUTION
    px_m_e = float(plate_dims[0]) / w
    px_m_u = float(plate_dims[1]) / h
    if kind == "flat_top":
        # ~3.5 m x 2.5 m plateau with soft edges: spread the flux instead of concentrating it
        e = trapezoid(w, int(3.5 / px_m_e), int(1.0 / px_m_e), device)
        u = trapezoid(h, int(2.5 / px_m_u), int(1.0 / px_m_u), device)
        img = u[:, None] * e[None, :]
    elif kind == "two_lobe":
        # two separated blobs 3 m apart: needs the two heliostats to split up
        yy, xx = torch.meshgrid(
            torch.arange(h, device=device, dtype=torch.float32),
            torch.arange(w, device=device, dtype=torch.float32),
            indexing="ij",
        )
        img = torch.zeros(h, w, device=device)
        for sign in (-1.0, 1.0):
            cx = (w - 1) / 2 + sign * (1.5 / px_m_e)
            cy = (h - 1) / 2
            img = img + torch.exp(
                -(((xx - cx) * px_m_e) ** 2 + ((yy - cy) * px_m_u) ** 2) / (2 * 0.7 ** 2)
            )
    else:
        raise ValueError(kind)
    pixel_area = px_m_e * px_m_u
    return img / (img.sum() * pixel_area) * power_w


# --------------------------------------------------------------------------- #
# Losses                                                                       #
# --------------------------------------------------------------------------- #
def build_losses(device, preprocess: bool = True):
    projection = MultiScaleProjectionLoss(projection_weight=1.0).to(device)
    if preprocess:
        lab.PREPROC, lab.PREPROC_SIGMA = "denoise", PREPROC_SIGMA
    else:
        lab.PREPROC = "blur"

    def prep(x):
        return lab.preprocess(x)

    def projection_loss(pred, target):
        return projection(pred.unsqueeze(0), target.unsqueeze(0))[0]

    def pixel_loss(pred, target):
        p = pred / pred.sum().clamp_min(1e-12)
        t = target / target.sum().clamp_min(1e-12)
        return ((p - t) ** 2).sum() * 1e4  # scaled so Adam sees a comparable gradient size

    kl = KLDivergenceLoss()

    def kl_loss(pred, target):
        """ARTIST's own aim-point objective, the only one its AimPointOptimizer supports."""
        return kl(
            prediction=pred.unsqueeze(0),
            ground_truth=target.unsqueeze(0),
            reduction_dimensions=(indices.batched_bitmap_e, indices.batched_bitmap_u),
        )[0]

    def centroid_loss(pred, target):
        """ARTIST's FocalSpotLoss in spirit: match only the centre of mass (in pixels)."""
        cp = get_center_of_mass(bitmaps=pred.unsqueeze(0))[0]
        ct = get_center_of_mass(bitmaps=target.unsqueeze(0))[0]
        return ((cp - ct) ** 2).sum()

    raw = {"projection": projection_loss, "pixel": pixel_loss, "kl": kl_loss,
           "centroid": centroid_loss}
    if not preprocess:
        return raw

    def wrap(fn):
        def wrapped(pred, target):
            return fn(prep(pred), prep(target))
        return wrapped

    return {k: wrap(v) for k, v in raw.items()}


# --------------------------------------------------------------------------- #
# Evaluation                                                                   #
# --------------------------------------------------------------------------- #
def evaluate(flux: torch.Tensor, target: torch.Tensor, intercept: torch.Tensor,
             plate_dims, max_flux: float, preprocess: bool = True) -> dict:
    """Physical metrics on the RAW flux; shape metrics on the preprocessed, normalized images.

    Raw ray-traced images carry ~20% per-pixel Monte-Carlo noise, which would otherwise dominate
    the shape metrics: two equally good solutions differ by their noise alone.
    """
    f = flux.detach().cpu().numpy()
    t = target.detach().cpu().numpy()
    if preprocess:
        fs = lab.preprocess(flux.detach()).cpu().numpy()
        ts = lab.preprocess(target.detach()).cpu().numpy()
    else:
        fs, ts = f, t
    px_e = float(plate_dims[0]) / f.shape[1]
    px_u = float(plate_dims[1]) / f.shape[0]
    pixel_area = px_e * px_u
    p = fs / max(fs.sum(), 1e-12)
    q = ts / max(ts.sum(), 1e-12)

    def w1(axis_len_m, marg_p, marg_q):
        cp, cq = np.cumsum(marg_p), np.cumsum(marg_q)
        return float(np.abs(cp - cq).sum() * axis_len_m / len(marg_p) * 100.0)  # cm

    return {
        "peak_flux_kw": float(f.max() / 1000.0),
        "peak_over_limit_pct": float(max(f.max() - max_flux, 0.0) / max_flux * 100.0),
        "area_over_limit_pct": float((f > max_flux).mean() * 100.0),
        "spillage_pct": float((1.0 - intercept.mean().item()) * 100.0),
        "power_on_target_kw": float(f.sum() * pixel_area / 1000.0),
        "target_power_kw": float(t.sum() * pixel_area / 1000.0),
        "total_variation_pct": float(0.5 * np.abs(p - q).sum() * 100.0),
        "w1_east_cm": w1(px_e * f.shape[1], p.sum(0), q.sum(0)),
        "w1_up_cm": w1(px_u * f.shape[0], p.sum(1), q.sum(1)),
    }


# --------------------------------------------------------------------------- #
# Run                                                                          #
# --------------------------------------------------------------------------- #
def load_scenario(name: str, device):
    path = SCENARIO_ROOT / name / "scenario.h5"
    with h5py.File(path) as fh:
        scenario = Scenario.load_scenario_from_hdf5(
            scenario_file=fh, device=device,
            number_of_surface_points_per_facet=torch.tensor([SURFACE_POINTS, SURFACE_POINTS]),
        )
    members = json.loads((SCENARIO_ROOT / name / "members.json").read_text())["members"]
    return scenario, members


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="be25_be37")
    ap.add_argument("--target", default="rendered_pair", choices=TARGETS)
    ap.add_argument("--losses", default=",".join(LOSSES))
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--sun", default="noon", choices=("noon", "sunrise", "sunset"))
    ap.add_argument("--no-preproc", action="store_true", help="skip the shared image preprocessing")
    ap.add_argument("--per-heliostat-sunshape", action="store_true",
                    help="trace each heliostat with its own calibrated sunshape (default: one "
                         "shared value for the desired image and every prediction)")
    ap.add_argument("--target-seed", type=int, default=0,
                    help="seed for the random aim points of the rendered_random target")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    set_logger_config()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    device = get_device()

    scenario, members = load_scenario(args.scenario, device)
    scenario.set_number_of_rays(RAYS)
    # Each heliostat keeps its OWN calibrated sunshape: ARTIST has one light source per scenario,
    # so the optimizer traces the heliostats separately and sums their bitmaps.
    calibrated = [calibrated_sunshape_std_mrad(h) or 2.09 for h in members]
    shared_sunshape = float(np.mean(calibrated))
    sunshapes = calibrated if args.per_heliostat_sunshape else None
    apply_sunshape(scenario, RAYS, shared_sunshape, device)
    hg = scenario.heliostat_field.heliostat_groups[0]
    target_index = scenario.solar_tower.target_name_to_index[TARGET_NAME]
    plate = scenario.solar_tower.target_areas[0].dimensions[target_index]
    log.info(f"{args.scenario}: {members}, calibrated sunshapes {[round(s, 2) for s in calibrated]} mrad, "
             f"using {'per heliostat' if sunshapes else f'{shared_sunshape:.2f} shared'}, "
             f"plate {float(plate[0]):.1f} x {float(plate[1]):.1f} m")

    from sun_positions import sunrise_noon_sunset_candidates
    sample = sunrise_noon_sunset_candidates(load_train_sun_positions())[args.sun][0]
    sun = torch.tensor(sample["incident_ray_direction"] + [0.0], dtype=torch.float, device=device)

    # Desired total power: what these heliostats actually deliver when aimed at the centre.
    probe = FluxAimOptimizer(
        scenario, hg, sun, target_index,
        target_flux=torch.ones(RESOLUTION, RESOLUTION, device=device),
        dni=DNI, max_flux_density=float("inf"), sunshapes=sunshapes, device=device,
    )
    with torch.no_grad():
        flux0, intercept0 = probe.render(probe.initial_motors)
    power_w = float(flux0.sum()) * probe.pixel_area
    log.info(f"aimed at centre: {power_w / 1000:.1f} kW on target, peak "
             f"{float(flux0.max()) / 1000:.1f} kW/m2, intercept {float(intercept0.mean()):.3f}")

    max_flux = MAX_FLUX_FRACTION * float(flux0.max())
    log.info(f"flux limit set to {max_flux / 1000:.1f} kW/m2 "
             f"({MAX_FLUX_FRACTION:.0%} of the concentrated peak)")
    if args.target.startswith("rendered_"):
        target_flux, target_motors = make_rendered_target(args.target, probe, device, args.target_seed)
        log.info("desired distribution rendered at offsets "
                 f"{[(round(a, 2), round(b, 2)) for a, b in rendered_offsets(args.target, probe.n_active, args.target_seed)]} m")
    else:
        target_flux, target_motors = make_target(args.target, power_w, plate, device), None
    losses = build_losses(device, preprocess=not args.no_preproc)
    log.info("image preprocessing: " + ("none (raw flux)" if args.no_preproc
                                        else f"minmax + 2 interp rounds + gaussian {PREPROC_SIGMA} + minmax"))
    out_dir = OUT_ROOT / f"{args.scenario}_{args.target}_{args.sun}{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    results = {"aim_at_centre": evaluate(flux0, target_flux, intercept0, plate, max_flux)}
    fluxes = {"target": target_flux.cpu().numpy(), "aim_at_centre": flux0.cpu().numpy()}
    for name in args.losses.split(","):
        log.info(f"=== optimizing with the {name} loss ===")
        opt = FluxAimOptimizer(
            scenario, hg, sun, target_index, target_flux,
            dni=DNI, max_flux_density=max_flux, sunshapes=sunshapes, device=device,
        )
        res = opt.optimize(losses[name], epochs=args.epochs, lr=LR)
        results[name] = evaluate(res["flux"], target_flux, res["intercept"], plate, max_flux)
        results[name]["history"] = res["history"]
        results[name]["motor_shift"] = (res["motors"] - res["initial_motors"]).cpu().tolist()
        if target_motors is not None:
            # The heliostats are interchangeable, so score the best assignment of aim points.
            # Hungarian algorithm, not a permutation search: 30 heliostats would be 2.6e32 permutations.
            from scipy.optimize import linear_sum_assignment
            hits_opt = probe._hit_points(res["motors"])
            hits_gt = probe._hit_points(target_motors)
            cost = torch.cdist(hits_opt, hits_gt).cpu().numpy()
            rows, cols = linear_sum_assignment(cost)
            results[name]["aim_error_m"] = [float(cost[r, c]) for r, c in zip(rows, cols)]
        fluxes[name] = res["flux"].cpu().numpy()
        log.info(f"{name}: {json.dumps({k: round(v, 2) for k, v in results[name].items() if isinstance(v, float)})}")

    np.savez(out_dir / "fluxes.npz", **fluxes)
    (out_dir / "results.json").write_text(json.dumps(results, indent=1))
    results["max_flux_kw"] = max_flux / 1000.0
    _report(results, fluxes, plate, out_dir, args, max_flux)


def _report(results, fluxes, plate, out_dir, args, max_flux) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = [k for k in fluxes if k not in ("target",)]
    max_flux_kw = max_flux / 1000.0
    rows = ["| run | peak kW/m2 | over limit % | area over % | spillage % | power kW | "
            "total variation % | W1 east cm | W1 up cm |", "|---|---|---|---|---|---|---|---|---|"]
    for k in ["aim_at_centre"] + [x for x in keys if x != "aim_at_centre"]:
        r = results[k]
        rows.append(
            f"| {k} | {r['peak_flux_kw']:.1f} | {r['peak_over_limit_pct']:.0f} | "
            f"{r['area_over_limit_pct']:.2f} | {r['spillage_pct']:.1f} | "
            f"{r['power_on_target_kw']:.1f} | {r['total_variation_pct']:.1f} | "
            f"{r['w1_east_cm']:.1f} | {r['w1_up_cm']:.1f} |")
    text = "\n".join(
        [f"# Flux shaping: {args.scenario}, {args.target} target, {args.sun} sun", "",
         f"Desired total power {results['aim_at_centre']['target_power_kw']:.1f} kW, "
         f"local flux limit {max_flux_kw:.1f} kW/m2, {args.epochs} epochs.", ""] + rows + [""])
    (out_dir / "RESULTS.md").write_text(text)
    print(text)

    n = len(keys) + 1
    ext = [-float(plate[0]) / 2, float(plate[0]) / 2, -float(plate[1]) / 2, float(plate[1]) / 2]
    # All images are peak-normalized so shapes are compared, never brightness.
    norm = {k: v / max(float(v.max()), 1e-12) for k, v in fluxes.items()}
    fig, axs = plt.subplots(2, n, figsize=(3.2 * n, 6.4))
    for j, k in enumerate(["target"] + keys):
        im = axs[0, j].imshow(norm[k], vmin=0, vmax=1, cmap="inferno", extent=ext)
        axs[0, j].set_title(k if k != "target" else "target (desired)", fontsize=9)
        fig.colorbar(im, ax=axs[0, j], fraction=0.046, label="normalized" if j == n - 1 else None)
        d = norm[k] - norm["target"]
        im2 = axs[1, j].imshow(d, vmin=-1, vmax=1, cmap="coolwarm", extent=ext)
        axs[1, j].set_title("difference to target (normalized)", fontsize=8)
        fig.colorbar(im2, ax=axs[1, j], fraction=0.046)
    fig.suptitle(f"{args.scenario}: desired vs achieved flux ({args.target}), peak-normalized")
    fig.tight_layout()
    fig.savefig(out_dir / "flux_comparison.png", dpi=150)
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    mid_u, mid_e = fluxes["target"].shape[0] // 2, fluxes["target"].shape[1] // 2
    e_axis = np.linspace(ext[0], ext[1], fluxes["target"].shape[1])
    u_axis = np.linspace(ext[2], ext[3], fluxes["target"].shape[0])
    norm_cut = {k: v / max(float(v.max()), 1e-12) for k, v in fluxes.items()}
    for k in ["target"] + keys:
        style = "k--" if k == "target" else "-"
        axs[0].plot(e_axis, norm_cut[k][mid_u], style, label=k, lw=2 if k == "target" else 1.2)
        axs[1].plot(u_axis, norm_cut[k][:, mid_e], style, label=k, lw=2 if k == "target" else 1.2)
    for ax, lab in zip(axs, ("east [m]", "up [m]")):
        ax.set_xlabel(lab)
        ax.set_ylabel("normalized flux")
        ax.legend(fontsize=7)
    fig.suptitle("Horizontal and vertical cuts through the target centre")
    fig.tight_layout()
    fig.savefig(out_dir / "flux_cuts.png", dpi=150)
    plt.close(fig)
    log.info(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
