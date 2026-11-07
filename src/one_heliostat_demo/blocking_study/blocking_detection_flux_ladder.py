"""Blocking-detection pilot, step 1: GT-vs-prediction flux ladder per sun position.

Question: can a blocked calibration sample be told apart from an unblocked one
by comparing its flux image against what the ray tracer predicts for the same
sun, aim point and (true) deflectometry surface, *without* blocking?

Synthetic setup (BA72, real deflectometry surface, trained Stage-1 kinematics
held fixed = zero pointing error, calibrated sunshape):

  - PREDICTION: blocking OFF, i.e. exactly what the training ray tracer sees.
    Rendered with a different Monte Carlo seed than the GT so the 0 % column
    shows the pure ray-tracing noise floor.
  - "GT": blocking ON (exact brute-force blocking), with the pose's real
    blockers (``identify_blockers``) tilted so the blocked ray fraction hits a
    ladder of target levels 0, 1, 2, 4, 8, 10, 15, 20, 25, 30, 35, 40 %
    (bisection on tilt; levels above the pose's maximum are skipped). One extra
    column uses the realistic "neighbours aimed at receiver" poses.

One figure per sun position (sunrise / noon / sunset). Per level: top panel =
GT flux with the prediction's iso-contour and both centroids overlaid, bottom
panel = normalised residual (GT - prediction, both scaled to unit sum, since
real images carry no absolute DNI scale). Titles give candidate detection
features: centroid shift [mrad] and L1 residual.

Usage
-----
    python blocking_detection_flux_ladder.py
    python blocking_detection_flux_ladder.py --poses noon --levels 0 4 10 20
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import pathlib
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
_src = _here.parents[1]
_sh = _src / "one_heliostat_demo" / "single_heliostat"
for _p in (str(_src), str(_sh), str(_here)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from artist.flux import get_center_of_mass  # noqa: E402
from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer  # noqa: E402
from artist.util import get_device, set_logger_config  # noqa: E402

from be25_centroid_scatter_no_blocking import apply_sunshape  # noqa: E402
from blocking_utils import (  # noqa: E402
    aimed_neighbour_surfaces, blocker_rotation_facing_direction, manually_rotated_surfaces, one_hot_mask,
)
from brute_blocking import capture_target_intersections, exact_blocking  # noqa: E402
from heliostat_context import (  # noqa: E402
    TARGET_NAME, default_out_dir, default_stage1_checkpoint, load_neighbourhood_scenario,
    load_stage1_kinematics, looks_reachable, target_plate_dimensions,
)
from sun_positions import sunrise_noon_sunset_candidates  # noqa: E402
from validate_blocking_flux import identify_blockers  # noqa: E402

log = logging.getLogger(__name__)

HELIOSTAT_ID = "BA72"
CALIBRATED_SUNSHAPE_STD_MRAD = 3.36  # ba72_sunshape_ideal_aim_calibration.py, bbox-threshold method
LEVELS_PCT = (0, 1, 2, 4, 8, 10, 15, 20, 25, 30, 35, 40)
SURFACE_POINTS = 50
RAYS = 10
BLUR_SIGMA = 1.25
GT_SEED, PRED_SEED = 7, 13
N_COARSE = 11
BISECT_ITERS = 6
TOL_PP = 0.25  # accept a level when within this many percentage points


class LadderRenderer:
    """BA72 neighbourhood scene with fixed Stage-1 kinematics and calibrated sunshape.

    Renders the studied heliostat's target flux either blocking-free (what the
    training ray tracer predicts) or with exact blocking, the pose's blockers
    tilted to ``tilt`` (1 = stowed, 0 = maximum blocking; ``None`` = realistic
    poses aimed at the receiver).
    """

    def __init__(self, heliostat_id: str = HELIOSTAT_ID, sunshape_mrad: float = CALIBRATED_SUNSHAPE_STD_MRAD,
                 rays: int = RAYS, surface_points: int = SURFACE_POINTS, stage1_kinematics: bool = True) -> None:
        self.device = device = get_device()
        self.scenario = scenario = load_neighbourhood_scenario(
            heliostat_id, "real", device, surface_points_per_facet=surface_points)
        self.rays = rays
        self.set_sunshape(sunshape_mrad)
        self.hg = hg = scenario.heliostat_field.heliostat_groups[0]
        self.hel_idx = hg.names.index(heliostat_id)
        if stage1_kinematics:  # False = nominal kinematics
            load_stage1_kinematics(hg.kinematics, default_stage1_checkpoint(heliostat_id), device)

        self.target_index = scenario.solar_tower.target_name_to_index[TARGET_NAME]
        self.tgt = torch.tensor([self.target_index], device=device)
        self.aim_point = scenario.solar_tower.get_centers_of_target_areas(target_area_indices=self.tgt, device=device)
        self.mask = one_hot_mask(self.hel_idx, 1, hg.number_of_heliostats, device)
        self.width_m, self.height_m = target_plate_dimensions(scenario, self.target_index)
        hel_pos = hg.positions[self.hel_idx, :3].detach().cpu().numpy()
        target_pos = self.aim_point.view(-1)[:3].detach().cpu().numpy()
        self.hel_dist_m = float(np.linalg.norm(hel_pos - target_pos))
        self.to_target_direction = torch.tensor(target_pos - hel_pos, dtype=torch.float)

    def set_sunshape(self, std_mrad: float) -> None:
        """Replace the sun with a Gaussian sunshape of the given std."""
        apply_sunshape(self.scenario, self.rays, std_mrad, self.device)
        self.scenario.set_number_of_rays(self.rays)

    def offset_aim_point(self, de_mrad: float, du_mrad: float) -> torch.Tensor:
        """Aim point moved so the reflected beam is off by (de, du) mrad: de horizontal
        (perpendicular to the line of sight), du vertical. Mimics a kinematic pointing error."""
        los = self.to_target_direction / self.to_target_direction.norm()
        up = torch.tensor([0.0, 0.0, 1.0])
        horiz = torch.linalg.cross(los, up)
        horiz = horiz / horiz.norm()
        offset = self.hel_dist_m / 1000.0 * (de_mrad * horiz + du_mrad * up)
        aim = self.aim_point.view(1, 4).clone()
        aim[0, :3] += offset.to(aim.device)
        return aim

    def _align(self, sun: torch.Tensor, aim_point: torch.Tensor | None = None) -> None:
        self.hg.activate_heliostats(active_heliostats_mask=self.mask, device=self.device)
        self.hg.align_surfaces_with_incident_ray_directions(
            aim_points=(self.aim_point if aim_point is None else aim_point).view(1, 4), incident_ray_directions=sun,
            active_heliostats_mask=self.mask, device=self.device,
        )

    def sun_tensor(self, sun_record: dict) -> torch.Tensor:
        return torch.tensor(sun_record["incident_ray_direction"] + [0.0], dtype=torch.float,
                            device=self.device).view(1, 4)

    def probe_reachable(self, sun: torch.Tensor) -> bool:
        with torch.no_grad():
            self._align(sun)
            rt = HeliostatRayTracer(scenario=self.scenario, heliostat_group=self.hg, blocking_active=False,
                                    world_size=1, rank=0, batch_size=1, random_seed=GT_SEED)
            with capture_target_intersections() as captured:
                rt.trace_rays(incident_ray_directions=sun, active_heliostats_mask=self.mask,
                              target_area_indices=self.tgt, device=self.device)
        e_px = captured["bitmap_e"][0].mean(dim=0).cpu().numpy()
        u_px = captured["bitmap_u"][0].mean(dim=0).cpu().numpy()
        return looks_reachable(e_px, u_px)

    def select_sun(self, pose: str, candidates: list[dict]):
        """First reachable candidate -> (sun_record, sun tensor, blocker rows), or None."""
        for c in candidates:
            sun = self.sun_tensor(c)
            if self.probe_reachable(sun):
                blockers = identify_blockers(self.scenario, self.hg, self.hel_idx, sun[0], self.target_index,
                                             self.aim_point, self.device)
                return c, sun, blockers
        return None

    def render(self, sun: torch.Tensor, blockers: list[int], tilt: float | None, blocking: bool, seed: int,
               blur_sigma: float = BLUR_SIGMA, aim_point: torch.Tensor | None = None,
               surfaces: torch.Tensor | None = None, target_index: int | None = None) -> tuple[np.ndarray, float]:
        """Flux (physical-up orientation) and blocked ray fraction (0..1).

        ``surfaces`` (with ``blocking=True``) overrides the blocker geometry with
        precomputed world surface points for every heliostat in the group.
        ``target_index`` renders onto another target area (pass a matching
        ``aim_point`` on it); default is the studied target.
        """
        hg, device = self.hg, self.device
        tgt = self.tgt if target_index is None else torch.tensor([target_index], device=device)
        if blocking and surfaces is None:  # computed BEFORE aligning: it re-aligns the whole field internally
            surfaces = aimed_neighbour_surfaces(hg, self.scenario, sun[0], self.target_index, device)
            if tilt is not None:
                rotation = blocker_rotation_facing_direction(self.to_target_direction, tilt)
                for row in blockers:
                    surfaces[row] = manually_rotated_surfaces(hg, row, rotation).to(device)
        with torch.no_grad():
            self._align(sun, aim_point)
            rt = HeliostatRayTracer(scenario=self.scenario, heliostat_group=hg, blocking_active=False,
                                    world_size=1, rank=0, batch_size=1, random_seed=seed)
            if blocking:
                rt.blocking_active = True
                rt.blocking_heliostat_surfaces_active = surfaces
                with exact_blocking():
                    flux_out, _, _, bf = rt.trace_rays(incident_ray_directions=sun, active_heliostats_mask=self.mask,
                                                       target_area_indices=tgt, device=device)
                blocked = float(1.0 - bf.item())
            else:
                flux_out, _, _, _ = rt.trace_rays(incident_ray_directions=sun, active_heliostats_mask=self.mask,
                                                  target_area_indices=tgt, device=device)
                blocked = 0.0
        # trace_rays returns row 0 = physical TOP; after this flip row 0 = physical BOTTOM, so
        # rows grow upward like get_center_of_mass's u (feedback_flux_bitmap_up_down_flip.md).
        # Display with origin="lower".
        flux = torch.flip(flux_out[0].detach().cpu(), dims=[0]).numpy()
        return (gaussian_filter(flux, sigma=blur_sigma) if blur_sigma > 0 else flux), blocked


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--poses", nargs="+", default=["sunrise", "noon", "sunset"])
    parser.add_argument("--levels", nargs="+", type=float, default=list(LEVELS_PCT))
    parser.add_argument("--out-dir", type=pathlib.Path, default=default_out_dir(HELIOSTAT_ID, "blocking_detection"))
    args = parser.parse_args()

    set_logger_config()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    for noisy in ("artist", "PIL", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    r = LadderRenderer()
    hg, device = r.hg, r.device
    width_m, height_m, hel_dist_m = r.width_m, r.height_m, r.hel_dist_m
    _render = r.render

    args.out_dir.mkdir(parents=True, exist_ok=True)
    candidates_all = sunrise_noon_sunset_candidates()
    summary = {}

    for pose in args.poses:
        selected = r.select_sun(pose, candidates_all[pose])
        if selected is None:
            log.warning(f"[{pose}] no reachable sun sample for {HELIOSTAT_ID}, skipping")
            continue
        sun_record, sun, blockers = selected
        log.info(f"=== {pose}: sample {sun_record['sample_id']} az={sun_record['sun_azimuth_deg']:.0f} "
                 f"el={sun_record['sun_elevation_deg']:.0f} blockers={[hg.names[r] for r in blockers]} ===")

        t0 = time.time()
        pred, _ = _render(sun, blockers, None, blocking=False, seed=PRED_SEED)
        log.info(f"[{pose}] one render took {time.time() - t0:.1f}s")

        # Coarse tilt scan from 1 (stowed, least blocking) to 0 (most blocking),
        # so blocked fraction rises along the scan; bisect each level on the
        # monotone part [start, argmax].
        cache: dict[float, tuple[np.ndarray, float]] = {}

        def bf_at(tilt: float) -> float:
            if tilt not in cache:
                cache[tilt] = _render(sun, blockers, tilt, blocking=True, seed=GT_SEED)
            return cache[tilt][1] * 100.0

        coarse = np.linspace(1.0, 0.0, N_COARSE)
        coarse_bf = np.array([bf_at(float(t)) for t in coarse])
        i_max = int(np.argmax(coarse_bf))
        log.info(f"[{pose}] coarse scan bf%: {np.round(coarse_bf, 1).tolist()}")

        columns = []
        for level in args.levels:
            if level == 0:
                columns.append({"label": "0 % (unblocked)", "flux": _render(sun, blockers, None, False, GT_SEED)[0],
                                "bf": 0.0, "tilt": None})
                continue
            if level < coarse_bf[0] - TOL_PP or level > coarse_bf[i_max] + TOL_PP:
                log.info(f"[{pose}] level {level}% outside reachable [{coarse_bf[0]:.1f}, {coarse_bf[i_max]:.1f}], skip")
                continue
            j = int(np.searchsorted(coarse_bf[: i_max + 1], level))
            lo, hi = float(coarse[max(j - 1, 0)]), float(coarse[min(j, i_max)])
            best = min((lo, hi), key=lambda t: abs(bf_at(t) - level))
            for _ in range(BISECT_ITERS):
                if abs(bf_at(best) - level) <= TOL_PP:
                    break
                mid = 0.5 * (lo + hi)
                if bf_at(mid) < level:
                    lo = mid
                else:
                    hi = mid
                best = min((lo, hi, mid, best), key=lambda t: abs(bf_at(t) - level))
            flux, bf = cache[best]
            columns.append({"label": f"{level:g} %", "flux": flux, "bf": bf * 100.0, "tilt": best})
            log.info(f"[{pose}] level {level}% -> tilt={best:.3f} bf={bf * 100:.2f}%")

        aimed_flux, aimed_bf = _render(sun, blockers, None, blocking=True, seed=GT_SEED)
        columns.append({"label": "realistic poses", "flux": aimed_flux, "bf": aimed_bf * 100.0, "tilt": None})

        for c in columns:
            c.update(_features(c["flux"], pred, width_m, height_m, hel_dist_m))
        title = (f"{HELIOSTAT_ID} {pose}: az {sun_record['sun_azimuth_deg']:.0f} deg, "
                 f"el {sun_record['sun_elevation_deg']:.0f} deg, sunshape {CALIBRATED_SUNSHAPE_STD_MRAD} mrad, "
                 f"blockers {', '.join(hg.names[r] for r in blockers)}")
        _plot(columns, pred, width_m, height_m, title, args.out_dir / f"{HELIOSTAT_ID.lower()}_{pose}_flux_ladder.png")

        summary[pose] = {
            "sample_id": sun_record["sample_id"], "sun_azimuth_deg": sun_record["sun_azimuth_deg"],
            "sun_elevation_deg": sun_record["sun_elevation_deg"], "blockers": [hg.names[r] for r in blockers],
            "coarse_tilts": coarse.tolist(), "coarse_blocked_pct": coarse_bf.tolist(),
            "columns": [{k: v for k, v in c.items() if k not in ("flux", "cgt", "cpred")} for c in columns],
        }
        np.savez_compressed(args.out_dir / f"{HELIOSTAT_ID.lower()}_{pose}_flux_cache.npz", pred=pred,
                            **{f"gt_{i}": c["flux"] for i, c in enumerate(columns)},
                            labels=np.array([c["label"] for c in columns]))

    (args.out_dir / "flux_ladder_summary.json").write_text(json.dumps(summary, indent=2))
    log.info(f"wrote {args.out_dir}")


def _features(gt: np.ndarray, pred: np.ndarray, width_m: float, height_m: float, dist_m: float) -> dict:
    """Candidate detection features, both images normalised to unit sum."""
    g = np.clip(gt, 0, None)
    p = np.clip(pred, 0, None)
    g = g / max(g.sum(), 1e-12)
    p = p / max(p.sum(), 1e-12)
    h, w = g.shape
    cg = get_center_of_mass(bitmaps=torch.from_numpy(g).float().unsqueeze(0))[0].numpy()
    cp = get_center_of_mass(bitmaps=torch.from_numpy(p).float().unsqueeze(0))[0].numpy()
    de_m = (cg[0] - cp[0]) * width_m / (w - 1)
    du_m = (cg[1] - cp[1]) * height_m / (h - 1)
    return {
        "centroid_shift_mrad": math.hypot(de_m, du_m) / dist_m * 1000.0,
        "l1_residual": float(np.abs(g - p).sum()),  # 0 = identical, 2 = disjoint
        "cgt": cg, "cpred": cp,
    }


def _plot(columns: list[dict], pred: np.ndarray, width_m: float, height_m: float, title: str,
          out: pathlib.Path) -> None:
    n = len(columns)
    ncol = min(n, 7)
    nblk = math.ceil(n / ncol)
    fig, axes = plt.subplots(2 * nblk, ncol, figsize=(2.6 * ncol, 5.6 * nblk), squeeze=False)
    extent = (-width_m / 2, width_m / 2, -height_m / 2, height_m / 2)
    vmax = max(c["flux"].max() for c in columns)
    p_n = pred / pred.sum()
    res_lim = max(np.abs(c["flux"] / c["flux"].sum() - p_n).max() for c in columns)
    h, w = pred.shape

    def to_m(c):  # bitmap (e, u) pixel -> plate metres; u (row) grows upward after the flip
        return (c[0] / (w - 1) - 0.5) * width_m, (c[1] / (h - 1) - 0.5) * height_m

    for ax in axes.ravel():
        ax.axis("off")
    for i, c in enumerate(columns):
        r, k = 2 * (i // ncol), i % ncol
        ax = axes[r, k]
        ax.axis("on")
        ax.imshow(c["flux"], cmap="inferno", vmin=0, vmax=vmax, extent=extent, origin="lower")
        ax.contour(pred, levels=[0.3 * pred.max()], colors="cyan", linewidths=0.8,
                   extent=extent, origin="lower")
        xg, yg = to_m(c["cgt"])
        xp, yp = to_m(c["cpred"])
        ax.plot(xp, yp, "+", color="cyan", ms=9, mew=1.5)
        ax.plot(xg, yg, "x", color="white", ms=7, mew=1.5)
        ax.set_title(f"{c['label']}\nblocked {c['bf']:.1f} %", fontsize=9)
        ax.set_xticks([]), ax.set_yticks([])

        ax = axes[r + 1, k]
        ax.axis("on")
        im = ax.imshow(c["flux"] / c["flux"].sum() - p_n, cmap="RdBu_r", vmin=-res_lim, vmax=res_lim,
                       extent=extent, origin="lower")
        ax.set_title(f"shift {c['centroid_shift_mrad']:.2f} mrad\nL1 {c['l1_residual']:.3f}", fontsize=9)
        ax.set_xticks([]), ax.set_yticks([])

    fig.subplots_adjust(right=0.9)
    fig.colorbar(im, cax=fig.add_axes([0.92, 0.3, 0.012, 0.4]), label="GT - prediction (unit-sum)")
    fig.suptitle(title + "\ncyan: blocking-free prediction (30 % iso-line, + centroid); white x: GT centroid; "
                 "red = more flux in GT, blue = missing in GT", fontsize=10)
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    log.info(f"wrote {out}")


if __name__ == "__main__":
    main()
