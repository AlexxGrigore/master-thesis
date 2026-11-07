"""True-reflection-axis evaluation of the KR loss-comparison runs (M0-M4).

`train.py` reports errors against the MEASURED centroid c_gt, which is what real data allows. On
these synthetic datasets theta* is known, so this script recomputes the honest metric: the angle
between the reflected central ray of the trained parameters and of theta*, on the held-out test
samples, plus the distance between where those rays hit the target.

theta* = nominal kinematics + the perturbation stored with the datasets. theta_hat comes from each
run's stage2_checkpoint.pt (and stage1_checkpoint.pt for the Stage-1-only baseline).

Usage
-----
    python kr_loss_analysis.py
    python kr_loss_analysis.py --per-sample   # 10 heliostats, per-sample errors kept
"""
from __future__ import annotations

import json
import logging
import pathlib
import sys

import numpy as np
import torch
import torch.nn.functional as F

_here = pathlib.Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

from artist.util import get_device, indices, set_logger_config  # noqa: E402
from gen_kr_dataset import DATASET_ROOT, VARIANTS  # noqa: E402
from heliostat_context import load_neighbourhood_scenario  # noqa: E402
from run_kr_loss_study import ALL_HELIOSTATS, CONDITIONS, HELIOSTATS, LOSSES, stage1_dir, stage2_dir  # noqa: E402

log = logging.getLogger(__name__)
_ROOT = _here.parents[2]
OUT = _ROOT / "new_outputs" / "kr_loss_study"
_PERT_KEYS = {"rotation": "rotation_rad", "translation": "translation_m",
              "actuator_angle": "actuator_angle_rad", "actuator_stroke": "actuator_stroke_m",
              "actuator_offset": "actuator_offset_m", "base_position": "base_position_m"}


def test_samples(variant: str, hid: str) -> list[dict]:
    split = DATASET_ROOT / variant / "dataset" / "test" / hid
    out = []
    for d in sorted(split.glob("[0-9]*")):
        out.append(json.loads((d / "calibration_properties.json").read_text()))
    return out


def rays_for(kin, hg, hel_idx: int, samples: list[dict], base_dev: torch.Tensor, device):
    """Reflected central ray and target hit point for every test sample."""
    n = len(samples)
    mask = torch.zeros(hg.number_of_heliostats, dtype=torch.long, device=device)
    mask[hel_idx] = n
    hg.activate_heliostats(active_heliostats_mask=mask, device=device)
    pad = torch.zeros(n, 1, device=device)
    kin.active_heliostat_positions = kin.active_heliostat_positions + torch.cat(
        [base_dev[hel_idx].expand(n, 3), pad], dim=1)
    motors = torch.tensor([s["motor_position"] for s in samples], dtype=torch.float32, device=device)
    suns = torch.tensor([s["incident_ray_direction"] for s in samples], dtype=torch.float32, device=device)
    orient = kin._compute_orientations_from_motor_positions(motors, device)
    normal = F.normalize((orient @ torch.tensor([0.0, -1.0, 0.0, 0.0], device=device))[:, :3], dim=-1)
    origin = (orient @ torch.tensor([0.0, 0.0, 0.0, 1.0], device=device))[:, :3]
    d = F.normalize(suns[:, :3], dim=-1)
    r = d - 2.0 * (d * normal).sum(-1, keepdim=True) * normal
    return r, origin


def hit_points(scenario, samples, r, origin, device):
    planar = scenario.solar_tower.target_areas[0]
    hits = []
    for i, s in enumerate(samples):
        ti = s["target_area_index"]
        c = planar.centers[ti, :3].to(device)
        nrm = F.normalize(planar.normals[ti, :3].to(device), dim=0)
        t = ((c - origin[i]) @ nrm) / (r[i] @ nrm)
        hits.append(origin[i] + t * r[i])
    return torch.stack(hits)


def apply_theta_star(kin, hid: str, hel_idx: int, device) -> torch.Tensor:
    pert = json.loads((DATASET_ROOT / "perturbations.json").read_text())[hid]
    k = kin
    t = lambda key: torch.tensor(pert[_PERT_KEYS[key]], dtype=torch.float32, device=device)  # noqa: E731
    k.rotation_deviation_parameters.data[hel_idx] += t("rotation")
    k.translation_deviation_parameters.data[hel_idx] += t("translation")
    k.actuators.optimizable_parameters.data[hel_idx, indices.actuator_initial_angle, :] += t("actuator_angle")
    k.actuators.optimizable_parameters.data[hel_idx, indices.actuator_initial_stroke_length, :] += t("actuator_stroke")
    k.actuators.non_optimizable_parameters.data[hel_idx, indices.actuator_offset, :] += t("actuator_offset")
    base = torch.zeros(k.rotation_deviation_parameters.shape[0], 3, device=device)
    base[hel_idx] = t("base_position")
    return base


def load_ckpt(kin, path: pathlib.Path, device) -> torch.Tensor:
    c = torch.load(path, map_location=device)
    kin.translation_deviation_parameters.data.copy_(c["translation"])
    kin.rotation_deviation_parameters.data.copy_(c["rotation"])
    kin.actuators.optimizable_parameters.data.copy_(c["act_angle"])
    kin.actuators.non_optimizable_parameters.data.copy_(c["act_offset"])
    return c["base_pos"].to(device).float()


def angle_mrad(a, b):
    return torch.atan2(torch.linalg.cross(a, b).norm(dim=-1), (a * b).sum(-1)) * 1000.0


@torch.no_grad()
def evaluate(heliostats=ALL_HELIOSTATS, out_name: str = "true_axis_results.json",
             per_sample: bool = False) -> None:
    """per_sample=True also stores every test sample's error, for mean/max per heliostat."""
    device = get_device()
    rows = []
    for hid in heliostats:
        scenario = load_neighbourhood_scenario(hid, "real", device, surface_points_per_facet=2)
        hg = scenario.heliostat_field.heliostat_groups[0]
        kin = hg.kinematics
        hel_idx = hg.names.index(hid)
        nominal = {
            "translation": kin.translation_deviation_parameters.detach().clone(),
            "rotation": kin.rotation_deviation_parameters.detach().clone(),
            "act_angle": kin.actuators.optimizable_parameters.detach().clone(),
            "act_offset": kin.actuators.non_optimizable_parameters.detach().clone(),
        }

        def reset():
            kin.translation_deviation_parameters.data.copy_(nominal["translation"])
            kin.rotation_deviation_parameters.data.copy_(nominal["rotation"])
            kin.actuators.optimizable_parameters.data.copy_(nominal["act_angle"])
            kin.actuators.non_optimizable_parameters.data.copy_(nominal["act_offset"])

        for condition, (variant, _, _) in CONDITIONS.items():
            samples = test_samples(variant, hid)
            if not samples:
                continue
            reset()
            base_true = apply_theta_star(kin, hid, hel_idx, device)
            r_true, o_true = rays_for(kin, hg, hel_idx, samples, base_true, device)
            hit_true = hit_points(scenario, samples, r_true, o_true, device)
            dist = (hit_true - o_true).norm(dim=-1)

            def err_for(ckpt: pathlib.Path):
                reset()
                base = load_ckpt(kin, ckpt, device)
                r, o = rays_for(kin, hg, hel_idx, samples, base, device)
                hit = hit_points(scenario, samples, r, o, device)
                return (angle_mrad(r, r_true).cpu().numpy(),
                        ((hit - hit_true).norm(dim=-1) / dist * 1000.0).cpu().numpy())

            s1_ckpt = stage1_dir(hid, variant) / "stage1_checkpoint.pt"
            s1_dir_err, s1_hit_err = err_for(s1_ckpt) if s1_ckpt.exists() else (None, None)
            for loss in LOSSES:
                ck = stage2_dir(hid, condition, loss) / "stage2_checkpoint.pt"
                if not ck.exists():
                    continue
                d_err, h_err = err_for(ck)
                summary = json.loads((stage2_dir(hid, condition, loss) / "stage2_summary.json").read_text())
                rows.append({
                    "heliostat": hid, "condition": condition, "loss": loss,
                    "axis_dir_mrad": float(np.median(d_err)), "axis_hit_mrad": float(np.median(h_err)),
                    "s1_axis_dir_mrad": float(np.median(s1_dir_err)) if s1_dir_err is not None else None,
                    "s1_axis_hit_mrad": float(np.median(s1_hit_err)) if s1_hit_err is not None else None,
                    "centroid_mrad": summary["after_stage2"]["centroid_mrad_median"],
                    "s1_centroid_mrad": summary["after_stage1"]["centroid_mrad_median"],
                    "pre_centroid_mrad": summary["pre_training"]["centroid_mrad_median"],
                    "minutes": summary.get("minutes"),
                })
                if per_sample:
                    rows[-1].update({
                        "axis_dir_per_sample": d_err.tolist(),
                        "axis_hit_per_sample": h_err.tolist(),
                        "s1_axis_dir_per_sample": s1_dir_err.tolist() if s1_dir_err is not None else None,
                        "s1_axis_hit_per_sample": s1_hit_err.tolist() if s1_hit_err is not None else None,
                    })
        log.info(f"{hid}: {sum(1 for r in rows if r['heliostat'] == hid)} runs evaluated")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / out_name).write_text(json.dumps(rows, indent=1))
    log.info(f"wrote {OUT / out_name} ({len(rows)} rows)")


def main() -> None:
    set_logger_config()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    for noisy in ("artist", "PIL", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if "--per-sample" in sys.argv:
        # the 10 study heliostats only: ALL_HELIOSTATS also holds the unfinished 30-heliostat
        # extension, whose partial runs would leak into every downstream table
        evaluate(HELIOSTATS, "true_axis_per_sample.json", per_sample=True)
    else:
        evaluate()


if __name__ == "__main__":
    main()
