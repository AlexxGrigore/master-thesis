"""Why is the sun size underestimated more for heliostats close to the tower?

For N clean training photos of one heliostat (draw 0 of its *_hr family), repeat the sun-size step of
blockmix_ba72.score (same aim refinement, 3 sun sizes x 4 renders, V = a + b s^2) and record:
  a, b                 the fitted curve
  sun share            b s^2 / (a + b s^2) at the true sun size: how much of the spot's variance is the sun's
  dV                   V_photo - V_sim(s_true): the variance mismatch at the true sun size
  predicted error      dV / (2 b s_true), the first-order sun-size error caused by dV
  actual error         s_hat - s_true
If the actual error follows dV / (2 b s), the size of the error is set by the sensitivity b (and by dV).

Rendering only. Usage (one heliostat per process):
    BLOCKMIX_HID=AM38 BLOCKMIX_TAG=am38_hr python -W ignore sun_bias_check.py [N]
"""

from __future__ import annotations

import json
import os
import pathlib
import sys

_here = pathlib.Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

import hr_draft_ba72 as hd  # noqa: E402  (100x100 surface points, 10 rays, as the pipeline)
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

bm = hd.bm
from blocking_detection_features import ShapeDescriptor  # noqa: E402
from blocking_detection_sunsize import stat_variance  # noqa: E402
from heliostat_context import target_plate_dimensions  # noqa: E402

OUT = bm.gen._ROOT / "new_outputs" / "sun_bias_check"
DRAW = 0


def main(n_photos: int) -> None:
    r = hd.renderer()
    dev = r.device
    split = bm.root(DRAW) / "clean" / "dataset" / "train" / bm.HID
    base = "p90" if bm.HID == "BA72" else "p50"
    truth = {x["train_index"]: x for x in json.loads((bm.root(DRAW) / base / "truth_train.json").read_text())}
    scores = {x["train_index"]: x for x in json.loads((bm.root(DRAW) / "clean" / "scores_train.json").read_text())}
    dirs = sorted(split.iterdir())
    pick = [dirs[i] for i in np.linspace(0, len(dirs) - 1, n_photos).round().astype(int)]
    seed, rows = 900_000, []
    for d in pick:
        k = int(d.name)
        cal = json.loads((d / "calibration_properties.json").read_text())
        img = np.flipud(np.asarray(Image.open(d / "flux_image.png"), dtype=np.float32) / 255.0).copy()
        tt = int(cal["target_area_index"])
        sun = torch.tensor(cal["incident_ray_direction"], dtype=torch.float, device=dev).view(1, 4)
        aim = torch.tensor(cal["focal_spot_enu"], dtype=torch.float, device=dev).view(1, 4)
        w, h = target_plate_dimensions(r.scenario, tt)
        desc = lambda f: ShapeDescriptor(f, w, h)  # noqa: E731

        def renders(n: int) -> list[np.ndarray]:
            nonlocal seed
            out = []
            for i in range(n):
                f, _ = r.render(sun, [], None, False, seed=seed + i, blur_sigma=0, aim_point=aim, target_index=tt)
                m = f.max()
                out.append(np.round(f / m * 255) / 255 if m > 0 else f)
            seed += n
            return out

        gt = desc(img)
        # aim refinement as in blockmix_ba72.score (2 iterations at the calibrated sun size)
        r.set_sunshape(bm.CALIBRATED_SUNSHAPE_STD_MRAD)
        b0 = desc(np.mean(renders(bm.DET_PRED_SEEDS), axis=0)).mu
        cols = []
        for axis in (0, 2):
            saved = aim.clone()
            aim[0, axis] += bm.AIM_STEP_M
            cols.append((desc(np.mean(renders(bm.DET_PRED_SEEDS), axis=0)).mu - b0) / bm.AIM_STEP_M)
            aim = saved
        jac = np.linalg.inv(np.column_stack(cols))
        for _ in range(bm.AIM_ITERATIONS):
            step = jac @ (gt.mu - desc(np.mean(renders(bm.DET_PRED_SEEDS), axis=0)).mu)
            aim[0, 0] += float(step[0])
            aim[0, 2] += float(step[1])
        curve = []
        for s in bm.DET_CURVE_SUNS:
            r.set_sunshape(s)
            curve.append(np.mean([stat_variance(desc(f)) for f in renders(bm.DET_PRED_SEEDS)]))
        b, a = np.polyfit(np.square(bm.DET_CURVE_SUNS), curve, 1)
        s_true = truth[k]["sun_mrad"]
        v_photo = stat_variance(gt)
        s_hat = float(np.sqrt(max((v_photo - a) / b, 1.0)))
        v_sim_true = a + b * s_true ** 2
        dv = v_photo - v_sim_true
        rows.append({"index": k, "s_true": s_true, "s_hat": s_hat, "s_hat_pipeline": scores[k]["sun_fit_mrad"],
                     "a": a, "b": b, "v_photo": v_photo, "sun_share": b * s_true ** 2 / v_sim_true,
                     "dv_rel": dv / v_sim_true, "pred_err": dv / (2 * b * s_true), "err": s_hat - s_true,
                     "curve_resid_rel": float(np.max(np.abs(np.array(curve) - (a + b * np.square(bm.DET_CURVE_SUNS))))
                                              / np.mean(curve))})
        x = rows[-1]
        print(f"{bm.HID} #{k:02d} sun share {x['sun_share']:.2f}  dV/V {x['dv_rel']:+.4f}  "
              f"pred err {x['pred_err']:+.3f}  err {x['err']:+.3f} (pipeline {x['s_hat_pipeline'] - s_true:+.3f})")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{bm.HID}.json").write_text(json.dumps(rows, indent=1))
    med = lambda key: float(np.median([x[key] for x in rows]))  # noqa: E731
    print(f"SUMMARY {bm.HID}: sun share {med('sun_share'):.2f}  b {med('b'):.3e}  dV/V {med('dv_rel'):+.4f}  "
          f"pred err {med('pred_err'):+.3f}  err {med('err'):+.3f}  curve misfit {med('curve_resid_rel'):.4f}")




def kin_test(n_photos: int, n_seeds: int = 8) -> None:
    """Variance at the TRUE sun size: photo vs simulated spot with ideal vs true kinematics.

    ideal: nominal kinematics, aim refined onto the photo's centroid (as the pipeline);
    true:  the draw's true kinematics (heliostat position excluded), aimed at the generator's aim point.
    """
    r = hd.renderer()
    dev = r.device
    kin = r.hg.kinematics
    tensors = (kin.rotation_deviation_parameters, kin.translation_deviation_parameters,
               kin.actuators.optimizable_parameters, kin.actuators.non_optimizable_parameters)
    nominal = [t.data.clone() for t in tensors]
    pert = bm.gen.load_perturbations(bm.root(DRAW), bm.HID)
    pert["base_position"] = [0.0, 0.0, 0.0]
    split = bm.root(DRAW) / "clean" / "dataset" / "train" / bm.HID
    base = "p90" if bm.HID == "BA72" else "p50"
    truth = {x["train_index"]: x for x in json.loads((bm.root(DRAW) / base / "truth_train.json").read_text())}
    dirs = sorted(split.iterdir())
    pick = [dirs[i] for i in np.linspace(0, len(dirs) - 1, n_photos).round().astype(int)]
    seed, rows = 950_000, []
    for d in pick:
        k = int(d.name)
        cal = json.loads((d / "calibration_properties.json").read_text())
        img = np.flipud(np.asarray(Image.open(d / "flux_image.png"), dtype=np.float32) / 255.0).copy()
        tt = int(cal["target_area_index"])
        sun = torch.tensor(cal["incident_ray_direction"], dtype=torch.float, device=dev).view(1, 4)
        w, h = target_plate_dimensions(r.scenario, tt)
        desc = lambda f: ShapeDescriptor(f, w, h)  # noqa: E731
        r.set_sunshape(truth[k]["sun_mrad"])

        def var(aim: torch.Tensor) -> tuple[float, np.ndarray]:
            nonlocal seed
            vs, mus = [], []
            for i in range(n_seeds):
                f, _ = r.render(sun, [], None, False, seed=seed + i, blur_sigma=0, aim_point=aim, target_index=tt)
                f = np.round(f / f.max() * 255) / 255
                dd = desc(f)
                vs.append(stat_variance(dd))
                mus.append(dd.mu)
            seed += n_seeds
            return float(np.mean(vs)), np.mean(mus, axis=0)

        gt = desc(img)
        # ideal kinematics, aim refined onto the photo's centroid (two plain fixed-point steps)
        for t, v in zip(tensors, nominal):
            t.data.copy_(v)
        aim = torch.tensor(cal["focal_spot_enu"], dtype=torch.float, device=dev).view(1, 4)
        for _ in range(3):
            _, mu = var(aim)
            aim[0, 0] += float(gt.mu[0] - mu[0])
            aim[0, 2] += float(gt.mu[1] - mu[1])
        v_ideal, mu_i = var(aim)
        # true kinematics, aimed where the generator aimed
        bm.gen.apply_perturbation(kin, pert, r.hel_idx, dev)
        v_true, mu_t = var(torch.tensor(cal["aim_point_enu"], dtype=torch.float, device=dev).view(1, 4))
        for t, v in zip(tensors, nominal):
            t.data.copy_(v)
        v_photo = stat_variance(gt)
        rows.append({"index": k, "v_photo": v_photo, "v_ideal": v_ideal, "v_true": v_true,
                     "photo_vs_ideal": v_photo / v_ideal - 1, "photo_vs_true": v_photo / v_true - 1,
                     "true_vs_ideal": v_true / v_ideal - 1,
                     "centroid_true_vs_photo_cm": float(np.linalg.norm(mu_t - gt.mu) * 100)})
        x = rows[-1]
        print(f"{bm.HID} #{k:02d} photo/ideal {x['photo_vs_ideal']:+.4f}  photo/true {x['photo_vs_true']:+.4f}  "
              f"true/ideal {x['true_vs_ideal']:+.4f}  (true-kin centroid vs photo {x['centroid_true_vs_photo_cm']:.1f} cm)")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{bm.HID}_kin.json").write_text(json.dumps(rows, indent=1))
    med = lambda key: float(np.median([x[key] for x in rows]))  # noqa: E731
    print(f"KIN {bm.HID}: photo vs ideal {med('photo_vs_ideal'):+.4f}  photo vs true {med('photo_vs_true'):+.4f}  "
          f"true vs ideal {med('true_vs_ideal'):+.4f}  centroid check {med('centroid_true_vs_photo_cm'):.1f} cm")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "kin":
        kin_test(int(sys.argv[2]) if len(sys.argv) > 2 else 6)
    else:
        main(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
