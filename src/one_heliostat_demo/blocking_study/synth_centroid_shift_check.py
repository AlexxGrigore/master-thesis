"""Does the real-data centroid-shift test (realdata_centroid_shift.py) find blocking where it is known to be?

Same regression on simulated photos with known blocking, using the saved v3 calibrations (no training):

  case        dataset (train photos blocked, selection and final test clean)     calibration
  50 %        BA72 p50cs (8 draws)                                               hB50 (blocked photos kept)
  maximum     BA72, BF39, AX39, AM38 pmax90cs (8 / 5 / 5 / 5 draws)              hBM
  control     the clean datasets of the same heliostats and draws                hA (clean training)

Per photo: residual r = direction to the photo's centroid minus the calibrated model (beam axis plus the simulated
surface offset), as in the real-data test. Three shifts:
  true      the photo's centroid minus the same photo's centroid in the clean dataset (same rays, no neighbours):
            the exact blocking shift, 0 on unblocked photos
  pointing  / upright   the shifts the real-data test predicts (neighbours aimed at the receiver / cone-test
            blockers upright), computed exactly as there

Expected if the method works: slope ~1 on the unabsorbable part of the true shift, positive for the predicted
shifts where blocking is present, ~0 in the clean control.

Output: new_outputs/realdata_centroid_shift/synthetic_check/ (per draw json, RESULTS.md, plot).

Usage
-----
    python synth_centroid_shift_check.py            # compute what is missing, then analyse
    python synth_centroid_shift_check.py --analyse
"""

from __future__ import annotations

import argparse
import json
import logging
import pathlib
import sys
import time

import numpy as np
import torch

_here = pathlib.Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

import realdata_centroid_shift as rc  # noqa: E402

log = logging.getLogger("synthcheck")
ROOT = rc.ROOT
DATA = ROOT / "datasets" / "synthetic"
RUNS = ROOT / "outputs" / "new_mapping_function"
OUT = rc.OUT / "synthetic_check"
DRAWS = {"BA72": 8, "BF39": 5, "AX39": 5, "AM38": 5}
CASES = {"50 %": ("p50cs", "hB50", ("BA72",)),
         "maximum": ("pmax90cs", "hBM", tuple(DRAWS)),
         "control": ("clean", "hA", tuple(DRAWS))}
SHIFTS = ("true", "pointing", "upright")
SPLITS = ("train", "val", "test")


def photos(hid: str, draw: int, variant: str) -> list[dict]:
    out = []
    for split in SPLITS:
        for d in sorted((DATA / f"{hid.lower()}_hr_s{draw}" / variant / "dataset" / split / hid).glob("[0-9]*")):
            cal = json.loads((d / "calibration_properties.json").read_text())
            clean = json.loads((DATA / f"{hid.lower()}_hr_s{draw}" / "clean" / "dataset" / split / hid / d.name /
                                "calibration_properties.json").read_text())
            out.append({"split": split, "k": int(d.name), "cal": cal, "clean_centroid": clean["focal_spot_enu"][:3]})
    return out


def kinematics(hid: str, draw: int, arm: str, device):
    import h5py
    from artist.scenario.scenario import Scenario
    from kr_loss_analysis import load_ckpt
    with h5py.File(ROOT / "scenarios" / "neighbourhoods" / hid / "scenario.h5") as fh:
        sc = Scenario.load_scenario_from_hdf5(scenario_file=fh, device=device,
                                              number_of_surface_points_per_facet=torch.tensor([2, 2]))
    hg = sc.heliostat_field.heliostat_groups[0]
    ck = RUNS / f"{hid.lower()}_hr_v3" / f"s{draw}" / arm / "stage2_centroid" / "stage2_checkpoint.pt"
    base = load_ckpt(hg.kinematics, ck, device)
    return hg, hg.names.index(hid), base, torch.load(ck, map_location=device)


def beams(hg, hel_idx: int, base, samples: list[dict], device) -> tuple[np.ndarray, np.ndarray]:
    from kr_loss_analysis import rays_for
    with torch.no_grad():
        r, o = rays_for(hg.kinematics, hg, hel_idx, samples, base, device)
    return o.cpu().numpy().astype(float), torch.nn.functional.normalize(r, dim=-1).cpu().numpy().astype(float)


def one(hid: str, draw: int, variant: str, arm: str, device) -> list[dict]:
    ph = photos(hid, draw, variant)
    samples = [p["cal"] for p in ph]
    hg, hel_idx, base, ck = kinematics(hid, draw, arm, device)
    origin, refl = beams(hg, hel_idx, base, samples, device)
    # Jacobian of the beam direction over the 12 Stage-2 parameters (as in the real-data test)
    kin = hg.kinematics
    tensors = {"rotation": kin.rotation_deviation_parameters, "act_angle": kin.actuators.optimizable_parameters,
               "act_offset": kin.actuators.non_optimizable_parameters}
    cols = []
    for name, idx in rc.TRAINED:
        rc._set(kin, ck)
        tensors[name].data[(hel_idx, *idx[1:])] += rc.EPS
        cols.append((beams(hg, hel_idx, base, samples, device)[1] - refl) / rc.EPS)
    rc._set(kin, ck)
    recs = []
    for k, p in enumerate(ph):
        o, c = origin[k], np.array(p["cal"]["focal_spot_enu"][:3], dtype=float)
        basis = rc.los_basis((c - o) / np.linalg.norm(c - o))
        recs.append({"split": p["split"], "k": p["k"], "target": int(p["cal"]["target_area_index"]),
                     "range_m": float(np.linalg.norm(c - o)), "origin": o.tolist(), "basis": basis.tolist(),
                     "centroid": c.tolist(), "sun": p["cal"]["incident_ray_direction"],
                     "r_mrad": (rc.angular(c, o, basis) - basis @ refl[k] * 1000).tolist(),
                     "s_true_mrad": (rc.angular(c, o, basis) - rc.angular(np.array(p["clean_centroid"]), o, basis)).tolist(),
                     "J": np.stack([basis @ col[k] * 1000 for col in cols], 1).tolist()})
    rc.shifts(hid, recs, device)
    return recs


def compute() -> None:
    from artist.util import get_device
    dev = get_device()
    for case, (variant, arm, hids) in CASES.items():
        for hid in hids:
            for d in range(DRAWS[hid]):
                f = OUT / f"{hid}_s{d}_{arm}.json"
                if f.exists():
                    continue
                t0 = time.time()
                recs = one(hid, d, variant, arm, dev)
                f.write_text(json.dumps(recs))
                log.info(f"{case}: {hid} s{d} {arm}: {len(recs)} photos, true shift on train median "
                         f"{np.median([np.hypot(*x['s_true_mrad']) for x in recs if x['split'] == 'train']):.3f} mrad "
                         f"({time.time() - t0:.0f}s)")


def regression(groups: list[list[dict]], key: str, rng, n_null: int = 1000) -> dict:
    """Slope of the residual on the shift `key`, raw and on the unabsorbable part, with shuffle and roll nulls."""
    R, S, Rp, Sp, J, O = [], [], [], [], [], []
    for v in groups:
        r = np.array([x["r_mrad"] for x in v]) - np.array([x["surface_offset_mrad"] for x in v])
        s = np.array([x[f"s_{key}_mrad"] for x in v])
        j = np.array([x["J"] for x in v])
        r, s = r - r.mean(0), s - s.mean(0)
        R.append(r)
        S.append(s)
        J.append(j)
        Rp.append(rc.unabsorbed(r, j))
        Sp.append(rc.unabsorbed(s, j))
        O.append(np.argsort([np.degrees(np.arctan2(-x["sun"][0], -x["sun"][1])) % 360 for x in v]))
    out = {"absorbed": 1 - (np.vstack(Sp) ** 2).sum() / max((np.vstack(S) ** 2).sum(), 1e-12),
           "beta_raw": rc.slope(np.vstack(R), np.vstack(S)), "beta": rc.slope(np.vstack(Rp), np.vstack(Sp))}

    def rolled(s, o):
        q = s.copy()
        q[o] = np.roll(s[o], rng.integers(len(s) // 4, 3 * len(s) // 4), axis=0)
        return q

    for name, perm in (("shuffle", lambda s, o: s[rng.permutation(len(s))]), ("roll", rolled)):
        null = np.array([rc.slope(np.vstack(Rp), np.vstack([rc.unabsorbed(perm(s, o), j) for s, o, j in zip(S, O, J)]))
                         for _ in range(n_null)])
        out[f"{name}_lo"], out[f"{name}_hi"] = np.quantile(null, [0.025, 0.975])
        out[f"{name}_p"] = float((np.abs(null) >= abs(out["beta"])).mean())
    return out


def analyse() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(0)
    L = ["# Check on simulated photos: does the centroid-shift test find blocking where it is known to be?", "",
         "Saved v3 calibrations, no training. Residual = photo centroid minus the calibrated model (axis plus "
         "simulated surface offset). Shifts: **true** = the photo's centroid minus its clean twin (exact, 0 on "
         "unblocked photos); **pointing / upright** = the shifts the real-data test predicts. beta = slope on the "
         "part of the shift the calibration cannot absorb (1 = the shift is fully in the residuals); beta raw = on "
         "the whole shift. Null ranges are 95 % of beta when the shifts are shuffled / rolled along the sun "
         "azimuth within each draw.", "",
         "| case | heliostats (draws) | shift | absorbed | beta raw | beta | shuffle null | p | roll null | p |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    rows = {}
    for case, (_variant, arm, hids) in CASES.items():
        for scope in ([hids] if len(hids) == 1 else [hids] + [(h,) for h in hids]):
            groups = [json.loads(f.read_text()) for h in scope for f in sorted(OUT.glob(f"{h}_s*_{arm}.json"))]
            if not groups:
                continue
            for key in SHIFTS:
                x = regression(groups, key, rng, 300 if len(scope) == 1 else 1000)
                rows[(case, scope, key)] = x
                label = ", ".join(f"{h} ({DRAWS[h]})" for h in scope) if len(scope) > 1 else f"{scope[0]} ({DRAWS[scope[0]]})"
                L.append(f"| {case if scope == (hids if len(hids) == 1 else hids) else ''} | {label} | {key} | "
                         f"{100 * x['absorbed']:.0f} % | {x['beta_raw']:+.2f} | **{x['beta']:+.2f}** | "
                         f"{x['shuffle_lo']:+.2f} .. {x['shuffle_hi']:+.2f} | {x['shuffle_p']:.3f} | "
                         f"{x['roll_lo']:+.2f} .. {x['roll_hi']:+.2f} | {x['roll_p']:.3f} |")
    real = (rc.OUT / "RESULTS.md").read_text()
    L += ["", "Real data for comparison (realdata_centroid_shift/RESULTS.md): beta -0.98 (pointing) / -0.86 (upright), "
          "roll-null p 0.016 / 0.094; beta raw +0.13 / -0.08.", ""]
    (OUT / "RESULTS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))

    fig, ax = plt.subplots(figsize=(8, 4.6))
    labels, vals, cols = [], [], []
    for case, (_v, _a, hids) in CASES.items():
        for key, c in zip(SHIFTS, ("#0b0b0b", "#2a78d6", "#1baf7a")):
            x = rows.get((case, hids, key))
            if x is None:
                continue
            labels.append(f"{case}\n{key}")
            vals.append((x["beta"], x["roll_lo"], x["roll_hi"]))
            cols.append(c)
    xs = np.arange(len(vals))
    for i, ((b, lo, hi), c) in enumerate(zip(vals, cols)):
        ax.fill_between([i - 0.3, i + 0.3], lo, hi, color="#e4e3df", zorder=1)
        ax.scatter(i, b, s=40, color=c, zorder=3)
    ax.axhline(1, color="#eb6834", ls=(0, (4, 3)), lw=1.2, label="shift fully in the residuals")
    ax.axhline(0, color="#52514e", lw=0.8)
    ax.set_xticks(xs, labels, fontsize=8)
    ax.set_ylabel("beta (unabsorbable part)")
    ax.set_title("simulated photos: slope found (dots) vs range under no effect (grey)", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "synthetic_check.png", dpi=150)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analyse", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    for noisy in ("artist", "PIL", "matplotlib", "gen_study", "train", "cshift"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    OUT.mkdir(parents=True, exist_ok=True)
    if not args.analyse:
        compute()
    analyse()


if __name__ == "__main__":
    main()
