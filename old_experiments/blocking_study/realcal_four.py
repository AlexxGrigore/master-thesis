"""Real-data calibration with modelled blocking, the paper's four heliostats (BA72, BF39, AX39, AM38).

Same recipe as realcal_ba72.py (shared Stage 1, Stage 2 centroid loss, 3 ray seeds per arm, per-photo sun size
from the pipeline's own estimate, PAINT's measured centroid as target). Arms:

  R0  blocking off
  R1  blocking on, the real blockers laid flat (tilt 1) on every train photo
  R3  blocking on, every train photo with the tilts that minimise the 25 % core detection score
      (modelall_ba72.fit_two, objective "score"; always applied). BA72 also keeps its earlier R2 (chi2 tilts).

Only TRAIN photos carry a neighbour pose; best-epoch and held-out photos are predicted without blocking.
Headline metric (real data): held-out direction error (reflection direction vs the measured centroid);
centroid error secondary.

Usage (from this directory)::

    python realcal_four.py motors HID        # add PAINT motor positions to the real photos (checked)
    python realcal_four.py fit               # score/chi2 tilt fits, every real train photo, 4 heliostats, 3 workers
    python realcal_four.py prep HID
    python realcal_four.py run               # all heliostats, arms, seeds; 3 at a time (resumable)
    python realcal_four.py report
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

_here = pathlib.Path(__file__).resolve().parent
ROOT = next(p for p in _here.parents if (p / "datasets" / "synthetic").is_dir())
SYN = ROOT / "datasets" / "synthetic"
HIDS = ("BA72", "BF39", "AX39", "AM38")
SEEDS = (0, 1, 2)
ARMS = {"R0": "blocking off", "R1": "neighbours flat", "R2": "chi2 tilts", "R3": "score tilts"}
NEW_ARMS = ("R0", "R1", "R3")
FITS = ROOT / "new_outputs" / "realdata_controls" / "core_edge" / "fit_core" / "real_score"
RESULTS = ROOT / "new_outputs" / "realcal_four"
N_PARALLEL = 3


def env_for(hid: str) -> dict:
    return dict(os.environ, BLOCKMIX_HID=hid, BLOCKMIX_TAG=f"{hid.lower()}_hr", BLOCKMIX_SCREEN="",
                HR_N_DRAWS="8" if hid == "BA72" else "5", MPLCONFIGDIR="/private/tmp/thesis-mpl")


def data(hid: str) -> pathlib.Path:
    return SYN / f"{hid.lower()}_hr_s0" / "real_photos"


def out(hid: str) -> pathlib.Path:
    return ROOT / "outputs" / "new_mapping_function" / f"{hid.lower()}_realcal"


def run_dir(hid: str, arm: str, seed: int) -> pathlib.Path:
    return out(hid) / f"{arm}_seed{seed}"


def _key(cal: dict) -> str:
    return "_".join(f"{v:.5f}" for v in cal["incident_ray_direction"][:3])


# --------------------------------------------------------------------------------------------- motors
def motors(hid: str) -> None:
    """PAINT motor positions into the real photos' calibration_properties.json (sun + centroid must match)."""
    import logging

    import numpy as np

    logging.disable(logging.INFO)
    import hr_draft_ba72 as hd
    import realdata_controls as rc

    rd = rc.rd
    cfg = rd.cfg
    r = hd.renderer()
    cfg.DATA_MODE = "real"
    cfg.USE_FIXED_SPLIT = True
    cfg.BENCHMARK_NAME = rd.BENCHMARK_NAME
    cfg.BENCHMARK_CSV = cfg.PAINT_DIR / "splits" / f"{rd.BENCHMARK_NAME}.csv"
    cfg.CALIBRATION_DIR = cfg.PAINT_DIR / rd.BENCHMARK_NAME / "calibration_properties"
    cfg.REAL_FLUX_DIR = cfg.PAINT_DIR / rd.BENCHMARK_NAME / "flux_image"
    sp = rd._load_fixed_split_real(hid, cfg, r.hg, r.scenario, r.device, hel_idx=r.hel_idx,
                                   n_hel=r.hg.number_of_heliostats)[:3]
    root = data(hid) / "dataset"
    n = 0
    for name, d in zip(("train", "validation", "test"), sp):
        folder = {"train": "train", "validation": "test", "test": "val"}[name]
        _, cen, rays, m, _, _ = d
        have = sorted((root / folder / hid).iterdir())
        assert len(have) == rays.shape[0], (hid, folder, len(have), rays.shape[0])
        for k in range(rays.shape[0]):
            p = root / folder / hid / f"{k:04d}" / "calibration_properties.json"
            c = json.loads(p.read_text())
            assert np.allclose(c["incident_ray_direction"], rays[k].view(-1).tolist(), atol=1e-7), (folder, k)
            assert np.allclose(c["focal_spot_enu"], cen[k].view(-1).tolist(), atol=1e-6), (folder, k)
            c["motor_position"] = [float(v) for v in m[k].view(-1).tolist()]
            p.write_text(json.dumps(c, indent=2))
            n += 1
    print(f"{hid}: motor positions added to {n} real photos", flush=True)


# --------------------------------------------------------------------------------------------- fits
def fit_jobs() -> list[tuple[str, int]]:
    jobs = [(h, int(p.name)) for h in HIDS for p in sorted((data(h) / "dataset" / "train" / h).iterdir())]
    return sorted(jobs, key=lambda j: (j[1], j[0]))


def fit_worker(hid: str, shard: int, n: int) -> None:
    """One heliostat's share of the real train photos (the renderer is per heliostat)."""
    import logging

    import numpy as np
    from PIL import Image

    logging.disable(logging.INFO)
    import hr_draft_ba72 as hd
    import modelall_ba72 as ma

    FITS.mkdir(parents=True, exist_ok=True)
    dest = FITS / f"{hid}_shard{shard}.json"
    done = json.loads(dest.read_text()) if dest.exists() else []
    have = {x["k"] for x in done}
    sun = {x["train_index"]: float(x["sun_fit_mrad"]) for x in
           json.loads((data(hid) / "scores_train.json").read_text())}
    ks = [k for h, k in fit_jobs() if h == hid][shard::n]
    todo = [k for k in ks if k not in have]
    if not todo:
        return
    r = hd.renderer()
    for k in todo:
        folder = data(hid) / "dataset" / "train" / hid / f"{k:04d}"
        cal = json.loads((folder / "calibration_properties.json").read_text())
        raw = np.flipud(np.asarray(Image.open(folder / "flux_image.png"), dtype=np.float64) / 255.0).copy()
        rec = ma.fit_two(r, cal, raw, sun[k], dict(hid=hid, k=k, key=_key(cal), sun_mrad=sun[k]))
        done.append(rec)
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(done))
        tmp.replace(dest)
        print(f"{hid} {k} chi2 {rec['chi2']['best_pct']:.1f} score {rec['score']['best_pct']:.1f} "
              f"{rec['seconds']:.0f} s", flush=True)


def fit_all() -> None:
    """3 workers; each walks the four heliostats in turn (one renderer load per heliostat and worker)."""
    def launch(i):
        codes = []
        with (FITS / f"worker{i}.log").open("a") as fh:
            for h in HIDS:
                codes.append(subprocess.call([sys.executable, __file__, "fit_one", h, str(i), str(N_PARALLEL)],
                                             stdout=fh, stderr=subprocess.STDOUT, cwd=str(_here), env=env_for(h)))
        return codes
    FITS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with ThreadPoolExecutor(N_PARALLEL) as pool:
        codes = list(pool.map(launch, range(N_PARALLEL)))
    print("fit exit codes", codes, f"{(time.time() - t0) / 60:.1f} min", flush=True)


def load_fits(hid: str) -> dict[int, dict]:
    return {x["k"]: x for p in sorted(FITS.glob(f"{hid}_shard*.json")) for x in json.loads(p.read_text())}


# --------------------------------------------------------------------------------------------- prep
def prep(hid: str) -> None:
    import numpy as np
    import torch

    import blockmix_ba72 as bm
    import hr_draft_ba72 as hd
    from blocking_utils import blocker_rotation_facing_direction, sample_key

    o = out(hid)
    o.mkdir(parents=True, exist_ok=True)
    sun = {}
    for split in ("train", "test", "val"):
        for x in json.loads((data(hid) / f"scores_{split}.json").read_text()):
            cal = json.loads((data(hid) / "dataset" / split / hid / f"{x['train_index']:04d}" /
                              "calibration_properties.json").read_text())
            sun[sample_key(torch.tensor(cal["incident_ray_direction"]))] = float(x["sun_fit_mrad"])
    (o / "sun_table.json").write_text(json.dumps(sun, indent=1))
    fits = load_fits(hid)
    train = sorted(int(p.name) for p in (data(hid) / "dataset" / "train" / hid).iterdir())
    assert sorted(fits) == train, f"{hid}: fits cover {len(fits)} of {len(train)} train photos"
    r = hd.renderer()
    hel_pos = r.hg.positions[r.hel_idx, :3].detach().cpu()
    row = {n: j for j, n in enumerate(r.hg.names)}
    blockers = tuple(bm.REAL_BLOCKERS)
    specs = {"R1": {}, "R3": {}}
    rows_out = []
    for k in train:
        cal = json.loads((data(hid) / "dataset" / "train" / hid / f"{k:04d}" / "calibration_properties.json")
                         .read_text())
        key = sample_key(torch.tensor(cal["incident_ray_direction"]))
        assert key == fits[k]["key"]
        los = torch.tensor(cal["focal_spot_enu"][:3], dtype=torch.float) - hel_pos
        tilts = {n: float(fits[k]["score"]["best_tilts"].get(n, 1.0)) for n in blockers}
        specs["R1"][key] = {row[n]: blocker_rotation_facing_direction(los, 1.0) for n in blockers}
        specs["R3"][key] = {row[n]: blocker_rotation_facing_direction(los, t) for n, t in tilts.items()}
        rows_out.append({"train_index": k, "score_pct": fits[k]["score"]["best_pct"],
                         "chi2_pct": fits[k]["chi2"]["best_pct"], "tilts": tilts})
    for arm, spec in specs.items():
        if arm == "R1" and (o / "spec_R1.json").exists():
            continue  # BA72: the spec its existing R1 runs used
        (o / f"spec_{arm}.json").write_text(json.dumps(bm._spec_json(spec, {"samples": rows_out}), indent=1))
    print(f"{hid}: blockers {blockers}, sun table {len(sun)}, specs for {len(train)} train photos, score-fitted "
          f"blocked median {np.median([x['score_pct'] for x in rows_out]):.1f} %", flush=True)


# --------------------------------------------------------------------------------------------- training
def one(hid: str, arm: str, seed: int, stage1_only: bool = False) -> None:
    import importlib
    import logging

    import torch

    import blockmix_train as bt
    import blocking_utils as bu
    from artist.util import get_device, set_logger_config

    set_logger_config()
    logging.getLogger("artist").setLevel(logging.WARNING)
    device = get_device()
    cfg, tr, gen, study = bt.cfg, bt.tr, bt.gen, bt.study
    dataset = data(hid) / "dataset"
    scenario_path = gen.SCENARIO_ROOT / hid / "scenario.h5"
    sunshape = study.calibrated_sunshape_std_mrad(hid)
    o = out(hid)
    s1 = o / "stage1"
    if not (s1 / "stage1_checkpoint.pt").exists():
        bt.common_cfg(1)
        cfg.CENTROID_TARGET_FROM_PREPROCESSED = False  # real photos: PAINT's measured centroid is the target
        t0 = time.time()
        res = tr.run(heliostat_id=hid, dataset_dir=dataset, output_dir=s1, cfg=cfg, device=device,
                     skip_stage2=True, make_plots=False, scenario_path=scenario_path, sunshape_std_mrad=sunshape)
        res["minutes"] = (time.time() - t0) / 60
        (s1 / "stage1_summary.json").write_text(json.dumps(res, indent=2, default=str))
    if stage1_only:
        return
    d = run_dir(hid, arm, seed)
    if (d / "stage2_summary.json").exists():
        return
    modelling = arm != "R0"
    bt.common_cfg(2, blocking=modelling)
    cfg.CENTROID_TARGET_FROM_PREPROCESSED = False
    cfg.STAGE2_RAY_SEED_OFFSET = seed
    cfg.PER_SAMPLE_SUN_MRAD = {k: float(v) for k, v in json.loads((o / "sun_table.json").read_text()).items()}
    if modelling:
        raw = json.loads((o / f"spec_{arm}.json").read_text())["per_sample"]
        table = {key: {int(rw): torch.tensor(rot, dtype=torch.float32) for rw, rot in rows.items()}
                 for key, rows in raw.items()}
        for name in ("one_heliostat_demo.blocking_study.blocking_utils", "blocking_utils"):
            try:
                mod = importlib.import_module(name)
            except ImportError:
                continue
            mod.PER_SAMPLE_BLOCKERS, mod.PER_SAMPLE_AIMS = table, None
        assert bu.PER_SAMPLE_BLOCKERS is table
    t0 = time.time()
    res = tr.run(heliostat_id=hid, dataset_dir=dataset, output_dir=d, cfg=cfg, device=device,
                 skip_stage2=False, make_plots=False, stage1_checkpoint=s1 / "stage1_checkpoint.pt",
                 scenario_path=scenario_path, blocking=modelling, sunshape_std_mrad=sunshape)
    res["minutes"] = (time.time() - t0) / 60
    res["arm"], res["seed"], res["hid"] = arm, seed, hid
    (d / "stage2_summary.json").write_text(json.dumps(res, indent=2, default=str))


def jobs() -> list[tuple[str, str, int]]:
    out_ = []
    for hid in HIDS:
        arms = ("R3",) if hid == "BA72" else ("R1", "R3", "R0")  # BA72 R0/R1 exist (realcal_ba72.py)
        out_ += [(hid, a, s) for s in SEEDS for a in arms]
    return out_


def run() -> None:
    def call(args, hid, log):
        with log.open("a") as fh:
            return subprocess.call([sys.executable, __file__, *args], stdout=fh, stderr=subprocess.STDOUT,
                                   cwd=str(_here), env=env_for(hid))
    # every heliostat's shared Stage 1 first (no ray tracing, quick)
    for hid in HIDS:
        out(hid).mkdir(parents=True, exist_ok=True)
        if not (out(hid) / "stage1" / "stage1_checkpoint.pt").exists():
            code = call(["stage1", hid], hid, out(hid) / "stage1.log")
            print(hid, "stage 1 exit", code, flush=True)

    def launch(job):
        hid, arm, seed = job
        if (run_dir(hid, arm, seed) / "stage2_summary.json").exists():
            return 0
        run_dir(hid, arm, seed).mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        code = call(["one", hid, arm, str(seed)], hid, out(hid) / f"{arm}_seed{seed}.log")
        print(hid, arm, seed, "exit", code, f"{(time.time() - t0) / 60:.1f} min", flush=True)
        return code
    js = jobs()
    with ThreadPoolExecutor(N_PARALLEL) as pool:
        codes = list(pool.map(launch, js))
    print("failed:", [j for j, c in zip(js, codes) if c] or "none", flush=True)


# --------------------------------------------------------------------------------------------- report
def report() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy.stats import wilcoxon

    RESULTS.mkdir(parents=True, exist_ok=True)
    md = ["# Real-data calibration with modelled blocking: BA72, BF39, AX39, AM38", "",
          "Real PAINT photos, split 50/20/20 (train / best-epoch / held out). Stage 1 shared per heliostat; Stage 2 "
          "centroid loss, 3 ray seeds per arm. Headline: held-out DIRECTION error (reflection direction vs the "
          "measured centroid); centroid error secondary. Per heliostat: median over held-out photos, mean over seeds. "
          "Held-out photos are predicted without blocking in every arm.", "",
          "| Heliostat | Stage 1 dir | R0 off dir | R1 flat dir | R3 score tilts dir | R2 chi2 tilts dir | "
          "Stage 1 cen | R0 cen | R1 cen | R3 cen | R3 fitted blocked % (median, train) |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    per = {}
    tests = ["", "Per photo (mean over seeds), R3 vs R0 and R3 vs R1, direction error:", "",
             "| Heliostat | R3 - R0 median diff | better / worse | Wilcoxon p | R3 - R1 median diff | better / worse | "
             "Wilcoxon p |", "|---|---|---|---|---|---|---|"]
    for hid in HIDS:
        s1f = out(hid) / "stage1" / "stage1_summary.json"
        if not s1f.exists():
            continue
        a1 = json.loads(s1f.read_text())["after_stage1"]
        cell = {}
        for arm in ARMS:
            rs = [json.loads((run_dir(hid, arm, s) / "stage2_summary.json").read_text()) for s in SEEDS
                  if (run_dir(hid, arm, s) / "stage2_summary.json").exists()]
            if rs:
                cell[arm] = (np.mean([r["after_stage2"]["direction_mrad_median"] for r in rs]),
                             np.mean([r["after_stage2"]["centroid_mrad_median"] for r in rs]), len(rs))
                per[(hid, arm)] = np.mean([np.array(r["per_sample_test"]["s2_direction_mrad"]) for r in rs], axis=0)
        sp = json.loads((out(hid) / "spec_R3.json").read_text())["samples"] if (out(hid) / "spec_R3.json").exists() \
            else []
        f = lambda a, i: f"{cell[a][i]:.2f}" if a in cell else "-"  # noqa: E731
        md.append(f"| {hid} | {a1['direction_mrad_median']:.2f} | {f('R0', 0)} | {f('R1', 0)} | {f('R3', 0)} | "
                  f"{f('R2', 0)} | {a1['centroid_mrad_median']:.2f} | {f('R0', 1)} | {f('R1', 1)} | {f('R3', 1)} | "
                  + (f"{np.median([x['score_pct'] for x in sp]):.1f} |" if sp else "- |"))
        row = [hid]
        for ref in ("R0", "R1"):
            if (hid, "R3") in per and (hid, ref) in per:
                dd = per[(hid, "R3")] - per[(hid, ref)]
                row += [f"{np.median(dd):+.3f}", f"{int((dd < 0).sum())} / {int((dd > 0).sum())}",
                        f"{wilcoxon(dd).pvalue:.2f}"]
            else:
                row += ["-", "-", "-"]
        tests.append("| " + " | ".join(row) + " |")
    (RESULTS / "RESULTS.md").write_text("\n".join(md + tests) + "\n")
    print("\n".join(md + tests))

    fig, axes = plt.subplots(1, len(HIDS), figsize=(3.2 * len(HIDS), 3.8), sharey=False)
    col = {"R0": "#0072B2", "R1": "#999999", "R3": "#D55E00"}
    for ax, hid in zip(axes, HIDS):
        for i, arm in enumerate(("R0", "R1", "R3")):
            if (hid, arm) not in per:
                continue
            v = per[(hid, arm)]
            ax.scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-.12, .12, len(v)), v, s=12,
                       color=col[arm], alpha=.6, edgecolor="none")
            ax.hlines(np.median(v), i - .25, i + .25, color="black", lw=2)
        ax.set_xticks(range(3), ["off", "flat", "score\ntilts"])
        ax.set_title(hid)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("held-out direction error [mrad]")
    fig.suptitle("Real photos: blocking off / neighbours flat / score-fitted tilts (bar = median)")
    fig.tight_layout()
    fig.savefig(RESULTS / "realcal_four.png", dpi=150)


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "motors":
        motors(sys.argv[2])
    elif c == "fit":
        fit_all()
    elif c == "fit_one":
        fit_worker(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    elif c == "prep":
        prep(sys.argv[2])
    elif c == "stage1":
        one(sys.argv[2], "R0", 0, stage1_only=True)
    elif c == "one":
        one(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    elif c == "run":
        run()
    elif c == "report":
        report()
