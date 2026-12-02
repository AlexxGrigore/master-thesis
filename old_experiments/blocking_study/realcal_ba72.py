"""Real-data calibration of BA72 with and without modelled blocking (Stage 1 + Stage 2 centroid).

Data: BA72's real PAINT calibration photos (``ba72_hr_s0/real_photos``, 49 train / 20 best-epoch / 20 held
out), per-photo sun size = the pipeline's own estimate on that photo (``real_photos/scores_*.json``).

Arms (all share one Stage 1, which never ray-traces; Stage 2 = centroid loss, settings of blockmix_train):

  R0  blocking off
  R1  blocking on, the three real blockers (AZ70, AZ71, BA71) laid flat (tilt 1) on every train photo
  R2  blocking on, per train photo the tilts the 25 % core fit found (fit_core_compare.py, plain real photos);
      flat where the fit found no blocking

Other neighbours stay aimed at the receiver (as in the fit). Only TRAIN photos carry a neighbour pose; the
best-epoch and held-out photos are predicted without blocking in every arm. Each arm runs with 3 ray seeds
(``cfg.STAGE2_RAY_SEED_OFFSET``). Centroid target = PAINT's measured centroid (the image-derived one is 4 cm off on real photos and
is refused by train.py). Metric: train.py's held-out evaluation, predicted vs measured spot centre
(centroid mrad) and the reflection direction (direction mrad).

Usage (from this directory)::

    python realcal_ba72.py prep
    python realcal_ba72.py run            # all arm x seed jobs, at most 3 at a time (resumable)
    python realcal_ba72.py one R2 1       # one job
    python realcal_ba72.py report
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("BLOCKMIX_HID", "BA72")
os.environ.setdefault("BLOCKMIX_TAG", "ba72_hr")
os.environ.setdefault("BLOCKMIX_SCREEN", "")
os.environ.setdefault("HR_N_DRAWS", "8")
os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/thesis-mpl")

import numpy as np  # noqa: E402

HID = "BA72"
_here = pathlib.Path(__file__).resolve().parent
ROOT = _here.parents[2]
DATA = ROOT / "datasets" / "synthetic" / "ba72_hr_s0" / "real_photos"
FITS = ROOT / "new_outputs" / "realdata_controls" / "core_edge" / "fit_core" / "real"
OUT = ROOT / "outputs" / "new_mapping_function" / "ba72_realcal"
RESULTS = ROOT / "new_outputs" / HID / "realcal"
ARMS = {"R0": "blocking off", "R1": "neighbours flat", "R2": "fitted tilts (25 % core)"}
SEEDS = (0, 1, 2)
BLOCKERS = ("AZ70", "AZ71", "BA71")
FIT_ARM = "core"
N_PARALLEL = 3


def prep() -> None:
    """Sun table (all splits) and the two neighbour-pose specs (train photos)."""
    import torch

    import blockmix_ba72 as bm
    import hr_draft_ba72 as hd
    from blocking_utils import blocker_rotation_facing_direction, sample_key

    OUT.mkdir(parents=True, exist_ok=True)
    sun = {}
    for split in ("train", "test", "val"):
        for x in json.loads((DATA / f"scores_{split}.json").read_text()):
            cal = json.loads((DATA / "dataset" / split / HID / f"{x['train_index']:04d}" /
                              "calibration_properties.json").read_text())
            sun[sample_key(torch.tensor(cal["incident_ray_direction"]))] = float(x["sun_fit_mrad"])
    (OUT / "sun_table.json").write_text(json.dumps(sun, indent=1))

    fits = {}
    for f in sorted(FITS.glob("shard*.json")):
        for x in json.loads(f.read_text()):
            if x["kind"] == "real":
                fits[x["k"]] = x
    r = hd.renderer()
    hel_pos = r.hg.positions[r.hel_idx, :3].detach().cpu()
    row = {n: j for j, n in enumerate(r.hg.names)}
    specs = {"R1": {}, "R2": {}}
    rows_out = []
    train = sorted(int(p.name) for p in (DATA / "dataset" / "train" / HID).iterdir())
    assert sorted(fits) == train, "fits must cover every train photo"
    for k in train:
        cal = json.loads((DATA / "dataset" / "train" / HID / f"{k:04d}" / "calibration_properties.json").read_text())
        key = sample_key(torch.tensor(cal["incident_ray_direction"]))
        los = torch.tensor(cal["focal_spot_enu"][:3], dtype=torch.float) - hel_pos
        fit = fits[k][FIT_ARM]
        tilts = {n: float(fit["fit_tilts"].get(n, 1.0)) for n in BLOCKERS}
        specs["R1"][key] = {row[n]: blocker_rotation_facing_direction(los, 1.0) for n in BLOCKERS}
        specs["R2"][key] = {row[n]: blocker_rotation_facing_direction(los, t) for n, t in tilts.items()}
        rows_out.append({"train_index": k, "fit_pct": fit["fit_pct"], "tilts": tilts})
    for arm, spec in specs.items():
        (OUT / f"spec_{arm}.json").write_text(json.dumps(bm._spec_json(spec, {"samples": rows_out}), indent=1))
    print(f"sun table {len(sun)} photos; specs for {len(train)} train photos; "
          f"R2 fitted blocked: median {np.median([x['fit_pct'] for x in rows_out]):.1f} %")


def run_dir(arm: str, seed: int) -> pathlib.Path:
    return OUT / f"{arm}_seed{seed}"


def one(arm: str, seed: int) -> None:
    import logging

    import torch

    import blockmix_train as bt
    import blocking_utils as bu
    from artist.util import get_device, set_logger_config

    set_logger_config()
    logging.getLogger("artist").setLevel(logging.WARNING)
    device = get_device()
    cfg, tr, gen, study = bt.cfg, bt.tr, bt.gen, bt.study
    dataset = DATA / "dataset"
    scenario_path = gen.SCENARIO_ROOT / HID / "scenario.h5"
    sunshape = study.calibrated_sunshape_std_mrad(HID)
    s1 = OUT / "stage1"
    if not (s1 / "stage1_checkpoint.pt").exists():
        bt.common_cfg(1)
        cfg.CENTROID_TARGET_FROM_PREPROCESSED = False  # real photos: PAINT's measured centroid is the target
        t0 = time.time()
        res = tr.run(heliostat_id=HID, dataset_dir=dataset, output_dir=s1, cfg=cfg, device=device,
                     skip_stage2=True, make_plots=False, scenario_path=scenario_path, sunshape_std_mrad=sunshape)
        res["minutes"] = (time.time() - t0) / 60
        (s1 / "stage1_summary.json").write_text(json.dumps(res, indent=2, default=str))
    out = run_dir(arm, seed)
    if (out / "stage2_summary.json").exists():
        return
    modelling = arm != "R0"
    bt.common_cfg(2, blocking=modelling)
    cfg.CENTROID_TARGET_FROM_PREPROCESSED = False  # real photos: PAINT's measured centroid is the target
    cfg.STAGE2_RAY_SEED_OFFSET = seed
    cfg.PER_SAMPLE_SUN_MRAD = {k: float(v) for k, v in json.loads((OUT / "sun_table.json").read_text()).items()}
    if modelling:
        raw = json.loads((OUT / f"spec_{arm}.json").read_text())["per_sample"]
        bu.PER_SAMPLE_BLOCKERS = {key: {int(rw): torch.tensor(rot, dtype=torch.float32) for rw, rot in rows.items()}
                                  for key, rows in raw.items()}
        bu.PER_SAMPLE_AIMS = None
        import importlib
        try:
            mod = importlib.import_module("one_heliostat_demo.blocking_study.blocking_utils")
            mod.PER_SAMPLE_BLOCKERS, mod.PER_SAMPLE_AIMS = bu.PER_SAMPLE_BLOCKERS, None
        except ImportError:
            pass
    t0 = time.time()
    res = tr.run(heliostat_id=HID, dataset_dir=dataset, output_dir=out, cfg=cfg, device=device,
                 skip_stage2=False, make_plots=False, stage1_checkpoint=s1 / "stage1_checkpoint.pt",
                 scenario_path=scenario_path, blocking=modelling, sunshape_std_mrad=sunshape)
    res["minutes"] = (time.time() - t0) / 60
    res["arm"], res["seed"] = arm, seed
    (out / "stage2_summary.json").write_text(json.dumps(res, indent=2, default=str))


def run() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    # Stage 1 first, alone (shared by every job)
    if not (OUT / "stage1" / "stage1_checkpoint.pt").exists():
        with (OUT / "stage1.log").open("a") as fh:
            subprocess.call([sys.executable, __file__, "one", "R0", "0", "--stage1-only"], stdout=fh,
                            stderr=subprocess.STDOUT, cwd=str(_here))
    jobs = [(a, s) for s in SEEDS for a in ("R1", "R2", "R0")]  # long blocking jobs first

    def launch(job):
        arm, seed = job
        if (run_dir(arm, seed) / "stage2_summary.json").exists():
            return 0
        run_dir(arm, seed).mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        with (OUT / f"{arm}_seed{seed}.log").open("a") as fh:
            code = subprocess.call([sys.executable, __file__, "one", arm, str(seed)], stdout=fh,
                                   stderr=subprocess.STDOUT, cwd=str(_here))
        print(arm, seed, "exit", code, f"{(time.time() - t0) / 60:.1f} min", flush=True)
        return code

    with ThreadPoolExecutor(N_PARALLEL) as pool:
        codes = list(pool.map(launch, jobs))
    print("exit codes", codes, flush=True)


def report() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import wilcoxon

    RESULTS.mkdir(parents=True, exist_ok=True)
    s1 = json.loads((OUT / "stage1" / "stage1_summary.json").read_text())
    runs = {}
    for arm in ARMS:
        for s in SEEDS:
            f = run_dir(arm, s) / "stage2_summary.json"
            if f.exists():
                runs[(arm, s)] = json.loads(f.read_text())
    md = [f"# {HID} real-data calibration: blocking modelled or not", "",
          "Real PAINT photos, 49 train / 20 best-epoch / 20 held out. Stage 1 shared; Stage 2 centroid loss, 3 ray "
          "seeds per arm. Held-out error = predicted vs measured spot centre, and the reflection direction "
          "(both mrad; real photos have no true axis). Held-out photos are predicted without blocking in every arm.",
          "", "| Run | Centroid, median | Centroid, mean | Direction, median | Direction, mean | Minutes |",
          "|---|---|---|---|---|---|"]
    a1 = s1["after_stage1"]
    md.append(f"| Stage 1 only | {a1['centroid_mrad_median']:.3f} | {a1['centroid_mrad_mean']:.3f} | "
              f"{a1['direction_mrad_median']:.3f} | {a1['direction_mrad_mean']:.3f} | - |")
    per = {}
    for (arm, s), r in sorted(runs.items()):
        a = r["after_stage2"]
        md.append(f"| {arm} {ARMS[arm]}, seed {s} | {a['centroid_mrad_median']:.3f} | {a['centroid_mrad_mean']:.3f} | "
                  f"{a['direction_mrad_median']:.3f} | {a['direction_mrad_mean']:.3f} | {r['minutes']:.0f} |")
        per.setdefault(arm, []).append(np.array(r["per_sample_test"]["s2_centroid_mrad"]))
    md += ["", "Per arm, mean over seeds of the held-out per-photo centroid error:", "",
           "| Arm | Median | Mean | vs R0: photos better / worse | Wilcoxon p |", "|---|---|---|---|---|"]
    mean = {arm: np.mean(v, axis=0) for arm, v in per.items()}
    for arm, v in mean.items():
        cmp = ""
        if arm != "R0" and "R0" in mean:
            d = v - mean["R0"]
            cmp = f"{int(np.sum(d < 0))} / {int(np.sum(d > 0))} | {wilcoxon(d).pvalue:.2f}"
        else:
            cmp = "- | -"
        md.append(f"| {arm} {ARMS[arm]} | {np.median(v):.3f} | {np.mean(v):.3f} | {cmp} |")
    fig, ax = plt.subplots(figsize=(6.5, 4))
    col = {"R0": "#0072B2", "R1": "#999999", "R2": "#D55E00"}
    for i, arm in enumerate(per):
        for j, v in enumerate(per[arm]):
            ax.scatter(np.full(len(v), i) + (j - 1) * 0.12 + np.random.default_rng(j).uniform(-0.03, 0.03, len(v)),
                       v, s=12, color=col[arm], alpha=0.5, edgecolor="none")
            ax.plot([i + (j - 1) * 0.12 - 0.05, i + (j - 1) * 0.12 + 0.05], [np.median(v)] * 2, color="black", lw=1.5)
    ax.axhline(a1["centroid_mrad_median"], color="grey", ls=":", lw=1, label="Stage 1 median")
    ax.set_xticks(range(len(per)), [f"{a}\n{ARMS[a]}" for a in per], fontsize=8)
    ax.set_ylabel("held-out centroid error (mrad)")
    ax.set_title(f"{HID} real photos: per-photo error, 3 seeds per arm (bar = median)", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "realcal_centroid.png", dpi=150)
    (RESULTS / "RESULTS.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prep":
        prep()
    elif cmd == "one":
        if "--stage1-only" in sys.argv:
            import blockmix_train as _bt  # noqa: F401
            one.__globals__  # noqa: B018
            # Stage 1 is created on demand inside one(); run it without a Stage 2
            _orig = run_dir
            OUT.mkdir(parents=True, exist_ok=True)
            (OUT / "_s1_probe").mkdir(exist_ok=True)
            (OUT / "_s1_probe" / "stage2_summary.json").write_text("{}")
            globals()["run_dir"] = lambda a, s: OUT / "_s1_probe"
            one("R0", 0)
            globals()["run_dir"] = _orig
        else:
            one(sys.argv[2], int(sys.argv[3]))
    elif cmd == "run":
        run()
    elif cmd == "report":
        report()
