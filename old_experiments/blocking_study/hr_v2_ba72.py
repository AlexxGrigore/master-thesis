"""BA72 100x100 study, training v2: clean selection split + fixed cosine Stage-2 schedule.

Same datasets, detection and neighbour fits as the 8-draw run (family ba72_hr, untouched). Only the
training changes, outputs go to outputs/new_mapping_function/ba72_hr_v2:

  1. the selection split ("test" folder, picks the best Stage-2 epoch) is the CLEAN version of the same
     20 photos in every arm; blocking, removal and modelling touch the training photos only;
  2. Stage 2 runs 500 epochs with a fixed cosine learning-rate decay to 0.1x (no plateau scheduler);
  3. the best epoch is picked on the selection split, but not before epoch 50.

Per blocked variant a combined dataset folder <variant>cs[_suffix] is built from symlinks: train from the
variant, test (selection) and val (final evaluation) from "clean", so only the training photos are blocked. Its sun table keeps the
variant's per-photo sun fits for the train photos and the clean fits for the selection photos; its neighbour
specs keep the train photos only, so no clean selection photo is ever predicted with blocking.

Usage
-----
    python hr_v2_ba72.py setup 1                  # combined datasets + settings + arm registry (no training)
    python hr_v2_ba72.py train 1 hA hB50 hD50 hF50  # train these arms on draw 1 (3 in parallel)
    BLOCKMIX_OUT_TAG=ba72_hr_v3 python hr_v2_ba72.py train 1 ...   # v3 settings (see SETTINGS)
    BLOCKMIX_OUT_TAG=ba72_hr_v3 python hr_v2_ba72.py train_all     # FULL_ARMS over draws 0-7
"""

from __future__ import annotations

import os

os.environ.setdefault("BLOCKMIX_TAG", "ba72_hr")
os.environ.setdefault("BLOCKMIX_OUT_TAG", "ba72_hr_v2")

import json  # noqa: E402
import logging  # noqa: E402
import pathlib  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402

import torch  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

import blockmix_ba72 as bm  # noqa: E402
from blocking_utils import sample_key  # noqa: E402

log = logging.getLogger("hr_v2")

OUT_ROOT = bm.gen._ROOT / "outputs" / "new_mapping_function" / os.environ["BLOCKMIX_OUT_TAG"]
OLD_ARMS = bm.gen._ROOT / "outputs" / "new_mapping_function" / os.environ["BLOCKMIX_TAG"] / "arms.json"
_V2 = {"stage2_epochs": 500, "schedule": "cosine", "cosine_min_factor": 0.1, "best_min_epoch": 50,
       "selection_split": "clean"}
# v3: additionally batch size 1 in every arm (equal updates) and translations + base position frozen in Stage 2
SETTINGS = {"ba72_hr_v2": _V2,
            "ba72_hr_v3": {**_V2, "mini_batch_size": 1, "stage2_param_set": "no_position"}}
# other heliostats use the same v3 settings under <hid>_hr_v3
TRAINING = SETTINGS.get(os.environ["BLOCKMIX_OUT_TAG"]) or (
    SETTINGS["ba72_hr_v3"] if os.environ["BLOCKMIX_OUT_TAG"].endswith("_hr_v3") else None)
if TRAINING is None:
    raise SystemExit(f"no training settings for {os.environ['BLOCKMIX_OUT_TAG']}")
PARALLEL = 3


def combined_name(variant: str) -> str:
    """p50 -> p50cs, p50_detected -> p50cs_detected (the spec lookup uses the part before '_')."""
    head, _, tail = variant.partition("_")
    return f"{head}cs" + (f"_{tail}" if tail else "")


def train_keys(variant_dir: pathlib.Path) -> set[str]:
    return {sample_key(torch.tensor(json.loads((d / "calibration_properties.json").read_text())
                                    ["incident_ray_direction"]))
            for d in (variant_dir / "dataset" / "train" / bm.HID).glob("[0-9]*")}


def build_combined(draw: int, variant: str) -> str:
    """Combined folder for one blocked variant; returns its name. 'clean' needs none."""
    if variant == "clean":
        return variant
    src, clean = bm.root(draw) / variant, bm.root(draw) / "clean"
    name = combined_name(variant)
    dst = bm.root(draw) / name
    ds = dst / "dataset"
    ds.mkdir(parents=True, exist_ok=True)
    links = {"train": src / "dataset" / "train", "test": clean / "dataset" / "test", "val": clean / "dataset" / "val"}
    links.update({p.name: p for p in (src / "dataset").iterdir() if p.is_file()})
    for k, target in links.items():
        link = ds / k
        if link.is_symlink() or link.exists():
            if link.resolve() == target.resolve():
                continue
            if k == "val" and link.is_symlink() and link.resolve() == (src / "dataset" / "val").resolve():
                link.unlink()  # older folders linked the variant's own val; the evaluation never reads its images
            else:
                raise RuntimeError(f"{link} points to {link.resolve()}, expected {target}")
        link.symlink_to(target)
    keys = train_keys(src)
    if len(keys) != len(list((src / "dataset" / "train" / bm.HID).glob("[0-9]*"))):
        raise RuntimeError(f"s{draw} {variant}: duplicate sun directions in train")
    # per-photo sun: the variant's fits on its train photos, the clean fits on the clean selection photos
    sun_v = json.loads((src / "sun_table.json").read_text())
    sun_c = json.loads((clean / "sun_table.json").read_text())
    sel = train_keys_split(clean, "test")
    table = {k: v for k, v in sun_v.items() if k in keys}
    table.update({k: v for k, v in sun_c.items() if k in sel})
    if len(table) != len(keys) + len(sel):
        raise RuntimeError(f"s{draw} {variant}: sun table covers {len(table)} of {len(keys) + len(sel)} photos")
    (dst / "sun_table.json").write_text(json.dumps(table))
    # neighbour specs (modelling arms read <head>cs/<spec>): train photos only
    for spec in ("blocker_spec_true.json", "blocker_spec_fitted.json"):
        if (src / spec).exists():
            raw = json.loads((src / spec).read_text())
            out = {"per_sample": {k: v for k, v in raw["per_sample"].items() if k in keys}}
            if raw.get("per_sample_aims"):
                out["per_sample_aims"] = {k: v for k, v in raw["per_sample_aims"].items() if k in keys}
            if "samples" in raw:
                out["samples"] = raw["samples"]
            (dst / spec).write_text(json.dumps(out))
            log.info(f"  s{draw} {name}/{spec}: {len(out['per_sample'])} of {len(raw['per_sample'])} entries kept")
    return name


def train_keys_split(variant_dir: pathlib.Path, split: str) -> set[str]:
    return {sample_key(torch.tensor(json.loads((d / "calibration_properties.json").read_text())
                                    ["incident_ray_direction"]))
            for d in (variant_dir / "dataset" / split / bm.HID).glob("[0-9]*")}


# removal beyond the 8-draw run's 50 % limit: built from the pipeline's existing flags (no new photos)
EXTRA_REMOVAL = (70, 90) if bm.HID == "BA72" else ()
# the full v3 set per draw (oracle removal and true-neighbour arms dropped)
FULL_ARMS = (["hA"] + [f"hB{p}" for p in (10, 30, 50, 70, 90)] + [f"hD{p}" for p in (10, 30, 50, 70, 90)]
             + [f"hF{p}" for p in (10, 30, 50, 70, 90)] + ["hB4", "hD4", "hF4"])
if bm.HID != "BA72":  # the extra heliostats: the core set at 50 %
    FULL_ARMS = ["hA", "hB50", "hD50", "hF50"]


def ensure_detected(draw: int, share: int) -> None:
    """p<share>_detected: p<share> without the train photos the detector flagged (renumbered), from
    pipeline_summary.json. Only train matters: the combined folder takes selection and test from clean."""
    import shutil
    src, dst = bm.root(draw) / f"p{share}", bm.root(draw) / f"p{share}_detected"
    if (dst / "removed.json").exists():
        return
    flags = set(json.loads((bm.root(draw) / "pipeline_summary.json").read_text())[f"p{share}"]["flags"]["train"])
    if dst.exists():
        shutil.rmtree(dst)
    s_ds, d_ds = src / "dataset", dst / "dataset"
    shutil.copytree(s_ds, d_ds, ignore=shutil.ignore_patterns("train"))
    (d_ds / "train" / bm.HID).mkdir(parents=True)
    j = 0
    for ph in sorted((s_ds / "train" / bm.HID).iterdir()):
        if int(ph.name) not in flags:
            shutil.copytree(ph, d_ds / "train" / bm.HID / f"{j:04d}")
            j += 1
    shutil.copy(src / "sun_table.json", dst / "sun_table.json")  # keyed by sun direction: the kept photos are a subset
    (dst / "removed.json").write_text(json.dumps({"train": sorted(flags)}))
    log.info(f"  s{draw} p{share}_detected: {j} train photos left ({len(flags)} flagged removed)")


def setup(draw: int) -> None:
    old = json.loads(OLD_ARMS.read_text())
    for p in EXTRA_REMOVAL:
        ensure_detected(draw, p)
        old.setdefault(f"hD{p}", {"variant": f"p{p}_detected", "label": f"{p} %, detected removal",
                                  "per_photo_sun": True})
    arms = {}
    for arm, c in old.items():
        c = dict(c)
        c["variant"] = build_combined(draw, c["variant"])
        arms[arm] = c
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    for path, data in ((OUT_ROOT / "arms.json", arms), (OUT_ROOT / "training.json", TRAINING)):
        if path.exists():
            have = json.loads(path.read_text())
            if any(k in data and data[k] != v for k, v in have.items()) or set(have) - set(data):
                raise RuntimeError(f"{path} exists with different content")
        path.write_text(json.dumps(data, indent=1))
    log.info(f"s{draw}: {len(arms)} arms registered in {OUT_ROOT}")


def run_arm(arm: str, draw: int) -> int:
    lp = OUT_ROOT / f"s{draw}" / f"{arm}.log"
    lp.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with lp.open("a") as fh:
        code = subprocess.call([sys.executable, str(_here / "blockmix_train.py"), "run", arm, str(draw)],
                               stdout=fh, stderr=subprocess.STDOUT, env=os.environ.copy())
    log.info(f"  {arm} s{draw} exit {code} ({(time.time() - t0) / 60:.1f} min)")
    return code


def train(draw: int, arms: list[str]) -> None:
    reg = json.loads((OUT_ROOT / "arms.json").read_text())
    # modelling arms need the Stage 1 of their source arm: run the others first
    first = [a for a in arms if not reg[a].get("spec")]
    second = [a for a in arms if reg[a].get("spec")]
    for phase in (first, second):
        with ThreadPoolExecutor(PARALLEL) as pool:
            codes = list(pool.map(lambda a: run_arm(a, draw), phase))
        if any(codes):
            raise SystemExit(f"failed: {[a for a, c in zip(phase, codes) if c]}")


def train_all(draws: list[int], arms: list[str]) -> None:
    """All arms over all draws, PARALLEL at a time: every non-modelling arm first, then the modelling arms
    (they reuse the Stage 1 of their source arm). Finished arms are skipped by blockmix_train (resume)."""
    for d in draws:
        setup(d)
    reg = json.loads((OUT_ROOT / "arms.json").read_text())
    failed = []
    for phase in ([a for a in arms if not reg[a].get("spec")], [a for a in arms if reg[a].get("spec")]):
        jobs = [(a, d) for d in draws for a in phase]
        with ThreadPoolExecutor(PARALLEL) as pool:
            codes = list(pool.map(lambda j: run_arm(*j), jobs))
        failed += [j for j, c in zip(jobs, codes) if c]
    log.info(f"train_all done; failed: {failed or 'none'}")
    if failed:
        raise SystemExit(f"failed: {failed}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    action = sys.argv[1]
    if action == "setup":
        setup(int(sys.argv[2]))
    elif action == "train":
        setup(int(sys.argv[2]))
        train(int(sys.argv[2]), sys.argv[3:])
    elif action == "train_all":  # python hr_v2_ba72.py train_all [draws, default 0-7]
        train_all([int(x) for x in sys.argv[2:]] or list(range(int(os.environ.get("HR_N_DRAWS", "8")))),
                  os.environ["HR_ARMS"].split(",") if os.environ.get("HR_ARMS") else list(FULL_ARMS))
    else:
        raise SystemExit(f"unknown action {action}")


if __name__ == "__main__":
    main()
