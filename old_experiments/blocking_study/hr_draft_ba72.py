"""Draft (one draw) of the full BA72 blocking study at photo/pipeline resolution 100x100 x 10 rays.

Training keeps 25x25 x 10 rays (blockmix_train.py). Everything lives in its own dataset family
(datasets/synthetic/ba72_hr_s<draw>, outputs/new_mapping_function/ba72_hr, new_outputs/BA72/ba72_hr), so the
25x25 results stay untouched for comparison.

World: 3 independent neighbour tilts (AZ70 / AZ71 / BA71), sun size random 3-4 mrad per photo (all splits).
Blocked photos are chosen PER SPLIT (train 49, selection split "test" 20, evaluation split "val" 20) with the
same share in every split, nested over shares (the photos blocked at 30 % stay blocked at 50 %, ...), among
the photos whose neighbours can block >= ELIGIBLE_MIN_PCT, in a fixed random order. A blocked photo gets an
independent random tilt per neighbour, redrawn until >= MIN_BLOCKED_PCT. The pipeline (sun size, detector,
3-tilt fit) runs on the train and selection splits; removal and modelling apply to both. The evaluation split
is blocked too, but the metric (true-axis hit error) does not use its images.

Detector: covariance shape change only (sun-size direction removed); flag limit = 99th percentile on the clean
train photos (sun 3-4 mrad) of draws 1-7.

Experiments (draw 0):
  R2  sun-size accuracy                        R5  50 %: A, B, C (oracle removal), D (detected), E (true), F (fitted)
  R3  detection rate vs blocking level         R6  shares 10/30/50/70/90: B, F; D up to 50 %
  R4  pattern recovery (fitted vs true %)      R7  robustness: 1-2 neighbours aimed at other targets, 50 %: B, D, E, F
Modelling arms (E, F) take their Stage 1 from the as-is arm of the same share.

Usage
-----
    python hr_draft_ba72.py prep        # datasets, detector, fits, specs, arm registry (no training)
    python hr_draft_ba72.py curve       # R3 (no training)
    python hr_draft_ba72.py train       # all arms, 3 in parallel
    python hr_draft_ba72.py report
"""

from __future__ import annotations

import os

SMOKE = bool(os.environ.get("HR_SMOKE"))  # scratch family, 3 blocked photos per split, 1 limit draw
os.environ.setdefault("BLOCKMIX_TAG", "ba72_hrsmoke" if SMOKE else "ba72_hr")

import json  # noqa: E402
import logging  # noqa: E402
import pathlib  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

import gen_kr_dataset as gen  # noqa: E402
import gen_study_dataset as gsd  # noqa: E402

gen.SURFACE_POINTS_PER_FACET = 100  # photos and every pipeline render
gsd.N_RAYS = 10

import blockmix_ba72 as bm  # noqa: E402
import sunblock_pipeline_ba72 as sp  # noqa: E402
from blockmix_aim_ba72 import make_world, n_aimed_rule  # noqa: E402
from blocking_utils import blocker_rotation_facing_direction, sample_key  # noqa: E402

log = logging.getLogger("hr_draft")

# Other heliostats (BLOCKMIX_HID): HR_N_DRAWS, HR_SHARES (e.g. "50") and HR_NO_AIM=1 (no aimed-elsewhere world)
N_DRAWS = int(os.environ.get("HR_N_DRAWS", "8"))
DRAW = int(os.environ.get("HR_DRAW", "0"))          # the draw this process prepares / curves
LIMIT_DRAWS = (1,) if SMOKE else tuple(d for d in range(N_DRAWS) if d != DRAW)  # flag limit: the OTHER draws
SHARES = tuple(int(x) for x in os.environ.get("HR_SHARES", "10,30,50,70,90").split(","))
BASE = f"p{max(SHARES)}"   # rendered once; the smaller shares are nested copies of it
AIM = not os.environ.get("HR_NO_AIM")
REMOVAL_MAX_SHARE = 50
SPLITS = ("train", "test", "val")      # test = selection split (SWAP_VAL_TEST), val = evaluation split
PIPE_SPLITS = ("train", "test")
SUN_RANGE = (3.0, 4.0)
ELIGIBLE_MIN_PCT = 15.0
MIN_BLOCKED_PCT = 8.0
MAX_REDRAWS = 15
ORDER_SEED = 2026
TILT_SEED = 77
CURVE_LEVELS = (5.0, 10.0, 15.0, 20.0, 30.0, 40.0)
PLAN = gen._ROOT / "datasets" / "synthetic" / f"{os.environ['BLOCKMIX_TAG']}_plan.json"
PARALLEL = 3


# --------------------------------------------------------------------------------------------- #
# Helpers                                                                                        #
# --------------------------------------------------------------------------------------------- #
def device():
    from artist.util import get_device
    return get_device()


def renderer():
    from blocking_detection_flux_ladder import LadderRenderer
    return LadderRenderer(heliostat_id=bm.HID, sunshape_mrad=bm.CALIBRATED_SUNSHAPE_STD_MRAD, rays=gsd.N_RAYS,
                          surface_points=gen.SURFACE_POINTS_PER_FACET, stage1_kinematics=False)


def split_dir(draw: int, variant: str, split: str) -> pathlib.Path:
    return bm.root(draw) / variant / "dataset" / split / bm.HID


def n_share(p: int, n: int) -> int:
    return int(round(p / 100 * n))


def base(draw: int, dev) -> None:
    """Clean dataset of the draw (theta* as in the 25x25 study) at 100x100 x 10, all splits complete."""
    free = bm.root(draw) / "defl_free" / "dataset"
    if not free.exists():
        bm._clean_dataset(draw, dev)
    rep = json.loads((free / f"generation_{bm.HID}.json").read_text())
    world = make_world(draw, dev)
    for s, (a, b) in world.boundaries.items():
        if rep["per_split_saved"][s] != b - a:
            raise RuntimeError(f"s{draw} {s}: photos dropped by the active-pixel filter, index mapping breaks")


def clean_variant(draw: int, dev, splits=SPLITS) -> dict:
    """'clean': every photo re-rendered at its own random sun (3-4 mrad), no blocking.

    Splits are rendered on demand: draws used only for the flag limit have just their train split; a split
    counts as rendered once its truth file exists.
    """
    out = bm.root(draw) / "clean"
    suns_path = out / "suns.json"
    todo = [s for s in splits if not (out / f"truth_{s}.json").exists()]
    if suns_path.exists() and not todo:
        return json.loads(suns_path.read_text())
    base(draw, dev)
    world = make_world(draw, dev)
    if not suns_path.exists():
        if out.exists():
            shutil.rmtree(out)
        shutil.copytree(bm.root(draw) / "defl_free" / "dataset", out / "dataset")
    suns = {}
    for k_s, split in enumerate(SPLITS):
        a, b = world.boundaries[split]
        rng = np.random.default_rng(1000 * draw + k_s)
        suns[split] = [float(rng.uniform(*SUN_RANGE)) for _ in range(b - a)]
    if suns_path.exists() and json.loads(suns_path.read_text()) != suns:
        raise RuntimeError(f"s{draw}: stored suns differ from the seeded draw")
    for split in todo:
        a, b = world.boundaries[split]
        for k in range(b - a):
            world.set_sun(suns[split][k])
            flux, _, cen = world.render_tilts(a + k, None)
            bm._save_sample(split_dir(draw, "clean", split) / f"{k:04d}", flux, cen)
        (out / f"truth_{split}.json").write_text(
            json.dumps([truth_record(k, suns[split][k]) for k in range(b - a)], indent=1))
    suns_path.write_text(json.dumps(suns))
    return suns


def plan(dev) -> dict:
    """Per split: photos whose real blockers can reach >= ELIGIBLE_MIN_PCT, in a fixed random order (draw 0)."""
    if PLAN.exists():
        return json.loads(PLAN.read_text())
    world = make_world(DRAW, dev)
    world.set_sun(bm.CALIBRATED_SUNSHAPE_STD_MRAD)
    rng = np.random.default_rng(ORDER_SEED)
    out = {}
    for split in SPLITS:
        a, b = world.boundaries[split]
        maxima = {}
        for k in range(b - a):
            rows = world.real_blockers(a + k)
            maxima[k] = max((world.render_tilts(a + k, {r: t for r in rows})[1] * 100 for t in (0.0, 0.2, 0.4, 0.6)),
                            default=0.0) if rows else 0.0
        eligible = [k for k, m in maxima.items() if m >= ELIGIBLE_MIN_PCT]
        order = [eligible[j] for j in rng.permutation(len(eligible))]
        if SMOKE:
            order = order[:3]
        out[split] = {"n": b - a, "order": order, "max_pct": maxima,
                      "n_blocked": {str(p): min(n_share(p, b - a), len(order)) for p in SHARES},
                      "capped": {str(p): n_share(p, b - a) > len(order) for p in SHARES}}
        log.info(f"plan {split}: {len(eligible)}/{b - a} eligible; blocked per share "
                 f"{out[split]['n_blocked']} (capped {[p for p, c in out[split]['capped'].items() if c]})")
    PLAN.write_text(json.dumps(out, indent=1))
    return out


def truth_record(k, sun, blocked=False, pct=0.0, tilts=None, single=None, aimed=None) -> dict:
    return {"train_index": k, "sun_mrad": sun, "blocked": blocked, "blocked_pct": pct, "tilts": tilts or {},
            "single_pct": single or {}, "aimed": aimed or {}}


def blocked_variant(draw: int, dev, name: str, share: int, aimed: bool) -> None:
    """Variant with the first n(share) planned photos of every split blocked (tilts, or aimed-elsewhere poses)."""
    out = bm.root(draw) / name
    if (out / "done").exists():
        return
    pl, suns = plan(dev), clean_variant(draw, dev)
    world = make_world(draw, dev)
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(bm.root(draw) / "clean" / "dataset", out / "dataset")
    rng = np.random.default_rng(TILT_SEED + 1000 * draw + (500 if aimed else 0))
    choices = n_aimed_rule() if aimed else None
    spec_rot, spec_aim = {}, {}
    for split in SPLITS:
        a, _ = world.boundaries[split]
        truth = [truth_record(k, suns[split][k]) for k in range(pl[split]["n"])]
        for k in pl[split]["order"][:pl[split]["n_blocked"][str(share)]]:
            i = a + k
            world.set_sun(suns[split][k])
            rows = world.real_blockers(i)
            los = world.spots[i, :3].detach().cpu() - world.hel_pos
            best = None
            for _ in range(MAX_REDRAWS):
                rots, aims, tilts, aim_info = {}, {}, {}, {}
                aim_rows = (set(rng.choice(rows, size=min(int(rng.choice(choices)), len(rows)), replace=False).tolist())
                            if aimed else set())
                for r in rows:
                    if r in aim_rows:
                        tt, p = world.random_point(rng, int(world.targets[i].item()))
                        aims[r] = p
                        aim_info[world.hg.names[r]] = {"target": tt, "point": p[:3].tolist()}
                    else:
                        t = float(rng.uniform(0.0, 1.0))
                        rots[r] = blocker_rotation_facing_direction(los, t)
                        tilts[world.hg.names[r]] = t
                flux, bf, cen = world.render_rot(i, rots, aims)
                if best is None or bf > best[4]:
                    best = (rots, aims, tilts, aim_info, bf, flux, cen)
                if bf * 100 >= MIN_BLOCKED_PCT:
                    break
            rots, aims, tilts, aim_info, bf, flux, cen = best
            stow = blocker_rotation_facing_direction(los, 1.0)
            single = {}
            for r in rows:  # each neighbour's own share at its true pose, the others stowed
                solo_rot = {q: (rots[q] if q == r else stow) for q in rows if q != r or q not in aims}
                single[world.hg.names[r]] = world.render_rot(i, solo_rot, {r: aims[r]} if r in aims else None)[1] * 100
            bm._save_sample(split_dir(draw, name, split) / f"{k:04d}", flux, cen)
            truth[k] = truth_record(k, suns[split][k], True, bf * 100, tilts, single, aim_info)
            spec_rot[sample_key(world.rays[i])] = rots
            spec_aim[sample_key(world.rays[i])] = aims
        (out / f"truth_{split}.json").write_text(json.dumps(truth, indent=1))
        nb = sum(t["blocked"] for t in truth)
        log.info(f"  {name} {split}: {nb}/{len(truth)} blocked, levels "
                 f"{np.round(sorted(t['blocked_pct'] for t in truth if t['blocked']), 1).tolist()[:3]}...")
    extra = {"per_sample_aims": {k: {str(r): p.tolist() for r, p in v.items()} for k, v in spec_aim.items() if v}}
    (out / "blocker_spec_true.json").write_text(json.dumps(bm._spec_json(spec_rot, extra), indent=1))
    (out / "done").write_text("")


def nested_share(draw: int, share: int, dev) -> None:
    """p<share>: copy of BASE (p90 by default) for the first n(share) planned photos per split, clean elsewhere."""
    name, src = f"p{share}", bm.root(draw) / BASE
    out = bm.root(draw) / name
    if (out / "done").exists() or f"p{share}" == BASE:
        return
    pl, suns = plan(dev), clean_variant(draw, dev)
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(bm.root(draw) / "clean" / "dataset", out / "dataset")
    full = json.loads((src / "blocker_spec_true.json").read_text())
    keep_keys = set()
    for split in SPLITS:
        t90 = json.loads((src / f"truth_{split}.json").read_text())
        truth = [truth_record(k, suns[split][k]) for k in range(pl[split]["n"])]
        for k in pl[split]["order"][:pl[split]["n_blocked"][str(share)]]:
            shutil.rmtree(split_dir(draw, name, split) / f"{k:04d}")
            shutil.copytree(split_dir(draw, BASE, split) / f"{k:04d}", split_dir(draw, name, split) / f"{k:04d}")
            truth[k] = t90[k]
            cal = json.loads((split_dir(draw, name, split) / f"{k:04d}" / "calibration_properties.json").read_text())
            keep_keys.add(sample_key(torch.tensor(cal["incident_ray_direction"])))
        (out / f"truth_{split}.json").write_text(json.dumps(truth, indent=1))
    spec = {"per_sample": {k: v for k, v in full["per_sample"].items() if k in keep_keys}}
    (out / "blocker_spec_true.json").write_text(json.dumps(spec, indent=1))
    (out / "done").write_text("")


def scores(draw: int, variant: str, split: str, r) -> list[dict]:
    path = bm.root(draw) / variant / f"scores_{split}.json"
    if path.exists():
        return json.loads(path.read_text())
    return bm.score(draw, variant, r, out_name=f"scores_{split}.json", split_name=split)


def flag_limit(r, dev) -> float:
    path = bm.root(DRAW).parent / (f"{bm.ROOT_TAG}_limit.json" if DRAW == 0 else f"{bm.ROOT_TAG}_limit_s{DRAW}.json")
    if path.exists():
        return json.loads(path.read_text())["limit"]
    vals = []
    for d in LIMIT_DRAWS:
        clean_variant(d, dev, splits=("train",))
        vals += [x["z_max"] for x in scores(d, "clean", "train", r)]
    lim = float(np.quantile(vals, 1 - bm.CALIB_FPR))
    path.write_text(json.dumps({"limit": lim, "n_clean": len(vals), "draws": list(LIMIT_DRAWS), "fpr": bm.CALIB_FPR}))
    log.info(f"flag limit {lim:.2f} from {len(vals)} clean photos of draws {list(LIMIT_DRAWS)}")
    return lim


def fit_flagged(draw: int, variant: str, split: str, only: set[int], r) -> dict:
    out = bm.root(draw) / variant / "pipeline" / f"records_{split}.json"
    have = {x["train_index"]: x for x in json.loads(out.read_text())} if out.exists() else {}
    todo = only - set(have)
    if todo:
        sp.DRAW, sp.VARIANT, sp.OUT = draw, variant, bm.root(draw) / variant / "pipeline"
        sp.OUT.mkdir(parents=True, exist_ok=True)
        tmp = f"records_{split}_new.json"
        sp.fit(r, only=todo, split_name=split, truth_name=f"truth_{split}.json", scores_name=f"scores_{split}.json",
               out_name=tmp)
        have.update({x["train_index"]: x for x in json.loads((sp.OUT / tmp).read_text())})
        out.write_text(json.dumps(sorted(have.values(), key=lambda x: x["train_index"]), indent=1))
    return have


def copy_without(draw: int, src: str, dst: str, remove: dict[str, set[int]]) -> None:
    """dst = src without the given photos of the given splits (renumbered); other splits unchanged."""
    s, d = bm.root(draw) / src / "dataset", bm.root(draw) / dst / "dataset"
    if d.parent.exists():
        shutil.rmtree(d.parent)
    shutil.copytree(s, d, ignore=shutil.ignore_patterns(*remove.keys()))
    for split, rm in remove.items():
        (d / split / bm.HID).mkdir(parents=True)
        j = 0
        for p in sorted((s / split / bm.HID).iterdir()):
            if int(p.name) not in rm:
                shutil.copytree(p, d / split / bm.HID / f"{j:04d}")
                j += 1
    (d.parent / "removed.json").write_text(json.dumps({k: sorted(v) for k, v in remove.items()}))


def pipeline(draw: int, variant_of, names: list[str], lim: float, r, dev) -> dict:
    """Detector + fits + specs + sun tables + removal sets for a list of blocked variants.

    variant_of(name, split, k) -> the variant whose photo k is the one in `name` (p90 for blocked photos of a
    nested share, clean otherwise), so each photo is scored and fitted once.
    """
    hel_pos = r.hg.positions[r.hel_idx, :3].detach().cpu()
    name_row = {n: j for j, n in enumerate(r.hg.names)}
    summary = {}
    for name in names:
        flags, recs_sun, fitted, truthsets = {}, {}, {}, {}
        for split in PIPE_SPLITS:
            truth = json.loads((bm.root(draw) / name / f"truth_{split}.json").read_text())
            src = {k: variant_of(name, split, k) for k in range(len(truth))}
            sc = {v: {x["train_index"]: x for x in scores(draw, v, split, r)} for v in set(src.values())}
            flags[split] = {k for k in range(len(truth)) if sc[src[k]][k]["z_max"] > lim}
            truthsets[split] = {k for k in range(len(truth)) if truth[k]["blocked"]}
            for v in set(src.values()):
                recs = fit_flagged(draw, v, split, {k for k in flags[split] if src[k] == v}, r)
                for k in flags[split]:
                    if src[k] == v:
                        fitted[(split, k)] = recs[k]
            for k in range(len(truth)):
                cal = json.loads((split_dir(draw, name, split) / f"{k:04d}" / "calibration_properties.json").read_text())
                recs_sun[sample_key(torch.tensor(cal["incident_ray_direction"]))] = sc[src[k]][k]["sun_fit_mrad"]
        spec, rows_out = {}, []
        for (split, k), rec in sorted(fitted.items()):
            if not rec["fit_tilts"]:
                continue
            cal = json.loads((split_dir(draw, name, split) / f"{k:04d}" / "calibration_properties.json").read_text())
            los = torch.tensor(cal["focal_spot_enu"][:3], dtype=torch.float) - hel_pos
            spec[sample_key(torch.tensor(cal["incident_ray_direction"]))] = {
                name_row[n]: blocker_rotation_facing_direction(los, t) for n, t in rec["fit_tilts"].items()}
            rows_out.append({"split": split, "index": k, "fit_tilts": rec["fit_tilts"], "fit_pct": rec["fit_pct"],
                             "true_pct": rec["true_pct"], "truly_blocked": rec["truly_blocked"]})
        (bm.root(draw) / name / "blocker_spec_fitted.json").write_text(
            json.dumps(bm._spec_json(spec, {"samples": rows_out}), indent=1))
        (bm.root(draw) / name / "sun_table.json").write_text(json.dumps(recs_sun))
        summary[name] = {s: {"blocked": len(truthsets[s]), "caught": len(flags[s] & truthsets[s]),
                             "false_alarms": len(flags[s] - truthsets[s]), "n": len(json.loads(
                                 (bm.root(draw) / name / f"truth_{s}.json").read_text()))} for s in PIPE_SPLITS}
        summary[name]["flags"] = {s: sorted(flags[s]) for s in PIPE_SPLITS}
        summary[name]["truth"] = {s: sorted(truthsets[s]) for s in PIPE_SPLITS}
        log.info(f"{name}: " + "; ".join(f"{s} caught {v['caught']}/{v['blocked']}, FA {v['false_alarms']}"
                                        for s, v in summary[name].items() if s in PIPE_SPLITS))
    return summary


def prep() -> None:
    dev = device()
    t0 = time.time()
    pl = plan(dev)
    suns = clean_variant(DRAW, dev)
    r = renderer()
    lim = flag_limit(r, dev)
    log.info(f"limit + clean photos ready ({(time.time() - t0) / 60:.1f} min)")
    blocked_variant(DRAW, dev, BASE, max(SHARES), aimed=False)
    for p in SHARES:
        nested_share(DRAW, p, dev)
    if AIM:
        blocked_variant(DRAW, dev, "aim50", 50, aimed=True)
    log.info(f"blocked photos ready ({(time.time() - t0) / 60:.1f} min)")

    def nested_src(name, split, k):
        p = int(name[1:])
        return BASE if k in pl[split]["order"][:pl[split]["n_blocked"][str(p)]] else "clean"

    summary = pipeline(DRAW, nested_src, [f"p{p}" for p in SHARES], lim, r, dev)
    if AIM:
        summary.update(pipeline(DRAW, lambda name, split, k: "aim50", ["aim50"], lim, r, dev))
    # clean twin needs its own sun table (step-1 estimate on the clean photos)
    tab = {}
    for split in PIPE_SPLITS:
        for x in scores(DRAW, "clean", split, r):
            cal = json.loads((split_dir(DRAW, "clean", split) / f"{x['train_index']:04d}" /
                              "calibration_properties.json").read_text())
            tab[sample_key(torch.tensor(cal["incident_ray_direction"]))] = x["sun_fit_mrad"]
    (bm.root(DRAW) / "clean" / "sun_table.json").write_text(json.dumps(tab))
    for name in [f"p{p}" for p in SHARES if p <= REMOVAL_MAX_SHARE] + (["aim50"] if AIM else []):
        copy_without(DRAW, name, f"{name}_detected", {s: set(summary[name]["flags"][s]) for s in PIPE_SPLITS})
        shutil.copy(bm.root(DRAW) / name / "sun_table.json", bm.root(DRAW) / f"{name}_detected" / "sun_table.json")
    if 50 in SHARES:  # oracle-removal twin only exists for the 50 % world
        copy_without(DRAW, "p50", "p50_oracle", {s: set(summary["p50"]["truth"][s]) for s in PIPE_SPLITS})
        shutil.copy(bm.root(DRAW) / "p50" / "sun_table.json", bm.root(DRAW) / "p50_oracle" / "sun_table.json")
    (bm.root(DRAW) / "pipeline_summary.json").write_text(json.dumps(summary, indent=1))

    import blockmix_train as bt
    arms = {"hA": {"variant": "clean", "label": "clean"}}
    for p in SHARES:
        arms[f"hB{p}"] = {"variant": f"p{p}", "label": f"{p} % blocked, as-is"}
        arms[f"hF{p}"] = {"variant": f"p{p}", "label": f"{p} %, fitted neighbours", "spec": "blocker_spec_fitted.json",
                          "stage1_from": f"hB{p}"}
        if p <= REMOVAL_MAX_SHARE:
            arms[f"hD{p}"] = {"variant": f"p{p}_detected", "label": f"{p} %, detected removal"}
    if 50 in SHARES:
        arms["hC50"] = {"variant": "p50_oracle", "label": "50 %, oracle removal"}
        arms["hE50"] = {"variant": "p50", "label": "50 %, true neighbours", "spec": "blocker_spec_true.json",
                        "stage1_from": "hB50"}
    if AIM:
        arms["hB4"] = {"variant": "aim50", "label": "aimed elsewhere, as-is"}
        arms["hD4"] = {"variant": "aim50_detected", "label": "aimed elsewhere, detected removal"}
        arms["hE4"] = {"variant": "aim50", "label": "aimed elsewhere, true poses", "spec": "blocker_spec_true.json",
                       "stage1_from": "hB4"}
        arms["hF4"] = {"variant": "aim50", "label": "aimed elsewhere, fitted tilts", "spec": "blocker_spec_fitted.json",
                       "stage1_from": "hB4"}
    for a in arms.values():
        a["per_photo_sun"] = True
    bt.OUT_ROOT.mkdir(parents=True, exist_ok=True)
    reg = bt.OUT_ROOT / "arms.json"
    if not reg.exists():
        reg.write_text(json.dumps(arms, indent=1))
    elif json.loads(reg.read_text()) != arms:
        raise RuntimeError("arm registry differs from the one already used")
    log.info(f"prep done in {(time.time() - t0) / 60:.1f} min; {len(arms)} arms registered")


# --------------------------------------------------------------------------------------------- #
# R3: detection rate vs blocking level                                                           #
# --------------------------------------------------------------------------------------------- #
def curve() -> None:
    dev = device()
    pl, suns = plan(dev), clean_variant(DRAW, dev)
    r = renderer()
    lim = flag_limit(r, dev)
    world = make_world(DRAW, dev)
    a, _ = world.boundaries["train"]
    out = bm.root(DRAW) / "curve"
    meta_path = out / "meta.json"
    if not meta_path.exists():
        if out.exists():
            shutil.rmtree(out)
        (out / "dataset" / "train" / bm.HID).mkdir(parents=True)
        rng = np.random.default_rng(31)
        meta, j = [], 0
        for k in sorted(pl["train"]["order"]):
            i = a + k
            world.set_sun(suns["train"][k])
            rows = world.real_blockers(i)
            # independent tilts: each neighbour has its own speed w_r; tilt_r = 1 - sc * w_r / min(w), so at sc = 1
            # every neighbour is upright (the photo's maximum) and below that they differ
            w = rng.uniform(0.2, 1.0, len(rows))

            def at(sc):
                tilts = {r_: float(np.clip(1 - sc * w_[0] / w.min(), 0, 1)) for r_, w_ in zip(rows, w[:, None])}
                return tilts, world.render_tilts(i, tilts, seed=gen.GENERATE_SEED)

            top = at(1.0)[1][1] * 100
            for level in CURVE_LEVELS:
                if top < level:
                    continue
                lo, hi = 0.0, 1.0
                for _ in range(10):
                    mid = (lo + hi) / 2
                    lo, hi = (mid, hi) if at(mid)[1][1] * 100 < level else (lo, mid)
                tilts, (flux, bf, cen) = at(hi)
                d = out / "dataset" / "train" / bm.HID / f"{j:04d}"
                shutil.copytree(split_dir(DRAW, "clean", "train") / f"{k:04d}", d)
                bm._save_sample(d, flux, cen)
                meta.append({"curve_index": j, "photo": k, "level": level, "blocked_pct": bf * 100})
                j += 1
            log.info(f"  curve photo {k}: max {top:.1f} %, {sum(m['photo'] == k for m in meta)} levels")
        meta_path.write_text(json.dumps(meta, indent=1))
    meta = json.loads(meta_path.read_text())
    sc = {x["train_index"]: x for x in scores(DRAW, "curve", "train", r)}
    clean = scores(DRAW, "clean", "train", r)
    rows_out = [{"level": 0.0, "n": len(clean), "flagged": sum(x["z_max"] > lim for x in clean)}]
    for level in CURVE_LEVELS:
        ms = [m for m in meta if m["level"] == level]
        rows_out.append({"level": level, "n": len(ms), "flagged": sum(sc[m["curve_index"]]["z_max"] > lim for m in ms),
                         "actual_pct_median": float(np.median([m["blocked_pct"] for m in ms])) if ms else None})
    (bm.root(DRAW) / "curve_summary.json").write_text(json.dumps({"limit": lim, "rows": rows_out}, indent=1))
    for x in rows_out:
        log.info(f"level {x['level']:4.0f} %: flagged {x['flagged']}/{x['n']}")


# --------------------------------------------------------------------------------------------- #
# Training + report                                                                              #
# --------------------------------------------------------------------------------------------- #
def run_arm(arm: str, draw: int = DRAW) -> int:
    import blockmix_train as bt
    if (bt.run_dir(arm, draw) / "results.json").exists():
        return 0
    lp = bt.OUT_ROOT / f"s{draw}" / f"{arm}.log"
    lp.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    code = 1
    for attempt in range(2):  # one retry: a crash (e.g. memory) should not lose the run
        with open(lp, "w") as fh:
            code = subprocess.call([sys.executable, str(_here / "blockmix_train.py"), "run", arm, str(draw)],
                                   stdout=fh, stderr=subprocess.STDOUT, cwd=str(_here), env={**os.environ})
        if code == 0:
            break
    log.info(f"  {arm} s{draw} exit {code} ({(time.time() - t0) / 60:.1f} min)")
    return code


def train(draws=None) -> None:
    import blockmix_train as bt
    draws = [DRAW] if draws is None else draws
    arms = json.loads((bt.OUT_ROOT / "arms.json").read_text())
    first = [a for a, c in arms.items() if not c.get("spec")]
    second = [a for a, c in arms.items() if c.get("spec")]
    for phase in (first, second):  # every as-is arm exists before a modelling arm needs its Stage 1
        jobs = [(a, d) for d in draws for a in phase]
        with ThreadPoolExecutor(PARALLEL) as pool:
            list(pool.map(lambda j: run_arm(*j), jobs))


def prep_all(draws=range(1, N_DRAWS), log_dir: str | None = None) -> None:
    """Per-draw preparation + detection curve, PARALLEL draws at a time (separate processes); raises if any fails,
    so training never starts on missing datasets."""
    log_dir = pathlib.Path(log_dir or os.environ.get("HR_LOG_DIR", "."))

    def one(d: int) -> int:
        t0 = time.time()
        with open(log_dir / f"{bm.HID.lower()}_prep_s{d}.log", "a") as fh:
            for step in ("prep", "curve"):
                code = subprocess.call([sys.executable, str(_here / "hr_draft_ba72.py"), step], stdout=fh,
                                       stderr=subprocess.STDOUT, cwd=str(_here), env={**os.environ, "HR_DRAW": str(d)})
                if code:
                    log.info(f"draw {d}: {step} FAILED (exit {code})")
                    return code
        log.info(f"draw {d} prepared ({(time.time() - t0) / 60:.1f} min)")
        return 0

    with ThreadPoolExecutor(PARALLEL) as pool:
        codes = dict(zip(draws, pool.map(one, draws)))
    bad = [d for d, c in codes.items() if c]
    if bad:
        raise SystemExit(f"preparation failed for draws {bad}")


def setup_all() -> None:
    """Shared, single-process step before parallel per-draw preparation: clean photos (all splits) and their
    train/selection scores for every draw, so per-draw processes only read other draws' files."""
    dev = device()
    plan(dev)
    r = renderer()
    for d in range(N_DRAWS):
        clean_variant(d, dev)
        for split in PIPE_SPLITS:
            scores(d, "clean", split, r)
        log.info(f"setup s{d} done")


def report() -> None:
    import blockmix_train as bt
    res = {}
    for path in bt.OUT_ROOT.glob(f"s{DRAW}/*/results.json"):
        r_ = json.loads(path.read_text())
        res[r_["arm"]] = float(np.median(r_["methods"]["stage2"]["axis_hit_mrad"]))
    old = {}
    old_root = gen._ROOT / "outputs" / "new_mapping_function" / "ba72_blockmix" / f"s{DRAW}"
    for arm in ("A3p", "B3p", "C3p", "D3p", "E3p", "F3p", "B4", "D4", "E4", "F4"):
        p = old_root / arm / "results.json"
        if p.exists():
            old[arm] = float(np.median(json.loads(p.read_text())["methods"]["stage2"]["axis_hit_mrad"]))
    summ = json.loads((bm.root(DRAW) / "pipeline_summary.json").read_text())
    lines = ["# BA72 draft at 100x100 x 10 rays (one draw), vs the 25x25 x 100 study (same draw)", "",
             "Photos and pipeline 100x100 points/facet x 10 rays; training 25x25 x 10 rays. Same nested share in every",
             "split (train / selection / evaluation); removal and modelling also on the selection split. One draw:",
             "differences below ~0.05 mrad are within draw-to-draw spread. Old runs blocked the TRAIN split only.", "",
             "## Detection (covariance only)", "", "| dataset | train caught | train false alarms | selection caught | "
             "selection false alarms |", "|---|---|---|---|---|"]
    for name, v in summ.items():
        lines.append(f"| {name} | {v['train']['caught']}/{v['train']['blocked']} | {v['train']['false_alarms']}/"
                     f"{v['train']['n'] - v['train']['blocked']} | {v['test']['caught']}/{v['test']['blocked']} | "
                     f"{v['test']['false_alarms']}/{v['test']['n'] - v['test']['blocked']} |")
    cs = bm.root(DRAW) / "curve_summary.json"
    if cs.exists():
        lines += ["", "## R3: detection rate vs blocking level (train photos, draw 0)", "",
                  "| level | flagged |", "|---|---|"]
        for x in json.loads(cs.read_text())["rows"]:
            lines.append(f"| {x['level']:.0f} % | {x['flagged']}/{x['n']} |")
    lines += ["", "## Retraining: pointing error on the evaluation split [mrad]", "",
              "| arm | 100x100 draft | 25x25 study (same draw, train-only blocking) |", "|---|---|---|"]
    pairs = {"hA": "A3p", "hB50": "B3p", "hC50": None, "hD50": "D3p", "hE50": "E3p", "hF50": "F3p",
             "hB4": "B4", "hD4": "D4", "hE4": "E4", "hF4": "F4"}
    arms = json.loads((bt.OUT_ROOT / "arms.json").read_text())
    for a in arms:
        o = pairs.get(a)
        lines.append(f"| {a} {arms[a]['label']} | {res.get(a, float('nan')):.3f} | "
                     f"{old[o]:.3f} |" if o in old else f"| {a} {arms[a]['label']} | {res.get(a, float('nan')):.3f} | - |")
    out = bt.RESULTS / "draft.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    from artist.util import set_logger_config
    set_logger_config()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    for noisy in ("artist", "PIL", "matplotlib", "gen_study", "sunblock", "blockmix", "gen_kr"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if sys.argv[1] == "train_all":
        bad = [d for d in range(N_DRAWS) if not (bm.root(d) / "pipeline_summary.json").exists()]
        if bad:
            raise SystemExit(f"draws {bad} are not prepared; refusing to train")
        train(list(range(N_DRAWS)))
    elif sys.argv[1] == "prep_all":  # BA72's draw 0 was prepared on its own first; other heliostats: all draws
        prep_all(range(1 if bm.HID == "BA72" else 0, N_DRAWS))
    else:
        {"prep": prep, "curve": curve, "train": train, "report": report, "setup_all": setup_all}[sys.argv[1]]()


if __name__ == "__main__":
    main()
