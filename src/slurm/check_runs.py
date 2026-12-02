"""Health check of finished calibration runs (plain Python, runs on the DAIC login node).

Scans ``run_meta.json`` files under the given roots and flags runs whose training looks wrong:

ES        Stage 2 stopped early (the reruns must run every epoch)
SHORT     Stage 2 ran fewer epochs than asked
LR        learning rate at the end above 0.15 x the start (the cosine did not decay)
FALLING   validation loss of the last 50 epochs below 0.6 x the 50 before (still improving, not converged)
WORSE     Stage 2 error above Stage 1 by more than 0.3 mrad (simulated) / 1 mrad (real)
BIG       simulated true direction error above 2 mrad
NAN       headline metric missing or not finite

Headline metric: simulated = true direction, real = direction (both median over test photos).
Runs that reuse another run (``same_as``) or report the uncalibrated model are skipped.

Usage::

    python3 slurm/check_runs.py <root> [<root> ...] [--glob '*/v3_sp100/*/*/run_meta.json'] [--flags-only]
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import statistics


def check(path: str) -> tuple[dict, list[str]]:
    m = json.load(open(path))
    sim = "/simulated/" in path
    key = "true_direction_mrad_median" if sim else "direction_mrad_median"
    s1 = (m.get("test_after_stage1") or {}).get(key)
    s2 = (m.get("test_after_stage2") or {}).get(key)
    info = {"path": path, "sim": sim, "s1": s1, "s2": s2, "minutes": m.get("minutes")}
    if m.get("same_as") or m.get("uncalibrated"):
        info["skipped"] = m.get("same_as") or "uncalibrated"
        return info, []
    flags = []
    if s2 is None or not math.isfinite(s2):
        flags.append("NAN")
    conv = m.get("convergence") or {}
    stopped = (m.get("stopped_epochs") or [None, None])[1]
    asked = m.get("stage2_epochs")
    ran = conv.get("stage2_epochs_run")
    if stopped is not None or conv.get("stage2_early_stopped"):
        flags.append(f"ES@{stopped}")
    if asked and ran is not None and ran < asked:
        flags.append(f"SHORT {ran}/{asked}")
    best = conv.get("stage2_best_epoch")
    info["best"] = best  # a best epoch near the end is normal with the cosine decay: not flagged
    hist = os.path.join(os.path.dirname(path), "stage2_epoch_history.csv")
    if os.path.exists(hist):
        rows = list(csv.DictReader(open(hist)))
        lr = [float(r["lr"]) for r in rows if r.get("lr")]
        if lr and lr[-1] > 0.15 * lr[0]:
            flags.append(f"LR {lr[-1] / lr[0]:.2f}x")
        allv = [float(r["val_loss"]) for r in rows if r.get("val_loss") not in ("", None)]
        val = allv[-50:]
        if len(val) >= 10 and statistics.mean(val) > 0:
            info["val_cv"] = statistics.pstdev(val) / statistics.mean(val)
        prev = allv[-100:-50]
        if len(allv) >= 300 and prev and statistics.mean(val) < 0.6 * statistics.mean(prev):
            # a converged run has flattened out: the last 50 epochs are not far below the 50 before.
            # (A higher final level than on clean data is the blocking effect, not a training fault.)
            flags.append(f"FALLING val {statistics.mean(prev):.4f}->{statistics.mean(val):.4f}")
    if s1 is not None and s2 is not None and math.isfinite(s2) and s2 - s1 > (0.3 if sim else 1.0):
        flags.append(f"WORSE {s1:.2f}->{s2:.2f}")
    if sim and s2 is not None and math.isfinite(s2) and s2 > 2.0:
        flags.append(f"BIG {s2:.2f}")
    return info, flags


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("roots", nargs="+")
    parser.add_argument("--glob", default="**/run_meta.json")
    parser.add_argument("--flags-only", action="store_true")
    args = parser.parse_args()
    paths = sorted({p for r in args.roots for p in glob.glob(os.path.join(r, args.glob), recursive=True)})
    groups: dict[str, list] = {}
    nflag = 0
    for p in paths:
        try:
            info, flags = check(p)
        except Exception as e:  # unreadable / partial file
            print(f"FLAG {p} UNREADABLE {type(e).__name__}")
            nflag += 1
            continue
        parts = p.split("/")
        group = "/".join(parts[-3:-1]) if info["sim"] else parts[-3]  # sim: dataset/arm, real: mode
        groups.setdefault(group, []).append(info)
        if flags:
            nflag += 1
            print(f"FLAG {p} {' | '.join(flags)} (S1 {info['s1']}, S2 {info['s2']})")
    if args.flags_only:
        print(f"SUMMARY {len(paths)} runs, {nflag} flagged")
        return
    print(f"{'group':28s} {'n':>4s} {'S1 med':>7s} {'S2 med':>7s} {'S2-S1 med':>9s} {'val cv med':>10s} {'min med':>7s}")
    for g in sorted(groups):
        v = [i for i in groups[g] if "skipped" not in i and i["s2"] is not None]
        if not v:
            continue
        d = [i["s2"] - i["s1"] for i in v if i["s1"] is not None]
        cv = [i["val_cv"] for i in v if "val_cv" in i]
        mins = [i["minutes"] for i in v if i.get("minutes")]
        med = lambda x: f"{statistics.median(x):.3f}" if x else "-"
        print(f"{g:28s} {len(v):4d} {med([i['s1'] for i in v if i['s1'] is not None]):>7s} {med([i['s2'] for i in v]):>7s} "
              f"{med(d):>9s} {med(cv):>10s} {med(mins):>7s}")
    print(f"SUMMARY {len(paths)} runs, {nflag} flagged")


if __name__ == "__main__":
    main()
