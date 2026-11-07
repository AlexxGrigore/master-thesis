"""Does scoring with the fitted calibration instead of nominal kinematics shrink the real covariance mismatch?

Same photos, same score, images captured by core_edge_check.py calibrated. Output:
new_outputs/realdata_controls/core_edge/covariance/RESULTS_calibrated.md
"""

from __future__ import annotations

import json
import shutil
import tempfile

import numpy as np
from scipy import stats as st

import covariance_pattern as cp
import injected_real_check as ic


def rows(hid: str, variant: str, splits: tuple[str, ...], cal: bool, keep_far: bool) -> dict:
    tmp = pathlib_tmp()
    raw0 = ic.RAW
    if cal:  # load_group reads <hid>_<variant>_<split>.npz
        for f in splits:
            (tmp / f"{hid}_{variant}_{f}.npz").symlink_to(raw0 / f"{hid}_{variant}_{f}_cal.npz")
        (tmp.parent / "plate_sizes.json").write_text((raw0.parent / "plate_sizes.json").read_text())
        ic.RAW = tmp
    c = json.loads((ic.ROOT / "new_outputs" / "realdata_controls" / f"{hid}.json").read_text()) if keep_far else None
    out = []
    for f in splits:
        keep = np.array([x["max_possible_pct"] < 4 for x in c if ic.FOLDER[x["split"]] == f]) if keep_far else None
        out += ic.load_group(hid, variant, f, keep)
    ic.RAW = raw0
    shutil.rmtree(tmp.parent)
    d = np.array([cp.frame(p)["d"] for p in out])
    sun = []
    for f in splits:
        s = np.load(raw0 / f"{hid}_{variant}_{f}{'_cal' if cal else ''}.npz")["sun"]
        sun.append(s)
    return {"d": d, "z": np.array([p["paper"] for p in out]), "k": [p["k"] for p in out], "sun": np.concatenate(sun)}


def pathlib_tmp():
    import pathlib
    root = pathlib.Path(tempfile.mkdtemp())
    (root / "raw").mkdir()
    return root / "raw"


def auc(a: np.ndarray, b: np.ndarray) -> float:
    return float(st.mannwhitneyu(a, b).statistic / (len(a) * len(b)))


def main() -> None:
    L = ["# Nominal versus calibrated kinematics in the score", "",
         "Relative covariance difference in the prediction's axes. Off-diagonal blocking signal on BA72: 0.036.", "",
         "| heliostat | n | score, nominal | score, calibrated | short-axis sd, nominal | calibrated | off-diagonal median, nominal | calibrated | "
         "off-diagonal sd, nominal | calibrated | robust sd, nominal | calibrated | sun, nominal | calibrated |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    rsd = lambda v: 1.4826 * np.median(np.abs(v - np.median(v)))  # noqa: E731
    jobs = [("BA72", "real_photos", ("train",))] + [(h, "real_photos", ("train", "test", "val")) for h in ic.CONTROLS]
    for h, v, sp in jobs:
        a, b = rows(h, v, sp, False, h in ic.FAR), rows(h, v, sp, True, h in ic.FAR)
        L.append(f"| {h} | {len(a['z'])} | {np.median(a['z']):.0f} | {np.median(b['z']):.0f} | {a['d'][:, 1].std():.3f} | {b['d'][:, 1].std():.3f} | "
                 f"{np.median(a['d'][:, 2]):+.3f} | {np.median(b['d'][:, 2]):+.3f} | {a['d'][:, 2].std():.3f} | {b['d'][:, 2].std():.3f} | "
                 f"{rsd(a['d'][:, 2]):.3f} | {rsd(b['d'][:, 2]):.3f} | {np.median(a['sun']):.2f} | {np.median(b['sun']):.2f} |")
    log = json.loads((ic.BASE / "real_injected" / "injected.json").read_text())
    bl = np.array([x["blocked"] for x in log])
    L += ["", "## BA72 real photos with a simulated shadow", "", "| kinematics | off-diagonal shift | its sd | shadow vs none (AUC, same set) | paired AUC | paper score AUC |", "|---|---|---|---|---|---|"]
    for cal in (False, True):
        i, b = rows("BA72", "real_injected", ("train",), cal, False), rows("BA72", "real_photos", ("train",), cal, False)
        di, db = i["d"][:, 2], b["d"][:, 2]
        L.append(f"| {'calibrated' if cal else 'nominal'} | {np.median((di - db)[bl]):+.3f} | {(di - db)[bl].std():.3f} | {auc(-di[bl], -di[~bl]):.2f} | "
                 f"{auc(-di[bl], -db[bl]):.2f} | {auc(i['z'][bl], i['z'][~bl]):.2f} |")
    (cp.OUT / "RESULTS_calibrated.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
