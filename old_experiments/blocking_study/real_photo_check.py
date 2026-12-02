"""Are the real photos in the mismatch figures the right images? Real photo as PAINT stores it, as our pipeline holds
it, and the simulation, for a few photos of AO32 and BE25. Each panel scaled to its own maximum, grey scale.

The real photo is PAINT's flux image (the output of DLR's UTIS model on the camera photo). Our copy is matched to the
PAINT file by correlation, trying both orientations.

Output: new_outputs/realdata_controls/core_edge/covariance/real_photo_check.png
"""

from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]
BENCH = "benchmark_split-balanced_train-50_validation-20"
RAW = ROOT / "new_outputs" / "realdata_controls" / "core_edge" / "raw"
N = 5


def main() -> None:
    files = {p.name.split("-")[0]: p for p in (ROOT / "datasets" / "paint" / BENCH / "flux_image").rglob("*-flux.png")}
    df = pd.read_csv(ROOT / "datasets" / "paint" / "splits" / f"{BENCH}.csv")
    fig, axes = plt.subplots(6, N, figsize=(2.1 * N, 13))
    for b, hid in enumerate(("AO32", "BE25")):
        pngs = {str(i): np.asarray(Image.open(files[str(i)])).astype(float)
                for i in df[(df.HeliostatId == hid) & (df.Split == "train")].Id if str(i) in files}
        with np.load(RAW / f"{hid}_real_photos_train.npz") as a:
            gt, pred = a["gt"][:N].astype(float), a["pred"][:N].astype(float)
        for k in range(N):
            g = np.flipud(gt[k])  # back to PAINT's orientation
            best = max(pngs, key=lambda i: np.corrcoef(pngs[i].ravel(), g.ravel())[0, 1])
            c = np.corrcoef(pngs[best].ravel(), g.ravel())[0, 1]
            for r, (img, label) in enumerate(((pngs[best], f"PAINT file {best}"), (g, f"our copy, r = {c:.4f}"),
                                              (np.flipud(pred[k]), "simulation"))):
                ax = axes[3 * b + r, k]
                ax.imshow(img / img.max(), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
                ax.set_xticks([]), ax.set_yticks([])
                ax.set_title(label, fontsize=8)
            print(hid, k, best, f"r={c:.5f}")
        for r, name in enumerate(("real, PAINT", "real, ours", "simulated")):
            axes[3 * b + r, 0].set_ylabel(f"{hid}\n{name}", fontsize=10)
    fig.tight_layout()
    fig.savefig(RAW.parent / "covariance" / "real_photo_check.png", dpi=140)


if __name__ == "__main__":
    main()
