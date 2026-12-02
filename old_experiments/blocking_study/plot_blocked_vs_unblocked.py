"""Slide figure: the same simulated BA72 calibration photo with blocking and without (clean twin).

Photo #25 of the 3-tilt world (draw 0): sunvar (36 % blocked by AZ70 / AZ71 / BA71) vs sunvar_clean (same sun
position, sun size and rays, no blocking). Both get the training preprocessing.
Output: new_outputs/BA72/blockmix/presentation/fig8_blocked_vs_unblocked.png
"""

import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
for _p in (str(_here), str(_here.parents[1])):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import blockmix_ba72 as bm  # noqa: E402
from fine_error_learning.pipeline import preprocess_predicted_flux  # noqa: E402

DRAW, PHOTO = 0, 25


def load(variant: str) -> np.ndarray:
    img = np.asarray(Image.open(bm.root(DRAW) / variant / "dataset" / "train" / bm.HID / f"{PHOTO:04d}" /
                                "flux_image.png"), dtype=np.float32) / 255.0
    return preprocess_predicted_flux(torch.tensor(img).unsqueeze(0), 4.5, 2)[0].numpy()


def main() -> None:
    pct = json.loads((bm.root(DRAW) / "sunvar" / "truth.json").read_text())[PHOTO]["blocked_pct"]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.6))
    for ax, img, label in ((axes[0], load("sunvar_clean"), "unblocked"),
                           (axes[1], load("sunvar"), f"blocked ({pct:.0f} %)")):
        ax.imshow(img, cmap="inferno", vmin=0, vmax=1)
        ax.set_axis_off()
        ax.text(0.5, -0.05, label, transform=ax.transAxes, ha="center", va="top", fontsize=15)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.11, wspace=0.05)
    out = bm.gen._ROOT / "new_outputs" / "BA72" / "blockmix" / "presentation" / "fig8_blocked_vs_unblocked.png"
    fig.savefig(out, dpi=150, facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
