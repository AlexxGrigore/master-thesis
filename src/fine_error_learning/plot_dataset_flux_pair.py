"""Render a side-by-side synthetic and real focal-spot image comparison."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def _load_peak_normalized(path: Path) -> np.ndarray:
    """Load a flux bitmap and normalize it by its own peak value."""
    image = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
    return image / max(float(image.max()), 1.0)


def main() -> None:
    """Create one new comparison PNG from two supplied focal-spot bitmaps."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", type=Path, required=True)
    parser.add_argument("--real", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--heliostat", default="AA23")
    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    images = [_load_peak_normalized(args.synthetic), _load_peak_normalized(args.real)]
    titles = [
        f"Synthetic ideal-surface flux — {args.heliostat}\n{args.synthetic.parent.name}",
        f"Real PAINT deflectometry flux — {args.heliostat}\n{args.real.stem}",
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), constrained_layout=True)
    for axis, image, title in zip(axes, images, titles, strict=True):
        rendered = axis.imshow(image, cmap="inferno", vmin=0.0, vmax=1.0, origin="lower")
        axis.set_title(title)
        axis.set_xlabel("target pixel x")
        axis.set_ylabel("target pixel y")
        fig.colorbar(rendered, ax=axis, shrink=0.82, label="peak-normalized flux")
    fig.suptitle("Focal-spot appearance: simulated vs measured", fontsize=15)
    fig.savefig(args.output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
