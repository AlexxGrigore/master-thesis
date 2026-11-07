"""How noisy are REAL flux images, compared with our simulated ones at different ray counts?

The M0 comparison in `loss_axis_bias.py` turned out to be a statement about the simulated noise
level: at 10 rays per surface point the edge of the spot jitters by ~0.7 mrad between two renders
of the same scene, while the centroid jitters by 0.03 mrad. So losses that read fine structure are
penalised by a simulation setting, not by physics. To set that ray count honestly, this script
measures the same roughness statistic on real PAINT flux images and on simulated ones.

Statistic: multi-scale roughness

    R(sigma) = mean |I - G_sigma(I)| / mean(I)    over spot pixels (peak-normalized I >= 0.2)

computed on RAW images (the experiment's own blur is applied to data and prediction alike, so it
cancels). Small sigma is dominated by noise, large sigma by real structure in the spot, so the
curve separates the two. The ray count whose curve matches the real one at small sigma is the
honest setting for the loss comparison.

Caveats: real images are UNet-denoised and 8-bit quantized, which removes part of the camera
noise, and they carry real structure the simulation may not reproduce. The comparison is therefore
a lower bound on real noise and an order-of-magnitude match, not an exact calibration.

Usage
-----
    python real_image_noise.py                 # all four heliostats
    python real_image_noise.py --heliostats BA72,BE25
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import pathlib
import sys

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter

_here = pathlib.Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

import loss_axis_bias as lab  # noqa: E402
from artist.util import get_device, set_logger_config  # noqa: E402
from be25_centroid_scatter_no_blocking import calibrated_sunshape_std_mrad  # noqa: E402

log = logging.getLogger(__name__)

OUT = lab._ROOT / "new_outputs" / "real_image_noise"
BENCHMARK = "benchmark_split-balanced_train-50_validation-10"
PAINT = lab._ROOT / "datasets" / "paint"
SIGMAS = (1.0, 2.0, 4.0, 8.0)
RAY_COUNTS = (5, 10, 20, 50, 100, 200)
N_REAL = 25
N_SIM = 5
SPOT_LEVEL = 0.2


def roughness(img: np.ndarray) -> dict[float, float]:
    """R(sigma) over spot pixels, on the peak-normalized image."""
    p = img / max(img.max(), 1e-12)
    mask = p >= SPOT_LEVEL
    if mask.sum() < 50:
        return {}
    out = {}
    for s in SIGMAS:
        sm = gaussian_filter(p, s)
        out[s] = float(np.abs(p - sm)[mask].mean() / p[mask].mean())
    return out


def real_images(hid: str) -> list[np.ndarray]:
    split_csv = PAINT / "splits" / f"{BENCHMARK}.csv"
    imgs = []
    for r in csv.DictReader(open(split_csv)):
        if r["HeliostatId"] != hid:
            continue
        p = PAINT / BENCHMARK / "flux_image" / r["Split"] / f"{r['Id']}-flux.png"
        if p.exists():
            imgs.append(np.asarray(Image.open(p).convert("L"), dtype=np.float32))
        if len(imgs) >= N_REAL:
            break
    return imgs


def sim_images(hid: str, rays: int, device) -> list[np.ndarray]:
    cal = calibrated_sunshape_std_mrad(hid)
    w = lab.World(hid, "real", True, cal, rays, 7, device)
    w.load_theta()
    data = torch.load(lab.data_path(hid), map_location=device)
    imgs = []
    for p in data["train"][:N_SIM]:
        with torch.no_grad():
            flux, _ = w.render(p["key"], p["sun"].to(device), p["motors"].to(device))
        imgs.append(flux.cpu().numpy())
    return imgs


def mean_curve(imgs: list[np.ndarray]) -> dict[str, float]:
    rs = [roughness(i) for i in imgs]
    rs = [r for r in rs if r]
    return {f"{s:.0f}": float(np.median([r[s] for r in rs])) for s in SIGMAS} if rs else {}


PREPROC_OPTIONS = [("raw", 0, 0.0), ("blur1.25", 0, 1.25), ("2int+g3", 2, 3.0), ("2int+g4.5", 2, 4.5),
                   ("2int+g6", 2, 6.0), ("2int+g8", 2, 8.0), ("2int+g10", 2, 10.0), ("2int+g14", 2, 14.0)]


def apply_preproc(x: torch.Tensor, rounds: int, sigma: float) -> torch.Tensor:
    """Same preprocessing as loss_axis_bias.preprocess, for a given (rounds, sigma)."""
    if rounds == 0:
        return x if sigma == 0 else lab.gaussian_blur(x, sigma)
    old = (lab.PREPROC, lab.PREPROC_ROUNDS, lab.PREPROC_SIGMA)
    lab.PREPROC, lab.PREPROC_ROUNDS, lab.PREPROC_SIGMA = "denoise", rounds, sigma
    try:
        return lab.preprocess(x)
    finally:
        lab.PREPROC, lab.PREPROC_ROUNDS, lab.PREPROC_SIGMA = old


def match_preproc(heliostats: list[str], rays: int, device) -> None:
    """Which preprocessing makes a simulated image look like a real one, over the whole curve?

    Criterion: distance between the roughness curves R(sigma) of the preprocessed SIMULATED image
    and of RAW real images, in log space and over all scales. Too little smoothing leaves ray
    noise (curve too high at small sigma); too much also flattens the real structure at large
    sigma, so the curve falls below the real one. The best match is the honest setting.
    """
    lines = ["# Matching simulated images to real ones", "",
             f"Simulated at {rays} rays / {lab.SURFACE_POINTS} surface points per facet, real surface, "
             "calibrated sunshape, blocking on.",
             "Distance = RMS of log10(R_sim / R_real) over sigma = 1, 2, 4, 8 px (0 is a perfect match).", ""]
    best_overall = {}
    for hid in heliostats:
        real = mean_curve(real_images(hid))
        if not real:
            continue
        cal = calibrated_sunshape_std_mrad(hid)
        w = lab.World(hid, "real", True, cal, rays, 7, device)
        w.load_theta()
        data = torch.load(lab.data_path(hid), map_location=device)
        raws = []
        for p in data["train"][:N_SIM]:
            with torch.no_grad():
                raws.append(w.render(p["key"], p["sun"].to(device), p["motors"].to(device))[0])
        lines += [f"## {hid}", "", "| preprocessing | R(1) | R(2) | R(4) | R(8) | distance |",
                  "|---|---|---|---|---|---|",
                  "| **real (raw)** | " + " | ".join(f"{real[f'{s:.0f}']:.3f}" for s in SIGMAS) + " | - |"]
        scored = []
        for name, rounds, sigma in PREPROC_OPTIONS:
            c = mean_curve([apply_preproc(x, rounds, sigma).cpu().numpy() for x in raws])
            if not c:
                continue
            d = float(np.sqrt(np.mean([np.log10(max(c[f"{s:.0f}"], 1e-9) / real[f"{s:.0f}"]) ** 2
                                       for s in SIGMAS])))
            scored.append((d, name, c))
            lines.append(f"| {name} | " + " | ".join(f"{c[f'{s:.0f}']:.3f}" for s in SIGMAS) + f" | {d:.2f} |")
        scored.sort()
        best_overall[hid] = scored[0][1]
        lines += ["", f"Best match: **{scored[0][1]}** (distance {scored[0][0]:.2f})", ""]
    lines += ["## Best preprocessing per heliostat", "", "| heliostat | preprocessing |", "|---|---|"]
    for hid, name in best_overall.items():
        lines.append(f"| {hid} | {name} |")
    (OUT / "PREPROC_MATCH.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--heliostats", default="BA72,BE25,AY37,AA23")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--match", action="store_true", help="pick the preprocessing that matches real images")
    ap.add_argument("--rays", type=int, default=10)
    args = ap.parse_args()
    set_logger_config()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    lab.SEED = args.seed
    device = get_device()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.match:
        match_preproc(args.heliostats.split(","), args.rays, device)
        return

    results = {}
    for hid in args.heliostats.split(","):
        real = mean_curve(real_images(hid))
        log.info(f"{hid} real ({N_REAL} images): {real}")
        sims = {}
        for rays in RAY_COUNTS:
            sims[rays] = mean_curve(sim_images(hid, rays, device))
            log.info(f"{hid} sim {rays:>3} rays: {sims[rays]}")
        results[hid] = {"real": real, "sim": sims}
    (OUT / "noise_curves.json").write_text(json.dumps(results, indent=1))

    # match: the ray count whose R(sigma=1) is closest to the real one
    lines = ["# Real vs simulated flux-image noise", "",
             "R(sigma) = mean |I - G_sigma(I)| / mean(I) over spot pixels (peak >= 0.2), raw images.",
             "Small sigma is dominated by noise, large sigma by real structure.", "",
             "| heliostat | source | R(1) | R(2) | R(4) | R(8) |", "|---|---|---|---|---|---|"]
    match = {}
    for hid, r in results.items():
        def row(label, c):
            return f"| {hid} | {label} | " + " | ".join(f"{c.get(f'{s:.0f}', float('nan')):.3f}" for s in SIGMAS) + " |"
        lines.append(row("**real**", r["real"]))
        for rays, c in r["sim"].items():
            lines.append(row(f"sim {rays} rays", c))
        if r["real"]:
            target = r["real"]["1"]
            best = min(r["sim"], key=lambda k: abs(r["sim"][k].get("1", 1e9) - target))
            match[hid] = best
        lines.append("| | | | | | |")
    lines += ["", "## Ray count matching the real R(1)", "", "| heliostat | rays |", "|---|---|"]
    for hid, rays in match.items():
        lines.append(f"| {hid} | {rays} |")
    (OUT / "REAL_IMAGE_NOISE.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, len(results), figsize=(4 * len(results), 3.6), squeeze=False)
    for ax, (hid, r) in zip(axs[0], results.items()):
        if r["real"]:
            ax.plot(SIGMAS, [r["real"][f"{s:.0f}"] for s in SIGMAS], "k-o", lw=2, label="real")
        for rays, c in r["sim"].items():
            if c:
                ax.plot(SIGMAS, [c[f"{s:.0f}"] for s in SIGMAS], "--", label=f"{rays} rays")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("smoothing sigma [px]")
        ax.set_ylabel("relative roughness")
        ax.set_title(hid)
        ax.legend(fontsize=7)
    fig.suptitle("Flux-image noise: real PAINT images vs simulation at several ray counts")
    fig.tight_layout()
    fig.savefig(OUT / "noise_curves.png", dpi=150)
    log.info(f"wrote {OUT}")


if __name__ == "__main__":
    main()
