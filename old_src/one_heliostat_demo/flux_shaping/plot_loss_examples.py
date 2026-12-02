"""Example flux plots per loss for the 30-heliostat runs (desired vs achieved)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

BASE = Path("/Users/alexandru/Master Thesis/master-thesis/new_outputs/flux_shaping")
OUT = BASE / "loss_examples_30"
OUT.mkdir(exist_ok=True)
PLATE = (8.6, 7.2)
EXT = [-PLATE[0] / 2, PLATE[0] / 2, -PLATE[1] / 2, PLATE[1] / 2]
DISPLAY_SIGMA = 2.0  # display only, the metrics come from results.json
KEYS = ["aim_at_centre", "projection", "pixel", "kl"]
LABEL = {"target": "desired", "aim_at_centre": "aim at centre", "projection": "projection",
         "pixel": "pixel", "kl": "KL divergence"}
COLOR = {"target": "black", "aim_at_centre": "0.55", "projection": "tab:blue",
         "pixel": "tab:orange", "kl": "tab:green"}


def load(target):
    d = BASE / f"near30_rendered_{target}_noon"
    npz = np.load(d / "fluxes.npz")
    raw = {k: npz[k] / 1000.0 for k in npz.files}
    fluxes = {k: gaussian_filter(v, DISPLAY_SIGMA) for k, v in raw.items()}
    res = json.load(open(d / "results.json"))
    return fluxes, res, raw


def panels(target):
    fluxes, res, raw = load(target)
    limit = res["aim_at_centre"]["peak_flux_kw"] / 2.0
    vmax = max(f.max() for f in fluxes.values())
    n = len(KEYS) + 1
    fig, axs = plt.subplots(2, n, figsize=(3.05 * n, 6.6))
    for j, k in enumerate(["target"] + KEYS):
        ax = axs[0, j]
        im = ax.imshow(fluxes[k], vmin=0, vmax=vmax, cmap="inferno", extent=EXT)
        ax.contour(np.flipud(fluxes[k]), levels=[limit], colors="cyan", linewidths=1.0, extent=EXT,
                   origin="lower")
        if k == "target":
            title = f"desired distribution\npeak {raw[k].max():.1f} kW/m2"
        else:
            r = res[k]
            aim = np.median(r["aim_error_m"]) if "aim_error_m" in r else None
            title = (f"{LABEL[k]}\npeak {r['peak_flux_kw']:.1f} kW/m2 "
                     f"({r['peak_over_limit_pct']:.0f}% over)\n"
                     f"misplaced {r['total_variation_pct']:.1f}%"
                     + (f", aim {aim:.2f} m" if aim is not None else ""))
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("east [m]", fontsize=8)
        if j == 0:
            ax.set_ylabel("up [m]", fontsize=8)
        ax.tick_params(labelsize=7)
        fig.colorbar(im, ax=ax, fraction=0.046, label="kW/m2" if j == n - 1 else None)

        ax = axs[1, j]
        d = fluxes[k] - fluxes["target"]
        # The three optimized losses share one scale; aiming at the centre is off that scale.
        s_loss = max(abs(fluxes[x] - fluxes["target"]).max() for x in KEYS if x != "aim_at_centre")
        s = abs(d).max() if k == "aim_at_centre" else max(s_loss, 1e-9)
        im2 = ax.imshow(d, vmin=-s, vmax=s, cmap="coolwarm", extent=EXT)
        sub = " (own scale)" if k == "aim_at_centre" else ""
        ax.set_title(("difference to desired [kW/m2]" + sub) if j else "(reference)", fontsize=8)
        ax.set_xlabel("east [m]", fontsize=8)
        ax.tick_params(labelsize=7)
        fig.colorbar(im2, ax=ax, fraction=0.046)
    fig.suptitle(f"30 heliostats, {target} target: desired vs achieved flux "
                 f"(cyan = {limit:.1f} kW/m2 limit)", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / f"flux_per_loss_{target}.png", dpi=150)
    plt.close(fig)


def cuts(target):
    fluxes, res, raw = load(target)
    limit = res["aim_at_centre"]["peak_flux_kw"] / 2.0
    e = np.linspace(EXT[0], EXT[1], fluxes["target"].shape[1])
    u = np.linspace(EXT[3], EXT[2], fluxes["target"].shape[0])  # row 0 = physical top
    row = fluxes["target"].shape[0] // 2
    col = fluxes["target"].shape[1] // 2
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for k in ["target"] + KEYS:
        style = dict(color=COLOR[k], lw=2.2 if k == "target" else 1.6,
                     ls="--" if k in ("target", "aim_at_centre") else "-")
        axs[0].plot(e, fluxes[k][row], label=LABEL[k], **style)
        axs[1].plot(u, fluxes[k][:, col], label=LABEL[k], **style)
    for ax, name in zip(axs, ["horizontal cut (up = 0)", "vertical cut (east = 0)"]):
        ax.axhline(limit, color="cyan", lw=1.2, label="flux limit")
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("position [m]")
        ax.set_ylabel("flux [kW/m2]")
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=8)
    fig.suptitle(f"30 heliostats, {target} target: flux profiles per loss", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / f"flux_cuts_per_loss_{target}.png", dpi=150)
    plt.close(fig)


for t in ["pair", "spread", "random"]:
    panels(t)
    cuts(t)
print("written to", OUT)
