"""Is each loss's bias against the true reflection axis a genuine CONSTANT
(fully explained by one population-level offset), or does it WANDER with sun
position (not explainable by any single offset)?

The joint-fit script (`aim_recovery_joint_fit.py`) reports only whether the
population-average bias (fit on TRAIN, one shared vector) sits near the true
axis -- it says nothing about how much any individual sample's own bias
deviates from that population average. This script closes that gap using
data we already have, with no new ray tracing:

  residual(sample) = per_sample_optimal_offset(sample) - shared_offset

`per_sample_optimal_offset` comes from `aim_recovery_fair_comparison.py`
(gradient-optimized independently for EVERY sample, same pipeline as the
joint fit -- including centroid, which is also gradient-optimized there,
not closed-form). `shared_offset` is the ONE vector `aim_recovery_joint_fit.py`
fit across all TRAIN samples. If a loss's bias is truly a constant, the
residual should be small and patternless. If it wanders with sun position,
the residual should be large and/or visibly correlated with sun azimuth /
elevation -- this is the direct, non-circular evidence for "this loss's
relationship to the true axis is unstable."

Usage
-----
    python aim_recovery_bias_stability.py AA24
    python aim_recovery_bias_stability.py AA24 --predicted-surface deflectometry
"""

from __future__ import annotations

import argparse
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
_ROOT = _here.parents[2]
BASE = _ROOT / "outputs" / "new_mapping_function" / "aim_recovery_comparison"

METHODS = [("centroid", "#c44e52", "o"), ("projection", "#4c72b0", "^"), ("contour", "#55a868", "s")]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("heliostat_id")
    parser.add_argument("--predicted-surface", choices=["ideal", "deflectometry"], default="ideal")
    parser.add_argument("--output-dir", type=pathlib.Path, default=None)
    args = parser.parse_args()
    hid = args.heliostat_id

    fair = json.loads((BASE / f"{hid}_fair" / "fair_comparison.json").read_text())
    variant_suffix = "" if args.predicted_surface == "ideal" else "_deflectometry"
    joint = json.loads((BASE / f"{hid}_joint_fit{variant_suffix}" / "joint_fit_results.json").read_text())

    per_sample = fair[args.predicted_surface]
    shared = {m: np.array(joint["results"][m]["delta_m"]) for m, _, _ in METHODS}

    residuals = {m: [] for m, _, _ in METHODS}
    meta = []
    for rec in per_sample:
        meta.append((rec["sun_azimuth_deg"], rec["sun_elevation_deg"]))
        for m, _, _ in METHODS:
            per_sample_delta_mrad = np.array(rec[f"{m}_east_up_mrad"])
            hel_dist_m = fair["hel_dist_m"]
            shared_delta_mrad = shared[m] / hel_dist_m * 1000.0
            residuals[m].append(per_sample_delta_mrad - shared_delta_mrad)
    for m, _, _ in METHODS:
        residuals[m] = np.array(residuals[m])

    print(f"{hid} ({args.predicted_surface}): residual of per-sample optimum vs. shared joint-fit offset")
    stats = {}
    for m, _, _ in METHODS:
        r = residuals[m]
        rms = float(np.sqrt((r ** 2).sum(axis=1).mean()))
        std_e, std_u = float(r[:, 0].std()), float(r[:, 1].std())
        print(f"  {m:10s} RMS residual={rms:.4f} mrad  std(east)={std_e:.4f}  std(up)={std_u:.4f}")
        stats[m] = {"rms_mrad": rms, "std_east_mrad": std_e, "std_up_mrad": std_u}

    # ---------------------------------------------------------------- plot
    plt.rcParams.update({"font.size": 11.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, len(METHODS), figsize=(6.0 * len(METHODS), 5.8), squeeze=False)
    axes = axes[0]
    az = np.array([m[0] for m in meta])

    for ax, (m, color, marker) in zip(axes, METHODS):
        r = residuals[m]
        sc = ax.scatter(r[:, 0], r[:, 1], c=az, cmap="twilight", s=45, edgecolor="k", linewidths=0.4, alpha=0.85)
        ax.axhline(0, color="0.6", lw=0.8, zorder=1)
        ax.axvline(0, color="0.6", lw=0.8, zorder=1)
        ax.scatter([0], [0], marker="*", s=250, color="black", zorder=6, label="shared offset (0 residual)")
        rms = stats[m]["rms_mrad"]
        ax.set_title(f"{m}\nRMS residual = {rms:.4f} mrad")
        ax.set_xlabel("east residual [mrad]")
        ax.set_ylabel("up residual [mrad]")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="upper right")
        cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label("sun azimuth [deg]", fontsize=9)

    fig.suptitle(f"{hid}: per-sample bias LEFT OVER after removing the best constant correction\n"
                 f"(predicted surface: {args.predicted_surface}) -- tight & patternless = stable, spread/patterned = unstable",
                 fontsize=12.5, fontweight="bold")
    fig.tight_layout()

    out_dir = args.output_dir or (BASE / f"{hid}_bias_stability{variant_suffix}")
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_path = out_dir / "bias_stability_residuals.png"
    fig.savefig(plot_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {plot_path}")

    (out_dir / "bias_stability.json").write_text(json.dumps({
        "heliostat_id": hid, "predicted_surface": args.predicted_surface, "stats": stats,
    }, indent=2))


if __name__ == "__main__":
    main()
