"""AD39 (50/20/20 real-data split) — per-sample pointing error vs sun elevation.

Evaluates ALL 90 samples (train + val + test), not just the 20 held-out test
samples, under the converged post-Stage-2 kinematic model, and plots error
(direction and centroid, mrad) against sun elevation to check whether AD39's
large errors concentrate at high elevation (as the test-flux grid suggested)
or are scattered independent of elevation.

Usage:
    python ad39_error_vs_elevation.py
"""

import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

_here = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_here.parent.parent))
sys.path.insert(0, str(_here.parent))

import config as cfg  # noqa: E402
import train as tr  # noqa: E402

HELIOSTAT_ID = "AD39"
_ROOT = _here.parents[2]
BENCHMARK_NAME = "benchmark_split-balanced_train-50_validation-20"
PAINT_DIR = _ROOT / "datasets" / "paint"
CKPT_DIR = _ROOT / "outputs" / "new_mapping_function" / "ad39_50_20_20_full" / "AD39"
OUT_DIR = CKPT_DIR / "plots"


def _configure_cfg():
    cfg.DATA_MODE = "real"
    cfg.USE_FIXED_SPLIT = True
    cfg.BENCHMARK_NAME = BENCHMARK_NAME
    cfg.BENCHMARK_CSV = PAINT_DIR / "splits" / f"{BENCHMARK_NAME}.csv"
    cfg.CALIBRATION_DIR = PAINT_DIR / BENCHMARK_NAME / "calibration_properties"
    cfg.REAL_FLUX_DIR = PAINT_DIR / BENCHMARK_NAME / "flux_image"
    cfg.HELIOSTAT_ID = HELIOSTAT_ID


def _resolve_scenario_path() -> pathlib.Path:
    scenario_path = pathlib.Path(cfg.SCENARIO_PATH_TEMPLATE.format(heliostat_id=HELIOSTAT_ID))
    if scenario_path.exists():
        return scenario_path
    fallback = _ROOT / "scenarios" / "neighbourhoods" / HELIOSTAT_ID / "scenario.h5"
    if fallback.exists():
        return fallback
    raise FileNotFoundError(f"No scenario found for {HELIOSTAT_ID}")


def _elevation_deg(rays: torch.Tensor) -> np.ndarray:
    sun = -rays.cpu().numpy()
    return np.degrees(np.arcsin(np.clip(sun[:, 2], -1.0, 1.0)))


def _azimuth_deg(rays: torch.Tensor) -> np.ndarray:
    """Compass azimuth (0=N, 90=E/sunrise, 180=S/solar noon, 270=W/sunset),
    same convention as train.py's compass_az."""
    sun = -rays.cpu().numpy()
    return np.degrees(np.arctan2(sun[:, 0], sun[:, 1])) % 360.0


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _configure_cfg()
    scenario_path = _resolve_scenario_path()

    scenario, hg, hel_dist_m, hel_idx = tr._load_scenario(
        HELIOSTAT_ID, cfg, device, scenario_path=scenario_path,
    )
    kinematic = hg.kinematics
    n_hel = hg.number_of_heliostats

    train_data, val_data, test_data, _ = tr._load_fixed_split_real(
        HELIOSTAT_ID, cfg, hg, scenario, device, hel_idx=hel_idx, n_hel=n_hel,
    )

    ckpt = torch.load(CKPT_DIR / "stage2_checkpoint.pt", map_location=device)
    kinematic.translation_deviation_parameters.data.copy_(ckpt["translation"].to(device))
    kinematic.rotation_deviation_parameters.data.copy_(ckpt["rotation"].to(device))
    kinematic.actuators.optimizable_parameters.data.copy_(ckpt["act_angle"].to(device))
    kinematic.actuators.non_optimizable_parameters.data.copy_(ckpt["act_offset"].to(device))
    kinematic._base_position_deviation = ckpt["base_pos"].to(device).clone().requires_grad_(True)

    rows = []
    for split_name, data in (("train", train_data), ("val", val_data), ("test", test_data)):
        flux, centroids, rays, motor_pos, active_mask, target_mask = data
        ev = tr._eval_test(
            scenario, hg, rays, active_mask, target_mask, centroids, motor_pos,
            hel_dist_m, cfg, device, label=split_name, hel_idx=hel_idx,
        )
        elev = _elevation_deg(rays)
        azim = _azimuth_deg(rays)
        for i in range(flux.shape[0]):
            rows.append(dict(
                split=split_name,
                azimuth_deg=float(azim[i]),
                elevation_deg=float(elev[i]),
                centroid_mrad=float(ev["errs_centroid_mrad"][i]),
                direction_mrad=float(ev["errs_direction_mrad"][i]),
            ))

    import pandas as pd
    df = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "ad39_error_vs_elevation.csv", index=False)

    # East (sunrise) -> South (solar noon) -> West (sunset): plot azimuth on an
    # axis that runs 45 -> 315 so the sun's daily arc reads left to right.
    df = df.sort_values("azimuth_deg").reset_index(drop=True)
    markers = {"train": "o", "val": "^", "test": "s"}

    fig, axes = plt.subplots(2, 1, figsize=(11, 9), sharex=True)

    # Panel 1 -- sky position (sun path), color = direction error.
    ax = axes[0]
    sc = None
    for split_name in ("train", "val", "test"):
        d = df[df["split"] == split_name]
        sc = ax.scatter(d["azimuth_deg"], d["elevation_deg"], c=d["direction_mrad"],
                         cmap="RdYlGn_r", vmin=0, vmax=df["direction_mrad"].quantile(0.95),
                         marker=markers[split_name], s=70, edgecolors="black", linewidths=0.4,
                         label=f"{split_name} (n={len(d)})")
    cbar = fig.colorbar(sc, ax=ax, pad=0.01)
    cbar.set_label("Direction error [mrad]")
    ax.set_ylim(0, 68)
    for az, lbl in ((90, "E (sunrise)"), (180, "S (solar noon)"), (270, "W (sunset)")):
        ax.axvline(az, color="gray", lw=0.8, ls=":", zorder=0)
        ax.text(az, 66, lbl, ha="center", va="top", fontsize=8, color="gray")
    ax.set(ylabel="Sun elevation [deg]",
           title="AD39 — sun path, marker color = direction error (post Stage 2)")
    ax.legend(fontsize=8, loc="lower center", ncol=3)
    ax.grid(alpha=0.25)

    # Panel 2 -- error vs azimuth, both metrics, sorted east to west.
    ax2 = axes[1]
    for split_name in ("train", "val", "test"):
        d = df[df["split"] == split_name]
        ax2.scatter(d["azimuth_deg"], d["direction_mrad"], marker=markers[split_name],
                    s=45, color="steelblue", edgecolors="black", linewidths=0.3,
                    label=f"direction, {split_name}" if split_name == "train" else None)
        ax2.scatter(d["azimuth_deg"], d["centroid_mrad"], marker=markers[split_name],
                    s=45, color="firebrick", edgecolors="black", linewidths=0.3, alpha=0.6,
                    label=f"centroid, {split_name}" if split_name == "train" else None)
    for az, lbl in ((90, "E"), (180, "S"), (270, "W")):
        ax2.axvline(az, color="gray", lw=0.8, ls=":", zorder=0)
    ax2.set(xlabel="Sun azimuth [deg]  (90=E sunrise, 180=S noon, 270=W sunset)",
            ylabel="Error [mrad]",
            title="AD39 — error vs sun azimuth, sorted sunrise to sunset")
    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="steelblue", markersize=8, label="direction error"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="firebrick", markersize=8, label="centroid error"),
        plt.Line2D([0], [0], marker="o", color="gray", markerfacecolor="none", markersize=8, label="train"),
        plt.Line2D([0], [0], marker="^", color="gray", markerfacecolor="none", markersize=8, label="val"),
        plt.Line2D([0], [0], marker="s", color="gray", markerfacecolor="none", markersize=8, label="test"),
    ]
    ax2.legend(handles=handles, fontsize=8, loc="upper left", ncol=2)
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "error_vs_elevation.png", dpi=150)
    print(f"Saved: {OUT_DIR / 'error_vs_elevation.png'}")

    r_dir_el = df["elevation_deg"].corr(df["direction_mrad"])
    r_dir_az = df["azimuth_deg"].corr(df["direction_mrad"])
    print(f"Pearson r (elevation vs direction_mrad): {r_dir_el:.3f}")
    print(f"Pearson r (azimuth   vs direction_mrad): {r_dir_az:.3f}")
    print(df.groupby("split")[["azimuth_deg", "elevation_deg", "direction_mrad", "centroid_mrad"]].median())

    morning = df[df["azimuth_deg"] < 180]
    afternoon = df[df["azimuth_deg"] >= 180]
    print(f"\nMorning (az<180, n={len(morning)}): direction median={morning['direction_mrad'].median():.2f} "
          f"mean={morning['direction_mrad'].mean():.2f} mrad")
    print(f"Afternoon (az>=180, n={len(afternoon)}): direction median={afternoon['direction_mrad'].median():.2f} "
          f"mean={afternoon['direction_mrad'].mean():.2f} mrad")


if __name__ == "__main__":
    main()
