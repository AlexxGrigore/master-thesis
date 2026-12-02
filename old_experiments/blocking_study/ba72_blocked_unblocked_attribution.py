"""Quantify how a blocked BA72 flux image relates to its unblocked counterpart.

Question: is blocked_flux(pixel) well-approximated by
unblocked_flux(pixel) * visibility_mask(pixel) (a pure multiplicative/
subtractive mask, consistent with blocking as ray interception), or does it
also redistribute/blur mass elsewhere? And does the "eats one side, centroid
moves the other way" premise (Wortberg's contour-loss argument) hold on
BA72's REAL deflectometry surface, or invert as project memory documents?

Reuses the exact same loading/tracing machinery as blocked_vs_unblocked_grid.py
(load_context, identify_blockers, manually_rotated_surfaces, trace_capture),
just adds numeric attribution instead of only the visual grid.
"""
from __future__ import annotations

import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
_src = _here.parents[1]
_sh = _src / "one_heliostat_demo" / "single_heliostat"
for _p in (str(_src), str(_sh), str(_here)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from artist.util import set_logger_config  # noqa: E402

from mirror_shadow_map import trace_capture  # noqa: E402
from validate_blocking_flux import (  # noqa: E402
    configure,
    identify_blockers,
    load_context,
    load_train_sun_positions,
    manually_rotated_surfaces,
    rotation_about_axis,
)

HELIOSTAT_ID = "BA72"
SUN_SAMPLE = "0011"


def centroid_of(img: np.ndarray):
    h, w = img.shape
    ys, xs = np.mgrid[0:h, 0:w]
    m = img.sum()
    if m <= 0:
        return None, None
    return float((img * ys).sum() / m), float((img * xs).sum() / m)


def main() -> None:
    set_logger_config()
    import logging
    logging.getLogger().setLevel(logging.WARNING)

    configure(HELIOSTAT_ID, out_name=HELIOSTAT_ID)
    from validate_blocking_flux import PLOT_DIR

    out_dir = PLOT_DIR.parent / "attribution"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cpu")
    scenario, hg, hel_idx, target_index, aim_center, hel_dist_m = load_context(
        device, surface_points_per_facet=100, rays_per_surface_point=10,
    )
    samples = load_train_sun_positions()
    sun_record = next(s for s in samples if s["sample_id"] == SUN_SAMPLE)
    sun = torch.tensor(sun_record["incident_ray_direction"] + [0.0], dtype=torch.float, device=device)
    d3 = sun[:3].detach().cpu()

    blocker_rows = identify_blockers(scenario, hg, hel_idx, sun, target_index, aim_center, device)
    print("blockers:", [str(hg.names[i]) for i in blocker_rows])

    sun_h = -d3[:2]
    n_vertical = torch.tensor([sun_h[0], sun_h[1], 0.0]) / torch.norm(sun_h)
    n_horizontal = torch.tensor([0.0, 0.0, 1.0])
    up = torch.tensor([0.0, 0.0, 1.0])
    x_w = torch.linalg.cross(up, n_vertical)
    x_w = x_w / x_w.norm()
    r_vertical = torch.stack([x_w, up, n_vertical], dim=1)
    tilt_axis = torch.linalg.cross(n_vertical, n_horizontal)
    tilt_axis = tilt_axis / tilt_axis.norm()

    def render(tilt: float):
        rotation = rotation_about_axis(tilt_axis, float(tilt) * np.pi / 2.0) @ r_vertical
        surfaces = torch.stack(
            [manually_rotated_surfaces(hg, row, rotation) for row in blocker_rows], dim=0
        )
        flux, frac, per_point = trace_capture(
            scenario, hg, hel_idx, sun, target_index, aim_center, surfaces, device
        )
        return flux.numpy(), float(frac)

    blocked, frac_blocked = render(0.0)
    unblocked, frac_unblocked = render(1.0)
    print(f"blocked_fraction: blocked={frac_blocked*100:.2f}%  unblocked={frac_unblocked*100:.2f}%")
    print(f"total flux: blocked={blocked.sum():.0f}  unblocked={unblocked.sum():.0f}  "
          f"ratio={blocked.sum()/unblocked.sum():.3f}")

    cy_b, cx_b = centroid_of(blocked)
    cy_u, cx_u = centroid_of(unblocked)
    print(f"centroid (row=u,col=e) blocked=({cy_b:.2f},{cx_b:.2f})  unblocked=({cy_u:.2f},{cx_u:.2f})")
    print(f"centroid shift (blocked - unblocked): d_u={cy_b-cy_u:+.3f} px  d_e={cx_b-cx_u:+.3f} px  "
          f"({'UP' if cy_b < cy_u else 'DOWN'} in image row terms, row 0 = top)")

    diff = blocked - unblocked
    eps = unblocked.max() * 0.02
    mask_present = unblocked > eps
    ratio = np.full_like(unblocked, np.nan)
    ratio[mask_present] = blocked[mask_present] / unblocked[mask_present]

    # "Unaffected" region: pixels where the multiplicative mask is close to 1
    # (ratio > 0.9) -- test whether flux there is essentially untouched.
    unaffected = mask_present & (ratio > 0.9)
    affected = mask_present & (ratio <= 0.9)
    if unaffected.sum() > 5:
        resid = (blocked[unaffected] - unblocked[unaffected])
        rel_resid = resid / unblocked[unaffected]
        print(f"\nUnaffected region (ratio>0.9, n={unaffected.sum()} px): "
              f"mean relative residual={rel_resid.mean()*100:.2f}%  std={rel_resid.std()*100:.2f}%")
    print(f"Affected region (ratio<=0.9): n={affected.sum()} px, "
          f"{affected.sum()/mask_present.sum()*100:.1f}% of the lit spot")
    frac_removed_in_affected = 1.0 - blocked[affected].sum() / unblocked[affected].sum() if affected.sum() else float("nan")
    print(f"Fraction of mass removed WITHIN the affected region: {frac_removed_in_affected*100:.1f}%")

    corr = np.corrcoef(blocked[mask_present], unblocked[mask_present])[0, 1]
    print(f"\nPearson corr(blocked, unblocked) over the lit spot: {corr:.4f}")

    # ---------------------------------------------------------------- #
    # Figure                                                              #
    # ---------------------------------------------------------------- #
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.5))
    vmax = max(blocked.max(), unblocked.max())

    im0 = axes[0, 0].imshow(unblocked, cmap="inferno", vmin=0, vmax=vmax)
    axes[0, 0].set_title(f"Unblocked\ntotal={unblocked.sum():.0f}")
    fig.colorbar(im0, ax=axes[0, 0], fraction=0.046)

    im1 = axes[0, 1].imshow(blocked, cmap="inferno", vmin=0, vmax=vmax)
    axes[0, 1].set_title(f"Blocked ({frac_blocked*100:.1f}% rays)\ntotal={blocked.sum():.0f}")
    fig.colorbar(im1, ax=axes[0, 1], fraction=0.046)

    dmax = np.abs(diff).max()
    im2 = axes[0, 2].imshow(diff, cmap="RdBu_r", vmin=-dmax, vmax=dmax)
    axes[0, 2].set_title("Difference (blocked - unblocked)\nblue = mass removed here")
    fig.colorbar(im2, ax=axes[0, 2], fraction=0.046)

    im3 = axes[1, 0].imshow(ratio, cmap="RdYlGn", vmin=0, vmax=1.2)
    axes[1, 0].set_title("Ratio blocked/unblocked\n(1.0 = untouched, multiplicative-mask test)")
    fig.colorbar(im3, ax=axes[1, 0], fraction=0.046)

    axes[1, 1].imshow(unaffected.astype(float) - affected.astype(float), cmap="RdYlGn", vmin=-1, vmax=1)
    axes[1, 1].set_title(f"Unaffected (green, ratio>0.9) vs\naffected (red): {affected.sum()/mask_present.sum()*100:.0f}% of spot affected")

    for name, img, cy, cx, c in [("unblocked", unblocked, cy_u, cx_u, "cyan"), ("blocked", blocked, cy_b, cx_b, "lime")]:
        axes[1, 2].imshow(img if name == "unblocked" else np.zeros_like(img), cmap="gray", alpha=0.0)
    axes[1, 2].imshow(unblocked, cmap="inferno", vmin=0, vmax=vmax, alpha=0.6)
    axes[1, 2].scatter([cx_u], [cy_u], c="cyan", marker="x", s=150, linewidths=3, label="unblocked centroid")
    axes[1, 2].scatter([cx_b], [cy_b], c="lime", marker="+", s=200, linewidths=3, label="blocked centroid")
    axes[1, 2].set_title(f"Centroid shift: d_row={cy_b-cy_u:+.2f}px, d_col={cx_b-cx_u:+.2f}px\n(row 0 = TOP of image)")
    axes[1, 2].legend(fontsize=9)

    fig.suptitle(
        f"{HELIOSTAT_ID} (real deflectometry surface), sun sample {SUN_SAMPLE}: "
        f"attributing blocked flux to unblocked flux\n"
        f"corr(blocked,unblocked) over lit spot = {corr:.3f}, "
        f"{affected.sum()/mask_present.sum()*100:.0f}% of spot pixels visibly affected",
        fontsize=12,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = out_dir / f"{HELIOSTAT_ID}_blocked_unblocked_attribution.png"
    fig.savefig(out, dpi=150)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
