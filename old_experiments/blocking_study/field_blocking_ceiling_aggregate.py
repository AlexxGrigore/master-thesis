"""Aggregate per-heliostat blocking-ceiling sweeps (`field_blocking_ceiling_sweep.py`)
across every heliostat that has one, into two field-wide plots.

  1. Summary scatter -- one point per heliostat: how much it CAN be blocked
     (max realistic blocked %) vs. the resulting centroid shift (max realistic,
     mrad), colored by heliostat-to-tower distance. Answers "which heliostats
     are actually at risk", and whether risk tracks distance or geometry
     (crowding).
  2. Azimuth band plot -- pools every heliostat's per-sample records into
     azimuth bins and plots the median + IQR of centroid shift across the
     whole field, realistic vs. theoretical. Tests whether BE25's own
     non-monotonic pattern (shift LOWEST near solar noon despite blocked %
     being highest there, worst near sunrise/sunset) is a field-wide property
     or BE25-specific.

Usage
-----
    python field_blocking_ceiling_aggregate.py
"""

from __future__ import annotations

import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
_ROOT = _here.parents[2]
CEILING_DIR = _ROOT / "outputs" / "new_mapping_function" / "blocking_ceiling"
OUT_DIR = CEILING_DIR / "_field_aggregate"


def load_all() -> list[dict]:
    results = []
    for d in sorted(CEILING_DIR.iterdir()):
        if not d.is_dir() or d.name.startswith("_"):
            continue
        f = d / "blocking_ceiling.json"
        if not f.exists():
            continue
        data = json.loads(f.read_text())
        if not data.get("records") or data.get("summary") is None:
            print(f"  skip {d.name}: {data.get('skipped_reason', 'no records')}")
            continue
        results.append(data)
    return results


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_data = load_all()
    print(f"Loaded {len(all_data)} heliostats with a completed blocking-ceiling sweep")

    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})

    # ---------------------------------------------------------------- plot 1: realistic-ceiling bar chart
    hids = [d["heliostat_id"] for d in all_data]
    hel_dist = np.array([d["hel_dist_m"] for d in all_data])
    real_frac_max = np.array([d["summary"]["realistic_max_blocked_frac"] for d in all_data]) * 100.0
    real_shift_max = np.array([d["summary"]["realistic_max_shift_mrad"] for d in all_data])
    theo_frac_max = np.array([d["summary"]["theoretical_max_blocked_frac"] for d in all_data]) * 100.0
    theo_shift_max = np.array([d["summary"]["theoretical_max_shift_mrad"] for d in all_data])

    def _ranked_area_plot(values, hids_in, title, ylabel, mean_fmt, out_path,
                           up_fractions=None):
        """Sorted-descending 'rank curve' instead of a per-item bar chart.

        With 300+ heliostats, individual bars/x-labels collide into noise.
        Plotting against RANK (not heliostat identity) and filling the area
        underneath reads as a clean distribution shape.
        """
        order_ = np.argsort(-values)
        hids_s = [hids_in[i] for i in order_]
        vals_s = values[order_]
        x = np.arange(len(vals_s))
        mean_v = float(values.mean())

        fig, ax = plt.subplots(figsize=(11, 6.2))
        if up_fractions is not None:
            frac_up_s = up_fractions[order_]
            down_part = vals_s * (1.0 - frac_up_s)
            up_part = vals_s * frac_up_s
            ax.fill_between(x, 0, down_part, step="mid", color=c_down, zorder=3, lw=0)
            ax.fill_between(x, down_part, down_part + up_part, step="mid", color=c_up, zorder=3, lw=0)
            from matplotlib.patches import Patch
            extra_handles = [Patch(facecolor=c_down, label="% of samples: centroid shifts DOWN"),
                              Patch(facecolor=c_up, label="% of samples: centroid shifts UP")]
        else:
            ax.fill_between(x, 0, vals_s, step="mid", color="#4c72b0", zorder=3, lw=0)
            extra_handles = []

        ax.axhline(mean_v, color="#c44e52", lw=1.6, ls="--", zorder=4,
                   label=f"field average: {mean_fmt.format(mean_v)}")

        ax.set_xlim(-2, len(x) + 1)
        ax.set_ylim(0, vals_s.max() * 1.08)
        ax.set_xlabel(f"heliostats, ranked by this metric ({len(x)} total)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=12)
        ax.legend(handles=[ax.get_lines()[-1]] + extra_handles, fontsize=9, loc="upper right", framealpha=0.9)
        ax.grid(alpha=0.25, axis="y")
        fig.tight_layout()
        fig.savefig(out_path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        print(f"Wrote {out_path}")

    _ranked_area_plot(
        real_frac_max, hids,
        title=f"How bad can blocking get, field-wide?\n"
              f"({len(all_data)} heliostats, real deflectometry, own geometric neighbours)",
        ylabel="max blocked rays [%]\n(realistic ceiling)",
        mean_fmt="{:.1f}%",
        out_path=OUT_DIR / "field_blocking_ceiling_summary.png",
    )

    # ---------------------------------------------------------------- plot 1b/1c: average centroid-shift bar charts
    # Two SEPARATE plots, each sorted by its own unit -- mrad (angular, distance-
    # independent) and cm (physical, at each heliostat's own target distance:
    # shift_m = shift_mrad * 1e-3 * hel_dist_m). They rank heliostats differently
    # (a close heliostat can have a large angular shift but a small physical one,
    # and vice versa), so a shared axis/ordering would misrepresent one of them.
    real_shift_mean_mrad = np.array([d["summary"]["realistic_mean_shift_mrad"] for d in all_data])
    real_shift_mean_cm = real_shift_mean_mrad * 1e-3 * hel_dist * 100.0
    # Per-heliostat fraction of samples where blocking pushes the centroid UP vs
    # DOWN -- not just the sign of the mean, since BA72-like heliostats flip
    # direction depending on blocking severity/sun position (see
    # project_blocking_direction_nonmonotonic.md). Each bar is split into two
    # stacked segments sized by that fraction, so a heliostat that is
    # consistently one direction reads as (near-)solid, and one that flips
    # sample to sample reads as visibly mixed.
    frac_up = np.array([
        float(np.mean([r["realistic_up_mrad"] >= 0.0 for r in d["records"]]))
        for d in all_data
    ])
    c_up, c_down = "#55a868", "#dd8452"

    for values, unit, fmt, fname in (
        (real_shift_mean_mrad, "mrad", "{:.3f} mrad", "field_blocking_ceiling_mean_shift_mrad.png"),
        (real_shift_mean_cm, "cm", "{:.2f} cm", "field_blocking_ceiling_mean_shift_cm.png"),
    ):
        unit_note = "at own target distance" if unit == "cm" else "angular, distance-independent"
        _ranked_area_plot(
            values, hids,
            title=f"How much does blocking move the centroid, field-wide?\n"
                  f"({len(all_data)} heliostats, real deflectometry, own geometric neighbours)",
            ylabel=f"mean centroid shift [{unit}]\n(realistic, {unit_note})",
            mean_fmt=fmt,
            out_path=OUT_DIR / fname,
            up_fractions=frac_up,
        )

    # ---------------------------------------------------------------- plot 2: azimuth band plot
    az_all, real_shift_all, theo_shift_all, real_frac_all = [], [], [], []
    for d in all_data:
        for r in d["records"]:
            az_all.append(r["sun_azimuth_deg"])
            real_shift_all.append(r["realistic_shift_mrad"])
            theo_shift_all.append(r["theoretical_shift_mrad"])
            real_frac_all.append(r["realistic_blocked_frac"] * 100.0)
    az_all = np.array(az_all)
    real_shift_all = np.array(real_shift_all)
    theo_shift_all = np.array(theo_shift_all)
    real_frac_all = np.array(real_frac_all)

    n_bins = 14
    edges = np.linspace(az_all.min(), az_all.max(), n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])

    def _binned_stats(values):
        med, q25, q75, n = [], [], [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = (az_all >= lo) & (az_all < hi)
            v = values[sel]
            if v.size == 0:
                med.append(np.nan); q25.append(np.nan); q75.append(np.nan); n.append(0)
            else:
                med.append(np.median(v)); q25.append(np.percentile(v, 25)); q75.append(np.percentile(v, 75))
                n.append(v.size)
        return np.array(med), np.array(q25), np.array(q75), np.array(n)

    real_med, real_q25, real_q75, n_per_bin = _binned_stats(real_shift_all)
    theo_med, theo_q25, theo_q75, _ = _binned_stats(theo_shift_all)
    frac_med, _, _, _ = _binned_stats(real_frac_all)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 9), sharex=True,
                                    gridspec_kw={"height_ratios": [1, 1.3]})
    ax1.plot(centers, frac_med, "-o", ms=4, color="#4c72b0")
    ax1.set_ylabel("median blocked rays [%]\n(realistic)")
    ax1.set_title(f"Field-wide blocking ceiling vs. sun azimuth ({len(all_data)} heliostats, "
                  f"{len(az_all)} pooled samples)")
    ax1.grid(alpha=0.25)

    c_real, c_theo = "#4c72b0", "#c44e52"
    ax2.fill_between(centers, real_q25, real_q75, color=c_real, alpha=0.22, zorder=2)
    ax2.plot(centers, real_med, "-o", ms=4.5, color=c_real, zorder=4, label="realistic (median, IQR band)")
    ax2.fill_between(centers, theo_q25, theo_q75, color=c_theo, alpha=0.18, zorder=1)
    ax2.plot(centers, theo_med, "-o", ms=4.5, color=c_theo, zorder=3, label="theoretical (median, IQR band)")
    ax2.set_xlabel("sun azimuth (east -> west)")
    ax2.set_ylabel("centroid shift [mrad]")
    ax2.legend(fontsize=9, loc="upper left", framealpha=0.9)
    ax2.grid(alpha=0.25)
    for c, n in zip(centers, n_per_bin):
        ax2.annotate(str(n), (c, 0), textcoords="offset points", xytext=(0, -14), fontsize=6.5,
                     color="0.5", ha="center")
    ax2.annotate("sample count per azimuth bin shown below axis", xy=(0.01, -0.16), xycoords="axes fraction",
                 fontsize=8, color="0.5")
    fig.tight_layout()
    p2 = OUT_DIR / "field_blocking_ceiling_azimuth_band.png"
    fig.savefig(p2, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {p2}")

    (OUT_DIR / "field_blocking_ceiling_aggregate.json").write_text(json.dumps({
        "n_heliostats": len(all_data), "heliostat_ids": hids,
        "realistic_max_shift_field_median_mrad": float(np.median(real_shift_max)),
        "realistic_max_shift_field_max_mrad": float(np.max(real_shift_max)),
        "worst_heliostat": hids[int(np.argmax(real_shift_max))],
    }, indent=2))
    print(f"Field median of per-heliostat max realistic shift: {np.median(real_shift_max):.4f} mrad")
    print(f"Worst heliostat: {hids[int(np.argmax(real_shift_max))]} "
          f"({real_shift_max.max():.4f} mrad)")


if __name__ == "__main__":
    main()
