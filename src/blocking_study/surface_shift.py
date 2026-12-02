"""How far does the measured mirror surface move the flux centroid, compared with the ideal surface?

For every calibration photo (all benchmark splits) of a heliostat: nominal kinematics, the photo's
sun direction, aim = its measured focal spot, blocking OFF. Rendered once with the deflectometry
surface (``scenarios/neighbourhoods/<hid>/scenario.h5``) and once with the ideal surface
(``scenarios/surface_effect/<hid>/scenario_ideal.h5``, built here from the same PAINT properties,
so kinematics and canting are identical). Same sun width (the photo's simulated window width,
``data.sun_windows.lookup``), same seed, 100 x 100 surface points per facet, 80 rays.

Centroid = ``get_center_of_mass`` + ``bitmap_coordinates_to_target_coordinates`` (no flip).
Shift = deflectometry centroid - ideal centroid, in mrad = metres / slant range x 1000.
Monte Carlo noise: the deflectometry surface rendered a second time with another seed
(every ``NOISE_EVERY``-th photo).

Usage (from ``src``)::

    python -m blocking_study.surface_shift build AY55 BA72      # ideal scenarios
    python -m blocking_study.surface_shift run --set paper30
    python -m blocking_study.surface_shift report

Outputs ``new_outputs/surface_shift/<set>/``: ``<hid>.json``, ``surface_shift.png``, ``RESULTS.md``.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

import numpy as np

SRC = pathlib.Path(__file__).resolve().parents[1]
REPO = SRC.parent
sys.path.insert(0, str(SRC))

PAPER30 = ("BG56 BG60 AP37 BC60 BE59 BA73 AY72 BA72 AP61 AY57 AY55 BD34 AY68 BG65 BE29 BB72 "
           "BB71 AP35 BC61 AP33 AP60 AY60 BC62 AY56 BC32 BA70 BA71 BA62 BA63 AZ47").split()
DLR38 = sorted(p.stem for p in (REPO / "new_outputs" / "realdata_centroid_shift").glob("*.json"))
SETS = {"paper30": PAPER30, "dlr38": DLR38}
IDEAL_ROOT = REPO / "scenarios" / "surface_effect"
OUT = REPO / "new_outputs" / "surface_shift"
SURFACE_POINTS, RAYS, SEED, SEED_NOISE = 100, 80, 910000, 920000
CLIP_FLUX = 0.01  # deflectometry and ideal flux on the plate differ by more than 1 % = spot cut by the plate edge
YMAX = 0.6  # figure y limit [mrad]; photos above it are drawn at the top edge with a count
MAX_MISS_M = 0.5  # centroid farther than this from the aim = beam (partly) off the plate: skip


def build(hids: list[str]) -> None:
    """Ideal-surface scenario of the studied heliostat alone (same PAINT properties and tower file
    as ``build_neighbourhood_scenario``; blocking is off here, so no neighbours are needed)."""
    import torch

    import config as paths
    from artist.io import paint_scenario_parser
    from artist.scenario.h5_scenario_generator import H5ScenarioGenerator
    from artist.util import constants as cd
    from artist.util.config import LightSourceConfig, LightSourceListConfig
    dev = torch.device("cpu")
    hdir = paths.PAINT_DIR / "heliostats"
    for hid in hids:
        out = IDEAL_ROOT / hid / "scenario_ideal.h5"
        if out.exists():
            continue
        t0 = time.monotonic()
        out.parent.mkdir(parents=True, exist_ok=True)
        plant, planar, cyl = paint_scenario_parser.extract_paint_tower_measurements(
            tower_measurements_path=hdir / "WRI1030197-tower-measurements.json", device=dev)
        hels, proto = paint_scenario_parser.extract_paint_heliostats_ideal_surface(
            paths=[(hid, hdir / hid / "Properties" / f"{hid}-heliostat-properties.json")],
            power_plant_position=plant.power_plant_position,
            number_of_nurbs_control_points=torch.tensor([20, 20]), device=dev)
        light = LightSourceListConfig(light_source_list=[LightSourceConfig(
            light_source_key="sun_1", light_source_type=cd.sun_key, number_of_rays=10,
            distribution_type=cd.light_source_distribution_is_normal, mean=0.0, covariance=4.3681e-06)])
        H5ScenarioGenerator(file_path=out, power_plant_config=plant, target_area_list_planar_config=planar,
                            target_area_list_cylindrical_config=cyl, light_source_list_config=light,
                            prototype_config=proto, heliostat_list_config=hels).generate_scenario()
        print(f"{hid}: ideal scenario in {time.monotonic() - t0:.0f} s", flush=True)


def _world(hid: str, path: str):
    import torch

    import blocking_study.world as W
    old = W.paths.NEIGHBOURHOOD_SCENARIO_TEMPLATE
    W.paths.NEIGHBOURHOOD_SCENARIO_TEMPLATE = path
    try:
        return W.PhotoWorld(hid, torch.device("cpu"), surface_points=SURFACE_POINTS, rays=RAYS)
    finally:
        W.paths.NEIGHBOURHOOD_SCENARIO_TEMPLATE = old


def _same_kinematics(a: pathlib.Path, b: pathlib.Path, hid: str) -> None:
    """Both scenarios must carry identical kinematics and canting for the studied heliostat."""
    import h5py
    with h5py.File(a) as fa, h5py.File(b) as fb:
        ga, gb = fa["heliostats"][hid], fb["heliostats"][hid]
        bad = []

        def visit(name, obj):
            if isinstance(obj, h5py.Dataset) and ("kinematics" in name or "canting" in name
                                                  or "translation_vector" in name or "position" in name):
                x, y = obj[()], gb[name][()]
                same = (np.allclose(x, y) if np.issubdtype(np.asarray(x).dtype, np.number)
                        else np.array_equal(x, y))
                if not same:
                    bad.append(name)
        ga.visititems(visit)
    if bad:
        raise RuntimeError(f"{hid}: kinematics differ between surfaces: {bad}")


def _edge(f: np.ndarray, px: int = 3) -> float:
    """Share of the bitmap's flux in its outer ``px`` pixels (spot touching the plate edge)."""
    inner = f[px:-px, px:-px].sum()
    return float(1.0 - inner / f.sum())


def run(hid: str, out_dir: pathlib.Path, noise_every: int) -> None:
    import logging

    import torch

    from data.sun_windows import lookup
    logging.disable(logging.INFO)
    torch.set_num_threads(int(os.environ.get("SS_THREADS", "3")))
    out_path = out_dir / f"{hid}.json"
    if out_path.exists():
        print(f"{hid}: done already", flush=True)
        return
    defl = REPO / "scenarios" / "neighbourhoods" / hid / "scenario.h5"
    ideal = IDEAL_ROOT / hid / "scenario_ideal.h5"
    import h5py
    with h5py.File(defl) as fh:  # measured surface: control points leave the facet plane (ideal: z = 0)
        z = max(float(np.abs(fh[f"heliostats/{hid}/surface/facets/{f}/control_points"][..., 2]).max())
                for f in fh[f"heliostats/{hid}/surface/facets"])
    if z < 1e-4:
        raise RuntimeError(f"{hid}: {defl} has no measured surface (control points flat)")
    note = f"deflectometry (max control-point height {z * 1000:.1f} mm) vs ideal (flat canted facets)"
    _same_kinematics(defl, ideal, hid)
    t0 = time.monotonic()
    wd, wi = _world(hid, str(defl)), _world(hid, str(ideal))
    table = lookup(hid)
    split_k, count = [], {}
    for s in wd.split_of:
        split_k.append((s, count.get(s, 0)))
        count[s] = count.get(s, 0) + 1
    rows, skipped = [], []
    for i in range(wd.n_photos):
        sun = table[split_k[i]]["sim_sun_mrad"]
        wd.set_sun(sun), wi.set_sun(sun)
        aim = wd.spots[i:i + 1].view(1, 4)
        a3 = aim.view(-1)[:3].numpy()
        slant = float(np.linalg.norm(a3 - wd.hel_pos.numpy()))
        fd, _, cd, _ = wd.render(i, aim=aim, seed=SEED)
        fi, _, ci, _ = wi.render(i, aim=aim, seed=SEED)
        cd, ci = cd[:3].numpy(), ci[:3].numpy()
        miss = max(np.linalg.norm(cd - a3), np.linalg.norm(ci - a3))
        if fd.sum() <= 0 or fi.sum() <= 0 or miss > MAX_MISS_M:
            skipped.append(dict(i=i, split=split_k[i][0], miss_m=float(miss)))
            continue
        d = (cd - ci) / slant * 1e3
        row = dict(i=i, split=split_k[i][0], k=split_k[i][1], sun_mrad=sun, slant_m=slant,
                   sun_dir=wd.rays[i, :3].tolist(), shift_mrad=float(np.linalg.norm(d)),
                   east_mrad=float(d[0]), north_mrad=float(d[1]), up_mrad=float(d[2]),
                   miss_ideal_m=float(np.linalg.norm(ci - a3)),
                   flux_ratio=float(fd.sum() / fi.sum()), edge_defl=_edge(fd), edge_ideal=_edge(fi))
        if i % noise_every == 0:
            cn = wd.render(i, aim=aim, seed=SEED_NOISE)[2][:3].numpy()
            row["noise_mrad"] = float(np.linalg.norm(cn - cd) / slant * 1e3)
        rows.append(row)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(hid=hid, surfaces=note, seconds=time.monotonic() - t0, rows=rows,
                                   skipped=skipped)))
    tmp.replace(out_path)
    med = np.median([r["shift_mrad"] for r in rows]) if rows else float("nan")
    print(f"{hid}: {len(rows)} photos, {len(skipped)} skipped, median {med:.3f} mrad, "
          f"{time.monotonic() - t0:.0f} s", flush=True)


def _clipped(r: dict) -> bool:
    return abs(r["flux_ratio"] - 1.0) > CLIP_FLUX


def _stats(rows: list[dict]) -> dict:
    v = np.array([[r["east_mrad"], r["up_mrad"]] for r in rows])
    s = np.linalg.norm(v, axis=1)
    m = v.mean(0)
    res = np.linalg.norm(v - m, axis=1)
    return dict(n=len(rows), median=float(np.median(s)), p95=float(np.percentile(s, 95)), max=float(s.max()),
                mean_east=float(m[0]), mean_up=float(m[1]), mean_norm=float(np.linalg.norm(m)),
                std_vec=float(np.sqrt(((v - m) ** 2).sum(1).mean())),
                std_east=float(v[:, 0].std()), std_up=float(v[:, 1].std()),
                resid_median=float(np.median(res)), resid_p95=float(np.percentile(res, 95)))


def report(set_name: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = OUT / set_name
    data = {h: json.loads((out_dir / f"{h}.json").read_text()) for h in SETS[set_name]
            if (out_dir / f"{h}.json").exists()}
    st = {h: _stats(d["rows"]) for h, d in data.items()}
    allrows = [r for d in data.values() for r in d["rows"]]
    field = _stats(allrows)
    noise = np.array([r["noise_mrad"] for r in allrows if "noise_mrad" in r])
    resid_all = np.concatenate([np.linalg.norm(np.array([[r["east_mrad"], r["up_mrad"]] for r in d["rows"]])
                                               - [st[h]["mean_east"], st[h]["mean_up"]], axis=1)
                                for h, d in data.items()])
    order = sorted(st, key=lambda h: st[h]["median"])
    uncut = {h: [r for r in d["rows"] if not _clipped(r)] for h, d in data.items()}
    uncut = {h: u for h, u in uncut.items() if len(u) >= 5}
    resid_uncut = np.concatenate([np.linalg.norm(np.array([[r["east_mrad"], r["up_mrad"]] for r in u])
                                                 - np.array([[r["east_mrad"], r["up_mrad"]] for r in u]).mean(0),
                                                 axis=1) for u in uncut.values()])

    fig, ax = plt.subplots(figsize=(max(9, 0.36 * len(order) + 2), 4.8))
    rng = np.random.default_rng(0)
    for j, h in enumerate(order):
        s = np.array([r["shift_mrad"] for r in data[h]["rows"]])
        cl = np.array([_clipped(r) for r in data[h]["rows"]])
        x = j + rng.uniform(-0.25, 0.25, len(s))
        top = YMAX * 0.985
        ax.scatter(x[~cl], np.minimum(s[~cl], top), s=5, color="#2a6fdb", alpha=0.3, lw=0, zorder=1)
        ax.scatter(x[cl], np.minimum(s[cl], top), s=7, color="#d62728", alpha=0.6, lw=0, zorder=2)
        if (s > YMAX).any():
            ax.text(j, YMAX * 1.01, f"{(s > YMAX).sum()} up to\n{s.max():.1f}", ha="center", va="bottom",
                    fontsize=7, color="#d62728")
        ax.plot([j - 0.32, j + 0.32], [st[h]["median"]] * 2, color="black", lw=2, zorder=3)
        ax.scatter(j, st[h]["mean_norm"], marker="D", s=26, color="#e07b39", edgecolor="white", lw=0.8, zorder=4)
        ax.scatter(j, st[h]["resid_median"], marker="v", s=30, color="#2ca02c", edgecolor="white", lw=0.8,
                   zorder=4)
    ax.axhspan(0, float(np.percentile(noise, 95)), color="#bbbbbb", alpha=0.4, lw=0, zorder=0)
    ax.set_xticks(range(len(order)), order, rotation=90, fontsize=9)
    ax.set_xlim(-0.7, len(order) - 0.3)
    ax.set_ylim(0, YMAX)
    ax.set_ylabel("Centroid shift, measured vs ideal surface [mrad]")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.2)
    hd = [plt.Line2D([], [], ls="", marker="o", ms=5, color="#2a6fdb", alpha=0.6, label="One photo"),
          plt.Line2D([], [], ls="", marker="o", ms=5, color="#d62728", alpha=0.8,
                     label=f"One photo, plate cuts the spot (flux differs > {CLIP_FLUX:.0%})"),
          plt.Line2D([], [], color="black", lw=2, label="Median"),
          plt.Line2D([], [], ls="", marker="D", ms=6, color="#e07b39", label="Constant part (mean shift)"),
          plt.Line2D([], [], ls="", marker="v", ms=7, color="#2ca02c",
                     label="Varying part (median distance to the mean)"),
          plt.Rectangle((0, 0), 1, 1, color="#bbbbbb", alpha=0.4, label="Ray-sampling noise (95 %)")]
    ax.legend(handles=hd, loc="upper left", frameon=False, fontsize=9, bbox_to_anchor=(0, 0.97))
    fig.tight_layout()
    fig.savefig(out_dir / "surface_shift.png", dpi=180)
    fig.savefig(out_dir / "surface_shift.pdf")
    plt.close(fig)

    L = [f"# Measured vs ideal mirror surface: flux centroid shift ({set_name})", "",
         f"{len(data)} heliostats, {len(allrows)} calibration photos (all splits), blocking off. Each photo "
         "rendered with the deflectometry surface and with the ideal surface: nominal kinematics, the photo's "
         f"sun direction and simulated window sun width, aim = measured focal spot, {SURFACE_POINTS} x "
         f"{SURFACE_POINTS} surface points per facet, {RAYS} rays, same seed. Shift = centroid distance on the "
         "target / slant range. Constant part = length of the heliostat's mean shift vector (absorbable by the "
         "kinematic fit); varying part = distance of each photo's shift from that mean (not absorbable).", "",
         f"Skipped photos (beam partly off the plate): {sum(len(d['skipped']) for d in data.values())}.", "",
         "## Field", "",
         "| | median | 95th pct | max |", "|---|---|---|---|",
         f"| shift | {field['median']:.3f} | {field['p95']:.3f} | {field['max']:.3f} |",
         f"| varying part (per-heliostat mean removed) | {np.median(resid_all):.3f} | "
         f"{np.percentile(resid_all, 95):.3f} | {resid_all.max():.3f} |",
         f"| ray-sampling noise ({len(noise)} photos) | {np.median(noise):.4f} | {np.percentile(noise, 95):.4f} | "
         f"{noise.max():.4f} |", "",
         "Photos where the plate edge cuts one of the two spots (flux on the plate differs by more than "
         f"{CLIP_FLUX:.0%}): {sum(_clipped(r) for r in allrows)} of {len(allrows)}. Shift without them: median "
         f"{np.median([r['shift_mrad'] for r in allrows if not _clipped(r)]):.3f}, 95th pct "
         f"{np.percentile([r['shift_mrad'] for r in allrows if not _clipped(r)], 95):.3f}, max "
         f"{max(r['shift_mrad'] for r in allrows if not _clipped(r)):.3f}; with the cut: median "
         f"{np.median([r['shift_mrad'] for r in allrows if _clipped(r)] or [np.nan]):.3f}, max "
         f"{max([r['shift_mrad'] for r in allrows if _clipped(r)] or [np.nan]):.3f} mrad.", "",
         "Without the cut photos: constant part per heliostat median "
         f"{np.median([_stats(u)['mean_norm'] for u in uncut.values()]):.3f}, max "
         f"{max(_stats(u)['mean_norm'] for u in uncut.values()):.3f}; varying part (distance from the heliostat's "
         f"mean) median {np.median(resid_uncut):.3f}, 95th pct {np.percentile(resid_uncut, 95):.3f}, max "
         f"{resid_uncut.max():.3f} mrad. The cut is physical (the camera sees the same plate), so a calibration "
         "that renders the measured surface reproduces it and one with the ideal surface does not.", "",
         f"Constant part over heliostats: median {np.median([s['mean_norm'] for s in st.values()]):.3f}, max "
         f"{max(s['mean_norm'] for s in st.values()):.3f} mrad. Per-photo std of the shift vector within a "
         f"heliostat: median {np.median([s['std_vec'] for s in st.values()]):.3f}, max "
         f"{max(s['std_vec'] for s in st.values()):.3f} mrad.", "",
         "## Per heliostat (mrad, sorted by median)", "",
         "| heliostat | photos | median | 95th | max | mean east | mean up | constant | std vector | std east | "
         "std up | varying median | plate cuts spot |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for h in order:
        s = st[h]
        L.append(f"| {h} | {s['n']} | {s['median']:.3f} | {s['p95']:.3f} | {s['max']:.3f} | {s['mean_east']:+.3f} | "
                 f"{s['mean_up']:+.3f} | {s['mean_norm']:.3f} | {s['std_vec']:.3f} | {s['std_east']:.3f} | "
                 f"{s['std_up']:.3f} | {s['resid_median']:.3f} | {sum(_clipped(r) for r in data[h]['rows'])} |")
    (out_dir / "RESULTS.md").write_text("\n".join(L) + "\n")
    (out_dir / "summary.json").write_text(json.dumps(dict(field=field, per_heliostat=st,
                                                          noise_median=float(np.median(noise)),
                                                          noise_p95=float(np.percentile(noise, 95)),
                                                          varying_median=float(np.median(resid_all)),
                                                          varying_p95=float(np.percentile(resid_all, 95))),
                                                     indent=1))
    print("\n".join(L[:20]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "run", "report"])
    ap.add_argument("hids", nargs="*")
    ap.add_argument("--set", default="paper30", choices=list(SETS))
    ap.add_argument("--noise-every", type=int, default=1)
    a = ap.parse_args()
    hids = a.hids or SETS[a.set]
    if a.cmd == "build":
        build(hids)
    elif a.cmd == "run":
        for h in hids:
            run(h, OUT / a.set, a.noise_every)
    else:
        report(a.set)


if __name__ == "__main__":
    main()
