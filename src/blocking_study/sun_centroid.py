"""Does a wrong sun width move the flux centroid? Same photo rendered at several sun widths.

For every simulated train photo of the chosen heliostats (default: the 4 paper heliostats) the
photo is rendered with nominal kinematics, aimed at the measured focal spot, at its true sun
width (``truth/clean.json``) and at a grid of wrong widths (``WIDTHS``). All renders of one photo
share the ray seeds, so only the sun width differs. Done twice:

  unblocked  blocking off
  blocked    the photo's real blockers at the worst tilts of the simulated pool (``truth/worst.json``),
             only for photos where a neighbour can block >= 5 %

Shift = centroid(width) - centroid(true width), same blocking state, in mrad = metres / slant range.

Usage (from ``src``)::

    python -m blocking_study.sun_centroid run BA72
    python -m blocking_study.sun_centroid report

Outputs ``new_outputs/sun_centroid/``: ``<hid>.json``, ``sun_centroid.png``, ``RESULTS.md``.
"""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

from blocking_study.centroid_shift import MAX_MISS_M, MIN_POSSIBLE, PAPER, REF_MRAD, REPO, SCREEN, SIM_DATA

OUT = REPO / "new_outputs" / "sun_centroid"
WIDTHS = (1.5, 2.09, 2.5, 3.0, 4.0, 5.0)
SEEDS = 4
SEED0 = 910000


def _centroids(world, i, aim, sun, surf):
    world.set_sun(sun)
    cs, fl, pct = [], [], []
    for s in range(SEEDS):
        if surf is None:
            f, b, c, _ = world.render(i, aim=aim, seed=SEED0 + s)
        else:
            f, b, c, _ = world.render(i, aim=aim, seed=SEED0 + s, surfaces=surf)
        cs.append(c[:3].numpy())
        fl.append(float(f.sum()))
        pct.append(b)
    return np.mean(cs, 0), float(np.mean(fl)), float(np.mean(pct))


def run(hid: str) -> None:
    import logging

    import torch

    from blocking_study.world import PhotoWorld
    logging.disable(logging.INFO)
    torch.set_num_threads(int(os.environ.get("CS_THREADS", "3")))
    out_path = OUT / f"{hid}.json"
    if out_path.exists():
        print(f"{hid}: done already", flush=True)
        return
    plan = json.loads((SIM_DATA / hid / "plan.json").read_text())
    sun = {t["k"]: t["sun_mrad"] for t in json.loads((SIM_DATA / hid / "truth" / "clean.json").read_text())}
    worst = {t["k"]: t["tilts"] for t in json.loads((SIM_DATA / hid / "truth" / "worst.json").read_text())}
    screen = [p["max_pct"] for p in json.loads((SCREEN / f"{hid}.json").read_text())["per_photo"]
              if p["split"] == "train"]
    world = PhotoWorld(hid, torch.device("cpu"), surface_points=plan["surface_points"], rays=plan["rays"])
    real_rows = [world.hg.names.index(n) for n in plan["real_blockers"]]
    train = [i for i, s in enumerate(world.split_of) if s == "train"]
    rows, skipped, t0 = [], [], time.monotonic()
    for k, i in enumerate(train):
        if k not in sun:
            continue
        aim = world.spots[i:i + 1].view(1, 4)
        aim_xyz = aim.view(-1)[:3].cpu().numpy()
        slant = float(np.linalg.norm(aim_xyz - world.hel_pos.numpy()))
        states = [("unblocked", None)]
        rows_i = [r for r in real_rows if r in world.blockers(i)]
        wt = {world.hg.names.index(n): float(t) for n, t in worst.get(k, {}).items()}
        wt = {r: t for r, t in wt.items() if r in rows_i}
        if wt and k < len(screen) and screen[k] >= MIN_POSSIBLE:
            states.append(("blocked", world.neighbour_surfaces(i, wt, aim)))
        for state, surf in states:
            c_true, f_true, p_true = _centroids(world, i, aim, sun[k], surf)
            if f_true <= 0 or (state == "unblocked" and np.linalg.norm(c_true - aim_xyz) > MAX_MISS_M):
                skipped.append(dict(k=k, state=state, flux=f_true))
                continue
            for w in WIDTHS:
                c, f, p = _centroids(world, i, aim, w, surf)
                d = c - c_true
                rows.append(dict(k=k, state=state, sun_true=sun[k], sun=w, err_mrad=w - sun[k],
                                 blocked_true=p_true, blocked=p, slant_m=slant, flux=f, flux_true=f_true,
                                 shift_m=d.tolist(), shift_mrad=float(np.linalg.norm(d) / slant * 1e3),
                                 up_mrad=float(d[2] / slant * 1e3),
                                 horiz_mrad=float(np.hypot(d[0], d[1]) / slant * 1e3)))
        last = [r for r in rows if r["k"] == k]
        if last:
            print(f"{hid} k={k}: sun {sun[k]:.2f}, max shift "
                  + ", ".join(f"{s} {max(r['shift_mrad'] for r in last if r['state'] == s):.3f}"
                              for s in ("unblocked", "blocked") if any(r["state"] == s for r in last))
                  + " mrad", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(hid=hid, seconds=time.monotonic() - t0, rows=rows, skipped=skipped)))
    tmp.replace(out_path)
    print(f"{hid}: {len(rows)} rows, {len(skipped)} skipped in {time.monotonic() - t0:.0f} s", flush=True)


ERR_BINS = (-np.inf, -1.5, -0.5, 0.5, 1.5, np.inf)
ERR_NAMES = ("< -1.5", "-1.5 to -0.5", "-0.5 to 0.5", "0.5 to 1.5", "> 1.5")


def report() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = {p.stem: json.loads(p.read_text()) for p in sorted(OUT.glob("*.json")) if p.stem != "summary"}
    rows = [dict(r, hid=h) for h, d in data.items() for r in d["rows"]]
    cols = {"unblocked": "#0072B2", "blocked": "#D55E00"}
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    rng = np.random.default_rng(0)
    lines = ["# Does a wrong sun width move the flux centroid?", "",
             f"{len(data)} heliostats ({', '.join(data)}), simulated train photos, nominal kinematics. Each "
             f"photo rendered at its true sun width and at {', '.join(map(str, WIDTHS))} mrad with the same rays "
             "(4 seeds). Shift = centroid distance to the true-width centroid / slant range. Blocked = worst "
             "neighbour tilts, photos where >= 5 % can be blocked.", "",
             "| state | sun width error [mrad] | n | median shift [mrad] | 95th pct | max | median vertical |",
             "|---|---|---|---|---|---|---|"]
    summ = {}
    for state, off in (("unblocked", -0.18), ("blocked", 0.18)):
        rs = [r for r in rows if r["state"] == state and abs(r["err_mrad"]) > 0.05]
        if not rs:
            continue
        err = np.array([r["err_mrad"] for r in rs])
        sh = np.array([r["shift_mrad"] for r in rs])
        up = np.array([r["up_mrad"] for r in rs])
        b = np.digitize(err, ERR_BINS[1:-1])
        for ax, v in ((axes[0], sh), (axes[1], up)):
            ax.scatter(err + rng.uniform(-0.04, 0.04, len(err)), v, s=4, color=cols[state], alpha=0.25, lw=0)
            for j in range(len(ERR_NAMES)):
                g = v[b == j]
                if len(g):
                    x = float(np.median(err[b == j]))
                    ax.plot([x - 0.15, x + 0.15], [np.median(g)] * 2, color=cols[state], lw=3)
        summ[state] = {}
        for j, name in enumerate(ERR_NAMES):
            g, gu = sh[b == j], up[b == j]
            if not len(g):
                continue
            summ[state][name] = dict(n=int(len(g)), median=float(np.median(g)), p95=float(np.quantile(g, 0.95)),
                                     max=float(g.max()), up_median=float(np.median(gu)))
            lines.append(f"| {state} | {name} | {len(g)} | {np.median(g):.3f} | {np.quantile(g, 0.95):.3f} | "
                         f"{g.max():.3f} | {np.median(gu):+.3f} |")
        axes[0].scatter([], [], s=25, color=cols[state],
                        label=f"{state} ({len({(r['hid'], r['k']) for r in rs})} photos)")
    axes[0].axhline(REF_MRAD, color="#555555", ls="--", lw=1)
    axes[0].text(axes[0].get_xlim()[1], REF_MRAD, " calibration\n accuracy", fontsize=8, color="#555555",
                 va="center")
    axes[0].set_ylabel("Centroid shift vs true sun width [mrad]")
    axes[1].set_ylabel("Vertical shift [mrad] (+ = up)")
    axes[1].axhline(0, color="#999999", lw=0.8)
    for ax in axes:
        ax.axvline(0, color="#999999", lw=0.8)
        ax.set_xlabel("Sun width used - true sun width [mrad]")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0.0, 0.9))
    fig.text(0.01, 0.01, "One dot per photo and width, thick tick = median per error bin. Same rays in every "
             "render of a photo.", fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.03, 0.95, 1))
    fig.savefig(OUT / "sun_centroid.png", dpi=180)
    plt.close(fig)
    lines += ["", "![sun centroid](sun_centroid.png)", ""]
    (OUT / "RESULTS.md").write_text("\n".join(lines))
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        for h in sys.argv[2:] or PAPER:
            run(h)
    else:
        report()
