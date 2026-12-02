"""Closer to simulated unblocked or to simulated blocked? The limit and the checks on real photos.

Limit: 99th percentile of the score on the 343 simulated unblocked BA72 photos of draws 1-7, as in the paper.
Borrowed shadows: real photos of heliostats that cannot be blocked have no blocking poses, so their score is 0 by
construction. To test them anyway, each photo gets the spot changes BA72's poses cause at the nearest sun position,
applied to its own real mismatch in the prediction's axes. Any flag is then a false alarm caused by the mismatch alone.

Output: new_outputs/realdata_controls/core_edge/gain/ (RESULTS.md, gain_detection.png).
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats as st  # noqa: E402

import injected_real_check as ic  # noqa: E402

GAIN = ic.RAW.parent / "gain"
NEAR = ("AA49", "AE32", "AO32")
FAR = ("BA28", "BE35", "BE25")


def from_triu(t: list[float]) -> np.ndarray:
    return np.array([t[0], t[2], np.sqrt(2) * t[1]])


def borrowed_gain(m: np.ndarray, sd: np.ndarray, shifts: list[np.ndarray]) -> float:
    def perp(v: np.ndarray) -> np.ndarray:
        return v - (v @ sd) * sd

    d0 = perp(m) @ perp(m)
    return max((d0 - perp(m - b) @ perp(m - b) for b in shifts), default=0.0)


def real_axes(p: dict) -> tuple[np.ndarray, np.ndarray]:
    x, y = p["x"], p["y"]

    def mat(img: np.ndarray) -> np.ndarray:
        c = ic.moments(img, x, y)[1]
        return np.array([[c[0], c[2] / np.sqrt(2)], [c[2] / np.sqrt(2), c[1]]])

    P = mat(p["pred"])
    V = np.linalg.eigh(P)[1][:, ::-1]
    scale = np.linalg.norm(P)
    tr = lambda M: (V.T @ M @ V / scale)[np.triu_indices(2)].tolist()  # noqa: E731
    sd = from_triu(tr(mat(p["hi"]) - mat(p["lo"])))
    return from_triu(tr(mat(p["gt"]) - P)), sd / np.linalg.norm(sd)


def main() -> None:
    gain = lambda rows: np.array([x["gain"] for x in rows])  # noqa: E731
    load = lambda h, v: json.loads((GAIN / f"{h}_{v}.json").read_text())  # noqa: E731
    limit_rows = [x for d in range(1, 8) for x in json.loads((GAIN / f"limit_draw{d}.json").read_text())]
    lim = float(np.quantile(gain(limit_rows), 0.99))
    log = json.loads((ic.BASE / "real_injected" / "injected.json").read_text())
    bl = np.array([x["blocked"] for x in log])
    pct = np.array([x["true_pct"] for x in log])
    clean, p50, inj = load("BA72", "clean"), load("BA72", "p50"), load("BA72", "real_injected")
    ba72 = load("BA72", "real_photos")
    base = [x for x in ba72 if x["split"] == "train"][:49]

    # the borrowed poses: BA72's blocking poses at each simulated clean photo, nearest sun
    photos = ic.load_group("BA72", "clean", "train", None)
    sun_b = ic.sun_directions("ba72_hr", "BA72", "clean", "base", photos)
    pose_shifts = [[from_triu(q["shift_axes"]) for q in x["poses"] if q["gain"] is not None] for x in clean]

    # check: the borrowed formula on BA72's own real photos gives the score computed by the renderer
    chk = np.array([borrowed_gain(from_triu(x["mismatch_axes"]),
                                  (lambda v: v / np.linalg.norm(v))(from_triu(x["sun_axes"])),
                                  [from_triu(q["shift_axes"]) for q in x["poses"] if q["gain"] is not None])
                    for x in base])
    check = float(np.abs(chk - gain(base)).max())

    borrowed: dict[str, np.ndarray] = {}
    for h in (*NEAR, *FAR):
        c = json.loads((ic.ROOT / "new_outputs" / "realdata_controls" / f"{h}.json").read_text())
        ps = []
        for f in ("train", "test", "val"):
            keep = np.array([x["max_possible_pct"] < 4 for x in c if ic.FOLDER[x["split"]] == f]) if h in FAR else None
            ps += ic.load_group(h, "real_photos", f, keep)
        sun = ic.sun_directions(f"{h.lower()}_real", h, "real_photos", h, ps)
        v = []
        for p, s in zip(ps, sun):
            m, sd = real_axes(p)
            v.append(borrowed_gain(m, sd, pose_shifts[int(np.argmax(sun_b @ s))]))
        borrowed[h] = np.array(v)

    far_own = np.concatenate([gain(load(h, "real_photos")) for h in FAR])
    near_b = np.concatenate([borrowed[h] for h in NEAR])
    far_b = np.concatenate([borrowed[h] for h in FAR])
    lanes = [("simulated unblocked", gain(limit_rows), "#00A6D6"),
             ("simulated blocked", gain(p50)[bl], "#C8102E"),
             ("real far, own neighbours", far_own, "#E8A317"),
             ("real unblockable, borrowed shadows", near_b, "#B9791A"),
             ("real BA72 with a shadow", gain(inj)[bl], "#3F2A8C"),
             ("real BA72", gain(ba72), "#7A4FBF")]
    auc = lambda a, b: float(st.mannwhitneyu(a, b).statistic / (len(a) * len(b)))  # noqa: E731
    real_lim = float(np.quantile(near_b, 0.99))
    L = ["# Closer to simulated unblocked or to simulated blocked?", "",
         f"score = distance^2 to the unblocked spot - smallest distance^2 to a blocked spot (covariance, sun direction removed). "
         f"Limit {lim:.2e} = 99th percentile of {len(limit_rows)} simulated unblocked photos, draws 1-7. Check of the borrowed "
         f"formula on BA72's own photos: largest difference {check:.1e}.", "",
         "| photos | n | median | over the limit | over a limit from real unblockable photos |", "|---|---|---|---|---|"]
    for n, v, _ in lanes:
        L.append(f"| {n} | {len(v)} | {np.median(v):+.5f} | {100 * (v > lim).mean():.0f} % | {100 * (v > real_lim).mean():.0f} % |")
    L.append(f"| real far, borrowed shadows | {len(far_b)} | {np.median(far_b):+.5f} | {100 * (far_b > lim).mean():.0f} % | {100 * (far_b > real_lim).mean():.0f} % |")
    a, b = gain(inj), gain(base)
    L += ["", f"Limit from real unblockable photos (99th percentile, borrowed shadows): {real_lim:.5f}.", "",
          "| separation | AUC |", "|---|---|",
          f"| simulated blocked vs unblocked | {auc(gain(p50)[bl], gain(limit_rows)):.2f} |",
          f"| simulated blocked vs real unblockable, borrowed | {auc(gain(p50)[bl], near_b):.2f} |",
          f"| real shadow vs real no shadow, same set | {auc(a[bl], a[~bl]):.2f} |",
          f"| real shadow vs same photos without it | {auc(a[bl], b[bl]):.2f} |",
          f"| real shadow vs real unblockable, borrowed | {auc(a[bl], near_b):.2f} |",
          f"| real shadow vs real far, own neighbours | {auc(a[bl], far_own):.2f} |",
          "", "Real unblockable per heliostat, borrowed: " + ", ".join(f"{h} {np.median(borrowed[h]):.5f}" for h in (*NEAR, *FAR)),
          f"Share of shadowed photos above the same photo without it: {100 * (a[bl] > b[bl]).mean():.0f} %. "
          f"Blocked share vs score on shadowed photos: Spearman {st.spearmanr(pct[bl], a[bl])[0]:+.2f}."]
    (GAIN / "RESULTS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))

    fig, axes = plt.subplots(len(lanes), 1, figsize=(10, 6.2), sharex=True)
    thr = 1e-5
    edges = np.r_[-np.logspace(np.log10(3e-3), np.log10(thr), 8), np.linspace(-thr, thr, 5)[1:-1], np.logspace(np.log10(thr), np.log10(0.1), 28)]
    for ax, (n, v, color) in zip(axes, lanes):
        ax.hist(np.clip(v, edges[0], edges[-1]), bins=edges, color=color)
        ax.set_xscale("symlog", linthresh=thr)
        ax.axvline(lim, color="#52514e", ls=(0, (4, 3)), lw=1.3)
        ax.axvspan(lim, edges[-1], color="#C8102E", alpha=0.05, lw=0)
        ax.set_yticks([])
        ax.set_ylabel(n, rotation=0, ha="right", va="center")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.text(1.01, 0.5, f"{100 * (v > lim).mean():.0f} % flagged", transform=ax.transAxes, va="center")
    axes[0].text(lim, 1.05, "limit", transform=axes[0].get_xaxis_transform(), ha="center", color="#52514e")
    axes[-1].set_xlim(edges[0], edges[-1])
    axes[-1].set_xlabel("score: closer to simulated unblocked (left) or simulated blocked (right)")
    fig.tight_layout()
    fig.savefig(GAIN / "gain_detection.png", dpi=170)


if __name__ == "__main__":
    main()
