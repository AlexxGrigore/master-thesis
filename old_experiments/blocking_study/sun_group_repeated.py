"""Run ten balanced matched draws of the frozen shared-sun experiment.

Reuses the validated single-draw workers in isolated output directories. Keeps
one global pool of at most three rendering workers. Saves each photo and draw,
then evaluates the prespecified increase-in-error endpoint with date clusters.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE = ROOT / "new_outputs/realdata_controls/sun_group_expanded"
OUT = ROOT / "new_outputs/realdata_controls/sun_group_overnight_10_draws"
N_DRAWS = 10
CONDITIONS = ("none", "quarter", "half", "all_feasible")
BOUNDS = {"rotation": .005, "translation": .05, "actuator_angle": .005,
          "actuator_stroke": 0., "actuator_offset": .005, "base_position": .1}
SHAPES = {"rotation": 4, "translation": 9, "actuator_angle": 2,
          "actuator_stroke": 2, "actuator_offset": 2, "base_position": 3}
CODE_FILES = ("sun_group_repeated.py", "sun_group_pilot.py",
              "sun_group_feasibility.py", "sun_group_expanded.py", "gain_score.py")


def write_json(path: Path, data: object) -> None:
    """Save a checkpoint by atomic replacement."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def now() -> str:
    """Return a timezone-aware timestamp for machine-readable status."""
    return datetime.now(timezone.utc).isoformat()


def draw_root(draw: int) -> Path:
    """Return an isolated output directory for a draw."""
    return OUT / f"draw_{draw:02d}"


def code_hashes() -> dict:
    """Record hashes of the scientific entry points used by the run."""
    return {name: hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in CODE_FILES}


def prepare() -> dict:
    """Freeze geometry membership, balanced widths and per-draw perturbations."""
    groups = json.loads((SOURCE/"experiment_groups.json").read_text())
    selection = json.loads((SOURCE/"selection_summary.json").read_text())
    assert len(groups) == 10 and sum(len(g["photos"]) for g in groups) == 126
    heliostats = selection["selected_heliostats"]
    assert len(heliostats) == 38
    rng = np.random.default_rng(20261108)
    columns, rows = rng.permutation(10), rng.permutation(10)
    widths = np.linspace(2., 4., 10)
    schedule = [[float(widths[(int(columns[g])+int(rows[d])) % 10]) for g in range(10)] for d in range(10)]
    assert all(len(set(row)) == 10 for row in schedule)
    assert all(len({schedule[d][g] for d in range(10)}) == 10 for g in range(10))
    membership_hash = hashlib.sha256((SOURCE/"experiment_groups.json").read_bytes()).hexdigest()
    manifest = dict(draws=10,groups=10,observations_per_draw=126,heliostats=heliostats,
                    schedule_mrad=schedule,geometry_sha256=membership_hash,
                    bounds=BOUNDS,seed=42,primary_condition="quarter",
                    primary_endpoint="(shared blocked MAE - shared clean MAE) - (individual blocked MAE - individual clean MAE)",
                    max_render_workers=3,surface_points_per_facet=[100,100],rays_per_point=10,averaged_seeds=4)
    path = OUT/"manifest.json"
    if path.exists():
        assert json.loads(path.read_text()) == manifest, "Cannot mix an altered protocol into an existing run"
    else:
        write_json(path, manifest)
        write_json(OUT/"code_at_launch.json", code_hashes())
        (OUT/"code_snapshot").mkdir(exist_ok=True)
        for name in CODE_FILES:
            shutil.copy2(HERE/name,OUT/"code_snapshot"/name)
    for d in range(10):
        root = draw_root(d)
        for folder in ("feasibility/images", "sun_fits", "perturbations", "logs"):
            (root/folder).mkdir(parents=True, exist_ok=True)
        assigned = copy.deepcopy(groups)
        for i,g in enumerate(assigned):
            g["true_sun_mrad"] = schedule[d][i]
        target = root/"experiment_groups.json"
        if target.exists():
            assert json.loads(target.read_text()) == assigned
        else:
            write_json(target,assigned)
        write_json(root/"selection_summary.json",selection)
        for h in heliostats:
            seed = int.from_bytes(hashlib.sha256(h.encode()).digest()[:4],"little")
            generator = np.random.default_rng(np.random.SeedSequence([42,d+1,seed]))
            perturbation = {key:generator.uniform(-BOUNDS[key],BOUNDS[key],size).tolist() for key,size in SHAPES.items()}
            target = root/"perturbations"/f"{h}.json"
            if target.exists():
                assert json.loads(target.read_text()) == perturbation
            else:
                write_json(target,perturbation)
    return manifest


def environment(hid: str, draw: int | None) -> dict:
    """Configure a worker without changing any old experiment's default seeds."""
    env = {k:v for k,v in os.environ.items() if not k.startswith("SUN_GROUP_")}
    env.update(BLOCKMIX_HID=hid,BLOCKMIX_TAG=f"{hid.lower()}_real",BLOCKMIX_SCREEN="1",
               MPLCONFIGDIR="/private/tmp/thesis-mpl",PYTHONUNBUFFERED="1")
    if draw is not None:
        env.update(SUN_GROUP_SEED_NAMESPACE=f"draw_{draw:02d}|",
                   SUN_GROUP_FIT_SEED=str(920000+draw*1000),
                   SUN_GROUP_ORDER_NAMESPACE=f"42|draw_{draw:02d}")
    return env


def work(root: Path, hid: str) -> None:
    """Generate and fit one heliostat using the validated single-draw code."""
    import sun_group_feasibility as feasibility
    import sun_group_expanded as expanded
    feasibility.OUT=root
    feasibility.CHECK=root/"feasibility"
    expanded.OUT=root
    expanded.FIT=root/"sun_fits"
    feasibility.worker(hid)
    expanded.worker(hid)


def smoke() -> None:
    """Reproduce two existing matched pairs before starting independent draws."""
    root = OUT/"smoke_reproduction"
    hid = "AA23"
    groups = json.loads((SOURCE/"experiment_groups.json").read_text())
    selected=[]
    for group in groups:
        p=[p for p in group["photos"] if p["heliostat"]==hid]
        if p:
            copied=copy.deepcopy(group);copied["photos"]=p;selected.append(copied)
    assert sum(len(g["photos"]) for g in selected)==2
    for folder in ("feasibility/images","sun_fits","perturbations"):
        (root/folder).mkdir(parents=True,exist_ok=True)
    write_json(root/"experiment_groups.json",selected)
    shutil.copy2(SOURCE/"perturbations"/f"{hid}.json",root/"perturbations"/f"{hid}.json")
    with (root/"worker.log").open("a") as log:
        subprocess.run([sys.executable,__file__,"work",str(root),hid],env=environment(hid,None),
                       stdout=log,stderr=subprocess.STDOUT,check=True)
    old={r["id"]:r for r in json.loads((SOURCE/"sun_fits"/f"{hid}.json").read_text())}
    new=json.loads((root/"sun_fits"/f"{hid}.json").read_text())
    old_feas={r["id"]:r for r in json.loads((SOURCE/"feasibility"/f"{hid}.json").read_text())}
    new_feas=json.loads((root/"feasibility"/f"{hid}.json").read_text())
    differences=[]
    for r in new:
        assert r["status"]=="ok"
        for kind in ("clean","blocked"):
            delta=abs(r["independent"][kind]["width_mrad"]-old[r["id"]]["independent"][kind]["width_mrad"])
            assert delta<1e-4,(r["id"],kind,delta)
            differences.append(delta)
    for r in new_feas:
        assert abs(r["max_blocked_pct"]-old_feas[r["id"]]["max_blocked_pct"])<1e-5
        stem=f'g{r["group"]}_{hid}_{r["id"]}.npz'
        previous=np.load(SOURCE/"feasibility/images"/stem)
        reproduced=np.load(root/"feasibility/images"/stem)
        for kind in ("clean","blocked"):
            assert np.max(np.abs(previous[kind]-reproduced[kind]))<=1/255+1e-12
    write_json(OUT/"smoke_validation.json",dict(state="passed",photo_pairs=2,
               max_width_difference_mrad=max(differences),timestamp=now()))


def launch(draw: int, hid: str) -> str:
    """Run one resumable task inside the single bounded render pool."""
    assert code_hashes()==json.loads((OUT/"code_at_launch.json").read_text()), "Scientific source changed during the frozen run"
    root=draw_root(draw)
    with (root/"logs"/f"{hid}.log").open("a") as log:
        subprocess.run([sys.executable,__file__,"work",str(root),hid],env=environment(hid,draw),
                       stdout=log,stderr=subprocess.STDOUT,check=True)
    return hid


def draw_report(draw: int) -> dict:
    """Summarize and verify every shared fit against its analytic optimum."""
    import sun_group_expanded as expanded
    root=draw_root(draw)
    expanded.OUT=root;expanded.FIT=root/"sun_fits"
    os.environ["SUN_GROUP_ORDER_NAMESPACE"]=f"42|draw_{draw:02d}"
    stats=expanded.report()
    fits=json.loads((root/"fits.json").read_text())
    assert len(fits)==40
    for row in fits:
        if row["status"]!="ok":continue
        obs=row["observations"]
        assert len(obs)==row["photos"]
        a=np.array([x["curve"]["slope"] for x in obs]);b=np.array([x["curve"]["intercept"] for x in obs]);y=np.array([x["curve"]["observed_variance"] for x in obs])
        q=np.sum(a*(y-b)/y**2)/np.sum(a*a/y**2)
        exact=float(np.sqrt(np.clip(q,1,25)))
        assert abs(exact-row["shared"]["width_mrad"])<1e-5
    write_json(root/"validation.json",dict(analytic_shared_fits="passed",**stats))
    return stats


def aggregate(require_complete: bool=False) -> None:
    """Analyze paired error increases, clustering uncertainty by acquisition date."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    manifest=json.loads((OUT/"manifest.json").read_text())
    template=json.loads((SOURCE/"experiment_groups.json").read_text())
    by_group={g["group"]:g for g in template}
    allrows=[];completed=[]
    for d in range(10):
        path=draw_root(d)/"fits.json"
        if not path.exists():continue
        rows=json.loads(path.read_text())
        for r in rows:r["draw"]=d
        allrows.extend(rows);completed.append(d)
    write_json(OUT/"all_group_conditions.json",allrows)
    if not completed:return
    clean={(r["draw"],r["group"]):r for r in allrows if r["condition"]=="none" and r["status"]=="ok"}
    effects=[]
    for r in allrows:
        if r["condition"]=="none" or r["status"]!="ok" or (r["draw"],r["group"]) not in clean:continue
        c=clean[(r["draw"],r["group"])]
        individual=r["independent_mae"]-c["independent_mae"]
        shared=r["shared_absolute_error"]-c["shared_absolute_error"]
        effects.append(dict(draw=r["draw"],group=r["group"],condition=r["condition"],
                            date=by_group[r["group"]]["start_local"][:10],
                            individual_increase=individual,shared_increase=shared,
                            effect=shared-individual,achieved=r["achieved_blocked"],target=r["target_blocked"],photos=r["photos"]))
    write_json(OUT/"paired_effects.json",effects)
    primary=[r for r in effects if r["condition"]=="quarter"]
    group_effects=[]
    for g in range(1,11):
        rows=[r for r in primary if r["group"]==g]
        if len(rows)==len(completed):
            group_effects.append(dict(group=g,date=rows[0]["date"],effect=float(np.mean([r["effect"] for r in rows])),draws=len(rows)))
    complete=len(completed)==10 and len(group_effects)==10 and len(primary)==100
    ci=None;point=None
    if group_effects:
        values=np.array([r["effect"] for r in group_effects]);dates=sorted({r["date"] for r in group_effects})
        index=np.array([dates.index(r["date"]) for r in group_effects])
        rng=np.random.default_rng(20261108)
        counts=rng.multinomial(len(dates),np.full(len(dates),1/len(dates)),size=20000)
        weights=counts[:,index];boot=(weights@values)/weights.sum(axis=1)
        ci=[float(x) for x in np.quantile(boot,[.025,.975])];point=float(values.mean())
    conclusion="Run incomplete: no confirmatory conclusion."
    if complete and ci:
        if ci[1]<0:conclusion="The prespecified primary endpoint supports reduced blocking sensitivity under the tested synthetic model and acquisition templates."
        elif ci[0]>0:conclusion="The prespecified primary endpoint favors independent fitting under the tested synthetic model and acquisition templates."
        else:conclusion="Improved blocking robustness is not established by the prespecified primary endpoint: its interval includes zero."
    summary=dict(completed_draws=completed,complete=complete,primary_condition="quarter",primary_mean_effect_mrad=point,
                 acquisition_date_cluster_ci95_mrad=ci,group_effects=group_effects,conclusion=conclusion)
    write_json(OUT/"summary.json",summary)
    lines=["# Ten matched draws: shared versus per-photo sun estimation","",
           f"Completed draws: {len(completed)}/10. Ten geometry groups, 126 observations per draw, 38 heliostats. Ten balanced widths from 2 to 4 mrad; each geometry group receives each width once over ten draws.",
           "Independent generation perturbations and ray seeds per draw; matched clean/blocked seeds within each photo pair. Four-seed means, 100x100 points per facet and ten rays per point. Original three-point variance estimator and 1-5 mrad fit bounds for both methods. No reconstruction training.",
           "Primary endpoint: (shared blocked error - shared clean error) minus (independent blocked error - independent clean error), at the approximately 25%-affected target. Negative favors sharing. Conditions are capped by actual blocking feasibility; zero-blocking photos remain in every group.",
           "First average repeated draws within each group. The interval resamples acquisition dates (nine dates for ten groups), not individual photos or synthetic draws. This reflects limited acquisition-template diversity and does not establish real-data sunshape accuracy.","",
           f"**{conclusion}**","",
           f"Primary mean paired effect: {point:.6f} mrad." if point is not None else "No valid primary estimate yet.",
           f"Date-clustered 95% interval: [{ci[0]:.6f}, {ci[1]:.6f}] mrad." if ci else "No interval yet.","",
           "| Condition | Group-draw cases | Mean per-photo error | Mean shared error | Mean achieved affected fraction |",
           "|---|---:|---:|---:|---:|"]
    for condition in CONDITIONS:
        rr=[r for r in allrows if r["condition"]==condition and r["status"]=="ok"]
        if rr:
            lines.append(f"| {condition} | {len(rr)} | {np.mean([r['independent_mae'] for r in rr]):.6f} | {np.mean([r['shared_absolute_error'] for r in rr]):.6f} | {100*np.mean([r['achieved_blocked']/r['photos'] for r in rr]):.1f}% |")
    draws=[float(np.mean([r["effect"] for r in primary if r["draw"]==d])) for d in completed if any(r["draw"]==d for r in primary)]
    lines += ["",f"Between-draw SD of the conditional primary mean: {float(np.std(draws,ddof=1)):.6f} mrad." if len(draws)>1 else "Between-draw variability pending.",
              "The Monte Carlo spread is separate from acquisition-date uncertainty. Repeating the same templates does not create new independent field sessions.","",
              "| Geometry group | Acquisition date | Mean paired primary effect | Draws |","|---|---|---:|---:|"]
    for r in group_effects:lines.append(f"| {r['group']} | {r['date']} | {r['effect']:+.6f} | {r['draws']} |")
    qualified=[r for r in primary if r["achieved"]>=r["target"]]
    lines += ["",f"Target-attaining sensitivity subset: {len(qualified)}/{len(primary)} cases; mean effect {np.mean([r['effect'] for r in qualified]):.6f} mrad." if qualified else "No target-attaining cases.",
              "This subset is descriptive and does not replace the inclusive primary endpoint. Half and all-feasible conditions are secondary. Current camera artifacts, real atmosphere changes within a group, and untested neighbour poses remain outside the synthetic model."]
    (OUT/"RESULTS.md").write_text("\n".join(lines)+"\n")
    if group_effects:
        fig,ax=plt.subplots(figsize=(9,4.5))
        ax.axhline(0,color="#777",ls="--")
        ax.bar([r["group"] for r in group_effects],[r["effect"] for r in group_effects],color=["#00A6D6" if r["effect"]<0 else "#C8102E" for r in group_effects])
        ax.set_xticks(range(1,11));ax.set_xlabel("Acquisition group");ax.set_ylabel("Shared minus per-photo error increase (mrad)")
        ax.set_title(f"Prespecified blocking-robustness endpoint: {len(completed)}/10 draws\nNegative favors shared fitting; repeated draws averaged within group")
        ax.spines[["top","right"]].set_visible(False);fig.tight_layout();fig.savefig(OUT/"primary_group_effects.png",dpi=170);plt.close(fig)
    if require_complete:assert complete,"Missing draw/group results; confirmatory conclusion withheld"


def run() -> None:
    """Execute ten draws with photo-level checkpoints and a single worker pool."""
    manifest=prepare();status=OUT/"run_status.json";started=time.monotonic()
    write_json(status,dict(state="validating",draws=10,completed_draws=[],pid=os.getpid(),started=now()))
    try:
        if not (OUT/"smoke_validation.json").exists():smoke()
        completed=[];failed=[]
        for d in range(10):
            checkpoint=draw_root(d)/"run_status.json"
            if checkpoint.exists() and json.loads(checkpoint.read_text()).get("state")=="complete":
                completed.append(d);continue
            write_json(status,dict(state="running",draws=10,current_draw=d,completed_draws=completed,
                       failed_draws=failed,pid=os.getpid(),updated=now(),max_workers=3))
            draw_start=time.monotonic();failures=[]
            with ThreadPoolExecutor(max_workers=3) as pool:
                tasks={pool.submit(launch,d,h):h for h in manifest["heliostats"]}
                for task in as_completed(tasks):
                    try:print(f"draw {d}: {task.result()} complete",flush=True)
                    except Exception as exc:failures.append(dict(heliostat=tasks[task],error=str(exc)))
            try:
                stats=draw_report(d)
                state="complete" if not failures and stats["photo_fit_failures"]==0 else "complete_with_failures"
            except Exception as exc:
                stats=dict(report_error=str(exc));state="failed"
            write_json(checkpoint,dict(state=state,wall_minutes=(time.monotonic()-draw_start)/60,worker_failures=failures,**stats))
            if state=="complete":completed.append(d)
            else:failed.append(d)
            aggregate()
            print(f"draw {d}: {state}; successful draws {len(completed)}/10",flush=True)
        aggregate(require_complete=not failed)
        write_json(status,dict(state="complete" if not failed else "complete_with_failures",completed_draws=completed,
                   failed_draws=failed,wall_minutes=(time.monotonic()-started)/60,finished=now(),pid=os.getpid()))
    except Exception as exc:
        write_json(status,dict(state="failed",error=str(exc),updated=now(),pid=os.getpid()))
        raise


if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="work":work(Path(sys.argv[2]),sys.argv[3])
    elif len(sys.argv)>1 and sys.argv[1]=="report":aggregate()
    elif len(sys.argv)>1 and sys.argv[1]=="prepare":prepare()
    elif len(sys.argv)>1 and sys.argv[1]=="smoke":prepare();smoke()
    else:run()
