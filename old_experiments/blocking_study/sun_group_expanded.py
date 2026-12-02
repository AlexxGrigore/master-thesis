"""Fit known sun widths on ten actual acquisition-group geometries.

Reuse all feasibility renders, retain unblocked geometries, and compare the
original per-photo and shared variance estimator under nested blocking subsets.
No new reconstruction training or synthetic geometry selection.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import hashlib
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OUT=ROOT/'new_outputs/realdata_controls/sun_group_expanded'
FIT=OUT/'sun_fits'
CONDITIONS=('none','quarter','half','all_feasible')
POSITIVE_EPS=1e-8


def worker(hid: str) -> None:
    """Fit the saved clean and maximum-blocked observations for one heliostat."""
    import gain_score as gs
    import sun_group_pilot as pilot
    gs._imports();logging.disable(logging.INFO)
    rows=json.loads((OUT/'feasibility'/f'{hid}.json').read_text())
    dest=FIT/f'{hid}.json'
    results=json.loads(dest.read_text()) if dest.exists() else []
    done={x['id'] for x in results}
    if len(done)==len(rows):return
    model=gs.hd.renderer()
    for row in rows:
        if row['id'] in done:continue
        start=time.monotonic()
        result={k:row[k] for k in ('id','group','heliostat','true_sun_mrad','max_blocked_pct')}
        try:
            assert row['status']=='ok'
            data=np.load(OUT/'feasibility/images'/f'g{row["group"]}_{hid}_{row["id"]}.npz')
            cal=row['source_calibration']
            curves={};fits={};checked={}
            for kind in ('clean','blocked'):
                if kind=='blocked' and np.array_equal(data['blocked'],data['clean']):
                    curves[kind]=copy.deepcopy(curves['clean'])
                    fits[kind]=copy.deepcopy(fits['clean'])
                    checked[kind]=copy.deepcopy(checked['clean'])
                    continue
                c=pilot.variance_curve(model,cal,data[kind].astype(float),gs.bm)
                checked[kind]=pilot.estimate([c])
                c['diagnostic_mode']=c['mode']
                c['mode']='linear_squared_width'
                if c['slope']<=0:raise ValueError(f'{kind}: nonpositive original variance-response slope')
                curves[kind]=c
                fits[kind]=pilot.estimate([c])
            result.update(status='ok',curves=curves,independent=fits,independent_curve_checked=checked,
                          identical_pair=bool(np.array_equal(data['clean'],data['blocked'])))
        except Exception as exc:
            result.update(status='fit_error',error=str(exc))
        result['seconds']=time.monotonic()-start
        results.append(result);pilot.atomic_json(dest,results)
        print(hid,row['id'],result['status'],result.get('independent'),f"{result['seconds']:.1f}s",flush=True)


def affected_order(group, feasibility):
    """Choose a nested affected set independently of fitted sun widths."""
    eligible=[p for p in group['photos'] if feasibility[p['id']]['max_blocked_pct']>POSITIVE_EPS]
    namespace=os.environ.get('SUN_GROUP_ORDER_NAMESPACE','42')
    return sorted(eligible,key=lambda p:hashlib.sha256(f"{namespace}|{group['group']}|{p['id']}".encode()).hexdigest())


def report() -> dict:
    """Report primary fits, achieved contamination and a separate curve check."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import sun_group_pilot as pilot
    groups=json.loads((OUT/'experiment_groups.json').read_text())
    feasibility={r['id']:r for p in (OUT/'feasibility').glob('*.json') if p.name!='status.json' for r in json.loads(p.read_text())}
    records={r['id']:r for p in FIT.glob('*.json') for r in json.loads(p.read_text())}
    assert len(records)==126 and len(feasibility)==126
    summaries=[]
    for group in groups:
        ordered=affected_order(group,feasibility)
        for condition,target in zip(CONDITIONS,group['target_blocked_counts']):
            count=len(ordered) if condition=='all_feasible' else min(target,len(ordered))
            affected={p['id'] for p in ordered[:count]}
            row=dict(group=group['group'],condition=condition,target_blocked=target,
                     achieved_blocked=count,above_one_percent=sum(feasibility[i]['max_blocked_pct']>1 for i in affected),
                     photos=len(group['photos']),true_sun_mrad=group['true_sun_mrad'])
            selected=[];failed=[]
            for p in group['photos']:
                record=records[p['id']];kind='blocked' if p['id'] in affected else 'clean'
                if record['status']!='ok':failed.append(p['id']);continue
                selected.append(dict(id=p['id'],heliostat=p['heliostat'],kind=kind,
                                     curve=record['curves'][kind],width_mrad=record['independent'][kind]['width_mrad'],
                                     max_blocked_pct=record['max_blocked_pct']))
            if failed:
                row.update(status='incomplete_group',failed_ids=failed)
            else:
                fit=pilot.estimate([x['curve'] for x in selected]);truth=group['true_sun_mrad']
                sensitivity=[]
                for x in selected:
                    c=copy.deepcopy(x['curve']);c['mode']=c['diagnostic_mode'];sensitivity.append(c)
                    x['shared_relative_variance_residual']=float((pilot.prediction(x['curve'],fit['width_mrad'])-x['curve']['observed_variance'])/x['curve']['observed_variance'])
                row.update(status='ok',shared=fit,observations=selected,
                           independent_mae=float(np.mean([abs(x['width_mrad']-truth) for x in selected])),
                           shared_absolute_error=abs(fit['width_mrad']-truth),
                           curve_checked_shared=pilot.estimate(sensitivity))
            summaries.append(row)
    pilot.atomic_json(OUT/'fits.json',summaries)
    lines=['# Sun estimation: ten real acquisition-group geometries','',
           '126 actual observation geometries in ten <=30-minute groups from the existing 38-heliostat comparison set. Assign one known Gaussian width per group, evenly spaced from 2 to 4 mrad. Use measured deflectometry and seeded truth kinematic perturbations; fit with a separate nominal model and per-observation centroid refinement. No reconstruction training.',
           'Reuse the saved feasibility images: 100x100 surface points per facet, ten rays per point and four-seed averaging. Each clean/blocked pair shares truth parameters and seeds. Maximum blocking is over the existing seven common-neighbour tilts, not all physically possible poses.',
           'Retain all 126 photos. Fifty-five have zero found blocking; fifteen more have at most 1% blocking. Conditions target 0%, about 25%, about 50% and all feasible photos. Positive-blocking geometries are ordered by a fixed seed-42 hash of group and measurement ID, without using fit results. Subsets are nested; counts are capped by feasibility. Do not interpret all-feasible as all photos blocked.',
           'Both PRIMARY fits retain the current three-point full-image variance-versus-squared-width estimator (2.4, 3.4, 4.4 mrad), bounded at 1-5 mrad. Shared fits minimize mean squared relative variance residuals. Any interpolation sensitivity check is separate. No incomplete groups are silently fitted after dropping failed observations.','',
           '| Condition | Actually affected / 126 | >1% ray loss / 126 | Valid groups | Mean independent absolute error | Mean shared absolute error |',
           '|---|---:|---:|---:|---:|---:|']
    aggregate=[]
    for condition in CONDITIONS:
        rr=[r for r in summaries if r['condition']==condition];valid=[r for r in rr if r['status']=='ok']
        ma=float(np.mean([r['independent_mae'] for r in valid])) if valid else float('nan')
        ms=float(np.mean([r['shared_absolute_error'] for r in valid])) if valid else float('nan')
        aggregate.append(dict(condition=condition,groups=len(valid),individual_mae=ma,shared_mae=ms,
                              actually_affected=sum(r['achieved_blocked'] for r in rr),strong_affected=sum(r['above_one_percent'] for r in rr)))
        lines.append(f'| {condition} | {sum(r["achieved_blocked"] for r in rr)} | {sum(r["above_one_percent"] for r in rr)} | {len(valid)}/10 | {ma:.4f} mrad | {ms:.4f} mrad |')
    lines+=['','Errors are averaged equally over valid groups; within a group, the independent error is the mean over its observations. This is one synthetic realization, not ten independent repetitions with randomized geometry.',
            '', '| Group | Photos | Condition | Target affected | Achieved affected | >1% affected | True width | Shared estimate | Independent MAE | Shared error |',
            '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in summaries:
        suffix=f'{r["shared"]["width_mrad"]:.4f} | {r["independent_mae"]:.4f} | {r["shared_absolute_error"]:.4f}' if r['status']=='ok' else '- | - | -'
        lines.append(f'| {r["group"]} | {r["photos"]} | {r["condition"]} | {r["target_blocked"]} | {r["achieved_blocked"]} | {r["above_one_percent"]} | {r["true_sun_mrad"]:.3f} | '+suffix+' |')
    lines+=['','## Diagnostics and limitations','']
    failed=[r for r in records.values() if r['status']!='ok']
    bound=sum(f['at_bound'] for r in records.values() if r['status']=='ok' for f in r['independent'].values())
    lines+=[f'Per-photo fit failures: {len(failed)}. Independent fit results at a search bound (clean plus blocked, including identical pairs): {bound}.',
            'Real acquisition times supply realistic geometry templates, but group sun widths are assigned synthetic truths. Camera artifacts and real atmospheric variation within groups are not simulated. Some groups contain many repeats from one heliostat; these do not constitute additional independent heliostats.',
            'Photos with zero blocking remain part of every shared fit and may stabilize it. Compare results using the achieved contamination counts rather than treating the target labels as equal contamination across groups. The fixed affected ordering is a single realization, not a permutation robustness study.']
    for r in failed:lines.append(f'- {r["heliostat"]}, measurement {r["id"]}: {r["error"]}')
    lines+=['','## Separate curve sensitivity check','',
            '| Group | Condition | Original shared | Curve-checked shared |','|---|---|---:|---:|']
    for r in summaries:
        if r['status']=='ok':lines.append(f'| {r["group"]} | {r["condition"]} | {r["shared"]["width_mrad"]:.4f} | {r["curve_checked_shared"]["width_mrad"]:.4f} |')
    (OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    pilot.atomic_json(OUT/'aggregate.json',aggregate)
    fig,axes=plt.subplots(2,5,figsize=(20,9),sharex=False)
    for ax,group in zip(axes.ravel(),groups):
        rr=[r for r in summaries if r['group']==group['group']]
        ax.axhline(group['true_sun_mrad'],color='#777',ls='--',lw=1)
        values=[group['true_sun_mrad']]
        for j,r in enumerate(rr):
            if r['status']!='ok':continue
            for i,x in enumerate(r['observations']):
                offset=(i-(len(r['observations'])-1)/2)*.55/max(1,len(r['observations']))
                ax.scatter(j+offset,x['width_mrad'],color='#C8102E' if x['kind']=='blocked' else '#00A6D6',marker='x' if x['kind']=='blocked' else 'o',s=22,alpha=.65)
                values.append(x['width_mrad'])
            values.append(r['shared']['width_mrad'])
        if all(r['status']=='ok' for r in rr):ax.plot(range(4),[r['shared']['width_mrad'] for r in rr],color='#222',marker='D',lw=1.4)
        labels=[f'{r["achieved_blocked"]}/{r["photos"]}' for r in rr]
        ax.set_xticks(range(4),labels,fontsize=9)
        ax.set_xlabel('Actually affected photos')
        ax.set_title(f'Group {group["group"]}; true {group["true_sun_mrad"]:.2f} mrad',fontsize=11)
        lo=min(values);hi=max(values);mid=(hi+lo)/2;half=max(.12,(hi-lo)*.65);ax.set_ylim(mid-half,mid+half)
        ax.spines[['top','right']].set_visible(False)
    axes[0,0].set_ylabel('Estimated sun width (mrad)');axes[1,0].set_ylabel('Estimated sun width (mrad)')
    fig.suptitle('Ten acquisition-group templates: individual versus shared sun-width recovery\nBlue dots: clean; red crosses: maximum-blocked twins; black diamonds: shared; dashed: truth; separate vertical scales',fontsize=14)
    fig.tight_layout(rect=(0,0,1,.92));fig.savefig(OUT/'sun_width_recovery.png',dpi=170)
    fig2,ax=plt.subplots(figsize=(9,4.5))
    ax.plot(range(4),[a['individual_mae'] for a in aggregate],marker='o',label='Per-photo fit',color='#00A6D6')
    ax.plot(range(4),[a['shared_mae'] for a in aggregate],marker='D',label='Shared fit',color='#222')
    ax.set_xticks(range(4),[f'{a["actually_affected"]}/126 affected' for a in aggregate])
    ax.set_ylim(0,max(max(a['individual_mae'],a['shared_mae']) for a in aggregate)*1.15)
    ax.set_ylabel('Mean absolute sun-width error (mrad)');ax.set_title('Average recovery error across the ten groups\nAll geometries retained; contamination capped by actual blocking feasibility')
    ax.spines[['top','right']].set_visible(False);ax.legend();fig2.tight_layout();fig2.savefig(OUT/'sun_width_error.png',dpi=170)
    print('\n'.join(lines[:19]),flush=True)
    return dict(valid_photo_fits=126-len(failed),photo_fit_failures=len(failed),valid_groups=sum(r['status']=='ok' for r in summaries if r['condition']=='none'),bound_fits=bound)


def launch(hid):
    """Launch a resumable fitting worker for one heliostat."""
    env=dict(os.environ,BLOCKMIX_HID=hid,BLOCKMIX_TAG=f'{hid.lower()}_real',BLOCKMIX_SCREEN='1',MPLCONFIGDIR='/private/tmp/thesis-mpl')
    with (FIT/f'{hid}.log').open('a') as log:
        subprocess.run([sys.executable,__file__,'worker',hid],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    return hid


if __name__=='__main__':
    FIT.mkdir(parents=True,exist_ok=True)
    if len(sys.argv)>1:
        if sys.argv[1]=='worker':worker(sys.argv[2])
        else:report()
    else:
        status=OUT/'run_status.json';start=time.monotonic()
        status.write_text(json.dumps(dict(state='running',photos=126,max_workers=3,reusing_feasibility_images=True)))
        heliostats=json.loads((OUT/'selection_summary.json').read_text())['selected_heliostats']
        failures=[]
        with ThreadPoolExecutor(max_workers=3) as pool:
            tasks={pool.submit(launch,h):h for h in heliostats}
            for task in as_completed(tasks):
                try:print(task.result(),'complete',flush=True)
                except Exception as exc:failures.append(dict(heliostat=tasks[task],error=str(exc)))
        try:
            stats=report();state='complete' if stats['photo_fit_failures']==0 and not failures else 'complete_with_reported_fit_failures'
        except Exception as exc:
            stats=dict(report_error=str(exc));state='failed';raise
        finally:status.write_text(json.dumps(dict(state=state,wall_minutes=(time.monotonic()-start)/60,worker_failures=failures,**stats),indent=2))
