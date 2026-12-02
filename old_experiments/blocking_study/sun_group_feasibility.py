"""Check maximum blocking on the 126 selected real observation geometries.

Use the future experiment's assigned sun widths, deflectometry, seeded truth
perturbations, 100x100 surface grid, ten rays and four paired generation seeds.
No sun fitting or reconstruction training. Keep all members and record failures.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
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
CHECK=OUT/'feasibility'


def worker(hid):
    """Check one heliostat's selected geometries with resumable results."""
    import torch
    import gain_score as gs
    import sun_group_pilot as pilot
    from artist.io.paint_calibration_parser import PaintCalibrationDataParser
    gs._imports();logging.disable(logging.INFO)
    pilot.OUT=OUT
    groups=json.loads((OUT/'experiment_groups.json').read_text())
    selected=[(g,p) for g in groups for p in g['photos'] if p['heliostat']==hid]
    dest=CHECK/f'{hid}.json'
    results=json.loads(dest.read_text()) if dest.exists() else []
    done={r['id'] for r in results}
    if len(done)==len(selected):return
    try:
        nominal=gs.hd.renderer()
        truth,offset=pilot.build_truth(nominal,gs.hd,hid)
        parser=PaintCalibrationDataParser()
        mapping=[(hid,[Path(p['calibration_path']) for g,p in selected],[Path(p['flux_path']) for g,p in selected])]
        _,spots,suns,_,_,targets=parser.parse_data_for_reconstruction(
            heliostat_data_mapping=mapping,heliostat_group=truth.hg,scenario=truth.scenario,device=truth.device)
        assert len(spots)==len(selected)
    except Exception as exc:
        for group,p in selected:
            if p['id'] not in done:
                results.append(dict(id=p['id'],group=group['group'],heliostat=hid,status='scene_or_parser_error',error=str(exc)))
        pilot.atomic_json(dest,results)
        raise
    original=truth.render
    for i,(group,p) in enumerate(selected):
        if p['id'] in done:continue
        started=time.monotonic()
        row=dict(id=p['id'],group=group['group'],heliostat=hid,true_sun_mrad=group['true_sun_mrad'])
        try:
            tt=int(targets[i].item());sun=suns[i:i+1].to(dtype=torch.float);aim=spots[i:i+1].to(dtype=torch.float)
            truth.set_sunshape(group['true_sun_mrad'])
            namespace=os.environ.get('SUN_GROUP_SEED_NAMESPACE','')
            seed=910000+int.from_bytes(hashlib.sha256(f"{namespace}g{group['group']}_{hid}_{p['id']}".encode()).digest()[:3],'little')
            def render(surfaces=None):
                images=[];fractions=[]
                for j in range(pilot.SEEDS):
                    f,b=original(sun,[],None,surfaces is not None,seed=seed+j,blur_sigma=0,aim_point=aim,target_index=tt,surfaces=surfaces)
                    images.append(f);fractions.append(b)
                return np.mean(images,axis=0),float(np.mean(fractions)),fractions
            clean,_,_=render()
            if not np.isfinite(clean).all() or clean.max()<=0:raise ValueError('Clean exposure has no finite target flux')
            clean=pilot.quantize(clean)
            w,h=gs.bm.target_plate_dimensions(truth.scenario,tt)
            desc=gs.bm.ShapeDescriptor(clean,w,h)
            spread=float(np.trace(desc.cov));active=int((clean>.01*clean.max()).sum())
            if spread<1e-6 or active<16:raise ValueError(f'Degenerate clean spot: variance {spread:g}, active pixels {active}')
            candidates=gs.identify_blockers(truth.scenario,truth.hg,truth.hel_idx,sun[0],tt,aim,truth.device)
            los=aim[0,:3].detach().cpu()-truth.hg.positions[truth.hel_idx,:3].detach().cpu()-offset[truth.hel_idx].cpu()
            tilt_rows=[];best_image=None
            if candidates:
                receiver=truth.scenario.solar_tower.target_name_to_index['receiver']
                with torch.no_grad():
                    baseline=gs.bm.aimed_neighbour_surfaces(truth.hg,truth.scenario,sun[0],tt,truth.device,target_index_override=receiver)
                best=-1
                for tilt in pilot.TILTS:
                    surfaces=baseline.clone()
                    for r in candidates:
                        surfaces[r]=gs.bm.manually_rotated_surfaces(truth.hg,r,gs.bm.blocker_rotation_facing_direction(los,tilt)).to(truth.device)
                    flux,bf,seed_fractions=render(surfaces)
                    tilt_rows.append(dict(tilt=tilt,blocked_pct=100*bf,seed_blocked_pct=[100*b for b in seed_fractions]))
                    if bf>best:
                        best=bf;best_image=flux.copy();chosen=tilt
            else:
                best=0.;chosen=None;best_image=clean
            # Retain the checked frames so a future experiment can reuse the exact
            # clean/blocked truth, rather than regenerate it with new seeds.
            data=CHECK/'images'/f'g{group["group"]}_{hid}_{p["id"]}.npz'
            if best_image.max()>0:
                blocked=pilot.quantize(best_image)
                np.savez_compressed(data,clean=clean,blocked=blocked,incident_ray_direction=sun.cpu().numpy(),focal_spot_enu=aim.cpu().numpy(),target_index=tt,seed=seed)
            row.update(status='ok',max_blocked_pct=100*best,best_tilt=chosen,
                       candidates=[truth.hg.names[r] for r in candidates],tilt_grid=tilt_rows,
                       clean_variance=spread,clean_active_pixels=active,
                       blocked_has_flux=bool(best_image.max()>0),generation_seed=seed,
                       target_index=tt,source_calibration=dict(target_area_index=tt,incident_ray_direction=sun[0].cpu().tolist(),focal_spot_enu=aim[0].cpu().tolist()))
        except Exception as exc:
            row.update(status='geometry_or_render_error',error=str(exc))
        row['seconds']=time.monotonic()-started
        results.append(row);pilot.atomic_json(dest,results)
        print(hid,p['id'],row['status'],'maximum',row.get('max_blocked_pct'),f"{row['seconds']:.1f}s",flush=True)


def report():
    """Summarize actual blocking and feasibility by group."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    groups=json.loads((OUT/'experiment_groups.json').read_text())
    rows=[r for f in CHECK.glob('*.json') if f.name!='status.json' for r in json.loads(f.read_text())]
    assert len(rows)==126,len(rows)
    lookup={r['id']:r for r in rows}
    assert len(lookup)==126
    lines=['# Blocking feasibility of the ten selected acquisition groups','',
           '126 real observation geometries, using assigned group Gaussian widths from 2 to 4 mrad, measured deflectometry, seed-42 truth perturbations, 100x100 surface points per facet, ten rays per point and four-seed averaging.',
           'Maximum blocking is over the seven common-neighbour tilts 0.0-0.6 in steps of 0.1. Zero means no blocking found by this specified geometric screen and pose search, not a proof over every physical neighbour orientation. The >1% column separates potentially useful shadows from tiny numerical/grazing effects.',
           'All original group members are retained; source identities and actual fractions are saved. No sun fitting or reconstruction training was performed.','',
           '| Group | Photos | Valid geometries | Zero blocking found | >1% blocking | Maximum-fraction range among valid photos |',
           '|---|---:|---:|---:|---:|---|']
    zero=errors=useful=0
    for g in groups:
        rr=[lookup[p['id']] for p in g['photos']];valid=[r for r in rr if r['status']=='ok'];values=[r['max_blocked_pct'] for r in valid]
        nzero=sum(v<=1e-8 for v in values);nuse=sum(v>1 for v in values)
        zero+=nzero;errors+=len(rr)-len(valid);useful+=nuse
        rng=f'{min(values):.2f}-{max(values):.2f}%' if values else '-'
        lines.append(f'| {g["group"]} | {len(rr)} | {len(valid)} | {nzero} | {nuse} | {rng} |')
    lines+=['',f'Total: {126-errors}/126 valid geometries; {zero} with zero found blocking, {useful} with >1% blocking; {errors} geometry/scene/render errors.',
            'An all-blocked condition is physically attainable on this pose grid only if every group member has a nonzero, usable blocked twin. If some cannot be blocked, report achieved contamination counts instead of silently replacing them.',
            '', '## Problems', '']
    for r in rows:
        if r['status']!='ok':lines.append(f'- Group {r["group"]}, {r["heliostat"]}, measurement {r["id"]}: {r["status"]}: {r["error"]}')
    (CHECK/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    fig,axes=plt.subplots(2,5,figsize=(15,6),sharey=True)
    for ax,g in zip(axes.ravel(),groups):
        rr=[lookup[p['id']] for p in g['photos']];values=[r.get('max_blocked_pct',0) for r in rr]
        colors=['#C8102E' if r['status']!='ok' else '#00A6D6' if r['max_blocked_pct']>1 else '#b7b7b7' for r in rr]
        ax.bar(range(len(rr)),values,color=colors)
        ax.axhline(1,color='#666',ls='--',lw=.8)
        ax.set_title(f'Group {g["group"]}: {sum(v>1 for v in values)}/{len(rr)} above 1%')
        ax.set_xlabel('Photo in time order');ax.spines[['top','right']].set_visible(False)
    axes[0,0].set_ylabel('Maximum rays blocked (%)');axes[1,0].set_ylabel('Maximum rays blocked (%)')
    fig.suptitle('Blocking feasibility: fixed seven-tilt search, four-seed averages\nGray: at most 1% found blocking; invalid geometries are listed in the report')
    fig.tight_layout(rect=(0,0,1,.9));fig.savefig(CHECK/'blocking_feasibility.png',dpi=160)
    print('\n'.join(lines),flush=True)
    return dict(valid=126-errors,zero_blocking=zero,above_one_percent=useful,errors=errors)


def launch(hid):
    """Run one heliostat's feasibility checks in a bounded worker pool."""
    env=dict(os.environ,BLOCKMIX_HID=hid,BLOCKMIX_TAG='ba72_hr' if hid=='BA72' else f'{hid.lower()}_real',BLOCKMIX_SCREEN='1',MPLCONFIGDIR='/private/tmp/thesis-mpl')
    with (CHECK/f'{hid}.log').open('a') as log:
        subprocess.run([sys.executable,__file__,'worker',hid],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    return hid


if __name__=='__main__':
    for p in (CHECK,CHECK/'images',OUT/'perturbations'):p.mkdir(parents=True,exist_ok=True)
    if len(sys.argv)>1:
        if sys.argv[1]=='worker':worker(sys.argv[2])
        else:report()
    else:
        start=time.monotonic()
        (CHECK/'status.json').write_text(json.dumps(dict(state='running',photos=126,max_workers=3)))
        heliostats=json.loads((OUT/'selection_summary.json').read_text())['selected_heliostats']
        failures=[]
        with ThreadPoolExecutor(max_workers=3) as pool:
            tasks={pool.submit(launch,h):h for h in heliostats}
            for task in as_completed(tasks):
                try:print(task.result(),'complete',flush=True)
                except Exception as exc:failures.append(dict(heliostat=tasks[task],error=str(exc)))
        stats=report()
        (CHECK/'status.json').write_text(json.dumps(dict(state='complete',wall_minutes=(time.monotonic()-start)/60,worker_failures=failures,**stats),indent=2))
