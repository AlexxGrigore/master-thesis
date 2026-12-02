"""Extend the BA72 core pilot to all splits of draw 0, including worst case.

Reuses 122 pilot entries after checking the nested p50/p90 image identity.
Only inference/rendering: no training. Four intensity masks are fixed in advance.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from PIL import Image
import gain_score as gs
import gain_core_pilot as pilot

OUT = gs.OUT / 'core_one_draw'
JOBS = [('clean','train'),('clean','test'),('clean','val'),('p90','train'),('p90','test'),('p90','val'),('pmax90','train'),('real_photos','train'),('real_photos','test'),('real_photos','val')]


def average(frames):
    """Reproduce the gain renderer's quantized four-seed mean."""
    return np.mean([np.round(f/f.max()*255)/255 if f.max()>0 else f for f in frames],axis=0)


def estimate_sun(r,cal,img):
    """Estimate sun size from variance with the same three-point sun curve."""
    import torch
    bm=gs.bm;tt=int(cal['target_area_index'])
    w,h=bm.target_plate_dimensions(r.scenario,tt)
    desc=lambda f:bm.ShapeDescriptor(f,w,h)
    sun=torch.tensor(cal['incident_ray_direction'],dtype=torch.float,device=r.device).view(1,4)
    aim=torch.tensor(cal['focal_spot_enu'],dtype=torch.float,device=r.device).view(1,4)
    gt=desc(np.flipud(img).copy())
    def render():
        return average([r.render(sun,[],None,False,seed=300000+i,blur_sigma=0,aim_point=aim,target_index=tt)[0] for i in range(gs.SEEDS)])
    r.set_sunshape(bm.CALIBRATED_SUNSHAPE_STD_MRAD)
    base=desc(render()).mu;cols=[]
    for axis in (0,2):
        saved=aim.clone();aim[0,axis]+=bm.AIM_STEP_M
        cols.append((desc(render()).mu-base)/bm.AIM_STEP_M);aim=saved
    jac=np.linalg.inv(np.column_stack(cols))
    for _ in range(bm.AIM_ITERATIONS):
        delta=jac@(gt.mu-desc(render()).mu)
        aim[0,0]+=float(delta[0]);aim[0,2]+=float(delta[1])
    curve=[]
    for size in bm.DET_CURVE_SUNS:
        r.set_sunshape(size)
        # The paper averages per-seed variances rather than taking variance of
        # the mean. Preserve that estimator here.
        vals=[]
        for i in range(gs.SEEDS):
            f=r.render(sun,[],None,False,seed=300100+i,blur_sigma=0,aim_point=aim,target_index=tt)[0]
            if f.max()>0:f=np.round(f/f.max()*255)/255
            vals.append(bm.stat_variance(desc(f)))
        curve.append(float(np.mean(vals)))
    slope,intercept=np.polyfit(np.square(bm.DET_CURVE_SUNS),curve,1)
    if slope<=0:raise ValueError('Nonpositive sun-variance slope')
    return float(np.sqrt(max((bm.stat_variance(gt)-intercept)/slope,1.)))


def seed_reuse():
    """Copy pilot scores and verify identical nested blocked images."""
    base=gs.ROOT/'datasets/synthetic/ba72_hr_s0'
    for source,variant in [('clean','clean'),('p50','p90'),('real_photos','real_photos')]:
        dest=OUT/f'{variant}_train.json'
        if dest.exists():continue
        rows=json.loads((pilot.OUT/f'{source}.json').read_text())
        if source=='p50':
            for row in rows:
                k=row['k'];a=base/f'p50/dataset/train/BA72/{k:04d}';b=base/f'p90/dataset/train/BA72/{k:04d}'
                for name in ('flux_image.png','calibration_properties.json'):
                    assert (a/name).read_bytes()==(b/name).read_bytes(),(k,name)
        for row in rows:
            row.update(variant=variant,split='train',source='core_pilot',sun_source='pilot frozen per-photo fit')
        dest.write_text(json.dumps(rows))


def worker(variant,split):
    """Compute missing entries for one dataset group and split."""
    gs._imports();logging.disable(logging.INFO)
    dest=OUT/f'{variant}_{split}.json'
    results=json.loads(dest.read_text()) if dest.exists() else []
    done={x['k'] for x in results}
    base=gs.bm.root(0)/variant
    folders=sorted((base/'dataset'/split/'BA72').iterdir())
    ids=[int(p.name) for p in folders]
    if variant in ('p90','pmax90'):
        truth=json.loads((base/f'truth_{split}.json').read_text())
        ids=[t['train_index'] for t in truth if t['blocked']]
    if set(ids)<=done:
        print(variant,split,'reused',len(ids),flush=True);return
    raw_path=gs.RAW/f'BA72_{variant}_{split}.npz'
    raw=np.load(raw_path) if raw_path.exists() else None
    score_path=base/f'scores_{split}.json'
    saved={x['train_index']:x['sun_fit_mrad'] for x in json.loads(score_path.read_text())} if score_path.exists() else {}
    r=gs.hd.renderer();rows=[r.hg.names.index(n) for n in gs.bm.REAL_BLOCKERS]
    jac={};original=r.render
    for k in ids:
        if k in done:continue
        start=time.monotonic()
        folder=base/'dataset'/split/'BA72'/f'{k:04d}'
        cal=json.loads((folder/'calibration_properties.json').read_text())
        img=np.asarray(Image.open(folder/'flux_image.png'),dtype=np.float32)/255
        if raw is not None:
            size=float(raw['sun'][k]);lo=raw['lo'][k].astype(float);hi=raw['hi'][k].astype(float);source='saved raw capture'
        else:
            size=saved[k] if k in saved else estimate_sun(r,cal,img)
            lo=hi=None;source='saved original score' if k in saved else 'new three-point variance fit'
        calls=[]
        def capture(*args,**kwargs):
            f,b=original(*args,**kwargs);calls.append((args[3],f.copy()));return f,b
        r.render=capture
        try:result=gs.photo_gain(r,cal,img,size,lo,hi,rows,jac)
        finally:r.render=original
        unb=[f for blocking,f in calls if not blocking]
        pred=average(unb[-gs.SEEDS:])
        if lo is None:
            lo=average(unb[-3*gs.SEEDS:-2*gs.SEEDS]);hi=average(unb[-2*gs.SEEDS:-gs.SEEDS])
        bcalls=[f for blocking,f in calls if blocking];cursor=0;candidates=[]
        for pose in result['poses']:
            cursor+=1
            if pose['gain'] is not None:
                candidates.append((pose['pose'],average(bcalls[cursor:cursor+gs.SEEDS])));cursor+=gs.SEEDS
        w,h=gs.bm.target_plate_dimensions(r.scenario,int(cal['target_area_index']))
        scores=pilot.masked_scores(np.flipud(img),pred,candidates,lo,hi,w,h)
        discrepancy=abs(scores['0.0']['gain']-result['gain'])
        assert discrepancy<1e-8,(variant,split,k,discrepancy)
        results.append(dict(k=k,variant=variant,split=split,scores=scores,baseline_check=discrepancy,sun_fit_mrad=size,sun_source=source,seconds=time.monotonic()-start))
        tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(results));tmp.replace(dest)
        print(variant,split,k,'done',len(results),'/',len(ids),'seconds',round(results[-1]['seconds'],1),flush=True)
    assert len(results)==len(ids)


def report():
    """Write all-split distributions with separate random and worst-case rows."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy.stats import rankdata
    groups={v:sum([json.loads((OUT/f'{v}_{s}.json').read_text()) for vv,s in JOBS if vv==v],[]) for v in ('clean','p90','pmax90','real_photos')}
    assert [len(v) for v in groups.values()]==[89,77,44,89]
    colors=['#00A6D6','#C8102E','#7A1020','#7A4FBF']
    labels=['Simulated unblocked','Simulated blocked: random tilts','Simulated blocked: worst case','Real BA72']
    vals={lev:{v:np.array([x['scores'][str(lev)]['gain'] for x in rows]) for v,rows in groups.items()} for lev in pilot.LEVELS}
    allv=np.concatenate([a for z in vals.values() for a in z.values()]);low=min(-.001,allv.min()*1.1);high=max(.005,allv.max()*1.1)
    edges=np.unique(np.concatenate([-np.geomspace(.001,max(.001,-low),24),np.linspace(-.001,.001,45),np.geomspace(.001,high,28)]))
    fig,axes=plt.subplots(6,4,figsize=(16,15))
    lines=['# BA72: core score comparison, one draw, all splits','',
           '89 simulated unblocked + 77 random-tilt blocked + 44 worst-case blocked + 89 real photos = 299 entries. Nominal split 50/20/20; actual available split 49/20/20.',
           'Four fixed masks: full image and >=10%, >=25%, >=50% of the smoothed unblocked prediction peak. A common per-photo mask is applied to the observation and every candidate; images are renormalized within that mask. The best blocked candidate is reselected for each mask.',
           '122 pilot entries are reused. The 24 p50 blocked images were checked byte-for-byte against their p90 copies; their pilot sun fits and masks remain frozen. Their sun fits differ from the separately saved p90 fits by at most 0.000017 mrad. Remaining entries use saved sun fits where available, or a new three-point variance fit with fixed seeds. Newly rendered sun-direction endpoints use the same gain-renderer seeds.',
           'The dashed threshold is the exploratory 99th percentile of the 49 simulated clean training photos. The 40 other clean photos provide a separate synthetic check. Real BA72 blocking status is unknown; its flagged share is not a measured false-alarm rate. Mask levels were explored on the training pilot, so evaluation splits are also reported separately.','',
           '| Core | Clean median | Random blocked median | Worst-case median | Real median | Random vs real AUC | Worst vs real AUC | Real flagged | Synthetic clean held-out flagged |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    example=np.load(gs.OUT/'example_BA72_train_42.npz');pred=example['clean'].astype(float);real=example['real'].astype(float)
    smooth=pilot.gaussian_filter(pred,2);support=(pred>.01*pred.max())|(real>.01*real.max());yy,xx=np.where(support)
    for col,lev in enumerate(pilot.LEVELS):
        z=vals[lev];title='Full image' if lev==0 else f'Core >= {100*lev:g}% peak'
        train=np.array([x['scores'][str(lev)]['gain'] for x in groups['clean'] if x['split']=='train']);lim=np.quantile(train,.99)
        held=np.array([x['scores'][str(lev)]['gain'] for x in groups['clean'] if x['split']!='train'])
        def auc(b,r):
            ranks=rankdata(np.concatenate([r,b]));return (ranks[len(r):].sum()-len(b)*(len(b)+1)/2)/(len(b)*len(r))
        meds=[np.median(z[v]) for v in groups]
        lines.append(f'| {title} | '+ ' | '.join(f'{m:.7f}' for m in meds)+f' | {auc(z["p90"],z["real_photos"]):.3f} | {auc(z["pmax90"],z["real_photos"]):.3f} | {100*(z["real_photos"]>lim).mean():.1f}% | {100*(held>lim).mean():.1f}% |')
        for row,(v,label,color) in enumerate(zip(groups,labels,colors)):
            ax=axes[row,col];vls=z[v];ax.hist(vls,bins=edges,weights=np.ones(len(vls))*100/len(vls),color=color)
            ax.axvline(np.median(vls),color='black',lw=1.3);ax.axvline(lim,color='#666',ls='--',lw=1)
            ax.set_xscale('symlog',linthresh=.001,linscale=1);ax.set_xlim(low,high)
            ax.text(.98,.94,f'median {np.median(vls):.6f}',transform=ax.transAxes,ha='right',va='top',fontsize=9)
            if row==0:ax.set_title(title)
            if col==0:ax.set_ylabel(f'{label} (n={len(vls)})\nphotos (%)',fontsize=10)
            ax.spines[['top','right']].set_visible(False)
            ticks=[t for t in (-.01,-.001,0,.001,.01,.1) if low<=t<=high];ax.set_xticks(ticks,[f'{t:g}' for t in ticks])
            if row==3:ax.set_xlabel('Difference score')
        mask=np.ones(pred.shape,dtype=bool) if lev==0 else smooth>=lev*smooth.max()
        for row,img in ((4,pred),(5,real)):
            ax=axes[row,col];rgb=plt.get_cmap('inferno')(np.clip(img/img.max(),0,1))[...,:3];rgb[~mask]=.86
            ax.imshow(rgb,origin='lower')
            if lev:ax.contour(mask.astype(float),levels=[.5],colors=['#00D8E8'],linewidths=.8)
            ax.set_xlim(max(0,xx.min()-8),min(256,xx.max()+9));ax.set_ylim(max(0,yy.min()-8),min(256,yy.max()+9));ax.set_xticks([]);ax.set_yticks([])
            if col==0:ax.set_ylabel('Mask on prediction' if row==4 else 'Same mask on real\nBA72 training photo 42')
            if row==5:ax.set_xlabel(f'{100*(real*mask).sum()/real.sum():.1f}% real flux retained',fontsize=9)
    fig.suptitle('BA72: one draw, all available splits\nSolid: median; dashed: clean-training 99th percentile; gray: excluded pixels in the example',fontsize=14)
    fig.tight_layout(rect=(0,.01,1,.95));fig.savefig(OUT/'core_one_draw_distributions.png',dpi=160)
    lines+=['','## Separate results by split','', '| Split | Core | Clean n | Random n | Worst n | Real n | Random vs real AUC | Real flagged |','|---|---|---:|---:|---:|---:|---:|---:|']
    for split in ('train','test','val'):
        for lev in pilot.LEVELS:
            a={v:np.array([x['scores'][str(lev)]['gain'] for x in rows if x['split']==split]) for v,rows in groups.items()}
            train=np.array([x['scores'][str(lev)]['gain'] for x in groups['clean'] if x['split']=='train']);lim=np.quantile(train,.99)
            lines.append(f'| {split} | {lev:g} | '+ ' | '.join(str(len(a[v])) for v in groups)+f' | {auc(a["p90"],a["real_photos"]):.3f} | {100*(a["real_photos"]>lim).mean():.1f}% |')
    lines+=['','AUC measures how often a simulated blocked score exceeds a real score; this is a distribution comparison, not real-world classification accuracy. Only worst-case training images were blocked in the existing study.']
    (OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines),flush=True)


def launch(job):
    """Launch one resumable split, respecting the global pool of three."""
    v,s=job;env=dict(os.environ,BLOCKMIX_HID='BA72',BLOCKMIX_TAG='ba72_hr',BLOCKMIX_SCREEN='',MPLCONFIGDIR='/private/tmp/thesis-mpl')
    with (OUT/f'{v}_{s}.log').open('a') as log:
        subprocess.run([sys.executable,__file__,v,s],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    if len(sys.argv)>1:
        if sys.argv[1]=='report':report()
        else:worker(sys.argv[1],sys.argv[2])
    else:
        seed_reuse()
        with ThreadPoolExecutor(max_workers=3) as pool:
            for job in pool.map(launch,JOBS):pass
        report()
