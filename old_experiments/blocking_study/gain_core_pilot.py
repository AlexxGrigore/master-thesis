"""Compare full-image and fixed intensity-core difference scores on BA72 draw 0.

Uses the existing 49 clean photos, 24 blocked p50 photos, and 49 real training
photos. The prediction defines a shared mask for every candidate and observation.
Sun-size estimates, aim refinement, ray seeds, and pose bank stay unchanged.
Limits estimated from 49 clean photos are exploratory, not validated thresholds.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
import gain_score as gs

OUT = gs.OUT / 'core_pilot'
LEVELS = (0.0, 0.1, 0.25, 0.5)


def masked_scores(gt, pred, candidates, lo, hi, width, height):
    """Compute the same covariance gain after applying each fixed core mask."""
    yy, xx = np.indices(pred.shape)
    x = (xx / (pred.shape[1]-1) - .5) * width
    y = (yy / (pred.shape[0]-1) - .5) * height
    def cov(img, mask):
        a = np.clip(img.astype(float),0,None) * mask
        a /= a.sum()
        dx,dy=x-(a*x).sum(), y-(a*y).sum()
        return np.array([[(a*dx*dx).sum(), (a*dx*dy).sum()],[(a*dx*dy).sum(),(a*dy*dy).sum()]])
    smooth = gaussian_filter(pred.astype(float),2)
    out = {}
    for level in LEVELS:
        mask = np.ones(pred.shape,dtype=bool) if level==0 else smooth >= level*smooth.max()
        p = cov(pred,mask)
        scale = np.linalg.norm(p)
        sd=gs.bm._vec(cov(hi,mask)-cov(lo,mask))
        n=np.linalg.norm(sd)
        if not np.isfinite(n) or n<1e-14:
            raise ValueError('Degenerate sun-size direction')
        sd/=n
        g = cov(gt,mask)
        def dist(c):
            v=gs.bm._vec(g-c)
            v-=np.dot(v,sd)*sd
            return float(v@v / scale**2)
        d0=dist(p)
        gains=[(d0-dist(cov(f,mask)),name) for name,f in candidates]
        best=max(gains) if gains else (0.,None)
        out[str(level)] = dict(gain=best[0],best_pose=best[1],d0=d0,kept_flux=float((pred*mask).sum()/pred.sum()))
    return out


def worker(variant):
    """Render one group's unchanged candidate bank once for all core levels."""
    gs._imports()
    logging.disable(logging.INFO)
    r=gs.hd.renderer()
    rows=[r.hg.names.index(n) for n in gs.bm.REAL_BLOCKERS]
    a=np.load(gs.RAW / f'BA72_{variant}_train.npz')
    base=gs.bm.root(0)/variant/'dataset/train/BA72'
    ids=range(len(a['sun']))
    if variant=='p50':
        truth=json.loads((gs.bm.root(0)/variant/'truth_train.json').read_text())
        ids=[t['train_index'] for t in truth if t['blocked']]
    dest=OUT/f'{variant}.json'
    results=json.loads(dest.read_text()) if dest.exists() else []
    done={x['k'] for x in results}
    jac={}
    original=r.render
    for k in ids:
        if k in done: continue
        folder=base/f'{k:04d}'
        cal=json.loads((folder/'calibration_properties.json').read_text())
        img=np.asarray(Image.open(folder/'flux_image.png'),dtype=np.float32)/255
        calls=[]
        def capture(*args,**kwargs):
            f,b=original(*args,**kwargs)
            calls.append((args[3],f.copy()))
            return f,b
        r.render=capture
        result=gs.photo_gain(r,cal,img,float(a['sun'][k]),a['lo'][k].astype(float),a['hi'][k].astype(float),rows,jac)
        r.render=original
        def mean(fs):
            return np.mean([np.round(f/f.max()*255)/255 if f.max()>0 else f for f in fs],axis=0)
        pred=mean([f for blocking,f in calls if not blocking][-gs.SEEDS:])
        bcalls=[f for blocking,f in calls if blocking]
        cursor=0
        candidates=[]
        for pose in result['poses']:
            cursor+=1
            if pose['gain'] is not None:
                candidates.append((pose['pose'],mean(bcalls[cursor:cursor+gs.SEEDS])))
                cursor+=gs.SEEDS
        width,height=gs.bm.target_plate_dimensions(r.scenario,int(cal['target_area_index']))
        scores=masked_scores(np.flipud(img),pred,candidates,a['lo'][k],a['hi'][k],width,height)
        discrepancy=abs(scores['0.0']['gain']-result['gain'])
        assert discrepancy < 1e-8,(variant,k,discrepancy)
        results.append(dict(k=k,variant=variant,scores=scores,baseline_check=discrepancy))
        tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(results));tmp.replace(dest)
        print(variant,k,{level:round(v['gain'],7) for level,v in scores.items()},flush=True)
    assert len(results)==len(list(ids))


def report(illustrated=False):
    """Write the distribution comparison and its exploratory summary."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy.stats import rankdata
    groups={v:json.loads((OUT/f'{v}.json').read_text()) for v in ('clean','p50','real_photos')}
    assert [len(groups[v]) for v in groups]==[49,24,49]
    colors={'clean':'#00A6D6','p50':'#C8102E','real_photos':'#7A4FBF'}
    labels={'clean':'Simulated unblocked','p50':'Simulated blocked','real_photos':'Real BA72'}
    values={level:{v:np.array([x['scores'][str(level)]['gain'] for x in rows]) for v,rows in groups.items()} for level in LEVELS}
    allv=np.concatenate([v for z in values.values() for v in z.values()])
    neg=min(-.0005,float(allv.min()*1.1));pos=max(.005,float(allv.max()*1.1))
    edges=np.unique(np.concatenate([np.linspace(neg,0,18),np.linspace(0,.001,21),np.geomspace(.001,pos,25)]))
    fig,axes=plt.subplots(5 if illustrated else 3,4,figsize=(15,13) if illustrated else (15,8),sharex=False)
    lines=['# Full image versus intensity core: difference-score pilot','',
           'BA72 draw 0: 49 simulated unblocked, 24 simulated blocked (p50), 49 real training photos.',
           'The mask is derived from the unblocked prediction smoothed with sigma=2 pixels and shared by all images for that photo. Images are renormalized within the mask. Sun-size estimates and aim fitting are held fixed; the best blocked pose is reselected for each mask. The covariance scale and sun-size direction are recomputed inside the same mask.',
           'Limits are exploratory 99th percentiles of only 49 clean photos. This pilot does not validate a 1% false-alarm rate, and real BA72 blocking status is unknown.','',
           '| Pixels used | Clean median | Blocked median | Real median | Blocked vs real AUC | Real over pilot limit | Blocked over pilot limit |','|---|---:|---:|---:|---:|---:|---:|']
    for col,level in enumerate(LEVELS):
        z=values[level];lim=float(np.quantile(z['clean'],.99))
        b,zr=z['p50'],z['real_photos'];ranks=rankdata(np.concatenate([zr,b]));auc=float((ranks[len(zr):].sum()-len(b)*(len(b)+1)/2)/(len(b)*len(zr)))
        title='Full image' if level==0 else f'Core >= {100*level:g}% of peak'
        lines.append(f'| {title} | {np.median(z["clean"]):.7f} | {np.median(b):.7f} | {np.median(zr):.7f} | {auc:.3f} | {100*(zr>lim).mean():.0f}% | {100*(b>lim).mean():.0f}% |')
        for row,v in enumerate(groups):
            ax=axes[row,col];data=z[v]
            ax.hist(data,bins=edges,weights=np.ones(len(data))*100/len(data),color=colors[v])
            ax.axvline(np.median(data),color='black',lw=1.4)
            ax.axvline(lim,color='#666666',ls='--',lw=1)
            ax.set_xscale('symlog',linthresh=.001,linscale=1)
            ax.text(.98,.94,f'median {np.median(data):.6f}',ha='right',va='top',transform=ax.transAxes,fontsize=9)
            if row==0: ax.set_title(title,fontsize=12)
            if col==0: ax.set_ylabel(f'{labels[v]} (n={len(data)})\nphotos (%)')
            ax.spines[['top','right']].set_visible(False)
            ax.set_xlim(neg,pos)
            if row==2:
                ticks=[x for x in (-.001,0,.001,.01) if neg<=x<=pos]
                ax.set_xticks(ticks,[f'{x:g}' for x in ticks]);ax.set_xlabel('Difference score')
    if illustrated:
        example = np.load(gs.OUT / "example_BA72_train_42.npz")
        pred = example["clean"].astype(float)
        real = example["real"].astype(float)
        smooth = gaussian_filter(pred, 2)
        support = (pred > .01 * pred.max()) | (real > .01 * real.max())
        yy, xx = np.where(support)
        x0, x1 = max(0, xx.min()-8), min(pred.shape[1], xx.max()+9)
        y0, y1 = max(0, yy.min()-8), min(pred.shape[0], yy.max()+9)
        cmap = plt.get_cmap("inferno")
        for col, level in enumerate(LEVELS):
            mask = np.ones(pred.shape, dtype=bool) if level == 0 else smooth >= level * smooth.max()
            retained = float((real * mask).sum() / real.sum())
            for row, img in ((3, pred), (4, real)):
                ax = axes[row, col]
                rgb = cmap(np.clip(img / img.max(), 0, 1))[..., :3]
                # Omitted pixels have a flat neutral background; retained pixels
                # use the same brightness scale in every column.
                rgb[~mask] = (.86, .86, .86)
                ax.imshow(rgb, origin="lower")
                if level > 0:
                    ax.contour(mask.astype(float), levels=[.5], colors=["#00D8E8"], linewidths=1)
                ax.set_xlim(x0,x1); ax.set_ylim(y0,y1)
                ax.set_xticks([]); ax.set_yticks([])
                if col == 0:
                    ax.set_ylabel("Unblocked prediction\nused to define mask" if row == 3 else "Real BA72 sample 42\nsame mask applied", fontsize=10)
                if row == 3:
                    ax.set_title("All pixels kept" if level == 0 else f"Keep prediction >= {100*level:g}% peak", fontsize=10)
                else:
                    ax.set_xlabel(f"{100*retained:.1f}% of this real photo's flux retained", fontsize=9)
        fig.text(.5,.008,"Example: BA72 training photo 42. Gray = excluded pixels; cyan = mask boundary. Display brightness fixed across cuts.\nMask thresholds use the smoothed unblocked prediction; scores renormalize images inside each mask.",ha="center",fontsize=10)
    fig.suptitle('BA72 pilot: full image versus intensity cores\nSolid line: median; dashed: exploratory clean 99th percentile; horizontal scale shared',fontsize=13)
    fig.tight_layout(rect=(0,.045 if illustrated else 0,1,.95 if illustrated else .93))
    fig.savefig(OUT/('core_difference_distributions_examples.png' if illustrated else 'core_difference_distributions.png'),dpi=160)
    lines+=['','AUC here is the probability that a simulated blocked score exceeds a real BA72 score (ties count half). Values near 0.5 indicate overlap, not separation. No threshold or cut has been selected from this pilot.','',f'Maximum full-image reproduction discrepancy: {max(x["baseline_check"] for rows in groups.values() for x in rows):.3g}.']
    (OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines),flush=True)


def launch(v):
    """Run a group in a separate interpreter."""
    env=dict(os.environ,BLOCKMIX_HID='BA72',BLOCKMIX_TAG='ba72_hr',BLOCKMIX_SCREEN='',MPLCONFIGDIR='/private/tmp/thesis-mpl')
    with (OUT/f'{v}.log').open('a') as log:
        subprocess.run([sys.executable,__file__,v],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    if len(sys.argv)>1:
        if sys.argv[1]=='report_examples':report(illustrated=True)
        elif sys.argv[1]=='report':report()
        else:worker(sys.argv[1])
    else:
        with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(launch,('clean','p50','real_photos')))
        report()
