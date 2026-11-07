"""Render three matched real/unblocked/blocked spot comparisons."""
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / 'new_outputs/realdata_controls/core_edge/gain'
JOBS = [('BA72', 'train', 42), ('BE35', 'val', 2), ('BE35', 'train', 15)]


def render(hid, split, k):
    """Reproduce the stored score and capture its exact simulated spots."""
    import gain_score as gs
    from PIL import Image
    gs._imports()
    r = gs.hd.renderer()
    raw = np.load(gs.RAW / f'{hid}_real_photos_{split}.npz')
    folder = gs.bm.root(0) / 'real_photos/dataset' / split / hid / f'{k:04d}'
    cal = json.loads((folder / 'calibration_properties.json').read_text())
    img = np.asarray(Image.open(folder / 'flux_image.png'), dtype=np.float32) / 255
    rows = [r.hg.names.index(n) for n in gs.bm.REAL_BLOCKERS] if hid == 'BA72' else None
    calls = []
    original = r.render
    def capture(*args, **kw):
        f, bf = original(*args, **kw)
        blocking = args[3] if len(args) > 3 else kw.get('blocking', False)
        calls.append((blocking, f.copy()))
        return f, bf
    r.render = capture
    result = gs.photo_gain(r, cal, img, float(raw['sun'][k]), raw['lo'][k].astype(float), raw['hi'][k].astype(float), rows, {})
    def average(fs):
        return np.mean([np.round(f / f.max() * 255) / 255 if f.max() > 0 else f for f in fs], axis=0)
    unblocked = average([f for b, f in calls if not b][-gs.SEEDS:])
    bcalls = [f for b, f in calls if b]
    cursor = 0
    blocked = None
    for pose in result['poses']:
        cursor += 1
        if pose['gain'] is not None:
            fs = bcalls[cursor:cursor + gs.SEEDS]
            cursor += gs.SEEDS
            if pose['pose'] == result['best_pose']:
                blocked = average(fs)
    assert blocked is not None
    saved = json.loads((OUT / f'{hid}_real_photos.json').read_text())
    old = next(x for x in saved if x['split'] == split and x['k'] == k)
    print(hid, split, k, 'gain', result['gain'], 'previous', old['gain'], flush=True)
    np.savez_compressed(OUT / f'example_{hid}_{split}_{k}.npz', clean=unblocked, blocked=blocked, real=np.flipud(img), gain=result['gain'], pct=result['best_pct'], pose=result['best_pose'], sun=raw['sun'][k])


def plot():
    """Plot common normalized intensity and residuals for each example."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 3, figsize=(11, 10))
    resid, ra = plt.subplots(3, 2, figsize=(8, 10))
    flux_maps, residual_maps = [], []
    for row, (hid, split, k) in enumerate(JOBS):
        a = np.load(OUT / f'example_{hid}_{split}_{k}.npz')
        imgs = [a[key].astype(float) for key in ('clean','blocked','real')]
        imgs = [v / v.sum() for v in imgs]
        vmax = max(v.max() for v in imgs)
        mask = np.logical_or.reduce([v > 0.015 * v.max() for v in imgs])
        yy, xx = np.where(mask)
        x0,x1=max(0,xx.min()-8),min(256,xx.max()+9)
        y0,y1=max(0,yy.min()-8),min(256,yy.max()+9)
        for col,v in enumerate(imgs):
            ax=axes[row,col]
            im=ax.imshow(v,origin='lower',cmap='inferno',vmin=0,vmax=vmax)
            ax.contour(imgs[0],levels=[0.5 * imgs[0].max()],colors=['cyan'],linewidths=.8)
            ax.set_xlim(x0,x1); ax.set_ylim(y0,y1); ax.set_xticks([]);ax.set_yticks([])
            if row==0: ax.set_title(['Simulated unblocked','Simulated blocked','Real photo'][col])
            if col==0: ax.set_ylabel(f'{hid} / {split} #{k}\nsun {float(a["sun"]):.2f} mrad')
            if col==1: ax.text(.02,.02,f'{float(a["pct"]):.1f}% blocked',transform=ax.transAxes,color='white',fontsize=9)
        flux_maps.append(im)
        diff=[imgs[1]-imgs[0],imgs[2]-imgs[0]]
        mx=max(np.abs(v).max() for v in diff)
        for col,v in enumerate(diff):
            ax=ra[row,col]; rim=ax.imshow(v,origin='lower',cmap='RdBu_r',vmin=-mx,vmax=mx)
            ax.set_xlim(x0,x1);ax.set_ylim(y0,y1);ax.set_xticks([]);ax.set_yticks([])
            if row==0: ax.set_title(['Blocked minus unblocked','Real minus unblocked'][col])
            if col==0: ax.set_ylabel(f'{hid} / {split} #{k}')
        residual_maps.append(rim)
    fig.suptitle('Matched sun and target; per-photo sun-size fit and centroid alignment\nEach image normalized to unit total flux; cyan contour: unblocked 50% peak',fontsize=12)
    resid.suptitle('Shape changes relative to the unblocked prediction\nRed: more normalized flux; blue: less',fontsize=12)
    fig.subplots_adjust(top=.91,bottom=.03,left=.09,right=.82,hspace=.16,wspace=.05)
    resid.subplots_adjust(top=.91,bottom=.03,left=.1,right=.81,hspace=.16,wspace=.05)
    for row in range(3):
        for figure, grid, maps in [(fig, axes, flux_maps), (resid, ra, residual_maps)]:
            pos = grid[row,-1].get_position()
            cax = figure.add_axes([0.85, pos.y0 + pos.height * .12, .015, pos.height * .76])
            figure.colorbar(maps[row], cax=cax, format='%.1e')
    fig.savefig(OUT / 'flux_real_examples.png',dpi=160)
    resid.savefig(OUT / 'flux_real_examples_residuals.png',dpi=160)


if __name__ == '__main__':
    if len(sys.argv)>1:
        render(sys.argv[1],sys.argv[2],int(sys.argv[3]))
    else:
        for h,s,k in JOBS:
            env=dict(os.environ,BLOCKMIX_HID=h,BLOCKMIX_TAG='ba72_hr' if h=='BA72' else 'be35_real',BLOCKMIX_SCREEN='' if h=='BA72' else '1',MPLCONFIGDIR='/private/tmp/thesis-mpl')
            subprocess.run([sys.executable,__file__,h,s,str(k)],env=env,check=True)
        plot()
