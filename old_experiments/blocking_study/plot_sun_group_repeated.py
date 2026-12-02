"""Plot the completed ten-draw sun-width experiment without new simulations."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'new_outputs/realdata_controls/sun_group_overnight_10_draws'
CYAN,INK,GRAY='#00A6D6','#242424','#858585'
CONDITIONS=('none','quarter','half','all_feasible')


def main():
    """Write error, recovery, and paired-endpoint figures from saved fits."""
    rows=json.loads((OUT/'all_group_conditions.json').read_text())
    effects=json.loads((OUT/'paired_effects.json').read_text())
    summary=json.loads((OUT/'summary.json').read_text())
    assert summary['complete'] and len(rows)==400
    z={c:[r for r in rows if r['condition']==c and r['status']=='ok'] for c in CONDITIONS}
    x=np.array([100*np.mean([r['achieved_blocked']/r['photos'] for r in z[c]]) for c in CONDITIONS])
    independent=np.array([np.mean([r['independent_mae'] for r in z[c]]) for c in CONDITIONS])
    shared=np.array([np.mean([r['shared_absolute_error'] for r in z[c]]) for c in CONDITIONS])
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for ax,iv,sv,title,ylabel in zip(axes,(independent,independent-independent[0]),(shared,shared-shared[0]),
         ('Total estimation error','Extra error after adding blocking'),
         ('Mean absolute error (mrad)','Increase from clean baseline (mrad)')):
        ax.plot(x,iv,'o-',color=CYAN,label='One width per photo',lw=2,ms=6)
        ax.plot(x,sv,'D-',color=INK,label='One shared width per group',lw=2,ms=6)
        ax.set_title(title,loc='left',fontsize=13)
        ax.set_xlabel('Mean fraction of photos actually affected (%)')
        ax.set_ylabel(ylabel)
        ax.set_xticks(x,[f'{v:.1f}' if v else '0' for v in x]);ax.set_ylim(bottom=0)
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',alpha=.15)
    axes[0].legend(frameon=False,fontsize=10)
    fig.suptitle('Ten matched draws: 10 acquisition groups, 126 photos per draw, 38 heliostats',fontsize=13)
    fig.tight_layout(rect=(0,0,1,.91))
    fig.savefig(OUT/'error_comparison.png',dpi=180);plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(12,4.7),gridspec_kw={'width_ratios':[2.5,1]})
    g=summary['group_effects'];values=np.array([r['effect'] for r in g])
    axes[0].bar([r['group'] for r in g],values,color=[CYAN if v<0 else '#C8102E' for v in values])
    axes[0].axhline(0,color=GRAY,lw=1)
    axes[0].set_xticks(range(1,11));axes[0].set_xlabel('Acquisition group')
    axes[0].set_ylabel('Shared minus per-photo error increase (mrad)')
    axes[0].set_title('Blocking sensitivity by group',loc='left',fontsize=13)
    point=summary['primary_mean_effect_mrad'];lo,hi=summary['acquisition_date_cluster_ci95_mrad']
    axes[1].errorbar([0],[point],yerr=[[point-lo],[hi-point]],fmt='D',color=INK,capsize=7,ms=8)
    axes[1].axhline(0,color=GRAY,lw=1)
    axes[1].set_xlim(-.7,.7);axes[1].set_xticks([0],['Mean across groups'])
    axes[1].set_ylim(min(min(values),lo)*1.15,max(max(values),hi,0)+.004)
    axes[0].set_ylim(axes[1].get_ylim())
    axes[1].set_title('Mean and 95% interval',loc='left',fontsize=13)
    axes[1].text(.5,.06,f'{point:+.4f} mrad\n95% interval:\n[{lo:+.4f}, {hi:+.4f}]',ha='center',transform=axes[1].transAxes,fontsize=10)
    for ax in axes:ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Primary comparison at approximately 25% affected photos\nBelow zero favors sharing; repeated draws averaged within groups; interval clusters by acquisition date',fontsize=12)
    fig.tight_layout(rect=(0,0,1,.87));fig.savefig(OUT/'blocking_robustness.png',dpi=180);plt.close(fig)

    fig,axes=plt.subplots(2,2,figsize=(10,8),sharex=True,sharey=True)
    limits=[1.6,4.4]
    allvals=[]
    for col,c in enumerate(('none','quarter')):
        truths=[];pred=[]
        for r in z[c]:
            for o in r['observations']:truths.append(r['true_sun_mrad']);pred.append(o['width_mrad'])
        allvals.extend(pred)
        axes[0,col].scatter(truths,pred,s=10,alpha=.22,color=CYAN,edgecolors='none',rasterized=True)
        axes[1,col].scatter([r['true_sun_mrad'] for r in z[c]],[r['shared']['width_mrad'] for r in z[c]],s=24,alpha=.7,color=INK,marker='D')
        axes[0,col].set_title('No blocking' if c=='none' else '~25% photos affected',fontsize=13)
        for row,metric in [(0,'independent_mae'),(1,'shared_absolute_error')]:
            axes[row,col].text(.04,.94,f'Mean error: {np.mean([r[metric] for r in z[c]]):.4f} mrad',transform=axes[row,col].transAxes,va='top',fontsize=10)
    limits=[min(1.8,min(allvals)-.05),max(4.2,max(allvals)+.05)]
    for ax in axes.ravel():
        ax.plot(limits,limits,'--',color=GRAY,lw=1,zorder=0)
        ax.set_xlim(limits);ax.set_ylim(limits);ax.set_aspect('equal')
        ax.spines[['top','right']].set_visible(False)
    axes[0,0].set_ylabel('Per-photo estimate (mrad)')
    axes[1,0].set_ylabel('Shared group estimate (mrad)')
    for ax in axes[1]:ax.set_xlabel('Known true width (mrad)')
    fig.suptitle('Recovery of the assigned sun width over ten draws\nDashed line: exact recovery; errors averaged equally over geometry groups',fontsize=12)
    fig.tight_layout(rect=(0,0,1,.92));fig.savefig(OUT/'truth_vs_estimate.png',dpi=180);plt.close(fig)
    print('Saved error_comparison.png, blocking_robustness.png, truth_vs_estimate.png')


if __name__=='__main__':main()
