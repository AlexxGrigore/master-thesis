"""Simulated v3 report (run from outputs/daic_v3_sim). Reproduces the report of 2026-11-21."""
import json,glob,statistics as st
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
V={}
for f in glob.glob('*/v3_sp100/*/*/run_meta.json'):
    h,_,ds,arm,_=f.split('/'); t=json.load(open(f)).get('test_after_stage2')
    if t: V[(h,ds,arm)]=(t['true_direction_mrad_mean'],t['centroid_mrad_mean'])
S=['clean','p10','p30','p50','p70','p90','worst']; X=[0,10,30,50,70,90,100]
hs=sorted({k[0] for k in V if all((k[0],s,a) in V for s in S for a in ['flat','off'])})
fig,axs=plt.subplots(1,2,figsize=(10,4))
for ax,i,t in zip(axs,[0,1],['True direction error','Centroid error']):
  for arm,c,lab in [('flat','#2a6fdb','Neighbours flat'),('off','#e07b39','Blocking not modelled')]:
    y=[st.median(V[(h,s,arm)][i] for h in hs) for s in S]
    ax.plot(X,y,'-o',color=c,lw=2,ms=6,label=lab)
    if arm=='flat':
      for x,v in zip(X,y): ax.annotate(f'{v:.3f}',(x,v),textcoords='offset points',xytext=(0,8),ha='center',fontsize=8,color=c)
  ax.set_title(t); ax.set_xlabel('Blocked training photos [%]'); ax.set_ylabel('Error after Stage 2 [mrad]')
  ax.set_xticks(X); ax.set_xticklabels(['0','10','30','50','70','90','all'])
  ax.grid(alpha=.3); ax.spines[['top','right']].set_visible(False)
axs[0].legend(frameon=False,loc='upper left')
fig.suptitle(f'Simulated, {len(hs)} heliostats, median over heliostats of mean test error',fontsize=10)
fig.tight_layout(); fig.savefig('report/flat_vs_blocked_share.png',dpi=160)
print(len(hs))
