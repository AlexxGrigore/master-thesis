"""Simulated v3 report (run from outputs/daic_v3_sim). Reproduces the report of 2026-11-21."""
import json,glob,statistics as st
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator,FixedFormatter,NullLocator
V={}
for f in glob.glob('*/v3_sp100/*/*/run_meta.json'):
    h,_,ds,arm,_=f.split('/'); t=json.load(open(f)).get('test_after_stage2')
    if t: V[(h,ds,arm)]=t['true_direction_mrad_mean']
H=[h for h in {k[0] for k in V} if all((h,*k) in V for k in [('clean','off'),('worst','off'),('worst','model_all')])]
R=sorted([(h,V[(h,'clean','off')],V[(h,'worst','off')],V[(h,'worst','model_all')]) for h in H],key=lambda r:r[2]-r[1],reverse=True)
c=[r[1] for r in R];o=[r[2] for r in R];m=[r[3] for r in R]
dn=[abs(a-b) for a,b in zip(o,c)]; dm=[abs(a-b) for a,b in zip(m,c)]
fig,ax=plt.subplots(figsize=(8,9)); y=range(len(R))
for i,(h,a,b,d) in enumerate(R): ax.plot([a,b],[i,i],color='#ccc',lw=1.5,zorder=1)
ax.scatter(c,y,color='#555',s=40,label='Clean',zorder=3,edgecolors='white',linewidths=1)
ax.scatter(o,y,color='#e07b39',s=40,label='Max blocking, not modelled',zorder=3,edgecolors='white',linewidths=1)
ax.scatter(m,y,color='#2a6fdb',s=40,label='Max blocking, modelled',zorder=4,marker='D',edgecolors='white',linewidths=1)
ax.set_yticks(list(y)); ax.set_yticklabels([r[0] for r in R],fontsize=8); ax.invert_yaxis()
ax.set_xscale('log'); t=[0.2,0.3,0.5,0.7,1.0,1.5]
ax.xaxis.set_major_locator(FixedLocator(t)); ax.xaxis.set_major_formatter(FixedFormatter([str(x) for x in t])); ax.xaxis.set_minor_locator(NullLocator())
ax.set_xlabel('True reflection axis error [mrad] (log scale)')
ax.set_title(f'Clean vs maximum blocking, 33 heliostats\ntypical distance from clean: not modelled {st.median(dn):.3f}, modelled {st.median(dm):.3f} mrad',fontsize=10)
ax.legend(frameon=False,fontsize=8,loc='lower right'); ax.grid(alpha=.3,axis='x'); ax.spines[['top','right']].set_visible(False)
fig.tight_layout(); fig.savefig('report/clean_vs_maxblocked.png',dpi=160)
