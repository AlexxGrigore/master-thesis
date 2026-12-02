"""Simulated v3 report (run from outputs/daic_v3_sim). Reproduces the report of 2026-11-21."""
import json,glob,statistics as st
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
V={}
for f in glob.glob('*/v3_sp100/*/*/run_meta.json'):
    h,_,ds,arm,_=f.split('/'); t=json.load(open(f)).get('test_after_stage2')
    if t: V[(h,ds,arm)]=t['true_direction_mrad_mean']
H=[h for h in {k[0] for k in V} if all((h,*k) in V for k in [('clean','off'),('worst','off'),('worst','model_all')])]
R=[(h,V[(h,'clean','off')],V[(h,'worst','off')],V[(h,'worst','model_all')]) for h in H]
R.sort(key=lambda r:r[2]-r[1],reverse=True)
c=[r[1] for r in R];o=[r[2] for r in R];m=[r[3] for r in R]
dn=[abs(a-b) for a,b in zip(o,c)]; dm=[abs(a-b) for a,b in zip(m,c)]
L=['# Clean vs maximum blocking, not modelled vs modelled (simulated, true reflection axis error)','',
'33 most-blocked heliostats, DAIC v3 runs (100x100 surface points, 500 Stage-2 epochs, no early stopping), one run each.',
'Maximum blocking = every blockable training photo blocked as strongly as its neighbours allow. Modelled = neighbour tilts fitted per photo, blocking in the ray tracer. Same kinematic error and same photos in all three columns; only the training photos differ.',
'Error = mean true reflection axis error over the clean test photos [mrad].','',
'## Summary','','| | Clean | Blocked, not modelled | Blocked, modelled |','|---|---|---|---|',
f'| Mean error | {st.mean(c):.3f} | {st.mean(o):.3f} | {st.mean(m):.3f} |',
f'| Typical distance from clean (median abs. difference) | - | {st.median(dn):.3f} | {st.median(dm):.3f} |',
f'| Heliostats more than 0.1 mrad from clean | - | {sum(x>0.1 for x in dn)} of {len(R)} | {sum(x>0.1 for x in dm)} of {len(R)} |',
f'| Closer to clean than not modelled | - | - | {sum(b<a for a,b in zip(dn,dm))} of {len(R)} (Wilcoxon p {wilcoxon(dn,dm).pvalue:.3f}) |','',
'## Per heliostat (sorted by the effect of blocking)','','| Heliostat | Clean | Blocked, not modelled | Blocked, modelled | Blocking effect | Left after modelling |','|---|---|---|---|---|---|']
for h,a,b,d in R: L.append(f'| {h} | {a:.3f} | {b:.3f} | {d:.3f} | {b-a:+.3f} | {d-a:+.3f} |')
open('report/clean_vs_maxblocked.md','w').write('\n'.join(L)+'\n')
fig,ax=plt.subplots(figsize=(8,9)); y=range(len(R))
for i,(h,a,b,d) in enumerate(R):
    ax.plot([a,b],[i,i],color='#ccc',lw=1.5,zorder=1)
ax.scatter(c,y,color='#555',s=40,label='Clean',zorder=3,edgecolors='white',linewidths=1)
ax.scatter(o,y,color='#e07b39',s=40,label='Max blocking, not modelled',zorder=3,edgecolors='white',linewidths=1)
ax.scatter(m,y,color='#2a6fdb',s=40,label='Max blocking, modelled',zorder=4,marker='D',edgecolors='white',linewidths=1)
ax.set_yticks(list(y)); ax.set_yticklabels([r[0] for r in R],fontsize=8); ax.invert_yaxis()
ax.set_xlabel('True reflection axis error [mrad]'); ax.set_xscale('log')
ax.set_title(f'Clean vs maximum blocking, 33 heliostats\ntypical distance from clean: not modelled {st.median(dn):.3f}, modelled {st.median(dm):.3f} mrad',fontsize=10)
ax.legend(frameon=False,fontsize=8,loc='lower right'); ax.grid(alpha=.3,axis='x'); ax.spines[['top','right']].set_visible(False)
fig.tight_layout(); fig.savefig('report/clean_vs_maxblocked.png',dpi=160)
print('\n'.join(L[:16]))
