"""Simulated v3 report (run from outputs/daic_v3_sim). Reproduces the report of 2026-11-21."""
import json,glob
V={}
for f in glob.glob('*/v3_sp100/*/*/run_meta.json'):
    h,_,ds,arm,_=f.split('/'); d=json.load(open(f)); t=d.get('test_after_stage2')
    if t: V[(h,ds,arm)]=t['true_direction_mrad_mean']
    elif d.get('same_as'): V[(h,ds,arm)]=None
S=['clean','p10','p30','p50','p70','p90','worst']; L=['0 %','10 %','30 %','50 %','70 %','90 %','all']
A=['off','flat','remove','detect_model','model_all']; AL=['Not modelled','Neighbours flat','Removal','Detect + model','Model all']
six=['BC60','AY72','BB72','AY68','BC61','AY57']
out=['# True reflection axis error per blocked share, six most affected heliostats','','Simulated v3, after Stage 2, mean over the 18 clean test photos [mrad], one run per cell. "-" = not run (the heliostat never reaches that share); "= off" = nothing flagged, identical to not modelled.','']
for h in six:
  out+=[f'## {h}','','| Blocked share | '+' | '.join(AL)+' |','|---|'+'---|'*len(A)]
  for s,l in zip(S,L):
    cells=[]
    for a in A:
      k=(h,s,a)
      cells.append('-' if k not in V else ('= off' if V[k] is None else f'{V[k]:.3f}'))
    out.append(f'| {l} | '+' | '.join(cells)+' |')
  out.append('')
open('report/six_heliostats_true_axis.md','w').write('\n'.join(out)+'\n'); print('\n'.join(out))
