"""Simulated v3 report (run from outputs/daic_v3_sim). Reproduces the report of 2026-11-21."""
import json,glob,csv
V={};NB={}
for f in glob.glob('*/v3_sp100/*/*/run_meta.json'):
    h,_,ds,arm,_=f.split('/'); d=json.load(open(f)); t=d.get('test_after_stage2')
    if t and arm=='flat': V[(h,ds)]=(t['true_direction_mrad_mean'],t['centroid_mrad_mean']); NB[(h,ds)]=d.get('n_truly_blocked')
S=['clean','p10','p30','p50','p70','p90','worst']; L=['0 %','10 %','30 %','50 %','70 %','90 %','all']
H=sorted({k[0] for k in V})
out=['# Flat-neighbour arm per heliostat, simulated v3 (after Stage 2)','',
'Error = mean over the 18 clean test photos [mrad]. "-" = not available (p90 not generated for 3 heliostats, which never reach 90 % blocked).',
'Sorted by the change from 0 % to all-blocked. Bold = above that heliostat\'s 0 % value by more than 0.05 mrad.','']
rows=[]
for i,name in [(0,'True direction error'),(1,'Centroid error')]:
  out+=[f'## {name} [mrad]','','| Heliostat | '+' | '.join(L)+' | all - 0 % |','|---|'+'---|'*(len(L)+1)]
  def dl(h): return V[(h,'worst')][i]-V[(h,'clean')][i]
  for h in sorted(H,key=dl,reverse=True):
    base=V[(h,'clean')][i]; cells=[]
    for s in S:
      if (h,s) not in V: cells.append('-'); continue
      v=V[(h,s)][i]; cells.append(f'**{v:.3f}**' if s!='clean' and v-base>0.05 else f'{v:.3f}')
    out.append(f'| {h} | '+' | '.join(cells)+f' | {dl(h):+.3f} |')
    rows.append([name,h]+[f'{V[(h,s)][i]:.4f}' if (h,s) in V else '' for s in S])
  d=[dl(h) for h in H]
  out+=['',f'{sum(x>0.05 for x in d)} of {len(H)} heliostats get worse by more than 0.05 mrad; {sum(abs(x)<=0.05 for x in d)} stay within ±0.05; {sum(x<-0.05 for x in d)} improve by more than 0.05.','']
out+=['## Blocked training photos per heliostat','','| Heliostat | '+' | '.join(L[1:])+' |','|---|'+'---|'*6]
for h in H: out.append(f'| {h} | '+' | '.join(str(NB.get((h,s),'-')) for s in S[1:])+' |')
open('report/per_heliostat_flat.md','w').write('\n'.join(out)+'\n')
w=csv.writer(open('report/per_heliostat_flat.csv','w')); w.writerow(['metric','heliostat']+L); w.writerows(rows)
print('\n'.join(out))
