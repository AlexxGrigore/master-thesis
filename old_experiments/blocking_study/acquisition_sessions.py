"""Inspect timestamp groups in three heliostats' existing real-photo benchmark.

Match the actual retained pipeline photos to PAINT IDs through their sun geometry,
then find nonoverlapping acquisition windows with a bounded total duration.
No ray tracing, fitting, or training is performed.
"""
import csv
from datetime import datetime,timedelta
from pathlib import Path
import json
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[3]
PAINT=ROOT/'datasets/paint'
BENCH=PAINT/'benchmark_split-balanced_train-50_validation-20'
OUT=ROOT/'new_outputs/realdata_controls/acquisition_sessions'
HELIOSTATS=('BA72','BE35','BE25')
LOCAL=ZoneInfo('Europe/Amsterdam')
SPLIT={'train':'train','validation':'test','test':'val'}


def windows(rows,minutes):
    """Partition sorted acquisitions with each group's total span bounded."""
    result=[]
    for row in sorted(rows,key=lambda r:r['timestamp']):
        if not result or row['timestamp']-result[-1][0]['timestamp']>minutes*60:
            result.append([row])
        else:result[-1].append(row)
    return result


def main():
    """Write the matched measurements, group statistics and timeline."""
    OUT.mkdir(parents=True,exist_ok=True)
    with (PAINT/'metadata/calibration_metadata_all_heliostats.csv').open() as f:
        metadata={r['Id']:r for r in csv.DictReader(f) if r['HeliostatId'] in HELIOSTATS}
    with (PAINT/'splits/benchmark_split-balanced_train-50_validation-20.csv').open() as f:
        selected=[r for r in csv.DictReader(f) if r['HeliostatId'] in HELIOSTATS]
    lookup={}
    for r in selected:
        path=BENCH/'calibration_properties'/r['Split']/f'{r["Id"]}-calibration-properties.json'
        if not path.exists():continue
        c=json.loads(path.read_text())
        key=(r['HeliostatId'],round(c['sun_elevation'],3),round(180-c['sun_azimuth'],2))
        lookup.setdefault(key,[]).append(r)
    rows=[]
    for h in HELIOSTATS:
        records=json.loads((ROOT/f'new_outputs/realdata_controls/{h}.json').read_text())
        tag='ba72_hr' if h=='BA72' else f'{h.lower()}_real'
        scores={}
        for split in ('train','test','val'):
            p=ROOT/f'datasets/synthetic/{tag}_s0/real_photos/scores_{split}.json'
            for s in json.loads(p.read_text()):scores[(split,s['train_index'])]=s['sun_fit_mrad']
        for x in records:
            split=SPLIT[x['split']]
            key=(h,round(x['sun_elevation_deg'],3),round(x['sun_azimuth_deg'],2))
            matches=lookup.get(key,[])
            if not matches:
                matches=[item for candidate, items in lookup.items() if candidate[0]==h and abs(candidate[1]-key[1])<.002 and abs(candidate[2]-key[2])<.02 for item in items]
            assert len(matches)==1,(h,x['index'],key,matches)
            m=matches[0];time=datetime.fromisoformat(metadata[m['Id']]['DateTime']).astimezone(LOCAL)
            rows.append(dict(heliostat=h,id=m['Id'],split=split,index=x['index'],timestamp=time.timestamp(),local_time=time.isoformat(),sun_fit_mrad=scores[(split,x['index'])],max_possible_pct=x['max_possible_pct']))
    (OUT/'measurements.json').write_text(json.dumps(rows,indent=2))
    lines=['# Acquisition sessions for BA72, BE35 and BE25','',
           'Actual photos retained in the existing 50/20/20 benchmark, matched to PAINT metadata by heliostat and sun geometry. Times below are Europe/Amsterdam local times, converted from timezone-aware metadata.',
           'Sun-fit values are the previously saved per-photo Gaussian-width fits, not new fits or independent sun measurements.','',
           '| Heliostat | Retained photos | First acquisition | Last acquisition | Dates | All metadata measurements |',
           '|---|---:|---|---|---:|---:|']
    for h in HELIOSTATS:
        rr=sorted([r for r in rows if r['heliostat']==h],key=lambda r:r['timestamp'])
        lines.append(f'| {h} | {len(rr)} | {rr[0]["local_time"][:10]} | {rr[-1]["local_time"][:10]} | {len({r["local_time"][:10] for r in rr})} | {sum(m["HeliostatId"]==h for m in metadata.values())} |')
    lines+=['','## Groups available in the benchmark','',
            'Groups are nonoverlapping windows starting at the first acquisition in each group; their total duration is at most the stated window. This avoids chaining successive short gaps into a long session. Counts depend on that boundary convention.','',
            '| Maximum window | Groups with >=2 photos | Groups with >=2 heliostats | Groups with all 3 heliostats | Photos in groups with >=2 heliostats |',
            '|---|---:|---:|---:|---:|']
    for minutes in (5,10,30,60):
        groups=windows(rows,minutes)
        multi=[g for g in groups if len({r['heliostat'] for r in g})>=2]
        lines.append(f'| {minutes} minutes | {sum(len(g)>=2 for g in groups)} | {len(multi)} | {sum(len({r["heliostat"] for r in g})==3 for g in groups)} | {sum(len(g) for g in multi)} |')
    lines+=['','## Same-heliostat groups','', '| Heliostat | Groups >=2 photos within 10 minutes | Within 30 minutes | Within 60 minutes |','|---|---:|---:|---:|']
    for h in HELIOSTATS:
        rr=[r for r in rows if r['heliostat']==h]
        counts=[sum(len(g)>=2 for g in windows(rr,m)) for m in (10,30,60)]
        lines.append(f'| {h} | '+ ' | '.join(map(str,counts))+' |')
    groups=windows(rows,30)
    candidates=[g for g in groups if len({r['heliostat'] for r in g})>=2]
    candidates.sort(key=lambda g:(-len({r['heliostat'] for r in g}),-len(g),g[-1]['timestamp']-g[0]['timestamp']))
    lines+=['','## Example shared acquisition windows (up to 30 minutes)','',
            '| Date | Local time | Span | BA72: count / fitted sun range | BE35: count / fitted sun range | BE25: count / fitted sun range |','|---|---|---:|---|---|---|']
    for g in candidates[:12]:
        a=datetime.fromtimestamp(g[0]['timestamp'],LOCAL);b=datetime.fromtimestamp(g[-1]['timestamp'],LOCAL)
        cells=[]
        for h in HELIOSTATS:
            v=[r['sun_fit_mrad'] for r in g if r['heliostat']==h]
            cells.append(f'{len(v)} / {min(v):.2f}-{max(v):.2f} mrad' if v else '-')
        lines.append(f'| {a:%Y-%m-%d} | {a:%H:%M}-{b:%H:%M} | {(b-a).total_seconds()/60:.1f} min | '+' | '.join(cells)+' |')
    lines+=['','Close acquisition times identify candidate groups, but do not prove stable atmospheric conditions. A joint sunshape fit should still allow for time variation and retain heliostat-specific optical effects and camera effects separately. Grouping by the clock is an exploratory constraint, not a validated sun estimator.',
            'The existing dataset folder names use `test` for the original validation split and `val` for the original test split; the records preserve that pipeline convention.',
            '', 'Files: `measurements.json`, `sessions.png`.']
    (OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines),flush=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    colors={'BA72':'#7A4FBF','BE35':'#00A6D6','BE25':'#E8A317'}
    fig,axes=plt.subplots(2,1,figsize=(12,7),gridspec_kw={'height_ratios':[1,1.3]})
    for i,h in enumerate(HELIOSTATS):
        rr=[r for r in rows if r['heliostat']==h]
        axes[0].scatter([datetime.fromtimestamp(r['timestamp'],LOCAL) for r in rr],[i]*len(rr),s=13,color=colors[h],alpha=.65)
    axes[0].set_yticks(range(3),HELIOSTATS);axes[0].xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m',tz=LOCAL));axes[0].set_title('All retained real photos: acquisition dates')
    if candidates:
        chosen=candidates[0];t0=chosen[0]['timestamp']
        for h in HELIOSTATS:
            rr=[r for r in chosen if r['heliostat']==h]
            axes[1].scatter([(r['timestamp']-t0)/60 for r in rr],[r['sun_fit_mrad'] for r in rr],label=h,color=colors[h],s=55)
        day=datetime.fromtimestamp(t0,LOCAL)
        axes[1].set_title(f'One shared acquisition window: {day:%d %b %Y}, starting {day:%H:%M} local time')
        axes[1].set_xlabel('Minutes after first photo');axes[1].set_ylabel('Previously fitted sun width (mrad)');axes[1].legend()
    for ax in axes:ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Can nearby acquisition times constrain sunshape?\nClose times are candidates for shared conditions, not proof of identical sunshape',fontsize=13)
    fig.tight_layout();fig.savefig(OUT/'sessions.png',dpi=160)


if __name__=='__main__':main()
