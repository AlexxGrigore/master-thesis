"""Select ten real acquisition groups for a larger shared-sun experiment.

Use only the existing real-data comparison set and the 50/20/20 benchmark.
Select nonoverlapping <=30-minute windows with 10-20 available observations
and at least two heliostats. Rank by heliostat diversity, then photo count,
then chronological order; no image-fit outcome enters the selection.
"""
from collections import Counter
import csv
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[3]
PAINT=ROOT/'datasets/paint'
BENCH=PAINT/'benchmark_split-balanced_train-50_validation-20'
OUT=ROOT/'new_outputs/realdata_controls/sun_group_expanded'
LOCAL=ZoneInfo('Europe/Amsterdam')


def group_windows(rows):
    """Partition observations into windows with total span <=30 minutes."""
    groups=[]
    for row in sorted(rows,key=lambda r:(r['timestamp'],r['id'])):
        if not groups or row['timestamp']-groups[-1][0]['timestamp']>1800:
            groups.append([row])
        else:groups[-1].append(row)
    return groups


def main():
    """Verify source files and save a transparent, outcome-independent selection."""
    OUT.mkdir(parents=True,exist_ok=True)
    allowed={p.stem for p in (ROOT/'new_outputs/realdata_centroid_shift').glob('*.json')}
    allowed.discard('AC25')
    with (PAINT/'splits/benchmark_split-balanced_train-50_validation-20.csv').open() as f:
        membership={r['Id']:r for r in csv.DictReader(f) if r['HeliostatId'] in allowed}
    rows=[];missing=[];invalid_target=[]
    with (PAINT/'metadata/calibration_metadata_all_heliostats.csv').open() as f:
        for meta in csv.DictReader(f):
            if meta['Id'] not in membership:continue
            source=membership[meta['Id']];split=source['Split']
            cal=BENCH/'calibration_properties'/split/f'{meta["Id"]}-calibration-properties.json'
            flux=BENCH/'flux_image'/split/f'{meta["Id"]}-flux.png'
            if not cal.exists() or not flux.exists():
                missing.append(meta['Id']);continue
            properties=json.loads(cal.read_text())
            if properties['target_name']=='receiver':
                invalid_target.append(meta['Id']);continue
            time=datetime.fromisoformat(meta['DateTime']).astimezone(LOCAL)
            rows.append(dict(id=meta['Id'],heliostat=meta['HeliostatId'],benchmark_split=split,
                             timestamp=time.timestamp(),local_time=time.isoformat(),
                             calibration_path=str(cal),flux_path=str(flux),
                             sun_azimuth=properties['sun_azimuth'],sun_elevation=properties['sun_elevation'],
                             target_name=properties['target_name']))
    assert len({r['id'] for r in rows})==len(rows),'Duplicate measurement identifiers'
    windows=group_windows(rows)
    eligible=[g for g in windows if 10<=len(g)<=20 and len({r['heliostat'] for r in g})>=2]
    eligible.sort(key=lambda g:(-len({r['heliostat'] for r in g}),-len(g),g[0]['timestamp']))
    selected=sorted(eligible[:10],key=lambda g:g[0]['timestamp'])
    assert len(selected)==10, f'Only {len(selected)} eligible groups'
    manifest=[]
    for i,group in enumerate(selected,1):
        counts=Counter(r['heliostat'] for r in group)
        manifest.append(dict(group=i,photo_count=len(group),heliostat_count=len(counts),
                             start_local=group[0]['local_time'],end_local=group[-1]['local_time'],
                             span_minutes=(group[-1]['timestamp']-group[0]['timestamp'])/60,
                             counts_per_heliostat=dict(sorted(counts.items())),photos=group))
    (OUT/'groups.json').write_text(json.dumps(manifest,indent=2))
    total=sum(g['photo_count'] for g in manifest)
    heliostats=sorted({r['heliostat'] for g in manifest for r in g['photos']})
    stats=dict(available_benchmark_measurements=len(rows),missing_source_files=len(missing),
               receiver_target_exclusions=len(invalid_target),windows_at_least_ten=sum(len(g)>=10 for g in windows),
               eligible_windows=len(eligible),selected_groups=10,selected_photos=total,
               selected_heliostats=heliostats)
    (OUT/'selection_summary.json').write_text(json.dumps(stats,indent=2))
    lines=['# Ten real acquisition groups for a larger shared-sun test','',
           'Selection only: this larger simulation experiment has not been generated or launched. Groups are drawn from the existing real-data comparison heliostats and the nominal 50/20/20 benchmark.',
           'Available source calibration JSON and flux PNG files were checked. This is a file-availability and target check, not a measurement-quality filter; no photo was accepted/rejected based on a fitted sun width, model residual, or desired outcome.',
           'Thirty-minute windows are nonoverlapping, anchored at the first remaining acquisition. Windows must contain 10-20 available photos and at least two heliostats. Choose ten by highest heliostat diversity, then photo count, then chronological order. Keep every photo in the selected window; no duplication or invented observation geometry.',
           f'**Selected: 10 groups, {total} real observation geometries, {len(heliostats)} distinct heliostats.**',
           f'Source checks: {len(rows)} available records, {len(missing)} missing-file records, {len(invalid_target)} receiver-target records excluded. There are {len(eligible)} eligible windows under the stated rule.',
           '', '| Group | Local date | Local time | Photos | Heliostats | Span | Largest contribution from one heliostat |',
           '|---|---|---|---:|---:|---:|---:|']
    for g in manifest:
        lines.append(f'| {g["group"]} | {g["start_local"][:10]} | {g["start_local"][11:16]}-{g["end_local"][11:16]} | {g["photo_count"]} | {g["heliostat_count"]} | {g["span_minutes"]:.1f} min | {max(g["counts_per_heliostat"].values())} |')
    lines+=['','## Interpretation and next experiment','',
            'These are genuine time groups in the available benchmark, rather than twenty synthetic samples invented for the initial three heliostats. Repeated photos from one heliostat are retained and are not equivalent to additional independent heliostats.',
            'The benchmark is subsampled from the acquisition archive; these counts describe this available benchmark rather than every image captured at the plant. No attempt was made to optimize window boundaries to maximize group sizes.',
            'A 30-minute window is a working shared-sunshape assumption, not evidence that the atmosphere was stable. The simulated recovery test can assign one known width to each group; real-data fitting must inspect disagreement and temporal variation.',
            f'If the same matched-twin synthetic design is authorized, it would require {total} clean and {total} maximum-blocked images ({2*total} unique images), reused across zero, approximately 25%, approximately 50%, and all photos blocked. Blocked percentages inside individual images would be measured maxima over the fixed tilt grid, not the percentage of photos replaced.',
            'Before generating those images, confirm that each selected geometry has a usable calibrated target and a loadable deflectometry neighbourhood; record any geometry with no feasible blocking rather than quietly replacing it.',
            '', '## Helio­stats represented', '', ', '.join(heliostats),
            '', 'Exact membership, original split names, acquisition times and source paths are saved in `groups.json`.']
    (OUT/'GROUPS.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines[:22]),flush=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(11,6.5))
    labels=[]
    for i,g in enumerate(manifest):
        start=g['photos'][0]['timestamp'];times=[(p['timestamp']-start)/60 for p in g['photos']]
        ax.plot([min(times),max(times)],[i,i],color='#b7b7b7',lw=2)
        ax.scatter(times,[i]*len(times),s=29,color='#00A6D6',edgecolors='white',linewidths=.4,zorder=3)
        labels.append(f'G{g["group"]}: {g["start_local"][:10]}, {g["start_local"][11:16]}')
        ax.text(30.5,i,f'{g["photo_count"]} photos / {g["heliostat_count"]} heliostats',va='center',fontsize=10)
    ax.set_yticks(range(10),labels);ax.invert_yaxis();ax.set_xlim(-.8,41)
    ax.set_xticks(range(0,31,5));ax.set_xlabel('Minutes after first acquisition in the group')
    ax.set_title(f'Ten actual acquisition groups: {total} photos across {len(heliostats)} heliostats\nEach dot is one measurement; groups span at most 30 minutes (local times)')
    ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='y',length=0)
    fig.tight_layout();fig.savefig(OUT/'group_timeline.png',dpi=170)


if __name__=='__main__':main()
