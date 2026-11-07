"""Score worst-case BA72 photos across eight draws, then update the figure."""
import concurrent.futures
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from PIL import Image
import gain_score as gs


def draw_scores(draw):
    """Render and save the blocked worst-case photos for one draw."""
    gs._imports()
    logging.disable(logging.INFO)
    r = gs.hd.renderer()
    rows = [r.hg.names.index(n) for n in gs.bm.REAL_BLOCKERS]
    base = gs.bm.root(draw) / 'pmax90'
    fits = {x['train_index']: x for x in json.loads((base / 'scores_train.json').read_text())}
    truth = json.loads((base / 'truth_train.json').read_text())
    dest = gs.OUT / f'worst_draw{draw}.json'
    out = json.loads(dest.read_text()) if dest.exists() else []
    done = {x['k'] for x in out}
    jac = {}
    for t in truth:
        k = t['train_index']
        if not t['blocked'] or k in done:
            continue
        folder = base / 'dataset' / 'train' / 'BA72' / f'{k:04d}'
        cal = json.loads((folder / 'calibration_properties.json').read_text())
        img = np.asarray(Image.open(folder / 'flux_image.png'), dtype=np.float32) / 255
        x = gs.photo_gain(r, cal, img, fits[k]['sun_fit_mrad'], None, None, rows, jac)
        x.update(draw=draw, k=k, variant='pmax90', true_pct=t['blocked_pct'])
        out.append(x)
        tmp = dest.with_suffix('.tmp')
        tmp.write_text(json.dumps(out))
        tmp.replace(dest)
        print(f'draw {draw} photo {k}: {x["gain"]:+.6f}; completed {len(out)}', flush=True)
    assert len(out) == sum(t['blocked'] for t in truth)


def launch(draw):
    """Launch one resumable draw with its own log."""
    env = dict(os.environ, BLOCKMIX_HID='BA72', BLOCKMIX_TAG='ba72_hr', BLOCKMIX_SCREEN='', MPLCONFIGDIR='/private/tmp/thesis-mpl')
    with (gs.OUT / f'worst_draw{draw}.log').open('a') as log:
        subprocess.run([sys.executable, __file__, str(draw)], env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    return draw


if __name__ == '__main__':
    if len(sys.argv) > 1:
        draw_scores(int(sys.argv[1]))
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            for d in pool.map(launch, range(8)):
                print(f'Draw {d} complete', flush=True)
        subprocess.run([sys.executable, str(Path(__file__).with_name('gain_ba72_three_groups.py'))], check=True)
