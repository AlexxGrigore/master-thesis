"""Render a fixed BA72 pose with and without the obstruction from the facet example."""
from pathlib import Path
import json
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import loss_axis_bias as lab
from blocking_utils import aimed_neighbour_surfaces
from heliostat_context import target_plate_dimensions
from be25_centroid_scatter_no_blocking import calibrated_sunshape_std_mrad
from artist_extensions.contour_loss import ContourExtractor


def main():
    """Save paired raw/preprocessed data and a slide-ready contour comparison."""
    torch.set_num_threads(2)
    device = torch.device('cpu')
    lab.SURFACE_POINTS = 25
    lab.PREPROC, lab.PREPROC_ROUNDS, lab.PREPROC_SIGMA = 'denoise', 2, 4.5
    out = Path(__file__).resolve().parents[3] / 'new_outputs/BA72/preprocessed_contour_comparison'
    out.mkdir(parents=True, exist_ok=True)
    sun = torch.tensor([0.037787847220897675, 0.4960194528102875, -0.8674888014793396, 0.0])
    std = calibrated_sunshape_std_mrad('BA72')
    w = lab.World('BA72', 'real', False, std, 10, 7, device)
    w.load_theta()
    motors = w.motors_for(sun)
    width, height = target_plate_dimensions(w.scenario, w.target_index)
    rows = [w.hg.names.index(h) for h in ['AZ70', 'AZ71']]
    surfaces = aimed_neighbour_surfaces(w.hg, w.scenario, sun, w.target_index, device,
                                       fixed_tilt_rows=rows, fixed_tilt=0.0)
    w._surfaces[0] = surfaces
    extractor = ContourExtractor(tau=0.58, eta=70, smoothing_rounds=2,
                                 gaussian_sigma=3, gaussian_kernel_size=13)
    saved, stats = {}, []
    with torch.no_grad():
        _, hit = w.reflection_axis(sun[None], motors)
        # Plot coordinate e follows bitmap columns, as viewed facing the tower; u is physical up.
        axis = np.array([width/2 - float(hit[0,0]-w.target_center[0]),
                         height/2 + float(hit[0,2]-w.target_center[2])])
        for name, blocked in [('unblocked', False), ('blocked', True)]:
            w.blocking = blocked
            raw, fraction = w.render(0, sun, motors)
            pp = lab.preprocess(raw)
            c = extractor(pp[None])[0].numpy()
            f = pp.numpy()
            yy, xx = np.indices(f.shape)
            centroid = [float(((xx+0.5)*width/256*f).sum()/f.sum()),
                        float(((256-yy-0.5)*height/256*f).sum()/f.sum())]
            # Ridge of the actual soft contour; omit columns with negligible edge response.
            peak = c.max(axis=0)
            ridge = c.argmax(axis=0).astype(float)
            ridge[peak < 0.1*c.max()] = np.nan
            curve = height-(ridge+0.5)*height/256
            saved.update({name+'_raw': raw.numpy(), name+'_preprocessed': f,
                          name+'_soft_contour': c, name+'_contour_u_m': curve})
            stats.append(dict(condition=name, blocked_fraction=fraction, centroid_m=centroid))
    shift = 1000*np.linalg.norm(np.array(stats[1]['centroid_m'])-stats[0]['centroid_m'])
    x = (np.arange(256)+0.5)*width/256
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), layout='constrained')
    for ax, name, label, st in zip(axes, ['unblocked','blocked'], ['Unblocked','Blocked'], stats):
        im = ax.imshow(saved[name+'_preprocessed'], extent=[0,width,0,height], origin='upper',
                       cmap='inferno', vmin=0, vmax=1)
        if name == 'blocked':
            ax.plot(x, saved['unblocked_contour_u_m'], '--', color='white', lw=2)
        ax.plot(x, saved[name+'_contour_u_m'], color='#24d7e8', lw=2.2)
        ax.scatter(*st['centroid_m'], marker='o', s=90, c='#24d7e8', edgecolors='black', zorder=5)
        ax.scatter(*axis, marker='+', s=180, linewidths=2.5, c='white', zorder=6)
        ax.set(xlim=(0,width), ylim=(0,height), xlabel='Target horizontal position [m]',
               ylabel='Target height [m]', title=f'{label} · {st["blocked_fraction"]:.1%} of rays blocked')
        ax.set_aspect('equal')
    handles = [Line2D([],[],color='#24d7e8',lw=2,label='Extracted upper contour'),
               Line2D([],[],color='gray',ls='--',lw=2,label='Unblocked reference'),
               Line2D([],[],marker='o',color='#24d7e8',ls='',markeredgecolor='black',label='Flux centroid'),
               Line2D([],[],marker='+',color='gray',ls='',markersize=10,label='True reflection axis')]
    fig.legend(handles=handles, loc='outside lower center', ncol=4, frameon=False)
    fig.colorbar(im, ax=axes, shrink=0.85, label='Preprocessed relative intensity')
    fig.suptitle('BA72 · fixed mirror pose and sun direction', fontsize=17)
    for ext in ['png','pdf']:
        fig.savefig(out/f'ba72_contour_comparison.{ext}', dpi=200)
    np.savez_compressed(out/'flux_data.npz', **saved, axis_hit_plot_m=axis, motors=motors.numpy(), sun=sun.numpy())
    metadata = dict(sun_direction=sun.tolist(), sunshape_std_mrad=std, surface_points_per_facet=[25,25],
                    rays_per_point=10, seed=7, bitmap=[256,256], axis_hit_plot_m=axis.tolist(),
                    conditions=stats, centroid_displacement_mm=shift,
                    blocker_setup='AZ70/AZ71 vertical; remaining neighbours aimed as in the existing facet script')
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2))
    (out/'README.md').write_text(f'''# BA72 upper-contour comparison

New paired renders at the exact sun direction from the existing facet figure. BA72 motors and kinematics are fixed; no optimization. Deflectometry, calibrated sunshape {std:.4f} mrad, 25×25 points per facet, 10 rays per point, 256×256 bitmap, shared seed 7.

Displayed images: min-max → two bilinear ×2 up/down rounds → separable Gaussian σ=4.5 (29 pixels) → min-max. Each image is normalized separately. No additional display smoothing. Native bitmap orientation (row zero at the top). Both panels display the full target extent ({width:.2f} × {height:.2f} m), without cropping.

Contour: existing ContourExtractor, threshold 0.58, eta 70, two internal interpolation rounds and σ=3 (13-pixel kernel). The plotted line is its strongest response per column, excluding columns below 10% of the global contour response. The full soft contour is saved. Dashed line: unblocked reference.

Blocking: AZ70/AZ71 vertical, other neighbours aimed as in the earlier facet script; exact blocking filter. Unblocked render disables blocking entirely. Blocked fraction: {stats[1]['blocked_fraction']:.2%}. Centroid displacement after preprocessing: {shift:.1f} mm.

The true-axis marker comes from forward kinematics at the recorded motors and ray/target-plane intersection, not the requested aim point. Target horizontal coordinates follow bitmap columns, as seen facing the tower.

This is a single-seed illustration, not a numerical/extraction variability test. Relative normalization and extraction can contribute to contour motion; it does not isolate geometric contour motion from those effects.
''')
    print(json.dumps(metadata,indent=2))
    print(out)

if __name__ == '__main__':
    main()
