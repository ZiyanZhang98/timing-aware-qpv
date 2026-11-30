"""Resolve Figure 5's small added areas without spatial hit-count quantization.

The legacy experiment is preserved. This study reuses its deployment and timing
streams, replacing spatial Monte Carlo by analytic ellipse/ray intersections.
Only the restricted, equal-speed timing profile is supported. Each sampled
realization must contain the nominal prover, making every radial section an
interval; otherwise this implementation refuses to integrate it.
"""
import argparse
import json
import hashlib
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .qdnl_phase_scalability import (
    LiteratureTimingParameters, SOURCE_INDEX, _random_deployment, _calibrate,
    _draw_residuals, _honest_rates, _write_csv,
)


SLACKS = np.array([0., .25, .5, .75, 1., 1.25, 1.5, 1.75, 2., 3.,
                   5., 10., 25., 50., 100., 250.])
STRESSES = np.array([0., .5, 1., 2., 4.])


def ellipse_radii(origin, directions, first, second, lengths):
    """Positive exit distances for confocal ellipses containing origin.

    lengths has arbitrary leading dimensions; the last returned dimension is
    ray direction. Coincident foci reduce to the circle case.
    """
    focal = second - first
    distance = np.linalg.norm(focal)
    axis = focal / distance if distance > 0 else np.array([1., 0.])
    normal = np.array([-axis[1], axis[0]])
    center = (first + second) / 2
    displacement = origin - center
    if np.any(lengths < np.linalg.norm(origin-first) + np.linalg.norm(origin-second)):
        raise ValueError('A timing realization excludes the radial origin.')
    major2 = (lengths[..., None] / 2) ** 2
    minor2 = major2 - (distance / 2) ** 2
    if np.any(minor2 <= 0):
        raise ValueError('Degenerate ellipse is unsupported.')
    u, v = directions @ axis, directions @ normal
    d, e = displacement @ axis, displacement @ normal
    aa = u*u / major2 + v*v / minor2
    bb = 2 * (d*u / major2 + e*v / minor2)
    cc = d*d / major2 + e*e / minor2 - 1
    root = np.sqrt(np.maximum(0., bb*bb - 4*aa*cc))
    # Rationalized positive root avoids subtracting nearly equal numbers.
    return np.where(bb >= 0, -2*cc / np.maximum(bb+root, 1e-300),
                    (-bb+root) / (2*aa))


def domain_radii(dep, directions, half_width=500.):
    """Clip rays to the original square intersected with verifier triangle."""
    radius = half_width / np.max(np.abs(directions), axis=1)
    p, triangle = dep['prover'], dep['verifiers']
    for i in range(3):
        start, end = triangle[i], triangle[(i+1) % 3]
        edge = end-start
        cross_p = edge[0]*(p-start)[1] - edge[1]*(p-start)[0]
        cross_u = edge[0]*directions[:, 1] - edge[1]*directions[:, 0]
        crossing = cross_u * cross_p < 0
        candidate = np.full(len(directions), np.inf)
        candidate[crossing] = -cross_p / cross_u[crossing]
        radius = np.minimum(radius, candidate)
    return radius


def danger_radii(dep, release, observation, slacks, allowance, params, directions,
                 risk=.05):
    """Empirical >=risk region boundary: kth largest realized radial boundary."""
    slacks = np.asarray(slacks, dtype=float)
    v, p = dep['verifiers'], dep['prover']
    distance = np.linalg.norm(v-p, axis=1)
    sends = (-distance[SOURCE_INDEX][None, :] / params.honest_speed_m_s * 1e9
             - params.channel_excess_ns + release)
    # Q and X0 share their source, so only the later release constrains fusion.
    source = np.column_stack([sends[:, :2].max(axis=1), sends[:, 2:]])
    deadline = (params.honest_processing_ns
                + distance[None, :] / params.honest_speed_m_s * 1e9
                + params.channel_excess_ns + params.cable_excess_ns
                + allowance - observation)
    radius = np.full((len(slacks), len(release), len(directions)), np.inf)
    for i in range(3):
        for j in range(i, 3):
            # Two directed input/output pairs share the same ellipse foci.
            available = np.minimum(deadline[:, j]-source[:, i],
                                   deadline[:, i]-source[:, j])
            lengths = ((slacks[:, None] + available[None, :]
                        - params.attack_processing_ns) * params.attack_speed_m_s * 1e-9)
            radius = np.minimum(radius, ellipse_radii(p, directions, v[i], v[j], lengths))
    index = len(release) - math.ceil(risk * len(release))
    return np.partition(radius, index, axis=1)[:, index, :]


def run(deployments=1000, rays=256, seed=72901, refinement_deployments=100):
    params = LiteratureTimingParameters()
    angles = (np.arange(rays)+.5) * (2*np.pi/rays)
    directions = np.column_stack([np.cos(angles), np.sin(angles)])
    # Interleaved half-resolution quadrature checks angular integration error.
    retention = np.zeros((deployments, len(STRESSES), len(SLACKS)))
    area = np.zeros_like(retention)
    fraction = np.zeros_like(retention)
    calibration = np.zeros((deployments, len(STRESSES), 2))
    errors = []
    max_radii = []
    started = time.perf_counter()
    for di, child in enumerate(np.random.SeedSequence(seed).spawn(deployments)):
        rng = np.random.default_rng(child)
        # Keep the legacy 512-probe RNG consumption, even though integration
        # no longer uses these probes, so timing/candidate draws stay paired.
        dep = _random_deployment(rng, 16, 512)
        cap = domain_radii(dep, directions)
        domain_area = np.pi * np.mean(np.maximum(cap**2 - 10.**2, 0.))
        baseline = None
        for mi, stress in enumerate(STRESSES):
            align, allowance = _calibrate(stress, params, seed+di*100+mi)
            calibration[di, mi] = align, allowance
            release, obs = _draw_residuals(rng, 64, stress, params)
            rates = _honest_rates(dep, release, obs, SLACKS, align, allowance, params)
            retention[di, mi] = np.mean(rates >= params.vvs_threshold, axis=1)
            radii = danger_radii(dep, release, obs, SLACKS, allowance, params, directions)
            max_radii.append(float(radii.max()))
            radii = np.minimum(radii, cap)
            occupied = np.maximum(radii**2 - 10.**2, 0.)
            if baseline is None:
                baseline = occupied[0].copy()
            added = np.maximum(occupied-baseline, 0.)
            area[di, mi] = np.pi * added.mean(axis=1)
            fraction[di, mi] = area[di, mi]/domain_area
            if di < refinement_deployments:
                coarse = np.pi * added[:, ::2].mean(axis=1)
                errors.extend(np.abs(coarse-area[di, mi]).tolist())
        if (di+1) % 50 == 0 or di+1 == deployments:
            print(f'{di+1}/{deployments} deployments; {time.perf_counter()-started:.1f}s', flush=True)
    rows = []
    sweet = []
    for mi, stress in enumerate(STRESSES):
        q10 = np.quantile(retention[:, mi], .1, axis=0)
        feasible = np.flatnonzero(q10 >= .95)
        wi_star = int(feasible[0]) if len(feasible) else None
        sweet.append(dict(stress_multiplier=float(stress),
                          slack_ns=None if wi_star is None else float(SLACKS[wi_star]),
                          preceding_tested_slack_ns=None if wi_star in (None, 0) else float(SLACKS[wi_star-1]),
                          median_added_area_m2=None if wi_star is None else float(np.median(area[:, mi, wi_star]))))
        for wi, slack in enumerate(SLACKS):
            a = area[:, mi, wi]
            rows.append(dict(stress_multiplier=float(stress), extra_slack_ns=float(slack),
                             vvs_retention_q10=float(q10[wi]),
                             vvs_retention_median=float(np.median(retention[:, mi, wi])),
                             added_area_m2_median=float(np.median(a)),
                             added_area_m2_q10=float(np.quantile(a, .1)),
                             added_area_m2_q90=float(np.quantile(a, .9)),
                             danger_area_median=float(np.median(fraction[:, mi, wi])),
                             danger_emergence_probability=float(np.mean(fraction[:, mi, wi] > .005)),
                             calibrated_slack_ns=float(np.median(calibration[:, mi, 1]))))
    summary = dict(parameters=asdict(params), deployments=deployments, states_per_deployment=64,
                   source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   numpy_version=np.__version__,
                   rays=rays, seed=seed, synthetic_not_measured=True,
                   method='analytic ellipse-ray intersections; empirical 5% feasibility boundary; angular midpoint quadrature',
                   domain='1 km square intersected with verifier triangle, excluding 10 m guard disk',
                   baseline='same deployment, stress=0 and extra slack=0',
                   sweet_point_definition='smallest tested slack with lower-decile candidate retention >=0.95; each retained candidate has empirical honest success >=0.95',
                   sweet_point_scope='empirical operating point on tested grid, not a security certificate or continuous optimum',
                   sweet_points=sweet, metrics=rows, extra_slacks_ns=SLACKS.tolist(),
                   stress_multipliers=STRESSES.tolist(),
                   angular_check=dict(deployments=min(deployments, refinement_deployments),
                                      coarse_rays=(rays+1)//2, fine_rays=rays,
                                      max_absolute_area_difference_m2=float(max(errors, default=0)),
                                      q99_absolute_area_difference_m2=float(np.quantile(errors, .99)) if errors else 0.),
                   max_unclipped_radius_m=max(max_radii),
                   seconds=time.perf_counter()-started)
    return summary, area, retention


def plot(summary, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import SymLogNorm
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.size': 9, 'axes.labelsize': 9, 'pdf.fonttype': 42})
    fig = plt.figure(figsize=(13.4, 4.65), layout='constrained')
    grid = fig.add_gridspec(2, 3, height_ratios=[1, .15],
                           width_ratios=[1, 1.18, 1.16])
    axes = [fig.add_subplot(grid[0, i]) for i in range(3)]
    footer = [fig.add_subplot(grid[1, i]) for i in range(3)]
    rows = summary['metrics']
    low = [x for x in summary['extra_slacks_ns'] if x <= 2]
    z = np.array([[next(r['vvs_retention_q10'] for r in rows
                       if r['stress_multiplier'] == s and r['extra_slack_ns'] == w)
                   for w in low] for s in STRESSES])
    im = axes[0].imshow(z, origin='lower', aspect='auto', vmin=0, vmax=1, cmap='viridis',
                        extent=(-.125, 2.125, -.5, 4.5))
    axes[0].set(xticks=[0, .5, 1, 1.5, 2], yticks=range(5),
                yticklabels=[f'{s:g}' for s in STRESSES],
                xlabel='Extra reply slack (ns)', ylabel='Stress factor',
                title='(a) Honest retention: low-slack detail')
    fig.colorbar(im, cax=footer[0], orientation='horizontal',
                 label='10th-percentile retained fraction', ticks=[0, .5, .95, 1])
    footer[0].set_xticklabels(['0', '0.5', '0.95', '1'])
    footer[0].tick_params(labelsize=8)
    footer[0].get_xticklabels()[-2].set_ha('right')
    footer[0].get_xticklabels()[-1].set_ha('left')
    slacks = summary['extra_slacks_ns']
    area_grid = np.array([[next(r['added_area_m2_median'] for r in rows
                               if r['stress_multiplier'] == s and r['extra_slack_ns'] == w)
                          for w in slacks] for s in STRESSES])
    area_im = axes[1].imshow(area_grid, origin='lower', aspect='auto',
                             cmap='magma', interpolation='nearest',
                             norm=SymLogNorm(linthresh=100, vmin=0, vmax=25000, base=10))
    shown_slacks = [0, .25, .5, 1, 2, 10, 50, 250]
    axes[1].set(xticks=[slacks.index(w) for w in shown_slacks],
                xticklabels=[f'{w:g}' for w in shown_slacks],
                yticks=range(len(STRESSES)), yticklabels=[f'{s:g}' for s in STRESSES],
                xlabel='Extra reply slack (ns; discrete settings)', ylabel='Stress factor',
                title='(b) Median added danger-zone area')
    axes[1].tick_params(axis='x', labelsize=8)
    # Equal-width cells denote sampled settings, not equal numerical increments.
    axes[1].set_xticks(np.arange(len(slacks)+1)-.5, minor=True)
    axes[1].set_yticks(np.arange(len(STRESSES)+1)-.5, minor=True)
    axes[1].grid(which='minor', color='white', alpha=.16, linewidth=.5)
    axes[1].tick_params(which='minor', bottom=False, left=False)
    area_bar = fig.colorbar(area_im, cax=footer[1], orientation='horizontal',
                           ticks=[0, 100, 1000, 5000, 25000],
                           label='Median added area (m²; symlog color scale)')
    area_bar.set_ticklabels(['0', '100', '1,000', '5,000', '25,000'])
    area_bar.minorticks_off()
    footer[1].tick_params(labelsize=8)
    for mi, s in enumerate(STRESSES):
        curve = [r for r in rows if r['stress_multiplier'] == s]
        point = summary['sweet_points'][mi]
        if point['slack_ns'] is not None:
            star = point['slack_ns']
            axes[0].plot(star, mi, '*', ms=10, color='white', mec='black', mew=.65)
            axes[1].plot(slacks.index(star), mi, '*', ms=10,
                         color='white', mec='black', mew=.65)
            failed = [r['extra_slack_ns'] for r in curve
                      if r['extra_slack_ns'] < star and r['vvs_retention_q10'] < .95]
            if failed:
                last_failed = max(failed)
                axes[2].hlines(mi, last_failed, star, color='#0072B2',
                               linewidth=10, alpha=.2, zorder=2)
                axes[2].plot(last_failed, mi, 'o', ms=6, mfc='white',
                             mec='#444444', mew=1.2, zorder=3)
            axes[2].plot(star, mi, '*', ms=12, color='#0072B2',
                         mec='black', mew=.6, zorder=4)
            label = f"{star:g} ns · {point['median_added_area_m2']:.0f} m²"
            if star == 0:
                label += '\nAlready meets target'
            axes[2].annotate(label, xy=(star, mi), xytext=(12, 0),
                             textcoords='offset points', va='center', fontsize=8.5)
        else:
            axes[2].text(.02, mi, 'No tested setting meets target', va='center', fontsize=8.5)
    axes[2].set(xticks=[0, .25, .5, .75], xticklabels=['0', '0.25', '0.50', '0.75'],
                yticks=range(len(STRESSES)), yticklabels=[f'{s:g}' for s in STRESSES],
                xlabel='Extra reply slack (ns)', ylabel='Stress factor',
                title='(c) Minimum feasible slack and added area',
                xlim=(-.045, .93), ylim=(-.5, len(STRESSES)-.5))
    axes[2].grid(alpha=.15)
    axes[2].set_axisbelow(True)
    footer[2].set_axis_off()
    footer[2].legend(handles=[
        Line2D([], [], marker='o', mfc='white', mec='#444444', linestyle='none',
               label='Last tested slack below target'),
        Line2D([], [], marker='*', ms=10, mfc='#0072B2', mec='black', linestyle='none',
               label='Sweet point: first tested slack meeting target'),
        Line2D([], [], color='#0072B2', linewidth=7, alpha=.2,
               label='Unresolved grid interval (not a confidence interval)'),
    ], loc='center left', frameon=False, fontsize=8, borderaxespad=0,
       handletextpad=.6, labelspacing=.35)
    fig.get_layout_engine().set(w_pad=.04, h_pad=.04)
    fig.savefig(out/'figure5_revised.png', dpi=220)
    fig.savefig(out/'figure5_revised.pdf')
    plt.close(fig)


def publication_panels(summary, out):
    """Export equal-size, title-free panels at their final two-column print size."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import SymLogNorm
    from matplotlib import font_manager

    font_manager.fontManager.addfont('/System/Library/Fonts/Supplemental/Arial.ttf')
    plt.rcParams.update({'font.family': 'Arial', 'font.size': 9,
                         'axes.labelsize': 9, 'xtick.labelsize': 8.5,
                         'ytick.labelsize': 9, 'pdf.fonttype': 42,
                         'axes.linewidth': .65, 'xtick.major.width': .65,
                         'ytick.major.width': .65})
    out.mkdir(parents=True, exist_ok=True)
    rows = summary['metrics']
    slacks = summary['extra_slacks_ns']
    low = [w for w in slacks if w <= 2]
    metrics = {(r['stress_multiplier'], r['extra_slack_ns']): r for r in rows}
    for panel in 'abc':
        # Identical page boxes and axis positions preserve alignment in LaTeX.
        fig = plt.figure(figsize=(2.30, 2.90))
        ax = fig.add_axes([.22, .37, .75, .61])
        ax.set(yticks=range(len(STRESSES)), yticklabels=[f'{s:g}' for s in STRESSES],
               ylabel='Stress factor', xlabel='Extra reply slack (ns)')
        ax.tick_params(pad=2, length=2.5)
        ax.xaxis.labelpad = 3
        ax.yaxis.labelpad = 2
        if panel in 'ab':
            settings = low if panel == 'a' else slacks
            key = 'vvs_retention_q10' if panel == 'a' else 'added_area_m2_median'
            z = np.array([[metrics[s, w][key] for w in settings] for s in STRESSES])
            norm = matplotlib.colors.Normalize(0, 1) if panel == 'a' else SymLogNorm(
                linthresh=100, vmin=0, vmax=25000, base=10)
            # pcolormesh retains the heatmap cells as vector rectangles.
            mesh = ax.pcolormesh(np.arange(len(settings)+1)-.5,
                                 np.arange(len(STRESSES)+1)-.5, z,
                                 cmap='viridis' if panel == 'a' else 'magma',
                                 norm=norm, linewidth=0, rasterized=False)
            shown = [0, .5, 1, 1.5, 2] if panel == 'a' else [0, .5, 2, 10, 250]
            ax.set(xticks=[settings.index(w) for w in shown],
                   xticklabels=[f'{w:g}' for w in shown],
                   xlim=(-.5, len(settings)-.5), ylim=(-.5, len(STRESSES)-.5))
            cax = fig.add_axes([.22, .165, .75, .045])
            ticks = [0, .5, 1] if panel == 'a' else [0, 100, 1000, 25000]
            cb = fig.colorbar(mesh, cax=cax, orientation='horizontal', ticks=ticks)
            cb.minorticks_off()
            cb.set_ticklabels(['0', '0.5', '1'] if panel == 'a' else ['0', '100', '1k', '25k'])
            cax.tick_params(labelsize=8.5, pad=2, length=2)
            cax.get_xticklabels()[-1].set_ha('right')
            if panel == 'b':
                ax.get_xticklabels()[-1].set_ha('right')
            # Use the same footer text baseline as the final legend item in (c).
            fig.text(.595, .035, '10th-percentile retention' if panel == 'a'
                     else 'Median added area (m²)', ha='center', va='center', fontsize=9)
        else:
            ax.set(xlim=(-.07, 1.0), ylim=(-.5, len(STRESSES)-.5),
                   xticks=[0, .25, .5], xticklabels=['0', '0.25', '0.50'])
            ax.grid(axis='x', color='#cccccc', linewidth=.5, alpha=.6)
            ax.set_axisbelow(True)
            legend_ax = fig.add_axes([.02, .015, .96, .225])
            legend_ax.set(xlim=(0, 1), ylim=(0, 1))
            legend_ax.set_axis_off()
            legend_ax.plot(.07, .88, 'o', mfc='white', mec='#444444', ms=4.5)
            legend_ax.plot(.07, .48, '*', mfc='#0072B2', mec='black', ms=8, mew=.5)
            legend_ax.plot([.015, .125], [.09, .09], color='#0072B2', lw=7, alpha=.2)
            for height, label in zip([.88, .48, .09],
                                     ['Last tested below target', 'Minimum feasible slack',
                                      'Unresolved grid interval']):
                legend_ax.text(.17, height, label, fontsize=8.5, va='center')
        for mi, point in enumerate(summary['sweet_points']):
            star = point['slack_ns']
            if star is None:
                continue
            if panel in 'ab':
                ax.plot(settings.index(star), mi, '*', ms=7,
                        mfc='white', mec='black', mew=.5)
            else:
                failed = [w for w in slacks if w < star and
                          metrics[STRESSES[mi], w]['vvs_retention_q10'] < .95]
                if failed:
                    left = max(failed)
                    ax.hlines(mi, left, star, color='#0072B2', lw=7, alpha=.2)
                    ax.plot(left, mi, 'o', ms=4.5, mfc='white', mec='#444444', mew=.9)
                ax.plot(star, mi, '*', ms=8, mfc='#0072B2', mec='black', mew=.5)
                ax.annotate(f"{star:g} ns\n{point['median_added_area_m2']:.0f} m²",
                            (star, mi), xytext=(7, 0), textcoords='offset points',
                            va='center', fontsize=8.5, linespacing=1.1)
        fig.savefig(out/f'figure5{panel}.pdf')
        fig.savefig(out/f'figure5{panel}.png', dpi=300)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--deployments', type=int, default=1000)
    parser.add_argument('--rays', type=int, default=256)
    parser.add_argument('--plot-only', action='store_true')
    parser.add_argument('--publication-panels-only', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.plot_only or args.publication_panels_only:
        summary = json.loads((args.output/'summary.json').read_text())
    else:
        summary, area, retention = run(args.deployments, args.rays)
        (args.output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
        np.savez_compressed(args.output/'deployment_metrics.npz', area_m2=area,
                            retention=retention, slacks=SLACKS, stresses=STRESSES)
        _write_csv(args.output/'metrics.csv', summary['metrics'])
        _write_csv(args.output/'sweet_points.csv', summary['sweet_points'])
    if args.publication_panels_only:
        publication_panels(summary, args.output/'panels')
    else:
        plot(summary, args.output)


if __name__ == '__main__':
    main()
