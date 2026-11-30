"""Regenerate the 12 independent, title-free experimental panels.

Run: python build_journal_figures.py
Requires numpy and matplotlib. Uses bundled results; no simulation is rerun.
Figure 5 uses the approved refined radial-area study, not spatial probe counts.
Each group has identical page boxes and axis positions; do not use tight crops.
Panel titles and (a)--(c) labels belong to Chapters/8-evaluation.tex.
"""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'journal_data'
OUT = ROOT / 'QPV_figures'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8,
    'axes.labelsize': 8, 'legend.fontsize': 6.8,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'lines.linewidth': 1.2,
    'axes.spines.top': False, 'axes.spines.right': False,
    'pdf.fonttype': 42, 'ps.fonttype': 42})
COLORS = ['#777777', '#0072B2', '#D55E00', '#009E73']

def read(name):
    with (DATA / name).open() as stream:
        return list(csv.DictReader(stream))

def panel():
    fig = plt.figure(figsize=(2.30, 2.15))
    ax = fig.add_axes([.25, .23, .71, .70])
    ax.tick_params(pad=2, length=3)
    ax.xaxis.labelpad = 3
    ax.yaxis.labelpad = 3
    ax.grid(alpha=.18)
    return fig, ax

def save(fig, name):
    fig.savefig(OUT / (name + '.pdf'))
    plt.close(fig)

vvs = read('vvs_metrics.csv')
for i, (key, factor, ylabel, name) in enumerate(zip(
        ['false_inclusion_rate', 'false_exclusion_rate', 'selection_jaccard'],
        [100, 100, 1], ['False inclusion (%)', 'False exclusion (%)', 'Intersection over union'],
        ['vvs_false_inclusion', 'vvs_false_exclusion', 'vvs_similarity'])):
    fig, ax = panel()
    for method, label, color in [('geometric VVS', 'Geometric VVS', COLORS[0]),
                                  ('mean TC-VVS', 'TC-VVS', COLORS[1])]:
        rows = sorted((r for r in vvs if r['method'] == method), key=lambda r: int(r['calibration_blocks']))
        x = [int(r['calibration_blocks']) for r in rows]
        ax.plot(x, [float(r[key])*factor for r in rows], 'o-', color=color, label=label, markersize=3)
    ax.set_xscale('log', base=2)
    ax.set_xticks(x, [str(a) for a in x])
    ax.set_xlabel('Calibration blocks'); ax.set_ylabel(ylabel)
    if i == 0:
        ax.set_yscale('symlog', linthresh=.05)
        ax.set_yticks([0, .05, 1, 10, 100], ['0', '0.05', '1', '10', '100'])
        ax.set_ylim(-.004, 200)
        ax.legend(loc='lower left', frameon=False, handlelength=1.5)
    elif i == 1:
        ax.set_ylim(-.2, 5)
    else:
        ax.set_ylim(0, 1.04)
    save(fig,name)

mpli = read('mpli_metrics.csv')
for i, (key, factor, ylabel, name) in enumerate(zip(
        ['false_safe_ratio', 'false_unsafe_ratio', 'hausdorff_km'],
        [100, 100, 1000], ['False-safe area (%)', 'False-unsafe area (%)', 'Hausdorff distance (m)'],
        ['mpli_false_safe', 'mpli_false_unsafe', 'mpli_hausdorff'])):
    fig, ax = panel()
    for method,label,color in [('conference MPLI','Nominal MPLI',COLORS[0]), ('TC-MPLI','TC-MPLI',COLORS[1])]:
        rows=sorted((r for r in mpli if r['method']==method),key=lambda r:float(r['stress']))
        x=[float(r['stress']) for r in rows]
        ax.plot(x,[float(r[key])*factor for r in rows],'o-',label=label,color=color,markersize=3)
    ax.set_position([.25, .23, .71, .65])
    ax.set_xlabel('Stress factor'); ax.set_ylabel(ylabel)
    ax.set_xticks(x, [f'{s:g}' for s in x])
    if i==0:
        fig.legend(*ax.get_legend_handles_labels(), loc='upper center',
                   bbox_to_anchor=(.56, 1.0), ncol=2, frameon=False,
                   fontsize=6.8, handlelength=1.3, columnspacing=.8, handletextpad=.4)
    save(fig,name)

scale = read('scalability_metrics.csv')
overhead = read('scalability_overhead.csv')
for i,(key,factor,ylabel,name) in enumerate(zip(
        ['median_seconds','peak_python_memory_mb',None], [1000,1,1],
        ['Time (ms)','Working memory (MiB)','Timing-aware / nominal'],
        ['scale_runtime','scale_memory','scale_overhead'])):
    fig,ax=panel()
    if i < 2:
        for method,label,color in zip(['geometric VVS','TC-VVS','nominal MPLI','TC-MPLI'],
                                     ['Geometric VVS','TC-VVS','Nominal MPLI','TC-MPLI'],COLORS):
            rows=sorted((r for r in scale if r['method']==method),key=lambda r:int(r['problem_size']))
            x=[int(r['problem_size']) for r in rows]
            ax.loglog(x,[float(r[key])*factor for r in rows],'o-',label=label,color=color,markersize=3)
    else:
        for field,label,color in [('tc_vvs_runtime_ratio','TC-VVS',COLORS[1]),('tc_mpli_runtime_ratio','TC-MPLI',COLORS[3])]:
            ax.semilogx([int(r['problem_size']) for r in overhead],[float(r[field]) for r in overhead],'o-',label=label,color=color,markersize=3)
    ax.set_xlabel('Number of evaluated locations'); ax.set_ylabel(ylabel)
    ax.set_xticks([100,1000,10000,100000])
    if i==0:
        ax.legend(frameon=False,fontsize=6.1,loc='upper left',handlelength=1.4,labelspacing=.2)
    elif i==2:
        ax.legend(frameon=False,loc='center right',handlelength=1.5)
    save(fig,name)

def publication_panels(summary, out):
    """Export equal-size, title-free panels at their final two-column print size."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import SymLogNorm
    from matplotlib import font_manager

    arial = Path('/System/Library/Fonts/Supplemental/Arial.ttf')
    if arial.exists():
        font_manager.fontManager.addfont(str(arial))
    plt.rcParams.update({'font.family': 'Arial' if arial.exists() else 'DejaVu Sans', 'font.size': 9,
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
        plt.close(fig)

summary = json.loads((DATA / 'phase_summary.json').read_text())
STRESSES = summary['stress_multipliers']
# Check that the bundled CSV and JSON describe the same approved study.
phase_rows = read('phase_metrics.csv')
assert len(phase_rows) == len(summary['metrics'])
for csv_row, row in zip(phase_rows, summary['metrics']):
    for key in row:
        assert np.isclose(float(csv_row[key]), row[key]), (key, csv_row, row)
publication_panels(summary, OUT)
print('Generated 12 separate PDF panels in QPV_figures; captions are in LaTeX.')
