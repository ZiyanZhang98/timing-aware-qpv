"""Regenerate publication figures from the bundled CSVs.

Run from any directory: python build_journal_figures.py
Requires numpy and matplotlib. No simulation is rerun.
Figures 3/4 use trial means and empirical 5th--95th percentile intervals.
Use --fidelity-only to regenerate only those figures and their six panels.
"""
from pathlib import Path
import csv
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'journal_data'
OUT = ROOT / 'journal_figures'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8,
    'axes.labelsize': 8, 'axes.titlesize': 8, 'legend.fontsize': 7,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'lines.linewidth': 1.2,
    'axes.spines.top': False, 'axes.spines.right': False,
    'pdf.fonttype': 42, 'ps.fonttype': 42})
COLORS = ['#777777', '#0072B2', '#D55E00', '#009E73']

def read(name):
    with (DATA / name).open() as f:
        return list(csv.DictReader(f))

def save(fig, name, panel_names=None):
    fig.savefig(OUT / (name + '.pdf'), bbox_inches='tight', pad_inches=.04)
    if panel_names:
        fig.savefig(OUT / (name + '.png'), dpi=240, bbox_inches='tight', pad_inches=.04)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for ax, panel_name in zip(fig.axes, panel_names):
            box = ax.get_tightbbox(renderer).transformed(fig.dpi_scale_trans.inverted()).padded(.04)
            # Export the same vector artists at the original journal-panel size.
            fig.savefig(OUT / (panel_name + '.pdf'), bbox_inches=box)
            fig.savefig(OUT / (panel_name + '.png'), dpi=300, bbox_inches=box)
    plt.close(fig)

def panels():
    return plt.subplots(1, 3, figsize=(7.05, 2.15), layout='constrained')

def draw_interval(ax, x, rows, key, factor, color):
    low = np.array([float(r[key + '_p05']) * factor for r in rows])
    high = np.array([float(r[key + '_p95']) * factor for r in rows])
    # Draw interval endpoints directly: for rare errors the mean can lie
    # outside the central percentile interval (e.g. p05=p95=0, mean>0).
    ax.errorbar(x, (low + high) / 2, yerr=(high - low) / 2,
                fmt='none', ecolor=color, elinewidth=.9, capsize=2.3,
                capthick=.9, alpha=.8, zorder=2)


vvs = read('vvs_intervals.csv')
fig, axes = panels()
for method, label, color in [('geometric VVS', 'Geometric VVS', COLORS[0]),
                              ('mean TC-VVS', 'TC-VVS', COLORS[1])]:
    rows = [r for r in vvs if r['method'] == method]
    x = [int(r['calibration_blocks']) for r in rows]
    for ax, key, factor in zip(axes, ['false_inclusion_rate', 'false_exclusion_rate', 'selection_jaccard'], [100, 100, 1]):
        draw_interval(ax, x, rows, key, factor, color)
        ax.plot(x, [float(r[key])*factor for r in rows], 'o-', color=color, label=label, markersize=3, zorder=3)
        ax.set_xscale('log', base=2)
        ax.set_xticks(x, [str(a) for a in x]); ax.set_xlabel('Calibration blocks')
        ax.grid(alpha=.18)
axes[0].set_yscale('symlog', linthresh=.05)
axes[0].set_ylim(-.005, 130)
axes[0].set_yticks([0, .05, 1, 10, 100], ['0', '0.05', '1', '10', '100'])
axes[0].set_ylabel('False inclusion (%)')
axes[1].set_ylabel('False exclusion (%)')
axes[1].set_ylim(-.5, max(float(r['false_exclusion_rate_p95'])*100 for r in vvs)*1.12)
axes[2].set_ylabel('Intersection over union'); axes[2].set_ylim(0, 1.04)
axes[0].legend(loc='upper right', frameon=False)
for ax, s in zip(axes, ['(a) False inclusion', '(b) False exclusion', '(c) Selection agreement']): ax.set_title(s)
save(fig, 'vvs', ['vvs_false_inclusion', 'vvs_false_exclusion', 'vvs_similarity'])

mpli = read('mpli_intervals.csv')
fig, axes = panels()
for method, label, color in [('conference MPLI', 'Nominal MPLI', COLORS[0]), ('TC-MPLI', 'TC-MPLI', COLORS[1])]:
    rows = [r for r in mpli if r['method'] == method]
    x = [float(r['stress']) for r in rows]
    for ax, key, factor in zip(axes, ['false_safe_ratio', 'false_unsafe_ratio', 'hausdorff_km'], [100, 100, 1000]):
        draw_interval(ax, x, rows, key, factor, color)
        ax.plot(x, [float(r[key])*factor for r in rows], 'o-', label=label, color=color, markersize=3, zorder=3)
        ax.set_xlabel('Timing stress'); ax.set_xticks(x); ax.grid(alpha=.18)
for ax, s, y in zip(axes, ['(a) Missed feasible area', '(b) Excess predicted area', '(c) Boundary displacement'], ['False-safe area (%)', 'False-unsafe area (%)', 'Hausdorff distance (m)']):
    ax.set_title(s); ax.set_ylabel(y)
axes[0].legend(loc='upper left', frameon=True, facecolor='white', edgecolor='none', framealpha=.9, fontsize=6.5)
axes[0].set_ylim(-.004, max(float(r['false_safe_ratio_p95'])*100 for r in mpli)*1.35)
save(fig, 'mpli', ['mpli_false_safe', 'mpli_false_unsafe', 'mpli_hausdorff'])

if '--fidelity-only' in sys.argv:
    print('Generated Figures 3/4 and six independent panels (PDF/PNG).')
    sys.exit(0)

phase = read('phase_metrics.csv')
stress = sorted({float(r['stress_multiplier']) for r in phase})
slack = sorted({float(r['extra_slack_ns']) for r in phase})
fig, axes = panels()
for ax, key, factor, title, cmap in zip(axes,
        ['vvs_retention_q10','danger_area_median','danger_emergence_probability'],
        [1,100,1], ['(a) Lower-decile retention','(b) Median added area (%)','(c) Emergence probability'],
        ['viridis','magma','viridis']):
    z=np.array([[next(float(r[key])*factor for r in phase if float(r['stress_multiplier'])==s and float(r['extra_slack_ns'])==w) for w in slack] for s in stress])
    im=ax.imshow(z, origin='lower', aspect='auto', cmap=cmap, vmin=0, vmax=1 if factor==1 else None)
    ax.set_xticks(range(len(slack)), [str(int(w)) for w in slack], rotation=45)
    ax.set_yticks(range(len(stress)), [str(s).rstrip('0').rstrip('.') for s in stress])
    ax.set_xlabel('Additional reply slack (ns)'); ax.set_ylabel('Timing stress')
    ax.set_title(title); fig.colorbar(im, ax=ax, fraction=.05, pad=.03)
save(fig,'phase')

scale = read('scalability_metrics.csv')
overhead = read('scalability_overhead.csv')
fig, axes = panels()
for method, color in zip(['geometric VVS','TC-VVS','nominal MPLI','TC-MPLI'], COLORS):
    rows=[r for r in scale if r['method']==method]
    x=[int(r['problem_size']) for r in rows]
    for ax,key,factor in zip(axes[:2],['median_seconds','peak_python_memory_mb'],[1000,1]):
        ax.loglog(x,[float(r[key])*factor for r in rows],'o-',label=method,color=color,markersize=3)
for key,label,color in [('tc_vvs_runtime_ratio','TC-VVS',COLORS[1]),('tc_mpli_runtime_ratio','TC-MPLI',COLORS[3])]:
    axes[2].semilogx([int(r['problem_size']) for r in overhead],[float(r[key]) for r in overhead],'o-',label=label,color=color,markersize=3)
for ax,title,ylabel in zip(axes,['(a) Kernel runtime','(b) Traced allocation','(c) Runtime ratio'],['Time (ms)','Working memory (MiB)','Timing-aware / nominal']):
    ax.set_xlabel('Query locations'); ax.set_title(title); ax.set_ylabel(ylabel); ax.grid(alpha=.18)
axes[0].legend(frameon=False,fontsize=6,loc='upper left')
axes[2].legend(frameon=False)
save(fig,'scale')
print('Generated four figures from journal_data CSVs.')
