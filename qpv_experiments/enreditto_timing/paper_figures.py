"""Build paper figures from immutable study outputs; no new simulations."""
import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .timing_model import INPUTS, VERIFIERS, TimingNoise, TimingConfig, schedule
from .paper_study import radial_boundary
from .timing_study import write_json

BLUE='#1766A3'
ORANGE='#CE6A18'
TEAL='#148477'


def read(path):
    return json.loads(path.read_text())


def save(fig, output, name):
    fig.savefig(output/(name+'.pdf'))
    fig.savefig(output/(name+'.png'),dpi=210)
    plt.close(fig)


def mean_se(values):
    return statistics.mean(values), statistics.stdev(values)/len(values)**.5


def median_boundary(summary, experiment, angles):
    base=TimingConfig.from_dict(summary['manifest']['base_config'])
    slack=next(g['slack_ns'] for g in summary['groups'] if g['experiment']==experiment and g['strength_ns']==40)
    counts=Counter()
    for seed in summary['manifest']['evaluation_seeds']:
        config=replace(base,seed=seed,deadline_slack_ns=slack,
                       noise=TimingNoise(mode='iid_discrete',discrete_half_range_ns=40))
        for r,p in enumerate(schedule(config)):
            state=tuple(round(p['sends_ns'][m]-config.target(r),8) for m in INPUTS)+tuple(round(p['deadlines_ns'][v]-config.target(r),8) for v in VERIFIERS)
            counts[state]+=1
    curves=np.stack([radial_boundary(state,base,angles) for state in counts])
    order=np.argsort(curves,axis=0)
    weights=np.array(list(counts.values()))[order]
    sorted_curves=np.take_along_axis(curves,order,axis=0)
    indices=np.argmax(np.cumsum(weights,axis=0)>=sum(counts.values())/2,axis=0)
    radius=sorted_curves[indices,np.arange(len(angles))]
    origin=np.array(base.positions_m['P'])
    return origin[:,None]+radius*np.array([np.cos(angles),np.sin(angles)])


def build(historical, results, output):
    output.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':8,'axes.labelsize':8,'axes.titlesize':9,
                         'legend.fontsize':7,'pdf.fonttype':42,'ps.fonttype':42})
    summary=read(historical/'summary.json')
    fig,axes=plt.subplots(1,3,figsize=(7.15,2.35),layout='constrained')
    for exp,label,color,marker in [('A_fixed','A: fixed deadline',BLUE,'o'),('B_frozen_slack','B: frozen slack',ORANGE,'s')]:
        groups=[g for g in summary['groups'] if g['experiment']==exp]
        for ax,metric in zip(axes[:2],('unsync_rate','acceptance_rate')):
            ax.errorbar([g['strength_ns'] for g in groups], [g['statistics'][metric]['mean'] for g in groups],
                        yerr=[g['statistics'][metric]['block_standard_error'] for g in groups],
                        color=color,marker=marker,markersize=3,linewidth=1.2,capsize=2,label=label)
        axes[2].plot([g['strength_ns'] for g in groups],[g['slack_ns'] for g in groups],color=color,marker=marker,markersize=3,label=label)
    for ax,title,y in zip(axes,['(a) Arrival alignment','(b) Honest reliability','(c) Window selection'],['Unsynchronized fraction','Honest acceptance','Total slack (ns)']):
        ax.set(title=title,xlabel='Three-point half-range J (ns)',ylabel=y)
        ax.grid(alpha=.2)
    axes[0].legend(loc='lower right');axes[0].set_ylim(-.04,1.05);axes[1].set_ylim(-.04,1.05)
    save(fig,output,'timing_paired_timing')

    grid=read(results/'refinement.json')['pairs'];polar=read(results/'polar.json')['groups']
    fig,axes=plt.subplots(1,3,figsize=(7.15,2.65),layout='constrained')
    for j,color in [(10,BLUE),(40,ORANGE)]:
        data=[r for r in grid if r['J_ns']==j];ref=next(r['delta_m2'] for r in polar if r['J_ns']==j and r['angles']==32768)
        axes[0].plot(range(len(data)),[100*(r['delta_m2']/ref-1) for r in data],'-o',color=color,markersize=3,label='J={} ns'.format(j))
    axes[0].axhline(0,color='0.4',ls=':',lw=1)
    axes[0].set(xticks=range(5),xticklabels=['25','12.5','6.25','3.13','1.56'],xlabel='Grid pitch (m)',ylabel='Area-increment deviation (%)',title='(a) Difference resolution')
    axes[0].legend();axes[0].grid(alpha=.2)
    angles=np.linspace(0,2*np.pi,4096,endpoint=False)
    boundaries=[]
    for exp,color,label in [('B_frozen_slack',ORANGE,'B: 40 ns slack'),('A_fixed',BLUE,'A: 5 ns slack')]:
        curve=median_boundary(summary,exp,angles);curve=np.column_stack((curve,curve[:,0]));boundaries.append(curve)
        axes[1].fill(*curve,color=color,alpha=.20)
        for ax in axes[1:]:ax.plot(*curve,color=color,lw=1.25,label=label)
    for name,point in summary['manifest']['base_config']['positions_m'].items():
        axes[1].plot(*point,'+' if name=='P' else '^',color='black',markersize=4)
        axes[1].annotate(name,point,xytext=(-4,3) if name=='V1' else (3,3),
                         ha='right' if name=='V1' else 'left',textcoords='offset points',fontsize=7)
    axes[1].set(xlabel='x (m)',ylabel='y (m)',title='(b) Median radial boundaries',xlim=(-1150,1150),ylim=(-150,1650));axes[1].set_aspect('equal')
    from matplotlib.patches import Rectangle
    top=max(b[1].max() for b in boundaries)
    bottom=min(b[1].max() for b in boundaries)-12
    bounds=(-35,35,bottom,top+4)
    axes[1].add_patch(Rectangle((bounds[0],bounds[2]),70,bounds[3]-bounds[2],fill=False,ls='--',edgecolor='black',lw=.8))
    axes[2].set(xlim=bounds[:2],ylim=bounds[2:],xlabel='x (m)',ylabel='y (m)',title='(c) Boundary detail, J=40 ns')
    axes[2].legend(loc='lower center');axes[2].grid(alpha=.2)
    save(fig,output,'timing_geometry_resolution')

    robust=read(results/'robustness.json')['cases'];areas=read(results/'continuous_area.json')['records']
    groups=[]
    for j in (10,40):
        for kind in ('Three-point','Gaussian','Gaussian + device'):
            case=next((c for c in robust if c['J_equivalent_ns']==j and c['device_jitter']==(kind=='Gaussian + device')),None)
            row=dict(J_ns=j,kind=kind)
            for exp,prefix in [('A_fixed','A'),('B_frozen_slack','B')]:
                if kind=='Three-point':
                    g=next(g for g in summary['groups'] if g['experiment']==exp and g['strength_ns']==j)
                    row[prefix+'_accept']=g['statistics']['acceptance_rate']['mean'];row[prefix+'_accept_se']=g['statistics']['acceptance_rate']['block_standard_error']
                    row[prefix+'_slack']=g['slack_ns'];row['unsync']=g['statistics']['unsync_rate']['mean']
                else:
                    blocks=[b for b in case['blocks'] if b['experiment']==exp]
                    row[prefix+'_accept'],row[prefix+'_accept_se']=mean_se([b['acceptance_rate'] for b in blocks])
                    row[prefix+'_slack']=blocks[0]['slack_ns'];row['unsync']=statistics.mean(b['unsync_rate'] for b in blocks)
            if kind=='Three-point':
                g=next(g for g in polar if g['J_ns']==j and g['angles']==32768)
                row['delta_m2'],row['delta_se_m2']=g['delta_m2'],g['delta_se_m2']
            else:
                group=[a for a in areas if a['J_ns']==j and a['device']==case['device_jitter'] and a['angles']==4096]
                row['delta_m2'],row['delta_se_m2']=mean_se([a['delta_m2'] for a in group])
            groups.append(row)
    write_json(results/'figure_data.json',dict(groups=groups))
    fig,axes=plt.subplots(1,3,figsize=(7.15,2.65),layout='constrained')
    x=np.array([0,1,2,4,5,6]);labels=['D','G','G+L']*2
    for prefix,color,offset in [('A',BLUE,-.13),('B',ORANGE,.13)]:
        axes[0].errorbar(x+offset,[g[prefix+'_accept'] for g in groups],yerr=[g[prefix+'_accept_se'] for g in groups],fmt='o',color=color,markersize=3,capsize=2,label=prefix)
    axes[0].axhline(.99,color='0.4',ls=':',lw=.8);axes[0].set(ylabel='Honest acceptance',ylim=(0,1.08),title='(a) Honest acceptance');axes[0].legend(loc='lower left',ncol=2)
    colors=[TEAL,BLUE,ORANGE]*2
    axes[1].bar(x,[g['B_slack'] for g in groups],color=colors,width=.65)
    axes[1].set(ylabel='B total slack (ns)',title='(b) Frozen slack')
    axes[2].bar(x,[g['delta_m2']/1000 for g in groups],yerr=[g['delta_se_m2']/1000 for g in groups],color=colors,width=.65,capsize=2)
    axes[2].set(ylabel='Paired area gain (10³ m²)',title='(c) Geometric cost')
    for ax in axes:
        ax.set(xticks=x,xticklabels=labels,xlabel='J-equivalent: 10 ns        40 ns')
        ax.axvline(3,color='0.7',ls=':',lw=.8);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    save(fig,output,'timing_robustness')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--historical',type=Path,required=True);p.add_argument('--results',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();build(a.historical,a.results,a.output)


if __name__=='__main__':main()
