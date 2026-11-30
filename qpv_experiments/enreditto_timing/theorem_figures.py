"""Numerical illustrations of T1--T5, independent of empirical A/B curves."""
import argparse
from dataclasses import replace
from fractions import Fraction
from itertools import product
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import ConvexHull
from scipy.stats import binom

from .certificate import certify
from .geometry import margin_ns
from .timing_model import INPUTS, VERIFIERS, TimingNoise, schedule, xor_config
from .paper_study import radial_boundary
from .security import ConditionalEnvelope, finite_round_bounds
from .timing_study import write_json

BLUE, ORANGE, GREEN = '#2166AC', '#D66B16', '#168675'


def save(fig, output, name):
    fig.savefig(output/(name+'.pdf'))
    fig.savefig(output/(name+'.png'), dpi=200)
    plt.close(fig)


def style(ax, title, xlabel, ylabel):
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.grid(alpha=.2)


def generate(output):
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size':8, 'axes.titlesize':9, 'axes.labelsize':8,
                         'legend.fontsize':7, 'pdf.fonttype':42})
    from .distributed import Deployment
    cfg = xor_config(rounds=1, interval_ns=20000., deadline_slack_ns=10.,
                     noise=TimingNoise(mode='iid_discrete', discrete_half_range_ns=10.))
    deployment = Deployment((.26,)*3)
    cert = certify(cfg, deployment)
    assert cert['honest_correct_exact']=='1' and cert['adversary_correct_upper_exact']=='3/4'
    output_data = {'config':cfg.to_dict(), 'deployment':{'fractions':[.26]*3},
                   'scope':'T3--T5 numerical certificate only for fixed closed W/E family',
                   'selected_certificate':cert, 'data_origin':'exact enumeration and analytic curves; no new Monte Carlo data'}

    # T1: true finite-support survival function, including right-continuous jumps.
    fig, axes = plt.subplots(1,2,figsize=(7.1,2.7),layout='constrained')
    tails=[]
    for j,color in [(10,BLUE),(20,ORANGE),(40,GREEN)]:
        spreads=np.array([j*(max(s)-min(s)) for s in product((-1,0,1),repeat=4)])
        windows=np.array([0.,j,2*j,85.])
        probs=[float(np.mean(spreads>w)) for w in windows]
        axes[0].step(windows,probs,where='post',color=color,label='J={} ns'.format(j))
        axes[0].plot(2*j,0,'o',color=color,ms=4)
        axes[0].annotate(str(2*j)+' ns',(2*j,0),xytext=(0,8),textcoords='offset points',ha='center',fontsize=7)
        assert Fraction(int(np.sum(spreads>j)),81)==Fraction(50,81)
        assert np.mean(spreads>0)==26/27
        tails.append(dict(J_ns=j,windows_ns=windows.tolist(),tail_probabilities=probs,quantile_rho_005_ns=2*j))
    axes[0].axhline(.05,color='0.3',ls=':',label=r'Target $\rho_0=0.05$')
    style(axes[0],'T1: choose an alignment window',r'$W_{\rm align}$ (ns)',r'$P(\Delta_{\rm align}>W_{\rm align})$')
    axes[0].set_ylim(-.06,1.02);axes[0].legend(loc='upper right')
    for shift,color,label in [(0,BLUE,'No common shift'),(50,ORANGE,'Common shift +50 ns')]:
        axes[1].scatter([shift]*4+[shift+30],range(5),color=color,label=label,s=22)
    axes[1].axvline(35,color='black',ls=':',lw=1)
    axes[1].text(62,2.35,'Latest reply\nlaunch: 35 ns',fontsize=7)
    axes[1].set(yticks=range(5),yticklabels=['Q arrives','X0 arrives','X1 arrives','X2 arrives','Response ready'],xlim=(-8,100))
    axes[1].set_ylim(4.3,-.7)
    axes[1].text(0,-.4,'No shift',color=BLUE,ha='center',fontsize=7)
    axes[1].text(50,-.4,'+50 ns shift',color=ORANGE,ha='center',fontsize=7)
    style(axes[1],'T1: alignment does not imply timeliness','Time relative to nominal arrival (ns)','')
    output_data['T1']=tails
    save(fig,output,'theorem_1')

    # T2: a single disclosed state, not a median over incompatible realizations.
    base = replace(cfg,noise=TimingNoise())
    plan = schedule(base)[0]
    signs=(-1,0,1,0)
    relative_sends={m:plan['sends_ns'][m]-base.target(0)+10*s for m,s in zip(INPUTS,signs)}
    angles=np.linspace(0,2*np.pi,4096,endpoint=False)
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.9),layout='constrained')
    curves=[];geometry=[]
    for slack,color in [(5,BLUE),(15,ORANGE),(30,GREEN)]:
        p=schedule(replace(base,deadline_slack_ns=slack))[0]
        row={'sends_ns':relative_sends,'deadlines_ns':{v:p['deadlines_ns'][v]-base.target(0) for v in VERIFIERS}}
        state=tuple(row['sends_ns'][m] for m in INPUTS)+tuple(row['deadlines_ns'][v] for v in VERIFIERS)
        radius=radial_boundary(state,base,angles)
        if curves:assert np.all(radius>=curves[-1])
        curves.append(radius)
        xy=np.array(base.positions_m['P'])[:,None]+radius*np.array([np.cos(angles),np.sin(angles)])
        xy=np.column_stack((xy,xy[:,0]));axes[0].plot(*xy,color=color,label='slack {} ns'.format(slack),lw=1.2)
        ys=np.linspace(1330,1370,301)
        margins=[margin_ns((0,y),row,base) for y in ys]
        axes[1].plot(ys,margins,color=color,label='slack {} ns'.format(slack))
        boundary_y=base.positions_m['P'][1]+radius[len(angles)//4]
        axes[1].plot(boundary_y,0,'o',color=color,ms=4)
        for k in range(0,len(angles),256):
            d=np.array([np.cos(angles[k]),np.sin(angles[k])]);origin=np.array(base.positions_m['P'])
            assert margin_ns(origin+(radius[k]-.001)*d,row,base)>0
            assert margin_ns(origin+(radius[k]+.001)*d,row,base)<0
        geometry.append(dict(slack_ns=slack,boundary_y_m=float(boundary_y),mean_area_m2=float(np.pi*np.mean(radius**2-100)),row=row))
    from matplotlib.patches import Circle
    axes[0].add_patch(Circle(base.positions_m['P'],10,fill=False,color='black',lw=.8))
    for n,p in base.positions_m.items():
        axes[0].plot(*p,'+' if n=='P' else '^',color='black',ms=4)
        axes[0].annotate(n,p,xytext=(-5,4) if n=='V1' else (4,4),ha='right' if n=='V1' else 'left',textcoords='offset points')
    axes[0].set_aspect('equal');axes[0].legend(loc='upper right');axes[0].set_xlim(-1150,1150)
    style(axes[0],r'T2: $\Gamma_{5}\subseteq\Gamma_{15}\subseteq\Gamma_{30}$','x (m)','y (m)')
    axes[1].axhline(0,color='black',ls=':',lw=1);axes[1].fill_between([1330,1370],0,150,color=GREEN,alpha=.08)
    style(axes[1],'T2: zero margin locates the boundary','y on the vertical ray x=0 (m)',r'Timing margin $M(x)$ (ns)')
    axes[1].set_ylim(-120,150);axes[1].legend()
    output_data['T2']=geometry
    save(fig,output,'theorem_2')

    # T3 restricted conditional law and why a marginal mean is insufficient.
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.8),layout='constrained')
    points=np.array([[float(Fraction(p['probabilities_exact'][0])),float(Fraction(p['probabilities_exact'][1]))] for p in cert['policies']])
    hull=ConvexHull(points)
    polygon=points[hull.vertices]
    axes[0].fill(polygon[:,0],polygon[:,1],color=BLUE,alpha=.18,label='Pre-block mixtures of six policies')
    labels={}
    for p,point in zip(cert['policies'],points):
        labels.setdefault(tuple(point),[]).append(p['policy']+str(p['hub']))
    for (pc,pw),names in labels.items():
        axes[0].plot(pc,pw,'o',color=BLUE,ms=4)
        axes[0].annotate(', '.join(names),(pc,pw),xytext=(3,7),textcoords='offset points',fontsize=7)
    axes[0].axvline(.75,color=ORANGE,ls='--',label=r'Support bound $a=3/4$')
    axes[0].plot(1,0,'*',color=GREEN,ms=8,label='Honest law')
    axes[0].set(xlim=(-.04,1.08),ylim=(-.02,.34));axes[0].legend(loc='upper left',fontsize=6.5)
    style(axes[0],'T3 instance: a conditional outcome envelope',r'$p_{\rm correct}$',r'$p_{\rm wrong}$')
    n=np.arange(1,101)
    iid=binom.sf(np.ceil(.5*n).astype(int)-1,n,.1)
    axes[1].semilogy(n,iid,color=BLUE,label='Independent Bernoulli(0.1)')
    axes[1].semilogy(n,np.full(len(n),.1),color=ORANGE,label='One Bernoulli draw held for entire block')
    axes[1].semilogy(n,np.exp(-2*n*(.5-.1)**2),color='0.4',ls=':',label='Bound if conditional mean is at most 0.1')
    axes[1].set_ylim(1e-27,1);axes[1].legend(loc='lower left',fontsize=6.5)
    style(axes[1],'Why T3 conditions on history',r'Block length $N$',r'$P(Z_N\geq N/2)$')
    output_data['T3']={'policy_points':points.tolist(),'counterexample':'Every marginal mean is 0.1; persistent model has conditional mean 1 after success.', 'counterexample_threshold':.5}
    save(fig,output,'theorem_3')

    # T4 error bounds use the same certified instance and fixed threshold.
    h,a=cert['honest_lower'],cert['adversary_upper'];d=cert['design'];t=d['threshold']
    env=ConditionalEnvelope(a,h,0.,1.,'closed-WE instance')
    ns=np.arange(1,601)
    forge=np.array([finite_round_bounds(env,int(n),t)['forge_upper'] for n in ns])
    reject=np.array([finite_round_bounds(env,int(n),t)['reject_upper'] for n in ns])
    exact=binom.sf(np.ceil(ns*t).astype(int)-1,ns,.75)
    assert np.all(exact<=forge+1e-15)
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.7),layout='constrained')
    axes[0].semilogy(ns,forge,color=ORANGE,label='T4 attack-accept bound')
    axes[0].semilogy(ns,exact,color=BLUE,ls='--',label='Exact iid tail, worst closed policy')
    axes[0].axhline(1e-6,color='black',ls=':',label=r'Target $\beta=10^{-6}$')
    axes[1].semilogy(ns,reject,color=GREEN,label='T4 honest-reject bound')
    axes[1].axhline(.01,color='black',ls=':',label=r'Target $\alpha=0.01$')
    axes[1].text(25,3e-5,'Exact honest rejection = 0\n(ideal h=1; not drawn on log scale)',fontsize=7)
    for ax in axes:
        ax.axvline(d['rounds'],color='0.5',ls='--');ax.legend(loc='upper right',fontsize=6.5)
        ax.set_xlabel('Number of rounds N');ax.set_ylabel('Probability / upper bound');ax.grid(alpha=.2)
    axes[0].set(title='T4: attack acceptance',ylim=(1e-16,1));axes[1].set(title='T4: honest rejection',ylim=(1e-5,1))
    output_data['T4']={'N':ns.tolist(),'threshold':t,'attack_bound':forge.tolist(),'honest_bound':reject.tolist(),'iid_attack_tail':exact.tolist()}
    save(fig,output,'theorem_4')

    # T5 finite-support transitions are discontinuous: draw sample points, never
    # interpolate through a gap or imply a continuous optimum from the scan.
    scan=[]
    for w in np.arange(0.,30.0001,.25):
        c=certify(replace(cfg,deadline_slack_ns=float(w)),deployment)
        scan.append(dict(slack_ns=float(w),h=c['honest_lower'],a=c['adversary_upper'],
                         N=None if c['design'] is None else c['design']['rounds'],status=c['status']))
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.7),layout='constrained')
    w=np.array([r['slack_ns'] for r in scan]);hs=np.array([r['h'] for r in scan]);aa=np.array([r['a'] for r in scan]);valid=hs>aa
    axes[0].plot(w,hs,'.',color=GREEN,ms=3,label='Honest lower bound h(w)')
    axes[0].plot(w,aa,'.',color=ORANGE,ms=3,label='Closed-family upper bound a(w)')
    axes[0].fill_between(w,aa,hs,where=valid,color=GREEN,alpha=.12)
    axes[0].set_ylim(0,1.08);axes[0].legend(loc='lower right',fontsize=6.5)
    style(axes[0],'T5 input: a positive conditional gap','Reply slack w (ns)','Conditional correct-score bound')
    axes[1].plot(w[valid],[r['N'] for r in scan if r['N'] is not None],'.',color=BLUE,ms=3)
    # Hatch intervals bracketed by invalid grid points; no fictitious N value.
    for left,right in zip(w[:-1],w[1:]):
        if not valid[np.where(w==left)[0][0]] and not valid[np.where(w==right)[0][0]]:
            axes[1].axvspan(left,right,color='0.9',zorder=0)
    axes[1].text(4,310,'No certificate',rotation=90,ha='center',color='0.4',fontsize=7)
    axes[1].text(24,310,'No certificate',rotation=90,ha='center',color='0.4',fontsize=7)
    axes[1].plot(10,275,'*',color=ORANGE,ms=9,label='w=10 ns: N=275, accept >=250 correct')
    axes[1].set_ylim(220,400);axes[1].set_yticks([225,250,275,300,350,400]);axes[1].legend(loc='upper left',fontsize=6)
    style(axes[1],'T5 output: sufficient finite-round design','Reply slack w (ns)',r'$N_{\min}^{\rm cert}(w)$')
    output_data['T5']=scan
    save(fig,output,'theorem_5')
    write_json(output/'numerical_results.json',output_data)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();generate(args.output)


if __name__=='__main__':main()
