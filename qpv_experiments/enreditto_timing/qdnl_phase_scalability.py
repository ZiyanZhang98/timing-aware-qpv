"""Literature-calibrated random-deployment and scalability experiments."""
import argparse, csv, hashlib, json, math, time, tracemalloc
from dataclasses import asdict, dataclass
from pathlib import Path
import numpy as np
from .timing_model import C

SOURCE_INDEX = np.array((0, 0, 1, 2), dtype=int)

@dataclass(frozen=True)
class LiteratureTimingParameters:
    honest_speed_m_s: float = C
    compute_ns: float = 117.3
    switch_ns: float = 50.0
    detector_ns: float = 17.7
    cable_excess_ns: float = 20.0
    channel_excess_ns: float = 22.22
    electrical_trigger_sigma_ns: float = .004
    optical_release_sigma_ns: float = .019
    observation_sigma_ns: float = .6
    calibration_quantile: float = .99
    vvs_threshold: float = .95
    attack_speed_m_s: float = C
    attack_processing_ns: float = 0.
    @property
    def honest_processing_ns(self):
        return self.compute_ns+self.switch_ns+self.detector_ns

def _triangle_area(v):
    a,b,c=v; return abs(np.cross(b-a,c-a))/2

def _triangle_quality(v):
    return 4*math.sqrt(3)*_triangle_area(v)/sum(np.sum((v[(i+1)%3]-v[i])**2) for i in range(3))

def _barycentric_points(v,n,rng,c=1.):
    return rng.dirichlet(np.full(3,c),n)@v

def _random_deployment(rng,candidates,probes):
    scale=10**rng.uniform(math.log10(2_000.),math.log10(20_000.))
    for _ in range(100):
        a=np.arange(3)*2*math.pi/3+rng.uniform(-.28,.28,3)
        r=scale*rng.uniform(.7,1.1,3)
        v=np.column_stack((r*np.cos(a),r*np.sin(a)))
        if _triangle_quality(v)>.45: break
    p=rng.dirichlet((6.,6.,6.))@v
    # Probe the 1 km by 1 km neighborhood in which nanosecond-scale timing
    # allowances can move the causal boundary by observable distances.
    spatial_probes=rng.uniform(p-500.,p+500.,(probes,2))
    return dict(verifiers=v,prover=p,candidates=_barycentric_points(v,candidates,rng),
                probes=spatial_probes,quality=_triangle_quality(v))

def _draw_residuals(rng,n,s,p):
    common=rng.normal(0.,s*p.electrical_trigger_sigma_ns,(n,1))
    release=np.repeat(common,4,axis=1)
    release[:,0]+=rng.normal(0.,s*p.optical_release_sigma_ns,n)
    observation=rng.normal(0.,s*p.observation_sigma_ns,(n,3))
    return release,observation

def _calibrate(s,p,seed,n=4096):
    release,obs=_draw_residuals(np.random.default_rng(seed),n,s,p)
    spread=np.ptp(release,axis=1)
    lateness=release.max(axis=1)[:,None]+obs
    return float(np.quantile(spread,p.calibration_quantile)),max(0.,float(np.quantile(lateness,p.calibration_quantile)))

def _honest_rates(dep,release,obs,extra,align,allowance,p):
    v,x=dep['verifiers'],dep['candidates']
    fwd=np.linalg.norm(v[SOURCE_INDEX,None,:]-x[None,:,:],axis=2)/p.honest_speed_m_s*1e9
    ret=np.linalg.norm(v[:,None,:]-x[None,:,:],axis=2)/p.honest_speed_m_s*1e9
    sends=-fwd[None,:,:]-p.channel_excess_ns+release[:,:,None]
    arrivals=sends+fwd[None,:,:]+p.channel_excess_ns
    ready=arrivals.max(axis=1)+p.honest_processing_ns
    observed=(ready[:,None,:]+ret[None,:,:]+p.channel_excess_ns+p.cable_excess_ns
              +obs[:,:,None])
    deadline=(p.honest_processing_ns+ret+p.channel_excess_ns+p.cable_excess_ns+allowance)
    eps=1e-9
    aligned=np.ptp(arrivals,axis=1)<=align+eps
    return np.stack([np.mean(aligned&np.all(observed<=deadline[None,:,:]+w+eps,axis=1),axis=0) for w in extra])

def _danger_masks(dep,release,obs,extra,allowance,p,guard,risk):
    v,q,x=dep['verifiers'],dep['prover'],dep['probes']
    fwd=np.linalg.norm(v[SOURCE_INDEX]-q,axis=1)/p.honest_speed_m_s*1e9
    ret=np.linalg.norm(v-q,axis=1)/p.honest_speed_m_s*1e9
    sends=-fwd[None,:]-p.channel_excess_ns+release
    deadline=(p.honest_processing_ns+ret[None,:]+p.channel_excess_ns
              +p.cable_excess_ns+allowance-obs)
    din=np.linalg.norm(v[SOURCE_INDEX,None,:]-x[None,:,:],axis=2)/p.attack_speed_m_s*1e9
    dout=np.linalg.norm(v[:,None,:]-x[None,:,:],axis=2)/p.attack_speed_m_s*1e9
    ready=(sends[:,:,None]+din[None,:,:]).max(axis=1)+p.attack_processing_ns
    response=ready[:,None,:]+dout[None,:,:]
    domain=(np.linalg.norm(x-q,axis=1)>=guard)&_inside_triangle(x,v)
    masks=[]
    for w in extra:
        prob=np.mean(np.all(response<=deadline[:,:,None]+w,axis=1),axis=0)
        masks.append((prob>=risk)&domain)
    return np.asarray(masks),domain

def experiment_b(params=LiteratureTimingParameters(),deployments=1000,states=64,candidates=16,probes=256,seed=72901):
    extra=np.array((0.,2.,5.,10.,25.,50.,100.,250.)); multipliers=np.array((0.,.5,1.,2.,4.))
    guard,risk,emergence=10.,.05,.005
    retention=np.empty((deployments,len(multipliers),len(extra)))
    danger=np.empty_like(retention); calibrated=np.empty((deployments,len(multipliers),2))
    qualities=np.empty(deployments); root=np.random.SeedSequence(seed)
    for di,child in enumerate(root.spawn(deployments)):
        rng=np.random.default_rng(child); dep=_random_deployment(rng,candidates,probes); qualities[di]=dep['quality']
        baseline=None
        for mi,s in enumerate(multipliers):
            align,allowance=_calibrate(s,params,seed+di*100+mi); calibrated[di,mi]=(align,allowance)
            release,obs=_draw_residuals(rng,states,s,params)
            rates=_honest_rates(dep,release,obs,extra,align,allowance,params)
            retention[di,mi]=np.mean(rates>=params.vvs_threshold,axis=1)
            masks,domain=_danger_masks(dep,release,obs,extra,allowance,params,guard,risk)
            if baseline is None: baseline=masks[0]
            danger[di,mi]=np.sum(masks&~baseline&domain[None,:],axis=1)/max(1,int(domain.sum()))
    rows=[]
    for mi,s in enumerate(multipliers):
        for wi,w in enumerate(extra):
            r,d=retention[:,mi,wi],danger[:,mi,wi]
            rows.append(dict(stress_multiplier=s,extra_slack_ns=w,
                vvs_retention_median=float(np.median(r)),vvs_retention_q10=float(np.quantile(r,.1)),vvs_retention_q90=float(np.quantile(r,.9)),
                danger_area_median=float(np.median(d)),danger_area_q10=float(np.quantile(d,.1)),danger_area_q90=float(np.quantile(d,.9)),
                danger_emergence_probability=float(np.mean(d>emergence)),alignment_window_ns=float(np.median(calibrated[:,mi,0])),
                calibrated_slack_ns=float(np.median(calibrated[:,mi,1]))))
    return dict(metrics=rows,extra_slacks_ns=extra.tolist(),stress_multipliers=multipliers.tolist(),deployments=deployments,
        states_per_deployment=states,candidates_per_deployment=candidates,probes_per_deployment=probes,
        vvs_operational_threshold=params.vvs_threshold,attack_risk_threshold=risk,guard_radius_m=guard,
        emergence_area_threshold=emergence,triangle_quality=dict(mean=float(qualities.mean()),q10=float(np.quantile(qualities,.1)),q90=float(np.quantile(qualities,.9))),
        geometry_scale_m='log-uniform 2000--20000',
        mpli_domain='intersection of the local probe square and the verifier triangle',
        calibration='independent 4096-state samples; 0.99 quantiles; frozen for evaluation')

def _measure(fn,repeats=5):
    times=[]; peaks=[]; value=None
    for _ in range(repeats):
        tracemalloc.start(); start=time.perf_counter(); value=fn(); times.append(time.perf_counter()-start)
        _,peak=tracemalloc.get_traced_memory(); tracemalloc.stop(); peaks.append(peak/1024**2)
    return float(np.median(times)),float(np.median(peaks)),value

def _inside_triangle(x,t):
    a,b,c=t; den=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
    u=((b[1]-c[1])*(x[:,0]-c[0])+(c[0]-b[0])*(x[:,1]-c[1]))/den
    v=((c[1]-a[1])*(x[:,0]-c[0])+(a[0]-c[0])*(x[:,1]-c[1]))/den
    return (u>0)&(v>0)&(u+v<1)

def _tc_vvs_scaling(points,states,seed,p,return_mask=False):
    triangle=np.array(((-70000.,-45000.),(75000.,-40000.),(0.,90000.)))
    release,obs=_draw_residuals(np.random.default_rng(seed),states,1.,p); align,allowance=_calibrate(1.,p,seed+1)
    success=(np.ptp(release,axis=1)<=align)&np.all(release.max(axis=1)[:,None]+obs<=allowance,axis=1)
    selected=_inside_triangle(points,triangle)&(np.mean(success)>=p.vvs_threshold)
    return selected if return_mask else int(selected.sum())

def _mpli_scaling(points,states,seed,p,nominal=False):
    v=np.array(((-70000.,-45000.),(75000.,-40000.),(0.,90000.))); src=v[SOURCE_INDEX]; origin=np.zeros(2)
    n=1 if nominal else states
    if nominal: release,obs,allowance=np.zeros((1,4)),np.zeros((1,3)),0.
    else: release,obs=_draw_residuals(np.random.default_rng(seed),n,1.,p); _,allowance=_calibrate(1.,p,seed+1)
    sends=-np.linalg.norm(src-origin,axis=1)[None,:]/p.honest_speed_m_s*1e9-p.channel_excess_ns+release
    deadlines=(p.honest_processing_ns+np.linalg.norm(v-origin,axis=1)[None,:]/p.honest_speed_m_s*1e9
               +p.channel_excess_ns+p.cable_excess_ns+allowance-obs)
    total=0
    for start in range(0,len(points),1024):
        x=points[start:start+1024]
        domain=_inside_triangle(x,v)
        din=np.linalg.norm(src[:,None,:]-x[None,:,:],axis=2)/C*1e9; dout=np.linalg.norm(v[:,None,:]-x[None,:,:],axis=2)/C*1e9
        ready=(sends[:,:,None]+din[None,:,:]).max(axis=1)
        feasible=np.all(ready[:,None,:]+dout[None,:,:]<=deadlines[:,:,None],axis=1)
        total+=int(np.sum((np.mean(feasible,axis=0)>=.05)&domain))
    return total

def experiment_c(params=LiteratureTimingParameters(),seed=83011,quick=False):
    sizes=(100,1000,10000) if quick else (100,1000,10000,100000); repeats=2 if quick else 5; states=64; rows=[]
    triangle=np.array(((-70000.,-45000.),(75000.,-40000.),(0.,90000.)))
    for size in sizes:
        rng=np.random.default_rng(seed+size); vp=rng.uniform(-100000.,100000.,(size,2)); mp=rng.uniform(-2000.,2000.,(size,2))
        jobs={'geometric VVS':lambda p=vp:int(_inside_triangle(p,triangle).sum()),
              'TC-VVS':lambda p=vp,n=size:_tc_vvs_scaling(p,states,seed+n,params),
              'nominal MPLI':lambda p=mp,n=size:_mpli_scaling(p,states,seed+n,params,True),
              'TC-MPLI':lambda p=mp,n=size:_mpli_scaling(p,states,seed+n,params,False)}
        for method,job in jobs.items():
            elapsed,peak,selected=_measure(job,repeats); rows.append(dict(method=method,problem_size=size,states=states,median_seconds=elapsed,peak_python_memory_mb=peak,decisions=selected,repeats=repeats))
    overhead=[]
    for size in sizes:
        q={r['method']:r for r in rows if r['problem_size']==size}
        overhead.append(dict(problem_size=size,tc_vvs_runtime_ratio=q['TC-VVS']['median_seconds']/q['geometric VVS']['median_seconds'],tc_mpli_runtime_ratio=q['TC-MPLI']['median_seconds']/q['nominal MPLI']['median_seconds']))
    comb=[dict(network_nodes=n,verifier_count=3,verifier_combinations=n*(n-1)*(n-2)//6) for n in sizes]
    return dict(metrics=rows,overhead=overhead,verifier_combinations=comb,
        mpli_domain='query locations inside the verifier triangle',
        note='fixed verifier triples; exhaustive verifier selection is reported, not executed')

def _write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

def _grid(exp,key):
    q={(r['stress_multiplier'],r['extra_slack_ns']):r[key] for r in exp['metrics']}
    return np.array([[q[s,w] for w in exp['extra_slacks_ns']] for s in exp['stress_multipliers']])

def plot_b(exp,out):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    data=(_grid(exp,'vvs_retention_q10'),100*_grid(exp,'danger_area_median'),
          _grid(exp,'danger_emergence_probability'))
    titles=('lower-decile TC-VVS retention','additional danger-zone area',
            'danger-zone emergence probability')
    labels=('10th-percentile retained fraction','median added area (%)','deployment probability')
    fig,axes=plt.subplots(1,3,figsize=(12,3.6),dpi=200)
    for i,(ax,z,title,label) in enumerate(zip(axes,data,titles,labels)):
        upper=1 if i!=1 else max(.01,float(z.max()))
        im=ax.imshow(z,origin='lower',aspect='auto',vmin=0,vmax=upper,cmap='viridis')
        ax.set_xticks(range(len(exp['extra_slacks_ns'])),[str(v) for v in exp['extra_slacks_ns']])
        ax.set_yticks(range(len(exp['stress_multipliers'])),[str(v) for v in exp['stress_multipliers']])
        ax.set(xlabel='extra reply slack (ns)',ylabel='Stress factor',title=title)
        fig.colorbar(im,ax=ax,label=label)
    fig.tight_layout(); fig.savefig(out/'experiment_b_phase_diagram.png'); fig.savefig(out/'experiment_b_phase_diagram.pdf'); plt.close(fig)

    panel_files=('phase_retention','phase_added_area','phase_emergence')
    for i,(z,label,panel_file) in enumerate(zip(data,labels,panel_files)):
        panel_fig,ax=plt.subplots(figsize=(3.8,3.1),dpi=200)
        upper=1 if i!=1 else max(.01,float(z.max()))
        im=ax.imshow(z,origin='lower',aspect='auto',vmin=0,vmax=upper,cmap='viridis')
        ax.set_xticks(range(len(exp['extra_slacks_ns'])),[str(v) for v in exp['extra_slacks_ns']])
        ax.set_yticks(range(len(exp['stress_multipliers'])),[str(v) for v in exp['stress_multipliers']])
        ax.set(xlabel='extra reply slack (ns)',ylabel='Stress factor')
        panel_fig.colorbar(im,ax=ax,label=label)
        panel_fig.tight_layout()
        panel_fig.savefig(out/f'{panel_file}.pdf',bbox_inches='tight')
        panel_fig.savefig(out/f'{panel_file}.png',bbox_inches='tight')
        plt.close(panel_fig)

def plot_c(exp,out):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    colors={'geometric VVS':'#777777','TC-VVS':'#2474a6','nominal MPLI':'#a06a3b','TC-MPLI':'#25845b'}
    display={'geometric VVS':'geometric VVS','TC-VVS':'TC-VVS',
             'nominal MPLI':'nominal MPLI','TC-MPLI':'TC-MPLI'}
    fig,axes=plt.subplots(1,3,figsize=(12,3.6),dpi=200)
    for method,color in colors.items():
        r=[x for x in exp['metrics'] if x['method']==method]; x=[a['problem_size'] for a in r]
        axes[0].plot(x,[a['median_seconds'] for a in r],'o-',label=display[method],color=color); axes[1].plot(x,[a['peak_python_memory_mb'] for a in r],'o-',label=display[method],color=color)
    for ax in axes[:2]: ax.set_xscale('log'); ax.set_yscale('log'); ax.grid(alpha=.2); ax.set_xlabel('candidate nodes / spatial queries')
    axes[0].set(ylabel='median execution time (s)',title='execution time'); axes[1].set(ylabel='peak traced memory (MiB)',title='working memory'); axes[0].legend(fontsize=7)
    r=exp['overhead']; x=[a['problem_size'] for a in r]
    axes[2].plot(x,[a['tc_vvs_runtime_ratio'] for a in r],'o-',color=colors['TC-VVS'],label='TC-VVS / geometric VVS'); axes[2].plot(x,[a['tc_mpli_runtime_ratio'] for a in r],'o-',color=colors['TC-MPLI'],label='TC-MPLI / nominal MPLI')
    axes[2].set_xscale('log'); axes[2].set_yscale('log'); axes[2].grid(alpha=.2); axes[2].set(xlabel='candidate nodes / spatial queries',ylabel='runtime ratio',title='timing-aware overhead'); axes[2].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out/'experiment_c_scalability.png'); fig.savefig(out/'experiment_c_scalability.pdf'); plt.close(fig)

    panel_files=('scale_runtime','scale_memory','scale_overhead')
    for i,panel_file in enumerate(panel_files):
        panel_fig,ax=plt.subplots(figsize=(3.8,3.1),dpi=200)
        if i<2:
            metric=('median_seconds','peak_python_memory_mb')[i]
            ylabel=('median execution time (s)','peak traced memory (MiB)')[i]
            for method,color in colors.items():
                rows=[item for item in exp['metrics'] if item['method']==method]
                x=[item['problem_size'] for item in rows]
                ax.plot(x,[item[metric] for item in rows],'o-',label=display[method],color=color)
            ax.set_xscale('log'); ax.set_yscale('log')
            ax.set(xlabel='candidate nodes / spatial queries',ylabel=ylabel)
            if i==0: ax.legend(fontsize=7)
        else:
            rows=exp['overhead']; x=[item['problem_size'] for item in rows]
            ax.plot(x,[item['tc_vvs_runtime_ratio'] for item in rows],'o-',color=colors['TC-VVS'],label='TC-VVS / geometric VVS')
            ax.plot(x,[item['tc_mpli_runtime_ratio'] for item in rows],'o-',color=colors['TC-MPLI'],label='TC-MPLI / nominal MPLI')
            ax.set_xscale('log'); ax.set_yscale('log')
            ax.set(xlabel='candidate nodes / spatial queries',ylabel='runtime ratio')
            ax.legend(fontsize=7)
        ax.grid(alpha=.2)
        panel_fig.tight_layout()
        panel_fig.savefig(out/f'{panel_file}.pdf',bbox_inches='tight')
        panel_fig.savefig(out/f'{panel_file}.png',bbox_inches='tight')
        plt.close(panel_fig)

def execute(output,quick=False):
    output=Path(output); output.mkdir(parents=True,exist_ok=True); p=LiteratureTimingParameters()
    b=experiment_b(p,deployments=80 if quick else 1000,states=32 if quick else 64,candidates=12 if quick else 16,probes=64 if quick else 512); c=experiment_c(p,quick=quick)
    _write_csv(output/'experiment_b_phase_metrics.csv',b['metrics']); _write_csv(output/'experiment_c_scalability_metrics.csv',c['metrics']); _write_csv(output/'experiment_c_overhead.csv',c['overhead']); _write_csv(output/'experiment_c_verifier_combinations.csv',c['verifier_combinations'])
    plot_b(b,output); plot_c(c,output)
    summary=dict(model='literature-calibrated-phase-scalability-v2',synthetic_not_measured=False,profile_scope='published component values transferred to three identical verifier profiles; QDNL deployment itself is not measured',parameters=asdict(p),experiment_b=b,experiment_c=c,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n'); return summary

def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,default=Path('results/qdnl_phase_scalability_v1')); p.add_argument('--quick',action='store_true'); a=p.parse_args(); execute(a.output,a.quick)

if __name__=='__main__': main()
