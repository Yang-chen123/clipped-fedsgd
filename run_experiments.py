"""Predeclared revision experiments, without seed search or outcome filtering."""
import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path
import platform
import sys
import time
import numpy as np
from scipy.integrate import quad
from scipy.stats import beta as beta_distribution
from scipy.stats import binom

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'reimplementation'))
from experiment import default_config,problem,local_grad,schedules,clip_gradient,csv_write
from proof_and_certificate import choose_base, constants


@lru_cache
def centered_pareto_moment(p, nu):
    mean = nu/(nu-1)
    # Substitute u=z**(-(nu-p)) in the p-th absolute centered moment.
    threshold = mean**(-(nu-p))
    integral, _ = quad(lambda u: abs(1-mean*u**(1/(nu-p)))**p, 0, 1,
                       points=[threshold], epsabs=1e-10, epsrel=1e-10)
    return nu/(nu-p)*integral


def noise_draw(rng,family,p,nu,dim,sigma,size):
    if nu<=p: raise ValueError('Require nu>p')
    if family=='skew_pareto':
        scale = sigma/centered_pareto_moment(p,nu)**(1/p)
        coordinate = rng.integers(dim, size=size)
        amplitude = scale*(1+rng.pareto(nu,size=size)-nu/(nu-1))
        result = np.zeros((*size,dim))
        np.put_along_axis(result,coordinate[...,None],amplitude[...,None],axis=-1)
        return result
    g=rng.standard_normal(tuple(size)+(dim,))
    if family=='pareto':
        g/=np.linalg.norm(g,axis=-1,keepdims=True)
        return g*(sigma*((nu-p)/nu)**(1/p)*(1+rng.pareto(nu,size=size)))[...,None]
    if family!='student_t': raise ValueError(family)
    logm=p/2*math.log(nu)+math.lgamma((dim+p)/2)+math.lgamma((nu-p)/2)-math.lgamma(dim/2)-math.lgamma(nu/2)
    scale=sigma*math.exp(-logm/p)
    return scale*g/np.sqrt(rng.chisquare(nu,size=size)[...,None]/nu)


def method(name, period=10, clip=1., heterogeneity=1., estimator='mean', schedule_p=1.4):
    return dict(name=name, period=period, clip=clip, heterogeneity=heterogeneity,
                estimator=estimator, schedule_p=schedule_p)


def schedule_group(family, p):
    return dict(id=f'schedule_{family}_p{p:.1f}', section='schedule_comparison',
                family=family, sigma=2.4, p=p, nu=(p+2)/2 if p<2 else 3.,
                T=10000, trials=100, batch=1,
                methods=[method('common_schedule'), method('p_dependent_exponents', schedule_p=p)])


def plan():
    groups=[]
    for family in ['pareto','student_t']:
        for sigma in [2.4,24.,240.]:
            methods=[method('clipped_P10'),method('unclipped_P10',clip=None),method('clipped_P1',period=1)]
            if sigma==24:
                methods += [method('clipped_P5',period=5),method('clipped_P20',period=20),
                            method('clip_half',clip=.5),method('clip_double',clip=2),
                            method('homogeneous',heterogeneity=0),method('heterogeneity_double',heterogeneity=2)]
            groups.append(dict(id=f'common_{family}_sigma{sigma:g}',section='common_schedule',family=family,sigma=sigma,p=1.4,nu=1.7,T=5000,trials=100,batch=1,methods=methods))
        # Noise severity comparison at a single common p moment and identical schedules.
        for nu in [1.5,3.]:
            groups.append(dict(id=f'tail_{family}_nu{nu:g}',section='tail_sensitivity',family=family,sigma=24.,p=1.4,nu=nu,T=5000,trials=100,batch=1,
                               methods=[method('clipped_P10'),method('unclipped_P10',clip=None)]))
        # All three methods query the same 10 samples/client/update, same T and P.
        groups.append(dict(id=f'robust_{family}',section='robust_baseline',family=family,sigma=24.,p=1.4,nu=1.7,T=1000,trials=100,batch=10,
                           methods=[method('clipped_mean'),method('unclipped_mean',clip=None),method('coordinate_MOM',clip=None,estimator='mom')]))
        groups.append(dict(id=f'certified_{family}',section='certified_parameters',family=family,sigma=2.4,p=1.4,nu=1.7,T=10000,trials=500,batch=1,
                           methods=[method('clipped_P10')],delta=.05))
        # For each noise law, pair the common schedule and the p-dependent exponents on identical draws.
        groups.extend(schedule_group(family, p) for p in [1.2, 1.6, 2.0])
    # Append the missing settings so the previously assigned RNG streams stay in place.
    groups.extend(schedule_group(family, p) for family in ['pareto','student_t'] for p in [1.4,1.8])
    groups.extend([
        dict(group, id=group['id'].replace('pareto','skew_pareto',1), family='skew_pareto')
        for group in groups if group['family']=='pareto'
    ])
    return dict(master_seed=20261123,bootstrap_seed=20261124,phase_seed=20261108,
                problem='fixed synthetic federated objective with the diagonal Q, phase array and initialization saved in fixed_problem.npz',
                primary='Paired unclipped/clipped comparisons: three noise families x sigma {2.4,24,240}, p=1.4, nu=1.7, T=5000, 100 runs',
                secondary='Other comparisons exploratory. All results saved; no selection by significance.',
                confidence='Exact sign test; Holm correction across nine clipping comparisons; bootstrap median log-ratio intervals exploratory',
                noise_independence='Independent runs and groups; shared exogenous noise within a group for paired comparisons',
                schedule='Practical base=2.88; schedule order 1.4 except the p-dependent comparator; certified runs use the computed sufficient base',
                heterogeneity='Scale each client phase deviation from its client mean by 0, 1 or 2, preserving the global objective.',
                chunk_steps=100,groups=groups)


def state_value(x, q, phi, beta0, beta1, heterogeneity, mean_cos, mean_sin):
    sin_x = np.sin(x)
    grad = q*x + beta0*sin_x + beta1*heterogeneity*np.sin(x-phi)
    if np.any(heterogeneity != 1.):
        mean_local_phase = sin_x*mean_cos - np.cos(x)*mean_sin
        grad += beta1*(1-heterogeneity)*mean_local_phase
    xb=x.mean(axis=-2,keepdims=True)
    sin_xb = np.sin(xb)
    global_g=(q*xb + beta0*sin_xb + beta1*(sin_xb*mean_cos-np.cos(xb)*mean_sin))[...,0,:]
    avg=grad.mean(axis=-2)
    return grad,np.sum(global_g**2,axis=-1)+np.sum(avg**2,axis=-1)


def simulate_group(group,cfg,q,phi,seeds,base,cert=None,*,state_evaluator=None,initial_state=None):
    M=len(group['methods']); N=group['trials']; T=group['T']; batch=group['batch']
    x=np.ones((M,N,cfg['m'],cfg['dim'])); residual=np.empty((M,N,T))
    if initial_state is not None:
        x[...] = initial_state
    running=np.zeros((M,N)); clipcount=np.zeros((M,N),dtype=np.int64)
    heterogeneity=np.array([m['heterogeneity'] for m in group['methods']])[:,None,None,None]
    if state_evaluator is None:
        mean_cos, mean_sin = np.cos(phi).mean(axis=0), np.sin(phi).mean(axis=0)

        def state_evaluator(x, heterogeneity):
            return state_value(x,q,phi,cfg['beta0'],cfg['beta1'],heterogeneity,mean_cos,mean_sin)
    thresholds=np.array([np.inf if m['clip'] is None else m['clip'] for m in group['methods']])[:,None,None,None]
    alpha,lam=np.array([schedules(m['schedule_p'],T,base) for m in group['methods']]).transpose(1,0,2)
    rngs=[np.random.default_rng(s) for s in seeds]
    max_safety=np.zeros((M,N)); crossed=np.zeros((M,N),dtype=bool)
    for start in range(0,T,100):
        count=min(100,T-start)
        noise=np.stack([noise_draw(r,group['family'],group['p'],group['nu'],cfg['dim'],group['sigma'],(count,cfg['m'],batch)) for r in rngs])
        for j in range(count):
            k=start+j
            grad,val=state_evaluator(x,heterogeneity)
            running+=val; residual[:,:,k]=running/(k+1)
            # Noise average is unbiased; MOM is a diagnostic robust baseline, not a reproduction of a cited algorithm.
            avgnoise=noise[:,j].mean(axis=-2)
            noisy=grad+avgnoise[None,:,:,:]
            for im,m in enumerate(group['methods']):
                if m['estimator']=='mom':
                    # Five disjoint groups of two samples, coordinatewise median of group means.
                    mom=np.median(noise[:,j].reshape(N,cfg['m'],5,2,cfg['dim']).mean(axis=-2),axis=-2)
                    noisy[im]=grad[im]+mom
            norms=np.linalg.norm(noisy,axis=-1,keepdims=True)
            threshold=lam[:,k,None,None,None]*thresholds
            factor=np.minimum(1.,threshold/np.maximum(norms,np.finfo(float).tiny))
            clipcount+=(norms[...,0]>threshold[...,0]).sum(axis=-1)
            x=x-alpha[:,k,None,None,None]*noisy*factor
            for im,m in enumerate(group['methods']):
                if (k+1)%m['period']==0:
                    x[im]=x[im].mean(axis=-2,keepdims=True)
            if cert:
                safety=2*np.max(np.linalg.norm(grad,axis=-1),axis=-1)/lam[:,k,None]
                max_safety=np.maximum(max_safety,safety)
                bound=4*cert['H_upper']/((k+1)*alpha[:,k,None])
                crossed|=residual[:,:,k]>bound
    if not np.isfinite(residual).all() or not np.isfinite(x).all():
        raise FloatingPointError('Nonfinite result; retain failure and investigate, never silently drop')
    return dict(residual=residual,final_states=x,clipped_fraction=clipcount/(cfg['m']*T),
                max_safety_ratio=max_safety,crossed_bound=crossed,
                iterations=np.arange(1,T+1),alpha=alpha,threshold=lam)


def exact_sign_p(wins,losses):
    n=wins+losses; k=min(wins,losses)
    return min(1.,2*sum(math.comb(n,j)*2.**(-n) for j in range(k+1))) if n else 1.


def summarize(frozen,out):
    summaries=[]; trialrows=[]; curves=[]; paired=[]; budgets=[]; highprob=[]
    rng=np.random.default_rng(frozen['bootstrap_seed'])
    for g in frozen['groups']:
        raw=np.load(out/'raw'/f'{g["id"]}.npz'); r=raw['residual']; N=g['trials']; t=raw['iterations']
        for im,m in enumerate(g['methods']):
            end=r[im,:,-1]; qs=np.quantile(end,[.25,.5,.75,.9,.95,.99])
            summaries.append(dict(group=g['id'],section=g['section'],noise=g['family'],sigma=g['sigma'],moment_order=g['p'],nu=g['nu'],method=m['name'],heterogeneity=m['heterogeneity'],schedule_p=m['schedule_p'],period=m['period'],batch=g['batch'],trials=N,T=g['T'],oracle_queries=g['T']*12*g['batch'],communications=g['T']//m['period'],initial_residual=r[im,0,0],final_q25=qs[0],final_median=qs[1],final_q75=qs[2],final_q90=qs[3],final_q95=qs[4],final_q99=qs[5],final_max=end.max(),clipped_fraction=raw['clipped_fraction'][im].mean()))
            for trial in range(N): trialrows.append(dict(group=g['id'],method=m['name'],trial=trial,final_residual=end[trial],clipped_fraction=raw['clipped_fraction'][im,trial]))
            checkpoints=np.unique(np.r_[np.geomspace(1,g['T'],220).astype(int),np.arange(1,g['T']//m['period']+1)*m['period']])
            quant=np.quantile(r[im],[.25,.5,.75,.95],axis=0)
            for tt in checkpoints:
                curves.append(dict(group=g['id'],method=m['name'],t=tt,queries=tt*12*g['batch'],communications=tt//m['period'],q25=quant[0,tt-1],median=quant[1,tt-1],q75=quant[2,tt-1],q95=quant[3,tt-1]))
            for budget in [50,100,250,500]:
                updates=budget*m['period']
                if updates<=g['T']:
                    vals=r[im,:,updates-1]
                    budgets.append(dict(group=g['id'],method=m['name'],communication_budget=budget,recorded_t=updates,updates_completed=updates,oracle_queries=updates*12*g['batch'],residual_median=np.median(vals),residual_q95=np.quantile(vals,.95)))
            if g['section']=='certified_parameters':
                cert=g['certificate']
                k=int(raw['crossed_bound'][im].sum())
                ordered = np.sort(end)
                lo_rank = int(binom.ppf(.025, N, .95))
                hi_rank = int(binom.ppf(.975, N, .95)) + 1
                highprob.append(dict(group=g['id'],delta=g['delta'],trials=N,Lambda=cert['Lambda'],H_upper=cert['H_upper'],clipping_level_margin=cert['margin'],crossings_any_t=k,empirical_crossing_rate=k/N,
                                     crossing_one_sided_95_upper=float(beta_distribution.ppf(.95,k+1,N-k)) if k<N else 1.,max_observed_clipping_safety_ratio=float(raw['max_safety_ratio'][im].max()),
                                     final_q95=qs[4],
                                     final_q95_ci_low=ordered[lo_rank-1] if lo_rank>=1 else 0.,
                                     final_q95_ci_high=ordered[hi_rank-1] if hi_rank<=N else math.inf,
                                     interpretation='finite-horizon crossing and residual statistics'))
        names=[m['name'] for m in g['methods']]
        if 'unclipped_P10' in names:
            a=r[names.index('clipped_P10'),:,-1]; b=r[names.index('unclipped_P10'),:,-1]
            lr=np.log(b/a); boots=np.median(lr[rng.integers(0,N,size=(5000,N))],axis=1)
            wins=int(np.sum(b>a)); losses=int(np.sum(b<a))
            paired.append(dict(group=g['id'],primary=g['section']=='common_schedule',trials=N,unclipped_over_clipped_median_ratio=np.median(b)/np.median(a),unclipped_over_clipped_q95_ratio=np.quantile(b,.95)/np.quantile(a,.95),
                               paired_geometric_median_ratio=float(np.exp(np.median(lr))),paired_ratio_bootstrap95_low=float(np.exp(np.quantile(boots,.025))),paired_ratio_bootstrap95_high=float(np.exp(np.quantile(boots,.975))),
                               clipped_wins=wins,clipped_losses=losses,exact_two_sided_sign_p=exact_sign_p(wins,losses),holm_adjusted_p_primary=''))
    prim=[r for r in paired if r['primary']]; ordered=sorted(prim,key=lambda r:r['exact_two_sided_sign_p']); prev=0
    for rank,row in enumerate(ordered):
        prev=max(prev,min(1.,(len(ordered)-rank)*row['exact_two_sided_sign_p'])); row['holm_adjusted_p_primary']=prev
    for name,rows in [('summary',summaries),('trials',trialrows),('curves',curves),('paired_comparisons',paired),('communication_budgets',budgets),('high_probability',highprob)]:
        if rows:
            csv_write(out/(name+'.csv'),rows)


def main():
    out=HERE/'outputs'; (out/'raw').mkdir(parents=True,exist_ok=True)
    frozen=plan(); cfg=default_config(); q,phi=problem(cfg)
    for g in frozen['groups']:
        if g['section']=='certified_parameters':
            cc=cfg.copy(); cc['sigma']=g['sigma']; g['certificate']=choose_base(cc,q,phi,g['delta'],g['p'])
    # Save protocol and analytic choices before reading or generating any outcomes.
    (out/'protocol.json').write_text(json.dumps(frozen,indent=2),encoding='utf-8')
    np.savez(out/'fixed_problem.npz',q=q,phi=phi,x1=np.ones(10))
    start=time.time(); root=np.random.SeedSequence(frozen['master_seed']); groupseeds=root.spawn(len(frozen['groups'])); seedrows=[]
    for gi,g in enumerate(frozen['groups']):
        seeds=groupseeds[gi].spawn(g['trials'])
        seedrows.extend(dict(group=g['id'],trial=i,entropy=s.entropy,spawn_key=list(s.spawn_key)) for i,s in enumerate(seeds))
        base=g.get('certificate',{}).get('Lambda',2.88)
        data=simulate_group(g,cfg,q,phi,seeds,base,g.get('certificate'))
        np.savez_compressed(out/'raw'/f'{g["id"]}.npz',**data)
        print(f'{g["id"]}: medians '+str(np.median(data['residual'][:,:,-1],axis=1).round(5).tolist())+f'; elapsed={time.time()-start:.1f}s',flush=True)
    (out/'seeds.json').write_text(json.dumps(seedrows,indent=2),encoding='utf-8')
    summarize(frozen,out)
    meta=dict(python=platform.python_version(),numpy=np.__version__,elapsed_seconds=time.time()-start,independent_group_runs=sum(g['trials'] for g in frozen['groups']),method_trajectories=sum(g['trials']*len(g['methods']) for g in frozen['groups']),status='new disclosed experiments, no guarantee of favorable results',
              scripts_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in HERE.glob('*.py')},protocol_sha256=hashlib.sha256((out/'protocol.json').read_bytes()).hexdigest())
    (out/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print('All planned groups completed and all results retained.')


if __name__=='__main__': main()
