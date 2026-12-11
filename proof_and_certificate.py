"""Evaluate the manuscript's sufficient clipping-level condition for the numerical instance."""
import math
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'reimplementation'))
from experiment import local_values,local_grad


def constants(cfg,q,phi,base,delta,p):
    L=float(np.max(q)+cfg['beta0']+abs(cfg['beta1']))
    zeta=2*abs(cfg['beta1'])*math.sqrt(cfg['dim'])
    x=np.ones((cfg['m'],cfg['dim']))
    flower=-cfg['dim']*(cfg['beta0']+abs(cfg['beta1']))
    gap=float(local_values(x,q,phi,cfg).mean()-flower)
    B=float(np.max(np.linalg.norm(local_grad(x,q,phi,cfg),axis=-1)))
    return bound_constants(cfg, base, delta, p, L=L, zeta=zeta, B=B, flower=flower, gap=gap)


def bound_constants(cfg, base, delta, p, *, L, zeta, B, flower, gap):
    k=p/(3*p-2); mu=1/(3*p-2); d=k-mu; P=cfg['period']
    t=np.arange(1,P,dtype=float); w=(t*(1+np.log(t))**2)**(-d)
    C0=4*float(w.sum())**2; C1=1.
    # Apply the manuscript's C2 bound and sum psi_t^-e <= 2 for e>=1.
    C2=2*(P-1)**2/base
    C3=2*base**(1-2*p); C4=2*base**(-p); C5=2*base**(-p)
    ell=math.log(4/delta)
    deterministic=gap+2*L*L*C2+24*cfg['sigma']**(2*p)*C3+80*L*cfg['sigma']**p*C4+L*math.sqrt(1920*cfg['sigma']**p*C5*ell)+16*L*C1*C1*ell
    mixed=math.sqrt(240*L*cfg['sigma']**p*C4*ell)+4*C1*math.sqrt(2*L)*ell
    H=2*(deterministic+mixed*mixed)+1
    rhs=max(1,8*L,2*B,2*(L*math.sqrt(C0)+zeta+math.sqrt(2*L*H)))
    return dict(p=p,delta=delta,L=L,zeta=zeta,B=B,f_lower=flower,Delta1=gap,
                C0=C0,C1=C1,C2_upper=C2,C3_upper=C3,C4_upper=C4,C5_upper=C5,
                H_upper=H,Lambda=base,lambda_rhs_upper=rhs,margin=base-rhs,
                kappa=k,mu=mu,all_exponents=[3*k-2*mu,k+(2*p-2)*mu,2*k-(2-p)*mu,4*k-(4-p)*mu],
                passed=bool(base>=rhs and min(3*k-2*mu,k+(2*p-2)*mu,2*k-(2-p)*mu,4*k-(4-p)*mu)>=1-1e-12),
                status='sufficient upper bounds used to check the manuscript parameter condition')


def choose_base(cfg,q,phi,delta,p):
    return select_base(lambda base: constants(cfg, q, phi, base, delta, p))


def select_base(evaluate):
    low=1.; high=2.
    while not evaluate(high)['passed']: high*=2
    for _ in range(60):
        mid=(low+high)/2
        if evaluate(mid)['passed']: high=mid
        else: low=mid
    base=math.ceil(high*1.05)
    return evaluate(base)


def zero_failure_upper(n,confidence=.95):
    return 1-(1-confidence)**(1/n)
