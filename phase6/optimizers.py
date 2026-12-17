"""Original NSGA-II search protocol and independent convex references."""
import time
import warnings
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linprog
from core import *

def run_nsga(profile,baselines,total,seed,variant,cfg):
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.problem import ElementwiseProblem
    from pymoo.core.sampling import Sampling
    from pymoo.optimize import minimize
    cap,upper,regions=bounds(profile,total,cfg);subset=VARIANTS[variant]
    diagnostics={'regional_repair_count':0,'sbx_divide_warning_count':0}
    class SamplingFromBaselines(Sampling):
        def _do(self,problem,n_samples,**kwargs):
            rng=np.random.default_rng(seed);rows=list(baselines[ALLOC].to_numpy(float))
            while len(rows)<n_samples:
                rows.append(repair(rng.random(27),total,cap,regions,cfg['min_region_share'],cfg['max_state_share'],diagnostics))
            return np.asarray(rows[:n_samples])
    class Problem(ElementwiseProblem):
        def __init__(self):
            super().__init__(n_var=27,n_obj=len(subset),n_ieq_constr=6,xl=np.zeros(27),xu=upper)
        def _evaluate(self,x,out,*args,**kwargs):
            share=np.asarray(x,float)/total
            raw=np.array([-float(np.dot(share,profile[c])) for c in SCORES]+[float(np.sum(share**2))])
            out['F']=raw[subset]
            regional=np.array([np.sum(x[regions==r]) for r in REGIONS])
            out['G']=np.r_[abs(float(x.sum())-total)/total-TOTAL_TOL,cfg['min_region_share']*total-regional]
    start=time.perf_counter()
    # Aggregate this specific warning without changing SBX arithmetic or RNG.
    # All other warnings retain their usual handling; feasibility checks remain.
    with warnings.catch_warnings():
        previous_showwarning=warnings.showwarning
        def showwarning(message,category,filename,lineno,file=None,line=None):
            if (issubclass(category,RuntimeWarning) and str(message)=='divide by zero encountered in power'
                    and filename.replace('\\','/').endswith('/pymoo/operators/crossover/sbx.py')):
                diagnostics['sbx_divide_warning_count']+=1
            else:previous_showwarning(message,category,filename,lineno,file,line)
        warnings.showwarning=showwarning
        warnings.filterwarnings('always',message='^divide by zero encountered in power$',category=RuntimeWarning,
            module=r'^pymoo\.operators\.crossover\.sbx$')
        result=minimize(Problem(),NSGA2(pop_size=int(cfg['population_size']),sampling=SamplingFromBaselines(),eliminate_duplicates=True),
            seed=int(seed),termination=('n_gen',int(cfg['generations'])),verbose=False)
    elapsed=time.perf_counter()-start
    if result.X is None:raise RuntimeError(f'No feasible solution: {variant}, {total}, seed {seed}.')
    f=pd.DataFrame(np.atleast_2d(result.X),columns=ALLOC)
    f['scenario_mw']=total;f['seed']=seed;f['variant']=variant;f['solution_id']=np.arange(len(f))
    f['method']='nsga2';f['run_seconds']=elapsed
    f=evaluate(profile,f);validate_allocations(profile,f,cfg)
    for key,value in diagnostics.items():f[key]=value
    return f

def preference_weights(variant,count=120):
    ix=VARIANTS[variant];m=len(ix)
    if count<m+1:raise ValueError(f'At least {m+1} weights required.')
    rng=np.random.default_rng(606000+m);w=[np.full(m,1/m)]
    for i in range(m):
        v=np.full(m,.001);v[i]=1-.001*(m-1);w.append(v)
    while len(w)<count:
        v=rng.dirichlet(np.full(m,.3 if len(w)%2 else 1.0));w.append((v+1e-6)/(1+m*1e-6))
    result=np.zeros((count,8));result[:,ix]=np.asarray(w);return result

def constraint_matrix(profile,total,cfg):
    _,upper,regions=bounds(profile,total,cfg)
    regional=np.array([(regions==r).astype(float) for r in REGIONS])
    A=np.vstack([np.eye(27),np.ones(27),regional])
    low=np.r_[np.zeros(27),1-TOTAL_TOL,np.repeat(cfg['min_region_share'],5)]
    high=np.r_[upper/total,1+TOTAL_TOL,np.repeat(np.inf,5)]
    return A,low,high

def solve_scalar(profile,total,cfg,weights):
    """Solve in shares, retaining the archived total-capacity tolerance.

    Unshifted objective = w_H HHI - sum_k w_k utility_k.
    Adding sum_k w_k converts its bound to normalized scalar cost.
    """
    import osqp
    w=np.asarray(weights,float)
    if w.shape!=(8,) or (w<0).any() or abs(w.sum()-1)>1e-10:raise ValueError('Invalid convex weights.')
    q=-profile[SCORES].to_numpy(float)@w[:7];h=float(w[7]);A,low,high=constraint_matrix(profile,total,cfg)
    start=time.perf_counter()
    if h==0:
        finite=np.isfinite(high);B=np.vstack([A[finite],-A]);rhs=np.r_[high[finite],-low]
        r=linprog(q,A_ub=B,b_ub=rhs,bounds=[(None,None)]*27,method='highs',
            options={'dual_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9})
        if not r.success:raise RuntimeError('LP failure: '+r.message)
        s=r.x;dual=r.ineqlin.marginals;lower=float(rhs@dual);primal=float(q@s)
        stationarity=float(np.max(np.abs(q-B.T@dual)));status='optimal';solver='HiGHS';iterations=int(r.nit)
    else:
        qp=osqp.OSQP();qp.setup(P=sparse.eye(27,format='csc')*(2*h),q=q,A=sparse.csc_matrix(A),l=low,u=high,
            eps_abs=1e-9,eps_rel=1e-9,max_iter=200000,polishing=True,verbose=False)
        r=qp.solve(raise_error=False)
        if r.info.status_val!=1:raise RuntimeError('QP failure: '+r.info.status)
        s=r.x;y=r.y;v=q+A.T@y
        support=float(np.sum(high[y>0]*y[y>0])+np.sum(low[y<0]*y[y<0]))
        lower=float(-support-v@v/(4*h));primal=float(h*(s@s)+q@s)
        stationarity=float(np.max(np.abs(2*h*s+q+A.T@y)))
        status=r.info.status;solver='OSQP';iterations=int(r.info.iter)
    residual=float(max(np.max(np.maximum(low-A@s,0)),np.max(np.maximum(A@s-high,0))))
    gap=primal-lower
    if not np.isfinite([primal,lower,residual,stationarity,gap]).all() or residual>2e-8 or stationarity>2e-7 or abs(gap)>2e-7:
        raise RuntimeError(f'Invalid convex certificate: primal={residual:g}, stationarity={stationarity:g}, gap={gap:g}.')
    x=s*total;raw=objectives(profile,x,total)[0]
    row=dict(scenario_mw=total,**dict(zip(ALLOC,x)),**dict(zip(RAW,raw)),fixed_index=float(index_from_raw(raw[None,:])[0]),
        scalar_cost=float(raw@w+w[:7].sum()),primal_objective=primal,dual_lower_bound=lower,duality_gap=gap,
        primal_residual=residual,stationarity_residual=stationarity,solver_status=status,solver=solver,
        iterations=iterations,solve_seconds=time.perf_counter()-start)
    validate_allocations(profile,pd.DataFrame([row]),cfg)
    return row

def convex_front(profile,total,cfg,variant,count):
    rows=[]
    for i,w in enumerate(preference_weights(variant,count)):
        row=solve_scalar(profile,total,cfg,w);row.update(variant=variant,weight_id=i,method='convex_preferences')
        row.update({f'weight_{j}':v for j,v in enumerate(w)});rows.append(row)
    return pd.DataFrame(rows)

def fixed_index_optimum(profile,total,cfg):
    row=solve_scalar(profile,total,cfg,np.full(8,1/8));row['fixed_index_upper_bound']=1/8-row['dual_lower_bound']
    row['method']='convex_fixed_index';return pd.DataFrame([row])
