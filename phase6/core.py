"""Definitions shared by the experiments. All phase5 inputs are read-only."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd

UFS = ['AC','AL','AP','AM','BA','CE','DF','ES','GO','MA','MT','MS','MG','PA','PB','PR','PE','PI','RJ','RN','RS','RO','RR','SC','SP','SE','TO']
OBJECTIVES = ['economic','connectivity','renewable','demographic','logistics','energy_scale','carbon','concentration_hhi']
SCORES = ['gdp_score','connectivity_score','renewable_score','demographic_score','logistics_score','energy_scale_score','carbon_utility']
VARIANTS = {'4_original':[0,1,2,6], '5_core':[0,1,2,6,7], '6_core':[0,1,2,5,6,7], '7_no_logistics':[0,1,2,3,5,6,7], '8_full':list(range(8))}
REGIONS = ['North','Northeast','Central-West','Southeast','South']
ALLOC = [f'alloc_{u}_mw' for u in UFS]
RAW = [f'full_objective_{o}' for o in OBJECTIVES]
TOTAL_TOL = 1e-5
DOM_TOL = 1e-8

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024), b''): h.update(chunk)
    return h.hexdigest()

def json_write(value, path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False,default=str),encoding='utf-8')
    os.replace(temp,path)

def csv_write(frame,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    frame.to_csv(temp,index=False,encoding='utf-8-sig');os.replace(temp,path)

def read_csv(path): return pd.read_csv(path,encoding='utf-8-sig')

def ordered(profile):
    if len(profile)!=27 or profile.UF.duplicated().any() or set(profile.UF)!=set(UFS):
        raise ValueError('Expected exactly 27 distinct federative units.')
    return profile.set_index('UF').loc[UFS].reset_index()

def minmax(values, benefit=True):
    x=np.asarray(values,float)
    if not np.isfinite(x).all():raise ValueError('Missing or nonfinite input; imputation is forbidden.')
    z=(x-x.min())/(x.max()-x.min()) if x.max()>x.min() else np.full(len(x),.5)
    return z if benefit else 1-z

def rescore(profile, carbon='total'):
    if carbon not in ['total','energy']:raise ValueError('Unknown carbon definition.')
    p=ordered(profile.copy())
    for src,dst in [('gdp_current_brl','gdp_score'),('broadband_value','connectivity_score'),('renewable_capacity_mw','renewable_score'),('population','demographic_score'),('road_paved_km_proxy','logistics_score'),('forecast_energy_mwh','energy_scale_score')]:
        p[dst]=minmax(p[src])
    if (p.energy_consumption_mwh<=0).any():raise ValueError('Consumption denominator must be positive.')
    p['carbon_intensity']=p['emissions_co2e_ar5_'+carbon]/p.energy_consumption_mwh
    p['carbon_utility']=minmax(p.carbon_intensity,False);p['carbon_definition']=carbon
    fields=['UF','population','gdp_current_brl','broadband_value','renewable_capacity_mw','energy_consumption_mwh',
        'emissions_co2e_ar5_total','emissions_co2e_ar5_energy','road_paved_km_proxy','forecast_energy_mwh',
        'forecast_low_mwh','forecast_high_mwh','region','carbon_intensity','carbon_definition']+SCORES
    fields += [k for k in ['aneel_snapshot_date','aneel_snapshot_year','historical_reference_year'] if k in p]
    return p[fields]

def objectives(profile,x,total):
    s=np.atleast_2d(np.asarray(x,float))/float(total)
    return np.column_stack([-s@profile[SCORES].to_numpy(float),np.sum(s*s,axis=1)])

def costs(raw):
    f=np.atleast_2d(raw).copy();f[:,:7]+=1
    if not np.isfinite(f).all() or np.min(f)<-2e-5 or np.max(f)>1+2e-5:
        raise ValueError('Objective outside normalized evaluation box.')
    return np.clip(f,0,1)

def index_from_raw(raw):return (-np.sum(raw[:,:7],axis=1)+1-raw[:,7])/8

def evaluate(profile,frame):
    pieces=[]
    for total,g in frame.groupby('scenario_mw',sort=False):
        g=g.copy();f=objectives(profile,g[ALLOC].to_numpy(float),total)
        g[RAW]=f;g['fixed_index']=index_from_raw(f);pieces.append(g)
    return pd.concat(pieces,ignore_index=True)

def bounds(profile,total,cfg):
    cap=cfg['base_beta']*profile.forecast_low_mwh.to_numpy(float)/(8760*cfg['base_pue']*cfg['base_utilization'])
    upper=np.minimum(cap,cfg['max_state_share']*total);regions=profile.region.to_numpy()
    if set(regions)!=set(REGIONS):raise ValueError('Unexpected macro-region labels.')
    if upper.sum()<total*(1-TOTAL_TOL)-1e-8 or any(upper[regions==r].sum()<cfg['min_region_share']*total-1e-8 for r in REGIONS):
        raise ValueError(f'Infeasible budget: {total:g} MW, beta={cfg["base_beta"]}.')
    return cap,upper,regions

def violations(profile,x,total,cfg):
    x=np.atleast_2d(x);_,upper,regions=bounds(profile,total,cfg)
    regional=np.column_stack([x[:,regions==r].sum(axis=1) for r in REGIONS])
    return np.maximum.reduce([np.maximum(-x,0).max(axis=1)/total,np.maximum(x-upper,0).max(axis=1)/total,
        np.maximum(abs(x.sum(axis=1)/total-1)-TOTAL_TOL,0),np.maximum(cfg['min_region_share']-regional/total,0).max(axis=1)])

def validate_allocations(profile,frame,cfg,tol=2e-8):
    if not np.isfinite(frame[ALLOC].to_numpy(float)).all():raise ValueError('Nonfinite allocation.')
    for total,g in frame.groupby('scenario_mw'):
        worst=float(violations(profile,g[ALLOC].to_numpy(float),total,cfg).max())
        if worst>tol:raise ValueError(f'Allocation violates feasibility by {worst:g} of total at {total:g} MW.')

def _capped_distribution(weights,capacity,amount):
    """Distribute a fixed amount, redistributing shares when a bound binds."""
    weights=np.maximum(np.asarray(weights,float),1e-9)
    capacity=np.asarray(capacity,float);x=np.zeros_like(capacity);left=float(amount)
    if left<0 or capacity.sum()<left-1e-8:raise ValueError('Insufficient capacity for a regional quota.')
    for _ in range(len(weights)+2):
        room=np.maximum(capacity-x,0);active=room>1e-12
        if left<=1e-10:break
        if not active.any():break
        ix=np.flatnonzero(active);w=weights[ix]
        add=np.minimum(left*w/w.sum(),room[ix]);x[ix]+=add;left-=float(add.sum())
    if left>1e-8:raise ValueError('Could not distribute the feasible capacity budget.')
    return x

def repair(weights,total,cap,regions,min_region,max_share,diagnostics=None):
    """Keep every successful legacy allocation exactly; repair failed quotas.

    The fallback uses the same weights and no additional random draws. Regional
    quotas are satisfied by capped redistribution before the residual budget is
    allocated. Neither the feasible region nor its tolerances is relaxed.
    """
    weights=np.asarray(weights,float);cap=np.asarray(cap,float);regions=np.asarray(regions)
    if not np.isfinite(weights).all() or not np.isfinite(cap).all() or (cap<0).any():
        raise ValueError('Invalid initialization weights or capacities.')
    upper=np.minimum(cap,max_share*total);x=np.zeros(len(weights));remaining=float(total)
    for r in REGIONS:
        ix=np.flatnonzero(regions==r);q=min(min_region*total,float(upper[ix].sum()))
        w=np.maximum(weights[ix],1e-9);local=np.minimum(q*w/w.sum(),upper[ix])
        x[ix]+=local;remaining-=float(local.sum())
    if remaining < -1e-8:remaining=0.
    for _ in range(len(weights)+3):
        active=x<upper-1e-8
        if remaining<=1e-8 or not active.any():break
        w=np.maximum(weights[active],1e-9);ix=np.flatnonzero(active)
        add=np.minimum(remaining*w/w.sum(),upper[ix]-x[ix]);x[ix]+=add;used=float(add.sum())
        if used<=1e-10:break
        remaining-=used
    if abs(x.sum()-total)>1e-6 or any(x[regions==r].sum()<min_region*total-1e-6 for r in REGIONS):
        quota=min_region*total
        if upper.sum()<total-1e-8 or len(REGIONS)*quota>total+1e-8:
            raise ValueError('Infeasible initialization budget; constraints were not relaxed.')
        x=np.zeros(len(weights))
        for r in REGIONS:
            ix=np.flatnonzero(regions==r)
            x[ix]=_capped_distribution(weights[ix],upper[ix],quota)
        remaining=max(0.,total-float(x.sum()))
        x+=_capped_distribution(weights,np.maximum(upper-x,0),remaining)
        if abs(x.sum()-total)>1e-6 or (x>upper+1e-8).any() or any(x[regions==r].sum()<quota-1e-6 for r in REGIONS):
            raise ValueError('Capped regional initialization failed its feasibility check.')
        if diagnostics is not None:diagnostics['regional_repair_count']=diagnostics.get('regional_repair_count',0)+1
    return x

def make_baselines(profile,total,cfg):
    cap,_,regions=bounds(profile,total,cfg);rows=[]
    vectors=[('equal',np.ones(27))]+[(OBJECTIVES[i],profile[c].to_numpy(float)) for i,c in enumerate(SCORES)]
    for name,w in vectors:
        x=repair(w,total,cap,regions,cfg['min_region_share'],cfg['max_state_share'])
        rows.append(dict(scenario_mw=total,method=name,**dict(zip(ALLOC,x))))
    return evaluate(profile,pd.DataFrame(rows))

def unique_front(x,raw=None):
    """Exact deduplication and Pareto dominance without front truncation."""
    x=np.asarray(x,float)
    if not len(x):return np.array([],dtype=int)
    _,idx=np.unique(x,axis=0,return_index=True);idx=np.sort(idx)
    f=x[idx] if raw is None else np.asarray(raw)[idx];keep=np.ones(len(idx),bool)
    for i in range(len(idx)):
        if np.any(np.all(f<=f[i],axis=1)&np.any(f<f[i],axis=1)):keep[i]=False
    return idx[keep]

def coverage(a,b,strict=False,tol=DOM_TOL):
    a=np.atleast_2d(a);b=np.atleast_2d(b)
    if not len(b):return float('nan')
    hit=np.zeros(len(b),bool)
    for v in a:
        mask=np.all(v<=b+tol,axis=1)
        if strict:mask &= np.any(v<b-tol,axis=1)
        hit |= mask
    return float(hit.mean())

def hv_hits(f,points):
    f=np.asarray(f);hit=np.zeros(len(points),bool)
    if not len(f):return hit
    f=f[unique_front(f)];eligible=np.flatnonzero(np.all(points>=f.min(axis=0),axis=1))
    for start in range(0,len(eligible),2048):
        ix=eligible[start:start+2048]
        for v in f:
            active=ix[~hit[ix]]
            if not len(active):break
            hit[active] |= np.all(points[active]>=v,axis=1)
    return hit

def metrics(f,baseline,points):
    hit=hv_hits(f,points);hv=float(hit.mean())
    return dict(hypervolume=hv,hv_mc_se=float(np.sqrt(hv*(1-hv)/len(points))),
        coverage_weak=coverage(f,baseline),coverage_strict=coverage(f,baseline,True),
        reverse_coverage_weak=coverage(baseline,f),reverse_coverage_strict=coverage(baseline,f,True),
        n_rows=len(f),n_unique=len(np.unique(f,axis=0)),n_front=len(unique_front(f)),hv_samples=len(points))
