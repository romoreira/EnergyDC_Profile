"""Separate scalar, set-quality, feasibility, and allocation evidence."""
from core import *

def summary(frame,keys,columns):
    rows=[]
    for key,g in frame.groupby(keys,sort=False):
        if not isinstance(key,tuple):key=(key,)
        row=dict(zip(keys,key));row['n_seeds']=len(g)
        for c in columns:
            x=g[c].to_numpy(float)
            for stat,value in [('mean',x.mean()),('std',x.std(ddof=1) if len(x)>1 else 0),('q05',np.quantile(x,.05)),('median',np.median(x)),('q95',np.quantile(x,.95))]:
                row[c+'_'+stat]=float(value)
        rows.append(row)
    return pd.DataFrame(rows)

def analysis(out,conditions,nsga,convex,optima,baseline,points,progress=print):
    tables=Path(out)/'tables';reference=conditions['reference']['profile']
    views={'anchor_total':reference,'anchor_energy':rescore(reference,'energy')}
    seed_rows=[];comparison=[];gaps=[];regrets=[];state_rows=[];centroids=[];constraint_rows=[];cross_rows=[]
    for condition,c in conditions.items():
        profile=c['profile'];cfg=c['cfg'];progress(f'  indicators: {condition}')
        for (variant,total),qf in convex.loc[convex.condition.eq(condition)].groupby(['variant','scenario_mw'],sort=False):
            pool=nsga.loc[nsga.condition.eq(condition)&nsga.variant.eq(variant)&nsga.scenario_mw.eq(total)]
            base=baseline.loc[baseline.condition.eq(condition)&baseline.scenario_mw.eq(total)]
            qo=optima.loc[optima.condition.eq(condition)&optima.scenario_mw.eq(total)].iloc[0]
            anchor_base=costs(objectives(reference,base[ALLOC].to_numpy(float),total))
            weights=qf[[f'weight_{i}' for i in range(8)]].to_numpy(float)
            qp_cost=qf.scalar_cost.to_numpy(float);qp_lower=qf.dual_lower_bound.to_numpy(float)+weights[:,:7].sum(axis=1)
            for seed,run in pool.groupby('seed',sort=True):
                anchor=costs(objectives(reference,run[ALLOC].to_numpy(float),total));met=metrics(anchor,anchor_base,points)
                met.update(condition=condition,variant=variant,scenario_mw=total,seed=int(seed),best_fixed_index=float(run.fixed_index.max()),
                    evaluation_space='frozen_phase5_total_eight',index_space='condition_native_eight')
                seed_rows.append(met)
                found=float(run.fixed_index.max());upper=float(qo.fixed_index_upper_bound)
                if found>upper+3e-7:raise ValueError('Candidate exceeds the convex index certificate.')
                gaps.append(dict(condition=condition,variant=variant,scenario_mw=total,seed=int(seed),
                    best_nsga_index=found,best_baseline_index=float(base.fixed_index.max()),convex_index=float(qo.fixed_index),
                    convex_index_upper_bound=upper,gap_to_convex=float(qo.fixed_index)-found,certified_upper_gap=upper-found,
                    relative_gap=(upper-found)/max(abs(upper),1e-12),improvement_over_best_seeded_baseline=found-float(base.fixed_index.max())))
                own=costs(run[RAW].to_numpy(float));best=(own@weights.T).min(axis=0);regret=best-qp_cost;bound=best-qp_lower
                if regret.min() < -3e-7:raise ValueError('Candidate beats a scalarization certificate beyond tolerance.')
                regrets.append(dict(condition=condition,variant=variant,scenario_mw=total,seed=int(seed),preferences=len(weights),
                    mean_scalar_gap=float(regret.mean()),median_scalar_gap=float(np.median(regret)),p95_scalar_gap=float(np.quantile(regret,.95)),
                    max_scalar_gap=float(regret.max()),mean_certified_gap=float(bound.mean()),fraction_within_1e_5=float(np.mean(bound<=1e-5))))
                if variant=='6_core':
                    ix=unique_front(run[ALLOC].to_numpy(float),own);centroid=run.iloc[ix][ALLOC].to_numpy(float).mean(axis=0)/total
                    centroids.extend(dict(condition=condition,scenario_mw=total,seed=int(seed),UF=u,mean_share=v) for u,v in zip(UFS,centroid))
            for view,ep in dict(views,condition_native_eight=profile).items():
                bcost=costs(objectives(ep,base[ALLOC].to_numpy(float),total));bhit=hv_hits(bcost,points)
                for name,frame in [('nsga_pooled',pool),('convex_preferences',qf),('baselines',base)]:
                    if frame.empty:continue
                    fc=costs(objectives(ep,frame[ALLOC].to_numpy(float),total));met=metrics(fc,bcost,points)
                    hit=hv_hits(fc,points);d=hit.astype(float)-bhit.astype(float)
                    met.update(condition=condition,variant=variant,scenario_mw=total,method=name,evaluation_space=view,
                        baseline_hypervolume=float(bhit.mean()),hv_minus_baselines=float(d.mean()),
                        hv_difference_mc_se=float(d.std(ddof=1)/np.sqrt(len(d))),
                        best_index_in_evaluation_space=float(index_from_raw(objectives(ep,frame[ALLOC].to_numpy(float),total)).max()))
                    comparison.append(met)
            if pool.empty:continue
            own_pool=costs(pool[RAW].to_numpy(float));own_q=costs(qf[RAW].to_numpy(float));ix=VARIANTS[variant]
            comparison.append(dict(condition=condition,variant=variant,scenario_mw=total,method='directional_search_vs_convex',
                evaluation_space='condition_native_objectives',coverage_weak=coverage(own_pool[:,ix],own_q[:,ix]),
                coverage_strict=coverage(own_pool[:,ix],own_q[:,ix],True),reverse_coverage_weak=coverage(own_q[:,ix],own_pool[:,ix]),
                reverse_coverage_strict=coverage(own_q[:,ix],own_pool[:,ix],True)))
            if variant=='6_core':
                ix=unique_front(pool[ALLOC].to_numpy(float),own_pool);x=pool.iloc[ix][ALLOC].to_numpy(float)
                cap,upper,regions=bounds(profile,total,cfg)
                for j,u in enumerate(UFS):
                    v=x[:,j]/total
                    state_rows.append(dict(condition=condition,scenario_mw=total,UF=u,n_unique_front=len(x),mean_share=float(v.mean()),
                        median_share=float(np.median(v)),q05_share=float(np.quantile(v,.05)),q95_share=float(np.quantile(v,.95)),mean_mw=float(x[:,j].mean())))
                    constraint_rows.append(dict(condition=condition,scenario_mw=total,UF=u,energy_cap_mw=cap[j],
                        state_share_cap_mw=cfg['max_state_share']*total,effective_cap_mw=upper[j],effective_cap_share=upper[j]/total,
                        energy_is_tighter=bool(cap[j]<cfg['max_state_share']*total),active_fraction=float(np.mean(abs(x[:,j]-upper[j])<=1e-6*total)),
                        mean_slack_mw=float((upper[j]-x[:,j]).mean()),activity_tolerance_mw=1e-6*total))
    seed=pd.DataFrame(seed_rows);cmp=pd.DataFrame(comparison);gap=pd.DataFrame(gaps);regret=pd.DataFrame(regrets);cent=pd.DataFrame(centroids)
    for name,frame in [('seed_metrics',seed),('comparison_metrics',cmp),('fixed_index_gaps',gap),('scalarization_gaps',regret),
        ('state_allocations',pd.DataFrame(state_rows)),('state_constraints',pd.DataFrame(constraint_rows)),('seed_state_centroids',cent)]:
        csv_write(frame,tables/(name+'.csv'))
    keys=['condition','variant','scenario_mw']
    csv_write(summary(seed,keys,['hypervolume','coverage_weak','coverage_strict','reverse_coverage_weak','best_fixed_index']),tables/'seed_summary.csv')
    csv_write(summary(gap,keys,['gap_to_convex','relative_gap','improvement_over_best_seeded_baseline']),tables/'fixed_index_gap_summary.csv')
    csv_write(summary(regret,keys,['mean_scalar_gap','p95_scalar_gap','max_scalar_gap','fraction_within_1e_5']),tables/'scalarization_gap_summary.csv')
    refcent=cent.loc[cent.condition.eq('reference')].drop(columns='condition');shifts=[];effects=[]
    for condition in conditions:
        if condition=='reference':continue
        cur=cent.loc[cent.condition.eq(condition)].drop(columns='condition')
        if cur.empty:continue
        paired=cur.merge(refcent,on=['scenario_mw','seed','UF'],suffixes=('_new','_reference'),validate='one_to_one')
        paired['condition']=condition;paired['delta_share_pp']=100*(paired.mean_share_new-paired.mean_share_reference);shifts.append(paired)
        for (total,seedid),g in paired.groupby(['scenario_mw','seed']):
            effects.append(dict(condition=condition,scenario_mw=total,seed=int(seedid),comparison='paired_seed_front_centroids',
                half_l1_share=float(np.abs(g.delta_share_pp).sum()/200),max_state_change_pp=float(np.abs(g.delta_share_pp).max())))
    if shifts:csv_write(pd.concat(shifts,ignore_index=True),tables/'allocation_shifts_by_seed.csv')
    if effects:csv_write(pd.DataFrame(effects),tables/'allocation_effects_by_seed.csv')
    ref=convex.loc[convex.condition.eq('reference')&convex.variant.eq('6_core')]
    changed=convex.loc[~convex.condition.eq('reference')&convex.variant.eq('6_core')];delta_rows=[];convex_shifts=[];active_rows=[]
    for condition,cur in changed.groupby('condition',sort=False):
        joined=cur.merge(ref,on=['scenario_mw','weight_id'],suffixes=('_new','_reference'),validate='one_to_one')
        for _,r in joined.iterrows():
            total=float(r.scenario_mw);delta=np.array([r[col+'_new']-r[col+'_reference'] for col in ALLOC])/total
            delta_rows.append(dict(condition=condition,scenario_mw=total,weight_id=int(r.weight_id),
                half_l1_share=float(np.abs(delta).sum()/2),max_state_change_pp=float(np.abs(delta).max()*100)))
            convex_shifts.extend(dict(condition=condition,scenario_mw=total,weight_id=int(r.weight_id),UF=u,delta_share_pp=100*d) for u,d in zip(UFS,delta))
    r_cfg=conditions['reference']['cfg'];r_prof=conditions['reference']['profile']
    for method,frame in [('convex_preferences',changed),('nsga_saved_rows',nsga.loc[nsga.variant.eq('6_core')&~nsga.condition.eq('reference')])]:
        for (condition,total),g in frame.groupby(['condition','scenario_mw']):
            x=g[ALLOC].to_numpy(float);_,upper,_=bounds(r_prof,total,r_cfg);excess=np.maximum(x-upper,0)
            cross_rows.append(dict(condition=condition,scenario_mw=total,method=method,target_constraint='reference_margin_and_beta',
                fraction_infeasible=float(np.mean(violations(r_prof,x,total,r_cfg)>2e-8)),max_state_excess_mw=float(excess.max()),
                mean_total_excess_mw=float(excess.sum(axis=1).mean())))
    for (condition,total),g in convex.loc[convex.variant.eq('6_core')].groupby(['condition','scenario_mw']):
        cap,upper,_=bounds(conditions[condition]['profile'],total,conditions[condition]['cfg']);x=g[ALLOC].to_numpy(float)
        for j,u in enumerate(UFS):
            active_rows.append(dict(condition=condition,scenario_mw=total,UF=u,energy_cap_mw=cap[j],effective_cap_mw=upper[j],
                state_share_cap_mw=conditions[condition]['cfg']['max_state_share']*total,
                energy_is_tighter=bool(cap[j]<conditions[condition]['cfg']['max_state_share']*total),
                active_fraction=float(np.mean(abs(x[:,j]-upper[j])<=total*1e-6)),mean_slack_mw=float((upper[j]-x[:,j]).mean())))
    for name,rows in [('convex_paired_effects',delta_rows),('convex_state_shifts',convex_shifts),('cross_feasibility',cross_rows),('convex_state_constraints',active_rows)]:
        csv_write(pd.DataFrame(rows),tables/(name+'.csv'))
    present=set(nsga.condition);beta_conditions={k for k in conditions if k.startswith('beta_')}
    status=dict(seed_stability='complete',convex_comparison='complete',
        margin_ablation='complete' if 'margin_zero' in present else 'convex_only',
        beta_carbon_sensitivity='complete' if beta_conditions<=present else 'convex_only',
        temporal_profile='complete' if 'profile_2023' in present else 'convex_only',
        normalization='Frozen total/energy anchor profiles for cross-condition indicators; native scores separately labelled.',
        carbon_scope='Regional emissions/consumption proxies, not electricity emission factors.',
        temporal_scope='Historical profile updated to 2023, including population-vintage change; snapshots and forecast held fixed.',
        forecast_scope='Margin ablation holds the forecast fixed; it does not establish added value of forecasting.',
        set_scope='Finite scalarization weights; no full-front recovery or equal compute-budget claim.')
    return status
