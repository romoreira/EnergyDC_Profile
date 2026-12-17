"""Strict import audit and controlled alternative profiles."""
from core import *

REQUIRED=['run_manifest.json','objective_definitions.json','processed/profile_used.csv',
    'processed/forecast_selection.json','processed/ibge_annual.csv','processed/anatel_annual.csv',
    'processed/epe_annual.csv','processed/seeg_annual.csv','tables/ablation_solutions.csv',
    'tables/robust_baselines.csv','tables/objective_ablation.csv']

def audit_source(source):
    source=Path(source)
    for name in REQUIRED:
        if not (source/name).is_file():raise FileNotFoundError(f'Missing phase5 input: {source/name}')
    m=json.loads((source/'run_manifest.json').read_text(encoding='utf-8'))
    if m.get('smoke'):raise ValueError('Phase5 source is a smoke test.')
    p=ordered(read_csv(source/'processed/profile_used.csv'));r=rescore(p)
    if not np.allclose(p[SCORES],r[SCORES],atol=1e-12,rtol=0):raise ValueError('Profile scores disagree with definitions.')
    f=read_csv(source/'tables/ablation_solutions.csv');b=read_csv(source/'tables/robust_baselines.csv')
    for frame in [f,b]:
        checked=evaluate(p,frame);original=pd.concat([g for _,g in frame.groupby('scenario_mw',sort=False)],ignore_index=True)
        if not np.allclose(checked[RAW],original[RAW],atol=1e-11,rtol=0) or not np.allclose(checked.fixed_index,original.fixed_index,atol=1e-11,rtol=0):
            raise ValueError('Saved objectives or indices disagree with allocations.')
        validate_allocations(p,frame,m['settings'])
    expected={(v,float(s),int(seed)) for v in VARIANTS for s in m['scenarios'] for seed in m['seeds']}
    actual=set((v,float(s),int(seed)) for v,s,seed in f.groupby(['variant','scenario_mw','seed']).groups)
    if actual!=expected:raise ValueError(f'Incomplete experiment: {len(actual)} versus {len(expected)} groups.')
    if any(len(g)!=8 for _,g in b.groupby('scenario_mw')):raise ValueError('Expected eight baselines per scenario.')
    return p,f,b,m,dict(solutions=len(f),runs=len(actual),states=27,inputs_sha256={n:digest(source/n) for n in REQUIRED},
        objectives_indices_and_constraints='verified',source_is_read_only=True)

def annual_column(source,file,column,year):
    f=read_csv(Path(source)/'processed'/file);f=ordered(f.loc[f.year.eq(year),['UF',column]])
    if not np.isfinite(f[column].to_numpy(float)).all():raise ValueError(f'Missing {column} in {year}.')
    return f[column].to_numpy(float)

def updated_profile(source,base,population_csv,year=2023):
    p=base.copy();provenance=[]
    for file,columns in [('ibge_annual.csv',['gdp_current_brl']),('anatel_annual.csv',['broadband_value']),
        ('epe_annual.csv',['energy_consumption_mwh']),('seeg_annual.csv',['emissions_co2e_ar5_total','emissions_co2e_ar5_energy'])]:
        for col in columns:
            p[col]=annual_column(source,file,col,year);provenance.append(dict(feature=col,reference_year=year,source=file))
    pop=read_csv(population_csv);pop=ordered(pop.loc[pop.year.eq(year)].copy())
    if not np.isfinite(pop.population.to_numpy(float)).all() or (pop.population<=0).any():raise ValueError('Invalid population.')
    p['population']=pop.population.to_numpy(float);p['historical_reference_year']=year
    provenance.append(dict(feature='population',reference_year=year,source=str(population_csv),
        note='IBGE population projection, revision 2024; population source vintage also changes.'))
    for col in ['forecast_energy_mwh','forecast_low_mwh','forecast_high_mwh','renewable_capacity_mw','road_paved_km_proxy']:
        if not np.array_equal(p[col],base[col]):raise AssertionError(f'{col} changed in temporal experiment.')
    return rescore(p),pd.DataFrame(provenance)

def build_conditions(source,base,settings,margin,population_csv):
    conditions={}
    def add(key,p,beta,rho,carbon,year):
        p=p.copy();p['forecast_low_mwh']=p.forecast_energy_mwh*(1-rho);p['forecast_high_mwh']=p.forecast_energy_mwh*(1+rho)
        conditions[key]=dict(profile=rescore(p,carbon),cfg=dict(settings,base_beta=beta,uncertainty_fraction=rho),
            beta=beta,margin=rho,carbon=carbon,profile_year=year)
    for beta in [.025,.05,.10]:
        for carbon in ['total','energy']:
            key='reference' if beta==.05 and carbon=='total' else f'beta_{beta:g}_{carbon}'
            add(key,base,beta,margin,carbon,2020)
    add('margin_zero',base,.05,0,'total',2020)
    newer,provenance=updated_profile(source,base,population_csv)
    add('profile_2023',newer,.05,margin,'total',2023)
    return conditions,provenance
