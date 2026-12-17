#!/usr/bin/env python3
"""Run the additive evaluation, preserving all phase5 inputs."""
from __future__ import annotations
import os
for _name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ.setdefault(_name,'1')
import argparse
import concurrent.futures
import importlib.metadata
import sys
import zipfile
import yaml
from core import *
from data import audit_source,build_conditions
from optimizers import run_nsga,convex_front,fixed_index_optimum

HERE=Path(__file__).resolve().parent

def progress(message):print(message,flush=True)

def cached(path,make):
    path=Path(path);receipt=path.with_suffix('.sha256')
    if path.exists():
        if not receipt.is_file() or receipt.read_text().strip()!=digest(path):
            raise ValueError(f'Checkpoint integrity failure: {path}. Remove only this checkpoint and its .sha256 to recompute it.')
        return read_csv(path)
    frame=make();csv_write(frame,path);receipt.write_text(digest(path),encoding='ascii');return frame

def nsga_task(args):
    path,profile,base,total,seed,variant,cfg,condition=args
    def make():
        frame=run_nsga(profile,base,total,seed,variant,cfg);frame['condition']=condition;return frame
    reused=Path(path).exists()
    try:
        frame=cached(path,make);validate_allocations(profile,frame,cfg)
    except Exception as exc:
        raise RuntimeError(f'{condition}, {total:g} MW, seed {seed}: {exc}') from exc
    repaired=int(frame['regional_repair_count'].iloc[0]) if 'regional_repair_count' in frame else None
    sbx=int(frame['sbx_divide_warning_count'].iloc[0]) if 'sbx_divide_warning_count' in frame else None
    return str(path),len(frame),reused,repaired,sbx

def report_job(i,n,result):
    path,count,reused,repaired,sbx=result
    detail='reused checkpoint' if reused else f'regional repairs={repaired}, SBX notices={sbx}'
    progress(f'  [{i}/{n}] {Path(path).stem}: {count} solutions; {detail}')

def package(out):
    out=Path(out);target=out/'phase6_results.zip';temp=target.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file() and p!=target and p!=temp and 'checkpoints' not in p.relative_to(out).parts and not p.name.endswith('.tmp'):
                z.write(p,p.relative_to(out))
    os.replace(temp,target);return target

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--config',type=Path,default=Path('config.yaml'),help='Existing project config; uses output_root only.')
    p.add_argument('--phase5',type=Path,help='Complete phase5 result directory; overrides config.')
    p.add_argument('--output',type=Path,help='Separate destination directory.')
    p.add_argument('--resume',action='store_true',help='Reuse validated checkpoints with identical inputs/code/settings.')
    p.add_argument('--workers',type=int,default=1,help='Parallel NSGA-II processes.')
    p.add_argument('--smoke',action='store_true',help='Two seeds, population 40, eight generations; NON-PUBLICATION test.')
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--analysis-only',action='store_true',help='All convex comparisons and archived metrics; skip new NSGA-II runs.')
    mode.add_argument('--figures-only',action='store_true',help='Regenerate graphics from existing output tables.')
    mode.add_argument('--prepare-only',action='store_true',help='Audit and construct inputs without optimizing.')
    p.add_argument('--weights',type=int,default=120,help='Positive scalarization weights per formulation/scenario.')
    p.add_argument('--hv-samples',type=int,default=30000,help='Shared uniform integration points; 30000 reproduces phase5.')
    p.add_argument('--population-csv',type=Path,default=HERE/'assets/population_2020_2023.csv')
    args=p.parse_args(argv)
    if args.workers<1 or args.weights<9 or args.hv_samples<1000:p.error('Require workers>=1, weights>=9, hv-samples>=1000.')
    if args.phase5:source=args.phase5.expanduser().resolve()
    else:
        config=args.config.expanduser().resolve()
        if not config.is_file():p.error('Use the existing --config, or --phase5 with the complete result directory.')
        doc=yaml.safe_load(config.read_text(encoding='utf-8'));root=Path(doc['output_root']).expanduser()
        if not root.is_absolute():root=config.parent/root
        source=(root/'phase5').resolve()
    out=(args.output or source.parent/('phase6_smoke' if args.smoke else 'phase6')).expanduser().resolve()
    if out==source or source in out.parents or out in source.parents:p.error('Output must be separate from the phase5 input tree.')
    if args.figures_only:
        if not (out/'evaluation_status.json').is_file():p.error('No completed analysis at --output.')
        stored=json.loads((out/'run_manifest.json').read_text());from figures import make_figures
        make_figures(out,stored['smoke']);progress(f'Archive: {package(out)}');return
    progress('[1/5] Auditing archived allocations, objectives, indices, and constraints')
    profile,archived,original_base,manifest,audit=audit_source(source)
    if abs(manifest['settings']['base_beta']-.05)>1e-12:raise ValueError('This design expects reference beta=0.05.')
    population=args.population_csv.expanduser().resolve()
    if not population.is_file():raise FileNotFoundError(population)
    bundled=population==(HERE/'assets/population_2020_2023.csv').resolve()
    if bundled:
        receipt=json.loads(population.with_suffix('.json').read_text())
        if digest(population)!=receipt['output_sha256']:raise ValueError('Bundled population excerpt was modified.')
    forecast=json.loads((source/'processed/forecast_selection.json').read_text())
    settings=dict(manifest['settings']);seeds=list(manifest['seeds']);scenarios=list(map(float,manifest['scenarios']))
    if args.smoke:seeds=seeds[:2];settings.update(population_size=40,generations=8)
    count=12 if args.smoke else args.weights;samples=min(args.hv_samples,5000) if args.smoke else args.hv_samples
    conditions,provenance=build_conditions(source,profile,settings,forecast['uncertainty_fraction'],population)
    for c in conditions.values():
        for total in scenarios:bounds(c['profile'],total,c['cfg'])
    versions={name:importlib.metadata.version(name) for name in ['numpy','pandas','scipy','pymoo','osqp','matplotlib','PyYAML','openpyxl']}
    if versions['pymoo']!='0.6.1.5':raise ValueError('Install pymoo==0.6.1.5 to preserve the search protocol.')
    fingerprint=dict(inputs=audit['inputs_sha256'],population_sha256=digest(population),settings=settings,
        scenarios=scenarios,seeds=seeds,weights=count,hv_samples=samples,hv_seed=12345,smoke=args.smoke,
        code={str(f.relative_to(HERE)):digest(f) for f in sorted(HERE.rglob('*.py')) if '__pycache__' not in f.parts},
        packages=versions,conditions={k:{v:c[v] for v in ['beta','margin','carbon','profile_year']} for k,c in conditions.items()})
    if out.exists() and any(out.iterdir()):
        if not args.resume:raise ValueError(f'{out} is nonempty. Use --resume or a new --output.')
        previous=json.loads((out/'run_manifest.json').read_text(encoding='utf-8'))
        if previous!=fingerprint:
            from compatibility import migrate_compatible_resume
            if not migrate_compatible_resume(previous,fingerprint,out,HERE):
                raise ValueError('Resume refused: inputs, code, packages, or settings changed outside the compatible patch. Choose a new --output.')
            progress('  Compatible regional-quota patch accepted; existing checkpoints are retained.')
        if args.analysis_only and (out/'evaluation_status.json').exists():
            if json.loads((out/'evaluation_status.json').read_text()).get('new_run_groups',0)>0:
                raise ValueError('This output already includes new runs. Resume without --analysis-only, or use --figures-only.')
    out.mkdir(parents=True,exist_ok=True)
    for folder in ['processed','tables','figures','checkpoints']:(out/folder).mkdir(exist_ok=True)
    json_write(fingerprint,out/'run_manifest.json');json_write(audit,out/'input_audit.json')
    json_write(dict(phase5=manifest['packages'],phase6=versions,
        differences={k:[v,versions.get(k)] for k,v in manifest['packages'].items() if versions.get(k)!=v}),out/'software_comparison.json')
    csv_write(provenance,out/'processed/temporal_provenance.csv');csv_write(read_csv(population),out/'processed/population_reference.csv')
    if bundled:json_write(receipt,out/'processed/population_provenance.json')
    else:json_write(dict(source=str(population),sha256=digest(population),note='User-supplied population; verify its source vintage.'),out/'processed/population_provenance.json')
    for key,c in conditions.items():csv_write(c['profile'],out/'processed'/f'profile_{key}.csv')
    json_write(dict(new_nsga_runs=7*len(scenarios)*len(seeds),reused_nsga_runs=5*len(scenarios)*len(seeds),
        convex_preference_solves=12*len(scenarios)*count,fixed_index_solves=8*len(scenarios),training_runs=0,smoke=args.smoke),out/'execution_plan.json')
    if args.prepare_only:progress(f'Input audit and plan saved at {out}');return
    base_parts=[]
    for key,c in conditions.items():
        for total in scenarios:
            g=original_base.loc[original_base.scenario_mw.eq(total)].copy() if key=='reference' else make_baselines(c['profile'],total,c['cfg'])
            validate_allocations(c['profile'],g,c['cfg']);g['condition']=key;base_parts.append(g)
    baseline=pd.concat(base_parts,ignore_index=True);csv_write(baseline,out/'tables/baselines.csv')
    progress('[2/5] Solving independent convex index and native-objective scalarizations')
    qp_parts=[];opt_parts=[]
    for key,c in conditions.items():
        for total in scenarios:
            for variant in VARIANTS if key=='reference' else ['6_core']:
                target=out/'checkpoints'/f'convex_{key}_{variant}_{total:g}.csv'
                q=cached(target,lambda:convex_front(c['profile'],total,c['cfg'],variant,count));q['condition']=key;qp_parts.append(q)
            q=cached(out/'checkpoints'/f'optimum_{key}_{total:g}.csv',lambda:fixed_index_optimum(c['profile'],total,c['cfg']))
            q['condition']=key;opt_parts.append(q)
        progress(f'  convex references complete: {key}')
    convex=pd.concat(qp_parts,ignore_index=True);optima=pd.concat(opt_parts,ignore_index=True)
    csv_write(convex,out/'tables/convex_solutions.csv');csv_write(optima,out/'tables/fixed_index_optima.csv')
    old=archived.loc[archived.seed.isin(seeds)&archived.scenario_mw.isin(scenarios)].copy();old['condition']='reference'
    parts=[old];tasks=[]
    if not args.analysis_only:
        for key,c in conditions.items():
            if key=='reference':continue
            for total in scenarios:
                b=baseline.loc[baseline.condition.eq(key)&baseline.scenario_mw.eq(total)]
                for seed in seeds:tasks.append((out/'checkpoints'/f'nsga_{key}_{total:g}_{seed}.csv',c['profile'],b,total,seed,'6_core',c['cfg'],key))
        progress(f'[3/5] {len(tasks)} NSGA-II jobs, workers={args.workers}; completed checkpoints are reused')
        if args.workers==1:
            for i,task in enumerate(tasks,1):
                report_job(i,len(tasks),nsga_task(task))
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as executor:
                futures=[executor.submit(nsga_task,t) for t in tasks]
                for i,future in enumerate(concurrent.futures.as_completed(futures),1):
                    report_job(i,len(tasks),future.result())
        parts.extend(read_csv(t[0]) for t in tasks)
    else:progress('[3/5] New NSGA-II runs skipped explicitly by --analysis-only')
    nsga=pd.concat(parts,ignore_index=True);csv_write(nsga,out/'tables/nsga_solutions.csv')
    diagnostics=[col for col in ['regional_repair_count','sbx_divide_warning_count'] if col in nsga]
    if diagnostics:
        csv_write(nsga.groupby(['condition','variant','scenario_mw','seed'],as_index=False)[diagnostics].first(),out/'tables/run_diagnostics.csv')
    progress('[4/5] Per-seed quality, optimization gaps, active bounds, and allocation effects')
    from analysis import analysis
    status=analysis(out,conditions,nsga,convex,optima,baseline,np.random.default_rng(12345).random((samples,8)),progress)
    if samples==30000 and len(seeds)==len(manifest['seeds']):
        current=read_csv(out/'tables/comparison_metrics.csv')
        current=current.loc[current.condition.eq('reference')&current.method.eq('nsga_pooled')&current.evaluation_space.eq('anchor_total')]
        expected=read_csv(source/'tables/objective_ablation.csv');joined=current.merge(expected,on=['variant','scenario_mw'],validate='one_to_one')
        if len(joined)!=len(expected) or not np.allclose(joined.hypervolume,joined.common_hypervolume,atol=1e-12,rtol=0):
            raise AssertionError('Historical hypervolume protocol did not reproduce phase5.')
        status['historical_hypervolumes_reproduced']=len(joined)
    for name,sha in audit['inputs_sha256'].items():
        if digest(source/name)!=sha:raise AssertionError('A phase5 input changed during execution.')
    status.update(smoke=args.smoke,archived_run_groups=old.groupby(['variant','scenario_mw','seed']).ngroups,
        new_run_groups=len(tasks),phase5_files_unchanged=True)
    json_write(status,out/'evaluation_status.json')
    progress('[5/5] Generating PDF/PNG figures, LaTeX tables, and return archive')
    from figures import make_figures
    make_figures(out,args.smoke);progress(f'Finished. Return this file: {package(out)}')
    if args.smoke:progress('SMOKE TEST ONLY: do not use these outputs in the manuscript.')

if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:
        print('\nInterrupted. Completed checkpoints are preserved; use --resume.',file=sys.stderr);sys.exit(130)
    except Exception as exc:
        print(f'\nSTOPPED: {exc}\nCompleted checkpoints remain available. Phase5 inputs were not modified by this script.',file=sys.stderr)
        raise
