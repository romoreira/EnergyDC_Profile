#!/usr/bin/env python3
"""Phase8: rerun the complete evaluation with two corrections.

1. Logistics from the national road system (SNV) instead of the DNIT survey sum.
2. NSGA-II with a projection repair, so offspring stay feasible and the search can move.

Everything else is phase6: inputs from phase5, conditions, baselines, convex
references, 720 NSGA-II runs (all rerun, none reused), indicators and figures.
Phase5 and phase6 folders are only read.
"""
from __future__ import annotations
import os
for _name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ.setdefault(_name, '1')
import argparse
import concurrent.futures
import importlib.metadata
import json
import sys
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import search  # noqa: E402  (puts phase6 on the path)
from logistics import read_snv, logistics_proxy  # noqa: E402
from core import (UFS, ALLOC, SCORES, VARIANTS, read_csv, csv_write, json_write, digest, ordered, rescore,  # noqa: E402
                  bounds, make_baselines, validate_allocations)
from data import build_conditions  # noqa: E402
from optimizers import convex_front, fixed_index_optimum  # noqa: E402

PHASE6_CODE = search.PHASE6


def progress(msg):
    print(msg, flush=True)


def cached(path, make):
    path = Path(path); receipt = path.with_suffix('.sha256')
    if path.exists():
        if not receipt.is_file() or receipt.read_text().strip() != digest(path):
            raise ValueError(f'Checkpoint integrity failure: {path}. Delete it and its .sha256 to recompute.')
        return read_csv(path)
    frame = make(); csv_write(frame, path); receipt.write_text(digest(path), encoding='ascii')
    return frame


def nsga_task(args):
    path, profile, base, total, seed, variant, cfg, condition = args
    def make():
        f = search.run_nsga_repaired(profile, base, total, seed, variant, cfg); f['condition'] = condition
        return f
    reused = Path(path).exists()
    try:
        frame = cached(path, make); validate_allocations(profile, frame, cfg)
    except Exception as exc:
        raise RuntimeError(f'{condition}, {variant}, {total:g} MW, seed {seed}: {exc}') from exc
    return str(path), len(frame), reused, float(frame['repaired_fraction'].iloc[0])


def load_phase5(source):
    for name in ['run_manifest.json', 'processed/profile_used.csv', 'processed/forecast_selection.json']:
        if not (source / name).is_file():
            raise FileNotFoundError(f'Missing phase5 input: {source / name}')
    manifest = json.loads((source / 'run_manifest.json').read_text(encoding='utf-8'))
    if manifest.get('smoke'):
        raise ValueError('The phase5 folder is a smoke test; use the complete run.')
    raw = ordered(read_csv(source / 'processed/profile_used.csv'))
    if not np.allclose(raw[SCORES], rescore(raw)[SCORES], atol=1e-12, rtol=0):
        raise ValueError('phase5 profile scores disagree with their definitions.')
    forecast = json.loads((source / 'processed/forecast_selection.json').read_text(encoding='utf-8'))
    return raw, manifest, forecast


def package(out):
    target = out / 'phase8_results.zip'; temp = target.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temp, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            rel = p.relative_to(out)
            if p.is_file() and p not in (target, temp) and 'checkpoints' not in rel.parts and not p.name.endswith('.tmp'):
                z.write(p, rel)
    os.replace(temp, target)
    return target


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('--config', type=Path, default=Path('config.yaml'), help='Project config (data_root and output_root).')
    ap.add_argument('--phase5', type=Path, help='Complete phase5 result folder (overrides config).')
    ap.add_argument('--phase6', type=Path, help='phase6 result folder, for the before/after report.')
    ap.add_argument('--snv', type=Path, help='SNV workbook (default <data_root>/DNIT/snv_202407a.xlsx).')
    ap.add_argument('--logistics-scope', choices=['all', 'federal'], default='all',
                    help="'all': every paved SNV segment, shared BR stretches counted once; 'federal': federal jurisdiction only.")
    ap.add_argument('--output', type=Path, help='Destination folder (default <output_root>/phase8).')
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--weights', type=int, default=120)
    ap.add_argument('--hv-samples', type=int, default=30000)
    ap.add_argument('--population-csv', type=Path, default=PHASE6_CODE / 'assets/population_2020_2023.csv')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--smoke', action='store_true', help='Two seeds, population 40, 8 generations, 12 weights; NOT publication results.')
    ap.add_argument('--figures-only', action='store_true')
    a = ap.parse_args(argv)

    config = a.config.expanduser().resolve()
    doc = yaml.safe_load(config.read_text(encoding='utf-8')) if config.is_file() else {}
    def from_config(key):
        if key not in doc:
            ap.error(f'{key} not found: pass --config with {key}, or the explicit path options.')
        p = Path(doc[key]).expanduser()
        return p if p.is_absolute() else config.parent / p
    source = (a.phase5 or from_config('output_root') / 'phase5').expanduser().resolve()
    root = source.parent
    out = (a.output or root / ('phase8_smoke' if a.smoke else 'phase8')).expanduser().resolve()
    phase6_out = (a.phase6 or root / 'phase6').expanduser().resolve()
    if a.figures_only:
        from report import finish
        finish(out, phase6_out, json.loads((out / 'run_manifest.json').read_text())['smoke'])
        progress(f'Archive: {package(out)}'); return
    snv_path = (a.snv or from_config('data_root') / 'DNIT/snv_202407a.xlsx').expanduser().resolve()
    if out in (source, phase6_out) or source in out.parents:
        ap.error('Output must be separate from the phase5/phase6 folders.')

    progress('[1/6] Reading phase5 and building the SNV logistics proxy')
    raw, manifest, forecast = load_phase5(source)
    if not snv_path.is_file():
        raise FileNotFoundError(f'SNV workbook not found: {snv_path}. Use --snv.')
    snv = read_snv(snv_path)
    km_all, stats_all = logistics_proxy(snv, 'all')
    km_fed, stats_fed = logistics_proxy(snv, 'federal')
    chosen = km_all if a.logistics_scope == 'all' else km_fed
    base_raw = raw.copy(); base_raw['road_paved_km_proxy'] = chosen
    base = rescore(base_raw)
    settings = dict(manifest['settings']); seeds = list(manifest['seeds']); scenarios = list(map(float, manifest['scenarios']))
    if abs(settings['base_beta'] - .05) > 1e-12:
        raise ValueError('This design expects reference beta=0.05.')
    if a.smoke:
        seeds = seeds[:2]; settings.update(population_size=40, generations=8)
    count = 12 if a.smoke else a.weights
    samples = min(a.hv_samples, 5000) if a.smoke else a.hv_samples
    population = a.population_csv.expanduser().resolve()
    versions = {n: importlib.metadata.version(n) for n in ['numpy', 'pandas', 'scipy', 'pymoo', 'osqp', 'matplotlib', 'PyYAML', 'openpyxl']}
    if versions['pymoo'] != '0.6.1.5':
        raise ValueError('Install pymoo==0.6.1.5 (same version as phase6) to keep the search protocol.')
    fingerprint = dict(phase5_profile=digest(source / 'processed/profile_used.csv'), snv=digest(snv_path),
                       logistics_scope=a.logistics_scope, population=digest(population), settings=settings,
                       scenarios=scenarios, seeds=seeds, weights=count, hv_samples=samples, hv_seed=12345, smoke=a.smoke,
                       packages=versions, code={f.name: digest(f) for f in sorted(HERE.glob('*.py'))},
                       phase6_code={f.name: digest(f) for f in sorted(PHASE6_CODE.glob('*.py'))})
    if out.exists() and any(out.iterdir()):
        if not a.resume:
            raise ValueError(f'{out} is not empty. Use --resume or a new --output.')
        if json.loads((out / 'run_manifest.json').read_text(encoding='utf-8')) != fingerprint:
            raise ValueError('Resume refused: inputs, code, packages or settings changed. Use a new --output.')
    for d in ['processed', 'tables', 'figures', 'checkpoints']:
        (out / d).mkdir(parents=True, exist_ok=True)
    json_write(fingerprint, out / 'run_manifest.json')
    csv_write(pd.DataFrame(dict(UF=UFS, previous_proxy=raw.road_paved_km_proxy.to_numpy(float), snv_paved_km_all=km_all,
                                snv_paved_km_federal=km_fed, used=chosen)), out / 'processed/logistics_snv.csv')
    json_write(dict(all=stats_all, federal=stats_fed, used=a.logistics_scope, source=str(snv_path)), out / 'processed/logistics_stats.json')

    progress('[2/6] Conditions and baselines')
    conditions, provenance = build_conditions(source, base, settings, float(forecast['uncertainty_fraction']), population)
    for c in conditions.values():
        for total in scenarios:
            bounds(c['profile'], total, c['cfg'])
    csv_write(provenance, out / 'processed/temporal_provenance.csv')
    for key, c in conditions.items():
        csv_write(c['profile'], out / 'processed' / f'profile_{key}.csv')
    parts = []
    for key, c in conditions.items():
        for total in scenarios:
            g = make_baselines(c['profile'], total, c['cfg']); validate_allocations(c['profile'], g, c['cfg'])
            g['condition'] = key; parts.append(g)
    baseline = pd.concat(parts, ignore_index=True); csv_write(baseline, out / 'tables/baselines.csv')

    progress('[3/6] Convex references')
    qp, opt = [], []
    for key, c in conditions.items():
        for total in scenarios:
            for variant in (VARIANTS if key == 'reference' else ['6_core']):
                q = cached(out / 'checkpoints' / f'convex_{key}_{variant}_{total:g}.csv',
                           lambda: convex_front(c['profile'], total, c['cfg'], variant, count))
                q['condition'] = key; qp.append(q)
            q = cached(out / 'checkpoints' / f'optimum_{key}_{total:g}.csv', lambda: fixed_index_optimum(c['profile'], total, c['cfg']))
            q['condition'] = key; opt.append(q)
        progress(f'  {key}')
    convex = pd.concat(qp, ignore_index=True); optima = pd.concat(opt, ignore_index=True)
    csv_write(convex, out / 'tables/convex_solutions.csv'); csv_write(optima, out / 'tables/fixed_index_optima.csv')

    tasks = []
    for key, c in conditions.items():
        for variant in (VARIANTS if key == 'reference' else ['6_core']):
            for total in scenarios:
                b = baseline.loc[baseline.condition.eq(key) & baseline.scenario_mw.eq(total)]
                for seed in seeds:
                    tasks.append((out / 'checkpoints' / f'nsga_{key}_{variant}_{total:g}_{seed}.csv',
                                  c['profile'], b, total, seed, variant, c['cfg'], key))
    progress(f'[4/6] {len(tasks)} NSGA-II runs with projection repair, workers={a.workers}')
    def report(i, res):
        path, n, reused, frac = res
        progress(f'  [{i}/{len(tasks)}] {Path(path).stem}: {n} solutions' + (' (checkpoint)' if reused else f'; repaired offspring {100 * frac:.1f}%'))
    if a.workers == 1:
        for i, t in enumerate(tasks, 1):
            report(i, nsga_task(t))
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as ex:
            futures = [ex.submit(nsga_task, t) for t in tasks]
            for i, f in enumerate(concurrent.futures.as_completed(futures), 1):
                report(i, f.result())
    nsga = pd.concat([read_csv(t[0]) for t in tasks], ignore_index=True)
    csv_write(nsga, out / 'tables/nsga_solutions.csv')
    diag = ['regional_repair_count', 'offspring_seen', 'offspring_repaired', 'repaired_fraction', 'run_seconds']
    csv_write(nsga.groupby(['condition', 'variant', 'scenario_mw', 'seed'], as_index=False)[diag].first(), out / 'tables/run_diagnostics.csv')

    progress('[5/6] Indicators (phase6 analysis, unchanged)')
    from analysis import analysis
    status = analysis(out, conditions, nsga, convex, optima, baseline, np.random.default_rng(12345).random((samples, 8)), progress)
    status.update(smoke=a.smoke, archived_run_groups=0, new_run_groups=len(tasks), logistics=a.logistics_scope,
                  search='NSGA-II with Euclidean projection repair of infeasible offspring')
    json_write(status, out / 'evaluation_status.json')

    progress('[6/6] Figures, before/after report and archive')
    from report import finish
    text = finish(out, phase6_out, a.smoke)
    progress('\n' + text)
    progress(f'Finished. Return this file: {package(out)}')
    if a.smoke:
        progress('SMOKE TEST ONLY: do not use these outputs in the manuscript.')


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nInterrupted. Completed checkpoints are kept; rerun with --resume.', file=sys.stderr)
        sys.exit(130)
