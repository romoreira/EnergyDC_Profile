#!/usr/bin/env python3
"""Phase7: does the forecast margin protect realized feasibility, and is a
per-state margin a better use of it? Reads phase5 (and phase6 for a cross-check);
never modifies them."""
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
import backtest as bt  # noqa: E402  (also puts phase6 on the path)
from core import UFS, ALLOC, SCORES, read_csv, csv_write, json_write, digest, ordered, rescore  # noqa: E402


def progress(msg):
    print(msg, flush=True)


def load_inputs(phase5):
    for name in ['run_manifest.json', 'processed/profile_used.csv', 'processed/forecast_selection.json']:
        if not (phase5 / name).is_file():
            raise FileNotFoundError(f'Missing phase5 input: {phase5 / name}')
    manifest = json.loads((phase5 / 'run_manifest.json').read_text(encoding='utf-8'))
    if manifest.get('smoke'):
        raise ValueError('The phase5 folder is a smoke test; use the complete run.')
    raw = ordered(read_csv(phase5 / 'processed/profile_used.csv'))
    profile = rescore(raw, 'total')
    if not np.allclose(raw[SCORES], profile[SCORES], atol=1e-12, rtol=0):
        raise ValueError('phase5 profile scores disagree with their definitions.')
    forecast = json.loads((phase5 / 'processed/forecast_selection.json').read_text(encoding='utf-8'))
    if forecast.get('selected_model') != 'seasonal_persistence':
        raise ValueError('This backtest reproduces seasonal persistence, the model selected in phase5.')
    keys = ['base_beta', 'base_pue', 'base_utilization', 'max_state_share', 'min_region_share']
    cfg = {k: float(manifest['settings'][k]) for k in keys}
    scenarios = [float(s) for s in manifest['scenarios']]
    return profile, cfg, scenarios, float(forecast['uncertainty_fraction']), manifest


def phase6_crosscheck(phase6, allocs, scenarios):
    """Our uniform-margin plans at the latest origin must equal phase6's reference 6_core convex plans."""
    path = phase6 / 'tables/convex_solutions.csv' if phase6 else None
    if not path or not path.is_file():
        return dict(phase6_convex_found=False)
    ref = read_csv(path)
    ref = ref[ref.condition.eq('reference') & ref.variant.eq('6_core')]
    worst = 0.0
    for total in scenarios:
        a = ref[ref.scenario_mw.eq(total)].sort_values('weight_id')[ALLOC].to_numpy(float)
        b = allocs[allocs.scenario_mw.eq(total) & allocs.rule.eq('uniform')].sort_values('weight_id')[ALLOC].to_numpy(float)
        if a.shape != b.shape:
            return dict(phase6_convex_found=True, phase6_shapes_match=False)
        worst = max(worst, float(np.abs(a - b).max()))
    return dict(phase6_convex_found=True, phase6_shapes_match=True, phase6_max_abs_diff_mw=worst,
                phase6_reproduced=bool(worst <= 1e-4))


def package(out):
    target = out / 'phase7_results.zip'
    temp = target.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temp, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            rel = p.relative_to(out)
            if p.is_file() and p not in (target, temp) and 'checkpoints' not in rel.parts and not p.name.endswith('.tmp'):
                z.write(p, rel)
    os.replace(temp, target)
    return target


def fmt_pct(x):
    return 'n/a' if x is None or not np.isfinite(x) else f'{100 * x:.1f}%'


def write_summary(out, checks, summary, origin_tab, state_freq, margins, cross, smoke):
    L = []
    if smoke:
        L.append('*** SMOKE TEST: NOT PUBLICATION RESULTS ***\n')
    L.append('PHASE7 SUMMARY: forecast-margin backtest\n')
    L.append('Checks')
    for k, v in checks.items():
        L.append(f'  {k}: {v}')
    main = summary[summary.window.eq(12)]
    L.append('\nRealized infeasibility (share of plans with >=1 state above the limit implied by actual consumption)')
    L.append('  window=12 months; origins: ' + ', '.join(sorted(origin_tab.origin.unique())))
    for total in sorted(main.scenario_mw.unique()):
        L.append(f'\n  {total:g} MW')
        s = main[main.scenario_mw.eq(total)]
        for rule, clip, label in [('none', 'none', 'no margin'), ('uniform', 'paper', 'uniform (paper rule)'),
                                  ('state', 'paper', 'per-state (same rule)')]:
            r = s[s.rule.eq(rule) & s.clip_rule.eq(clip)]
            if r.empty:
                continue
            r = r.iloc[0]
            L.append(f'    {label:24s} infeasible {fmt_pct(r.violation_rate)} [95% CI {fmt_pct(r.violation_ci_low)}-{fmt_pct(r.violation_ci_high)}]'
                     f' | excess mean {r.excess_mw_mean:.2f} MW | moved vs no margin: mean {r.redistributed_mw_mean:.1f} MW ({r.redistributed_pct_mean:.2f}%),'
                     f' median {r.redistributed_mw_median:.1f} MW | weighted-cost increase median {r.scalar_cost_increase_median:.2e}'
                     f' | infeasible origins {int(r.infeasible_origins)} | solver failures {int(r.solver_failures)}')
        sw = s[s.clip_rule.eq('sweep')].sort_values(['rule', 'q'])
        if len(sw):
            L.append('    sweep (rule, q: infeasible / mean moved %):')
            for rule in ['uniform', 'state']:
                pts = sw[sw.rule.eq(rule)]
                L.append('      ' + rule + ': ' + '; '.join(f'{q:.2f}: {fmt_pct(v)} / {m:.2f}%' for q, v, m in
                                                     zip(pts.q, pts.violation_rate, pts.redistributed_pct_mean)))
    rob = summary[summary.window.eq(36)]
    if len(rob):
        L.append('\nRobustness: 36-month holdout window, paper rule (infeasible / mean moved %)')
        for total in sorted(rob.scenario_mw.unique()):
            s = rob[rob.scenario_mw.eq(total)]
            L.append(f'  {total:g} MW: ' + '; '.join(f'{r.rule}: {fmt_pct(r.violation_rate)} / {r.redistributed_pct_mean:.2f}%'
                                                    for r in s.itertuples()))
    top = max(origin_tab.scenario_mw)
    o = origin_tab[origin_tab.window.eq(12) & origin_tab.scenario_mw.eq(top)]
    L.append(f'\nBy origin at {top:g} MW (infeasible share: none / uniform / per-state; median and worst realized growth)')
    for origin, g in o.groupby('origin'):
        v = {r.rule: r.violation_rate for r in g.itertuples()}
        first = g.iloc[0]
        L.append(f'  {origin}: {fmt_pct(v.get("none"))} / {fmt_pct(v.get("uniform"))} / {fmt_pct(v.get("state"))}'
                 f' | growth median {100 * first.realized_growth_median:+.1f}%, min {100 * first.realized_growth_min:+.1f}% ({first.realized_growth_min_uf})')
    f = state_freq[state_freq.window.eq(12) & state_freq.scenario_mw.eq(top)]
    L.append(f'\nStates most often above their realized limit at {top:g} MW (share of plans)')
    for rule in ['none', 'uniform', 'state']:
        g = f[f.rule.eq(rule)].sort_values('share_of_plans', ascending=False)
        g = g[g.share_of_plans > 0].head(6)
        L.append(f'  {rule}: ' + (', '.join(f'{r.UF} {fmt_pct(r.share_of_plans)}' for r in g.itertuples()) or 'none'))
    L.append('\nPresent-day margins (latest origin, q=0.9 clipped to [5%, 30%])')
    L.append(f'  uniform: {margins.rho_uniform.iloc[0]:.4f}; per-state range {margins.rho_state.min():.4f}-{margins.rho_state.max():.4f}')
    L.append('  per-state: ' + ', '.join(f'{r.UF} {r.rho_state:.3f}' for r in margins.sort_values('rho_state', ascending=False).itertuples()))
    L.append('\nPresent-day plans: per-state vs uniform margin (same 120 preferences)')
    for r in cross.itertuples():
        L.append(f'  {r.scenario_mw:g} MW: median moved {r.redistributed_mw_median:.1f} MW (p95 {r.redistributed_mw_p95:.1f});'
                 f' plans changed {fmt_pct(r.plans_changed)}; per-state plans breaking uniform bounds {fmt_pct(r.state_plans_violating_uniform_bounds)};'
                 f' uniform plans breaking per-state bounds {fmt_pct(r.uniform_plans_violating_state_bounds)}')
    (out / 'summary.txt').write_text('\n'.join(L) + '\n', encoding='utf-8')
    return '\n'.join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('--config', type=Path, default=Path('config.yaml'), help='Project config; only output_root is used.')
    ap.add_argument('--phase5', type=Path, help='Complete phase5 result folder (overrides config).')
    ap.add_argument('--phase6', type=Path, help='phase6 result folder, for the cross-check (optional).')
    ap.add_argument('--monthly', type=Path, help='Monthly EPE consumption CSV (UF, period, consumption_mwh).')
    ap.add_argument('--output', type=Path, help='Destination folder (default <output_root>/phase7).')
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--weights', type=int, default=120, help='Convex preferences per origin/scenario/rule (phase6 uses 120).')
    ap.add_argument('--origin-month', type=int, default=8, help='Calendar month of each planning origin (8 = August, as in the paper).')
    ap.add_argument('--first-origin-year', type=int, default=2008, help='First origin with a complete 36-month holdout.')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--smoke', action='store_true', help='Three origins and 12 preferences; NOT publication results.')
    ap.add_argument('--figures-only', action='store_true')
    a = ap.parse_args(argv)

    if a.phase5:
        phase5 = a.phase5.expanduser().resolve()
        root = phase5.parent
    else:
        config = a.config.expanduser().resolve()
        if not config.is_file():
            ap.error('Pass --config (project config.yaml) or --phase5.')
        root = Path(yaml.safe_load(config.read_text(encoding='utf-8'))['output_root']).expanduser()
        if not root.is_absolute():
            root = config.parent / root
        phase5 = (root / 'phase5').resolve()
    out = (a.output or root / ('phase7_smoke' if a.smoke else 'phase7')).expanduser().resolve()
    monthly = (a.monthly or root / 'phase3/processed/epe_monthly_consumption.csv').expanduser().resolve()
    phase6 = (a.phase6 or root / 'phase6').expanduser().resolve()

    if a.figures_only:
        from figures_phase7 import make_figures
        make_figures(out, json.loads((out / 'run_manifest.json').read_text())['smoke'])
        progress(f'Archive: {package(out)}')
        return

    progress('[1/5] Reading phase5 profile, settings and monthly consumption')
    profile, cfg, scenarios, rho_ref, manifest5 = load_inputs(phase5)
    if not monthly.is_file():
        raise FileNotFoundError(f'Monthly consumption not found: {monthly}. Use --monthly.')
    w = bt.load_monthly(monthly)
    weights = bt.preference_weights('6_core', 12 if a.smoke else a.weights)
    last_realized = w.index.max() - 12
    origins = [p for p in pd.period_range(f'{a.first_origin_year}-{a.origin_month:02d}', last_realized, freq='M')
               if p.month == a.origin_month]
    if a.smoke:
        origins = origins[-3:]
    if len(origins) < 3:
        raise ValueError('Fewer than three origins with observed next-year consumption.')

    versions = {n: importlib.metadata.version(n) for n in ['numpy', 'pandas', 'scipy', 'osqp', 'matplotlib', 'PyYAML']}
    fingerprint = dict(phase5_profile=digest(phase5 / 'processed/profile_used.csv'), monthly=digest(monthly),
                       settings=cfg, scenarios=scenarios, n_weights=len(weights), origins=[str(o) for o in origins],
                       windows=[12, 36], quantiles=bt.QUANTILES, paper_clip=bt.PAPER_CLIP, smoke=a.smoke, packages=versions,
                       code={f.name: digest(f) for f in sorted(HERE.glob('*.py'))},
                       phase6_code={n: digest(bt.PHASE6 / n) for n in ['core.py', 'optimizers.py']})
    if out.exists() and any(out.iterdir()):
        if not a.resume:
            raise ValueError(f'{out} is not empty. Use --resume or a new --output.')
        if json.loads((out / 'run_manifest.json').read_text(encoding='utf-8')) != fingerprint:
            raise ValueError('Resume refused: inputs, code, packages or settings changed. Use a new --output.')
    for d in ['tables', 'figures', 'checkpoints']:
        (out / d).mkdir(parents=True, exist_ok=True)
    json_write(fingerprint, out / 'run_manifest.json')

    progress('[2/5] Present-day margins and reproduction checks')
    checks, margins, shift, cross, allocs = bt.present_day(profile, cfg, scenarios, weights, w, rho_ref)
    checks.update(phase6_crosscheck(phase6, allocs, scenarios))
    for key in ['margin_reproduced', 'forecast_reproduced']:
        if not checks[key]:
            raise AssertionError(f'Reproduction check failed: {key}. See the values: {checks}')
    csv_write(margins, out / 'tables/present_day_margins.csv')
    csv_write(shift, out / 'tables/present_day_state_shift.csv')
    csv_write(cross, out / 'tables/present_day_cross_feasibility.csv')
    json_write(checks, out / 'checks.json')

    jobs = []
    for window, main in [(12, True), (36, False)]:
        for o in origins:
            path = out / 'checkpoints' / f'origin_w{window}_{o}.csv'
            jobs.append((path, profile, cfg, scenarios, weights, w, window, o, main))
    progress(f'[3/5] Backtest: {len(jobs)} origin jobs ({len(origins)} origins x 2 windows), workers={a.workers}')
    if a.workers == 1:
        for i, j in enumerate(jobs, 1):
            path, reused = bt.origin_job(j)
            progress(f'  [{i}/{len(jobs)}] {Path(path).stem}' + (' (checkpoint)' if reused else ''))
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as ex:
            futures = [ex.submit(bt.origin_job, j) for j in jobs]
            for i, f in enumerate(concurrent.futures.as_completed(futures), 1):
                path, reused = f.result()
                progress(f'  [{i}/{len(jobs)}] {Path(path).stem}' + (' (checkpoint)' if reused else ''))
    plans = pd.concat([read_csv(j[0]) for j in jobs], ignore_index=True)

    progress('[4/5] Summaries')
    summary = bt.summarize(plans)
    origin_tab = bt.by_origin(plans)
    state_freq = bt.state_violation_frequency(plans)
    csv_write(plans, out / 'tables/backtest_plans.csv')
    csv_write(summary, out / 'tables/backtest_summary.csv')
    csv_write(origin_tab, out / 'tables/backtest_by_origin.csv')
    csv_write(state_freq, out / 'tables/backtest_state_frequency.csv')
    text = write_summary(out, checks, summary, origin_tab, state_freq, margins, cross, a.smoke)

    progress('[5/5] Figures and archive')
    from figures_phase7 import make_figures
    make_figures(out, a.smoke)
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
