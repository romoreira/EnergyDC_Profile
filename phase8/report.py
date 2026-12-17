"""Figures (phase6 code) and a compact before/after report against phase6."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from core import UFS, ALLOC, SCORES, read_csv

SELECTED = ['SP', 'MG', 'RS', 'PR', 'BA', 'SC', 'PA', 'AC', 'AP', 'RR']
NAMES = {'nsga_pooled': 'NSGA-II pooled', 'convex_preferences': 'Convex (120)', 'baselines': 'Baselines'}


def _t(path):
    return read_csv(path) if Path(path).is_file() else None


def _f(x, d=6):
    return 'n/a' if x is None or (isinstance(x, float) and not np.isfinite(x)) else f'{x:.{d}f}'


def finish(out, phase6, smoke):
    from figures import make_figures
    out = Path(out); phase6 = Path(phase6)
    make_figures(out, smoke)
    (out / 'RESULTS_README.md').write_text(
        '# Phase8\n\n' + ('**TESTE REDUZIDO - NAO USAR NO PAPER.**\n\n' if smoke else '') +
        'Devolva o summary.txt. As tabelas e figuras seguem o formato da phase6, agora com a logistica do SNV '
        'e o NSGA-II com reparo por projecao. Todas as 720 execucoes sao novas.\n', encoding='utf-8')
    has6 = (phase6 / 'tables/comparison_metrics.csv').is_file()
    T = out / 'tables'; T6 = phase6 / 'tables'
    L = []
    if smoke:
        L.append('*** SMOKE TEST: NOT PUBLICATION RESULTS ***\n')
    L.append('PHASE8 SUMMARY: SNV logistics + NSGA-II with projection repair')
    L.append(f'phase6 found for comparison: {has6}' + ('' if has6 else f' (looked in {phase6})'))

    # A. Results that must not change: convex six-objective plans do not use logistics.
    L.append('\nA. Check: convex six-objective plans (all conditions) vs phase6')
    if has6:
        n, o = read_csv(T / 'convex_solutions.csv'), read_csv(T6 / 'convex_solutions.csv')
        k = ['condition', 'variant', 'scenario_mw', 'weight_id']
        for variant in sorted(n.variant.unique()):
            a = n[n.variant.eq(variant)].sort_values(k); b = o[o.variant.eq(variant)].sort_values(k)
            if len(a) == len(b) and (a[k].to_numpy() == b[k].to_numpy()).all():
                d = float(np.abs(a[ALLOC].to_numpy(float) - b[ALLOC].to_numpy(float)).max())
                tag = 'unchanged' if d <= 1e-4 else 'CHANGED'
                L.append(f'  {variant}: max |diff| {d:.2e} MW -> {tag}' + (' (expected: no logistics)' if variant in ('4_original', '5_core', '6_core', '7_no_logistics') else ' (expected to change: uses logistics)'))
            else:
                L.append(f'  {variant}: different row sets (smoke run or different weights)')

    # B. Logistics proxy.
    lg = read_csv(out / 'processed/logistics_snv.csv')
    lg['rank_old'] = lg.previous_proxy.rank(ascending=False).astype(int); lg['rank_new'] = lg.used.rank(ascending=False).astype(int)
    L.append('\nB. Logistics proxy by state (previous DNIT proxy -> SNV paved km; rank old -> new)')
    for r in lg.sort_values('used', ascending=False).itertuples():
        L.append(f'  {r.UF}: {r.previous_proxy:,.0f} -> {r.used:,.0f} km (federal only {r.snv_paved_km_federal:,.0f}); rank {r.rank_old} -> {r.rank_new}')

    # C. Readiness (mean of the seven utilities).
    new_p = read_csv(out / 'processed/profile_reference.csv')
    old_p = _t(phase6 / 'processed/profile_reference.csv')
    L.append('\nC. Descriptive readiness (mean of seven utilities): old -> new (rank)')
    rn = pd.Series(new_p[SCORES].mean(axis=1).to_numpy(), index=new_p.UF)
    ro = pd.Series(old_p[SCORES].mean(axis=1).to_numpy(), index=old_p.UF) if old_p is not None else None
    for uf in rn.sort_values(ascending=False).index[:12]:
        old = f'{ro[uf]:.3f} (#{int(ro.rank(ascending=False)[uf])})' if ro is not None else 'n/a'
        L.append(f'  {uf}: {old} -> {rn[uf]:.3f} (#{int(rn.rank(ascending=False)[uf])})')
    if ro is not None:
        L.append(f'  BA vs SC: old {ro["BA"]:.3f} vs {ro["SC"]:.3f}; new {rn["BA"]:.3f} vs {rn["SC"]:.3f}')

    # D. Search diagnostics.
    d = read_csv(T / 'run_diagnostics.csv')
    L.append('\nD. Search: share of offspring that needed repair (per run)')
    L.append(f'  median {100 * d.repaired_fraction.median():.1f}%, range {100 * d.repaired_fraction.min():.1f}-{100 * d.repaired_fraction.max():.1f}%;'
             f' median run time {d.run_seconds.median():.1f} s')

    # E. Table 5 equivalent.
    def table5(cm):
        cm = cm[cm.condition.eq('reference') & cm.variant.eq('6_core') & cm.evaluation_space.eq('anchor_total')]
        return cm.set_index(['scenario_mw', 'method'])
    L.append('\nE. Six objectives, common eight-objective space (Table 5): best index | HV | weak | strict   [phase6 -> phase8]')
    n5 = table5(read_csv(T / 'comparison_metrics.csv')); o5 = table5(read_csv(T6 / 'comparison_metrics.csv')) if has6 else None
    for total in sorted(n5.index.get_level_values(0).unique()):
        L.append(f'  {total:g} MW')
        for m in ['baselines', 'nsga_pooled', 'convex_preferences']:
            if (total, m) not in n5.index:
                continue
            r = n5.loc[(total, m)]
            o = o5.loc[(total, m)] if o5 is not None and (total, m) in o5.index else None
            def pair(col, dd=6):
                return (f'{_f(o[col], dd)} -> ' if o is not None else '') + _f(r[col], dd)
            L.append(f'    {NAMES[m]:16s} index {pair("best_index_in_evaluation_space")} | HV {pair("hypervolume")} | weak {pair("coverage_weak", 3)} | strict {pair("coverage_strict", 3)}')

    # F. Gain over the best seeded baseline and gap to the convex optimum.
    def gaps(path):
        g = read_csv(path); g = g[g.condition.eq('reference')]
        return g.groupby(['variant', 'scenario_mw']).agg(gain=('improvement_over_best_seeded_baseline', 'median'),
                                                         gap=('gap_to_convex', 'median'), best=('best_nsga_index', 'max'))
    L.append('\nF. Fixed index: median gain over best seeded baseline | median gap to convex optimum   [phase6 -> phase8]')
    gn = gaps(T / 'fixed_index_gaps.csv'); go = gaps(T6 / 'fixed_index_gaps.csv') if has6 else None
    for (v, total), r in gn.iterrows():
        o = go.loc[(v, total)] if go is not None and (v, total) in go.index else None
        L.append(f'  {v:15s} {total:6g} MW: gain {(_f(o.gain, 6) + " -> ") if o is not None else ""}{_f(r.gain, 6)}'
                 f' | gap {(_f(o.gap, 6) + " -> ") if o is not None else ""}{_f(r.gap, 6)}')

    # G. Table 6 equivalent.
    def table6(cm, seed):
        cm = cm[cm.condition.eq('reference') & cm.evaluation_space.eq('anchor_total')]
        rows = {}
        for v, g in cm.groupby('variant'):
            nsga = g[g.method.eq('nsga_pooled')].set_index('scenario_mw'); cvx = g[g.method.eq('convex_preferences')]
            s = seed[seed.condition.eq('reference') & seed.variant.eq(v)]
            rows[v] = dict(idx={t: nsga.loc[t, 'best_index_in_evaluation_space'] for t in nsga.index},
                           search_hv=s.hypervolume.mean(), convex_hv=cvx.hypervolume.mean(),
                           weak=nsga.coverage_weak.mean(), strict=nsga.coverage_strict.mean())
        return rows
    L.append('\nG. Objective count (Table 6): index 250/500/1000 | mean search HV | mean convex HV | pooled weak | pooled strict')
    tn = table6(read_csv(T / 'comparison_metrics.csv'), read_csv(T / 'seed_metrics.csv'))
    to = table6(read_csv(T6 / 'comparison_metrics.csv'), read_csv(T6 / 'seed_metrics.csv')) if has6 else {}
    for v in VARIANT_ORDER:
        if v not in tn:
            continue
        for tag, r in [('phase6', to.get(v)), ('phase8', tn[v])]:
            if r is None:
                continue
            L.append(f'  {v:15s} {tag}: ' + '/'.join(_f(r['idx'].get(t), 6) for t in sorted(r['idx'])) +
                     f' | {_f(r["search_hv"])} | {_f(r["convex_hv"])} | {_f(r["weak"], 3)} | {_f(r["strict"], 3)}')

    # H. Seed level.
    L.append('\nH. Per seed at the largest target: runs covering all 8 baselines (weak) | runs with strict cover > 0 | median HV')
    for tag, path in [('phase6', T6 / 'seed_metrics.csv' if has6 else None), ('phase8', T / 'seed_metrics.csv')]:
        if path is None:
            continue
        s = read_csv(path); s = s[s.condition.eq('reference')]; top = s.scenario_mw.max()
        for v, g in s[s.scenario_mw.eq(top)].groupby('variant'):
            L.append(f'  {tag} {v:15s}: {100 * (g.coverage_weak >= 1 - 1e-12).mean():.0f}% | {100 * (g.coverage_strict > 0).mean():.0f}% | {g.hypervolume.median():.6f}')

    # I. State shares (Table of mean allocated share).
    L.append('\nI. Mean share (%) in the six-objective search, unique common-front plans   [phase6 -> phase8]')
    sn = read_csv(T / 'state_allocations.csv'); so = _t(T6 / 'state_allocations.csv')
    for uf in SELECTED:
        parts = []
        for total in sorted(sn.scenario_mw.unique()):
            new = sn[sn.condition.eq('reference') & sn.scenario_mw.eq(total) & sn.UF.eq(uf)].mean_share
            old = so[so.condition.eq('reference') & so.scenario_mw.eq(total) & so.UF.eq(uf)].mean_share if so is not None else pd.Series(dtype=float)
            parts.append((f'{100 * old.iloc[0]:.2f} -> ' if len(old) else '') + (f'{100 * new.iloc[0]:.2f}' if len(new) else 'n/a'))
        L.append(f'  {uf}: ' + ' | '.join(parts))

    # J. NSGA-II sensitivity and cross-feasibility.
    L.append('\nJ. NSGA-II paired-seed shift (median half-L1, % of target) and cross-feasibility of zero-margin candidates')
    for tag, base in [('phase6', T6 if has6 else None), ('phase8', T)]:
        if base is None:
            continue
        e = _t(base / 'allocation_effects_by_seed.csv')
        if e is not None and len(e):
            m = e.groupby(['condition', 'scenario_mw']).half_l1_share.median().mul(100).round(2)
            L.append(f'  {tag} shift: ' + '; '.join(f'{c} {t:g}: {v}' for (c, t), v in m.items()))
        c = _t(base / 'cross_feasibility.csv')
        if c is not None and len(c):
            c = c[c.condition.eq('margin_zero') & c.method.eq('nsga_saved_rows')]
            L.append(f'  {tag} zero-margin NSGA-II rows infeasible under the margin: ' +
                     '; '.join(f'{r.scenario_mw:g} MW {100 * r.fraction_infeasible:.1f}%' for r in c.itertuples()))
    text = '\n'.join(L) + '\n'
    (out / 'summary.txt').write_text(text, encoding='utf-8')
    return text


VARIANT_ORDER = ['4_original', '5_core', '6_core', '7_no_logistics', '8_full']
