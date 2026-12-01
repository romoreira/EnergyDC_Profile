"""Rolling-origin backtest of the forecast margin used in the energy bounds.

For each historical origin, the planner sees only data up to that month. It
forecasts the next 12 months by seasonal persistence (the selected model),
estimates the margin from the preceding holdout errors, solves the same convex
six-objective preferences as phase6, and checks every plan against the energy
limit implied by the consumption that actually occurred in the next 12 months.

Only the energy bounds change across origins. State attributes, utilities,
weights, PUE, utilization, beta, the state cap and the regional minima are the
reference values, so differences isolate the margin rule.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

PHASE6 = Path(__file__).resolve().parent.parent / 'phase6'
if str(PHASE6) not in sys.path:
    sys.path.insert(0, str(PHASE6))
from core import UFS, ALLOC, read_csv, bounds, csv_write, digest  # noqa: E402
from optimizers import solve_scalar, preference_weights  # noqa: E402

HOURS = 8760.0
PAPER_Q = 0.90
PAPER_CLIP = (0.05, 0.30)   # rule used in the manuscript
SWEEP_CLIP = (0.00, 0.30)   # sweep: no floor, same ceiling
QUANTILES = [0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 1.00]


def load_monthly(path):
    """Wide month x state matrix (MWh); contiguous, complete and positive."""
    m = read_csv(path)
    need = {'UF', 'period', 'consumption_mwh'}
    if not need.issubset(m.columns):
        raise ValueError(f'Monthly file needs columns {sorted(need)}; found {list(m.columns)}')
    w = m.pivot_table(index='period', columns='UF', values='consumption_mwh', aggfunc='sum')
    w.index = pd.PeriodIndex(w.index.astype(str), freq='M')
    w = w.sort_index()
    if set(w.columns) != set(UFS):
        raise ValueError('Monthly series must contain exactly the 27 federative units.')
    full = pd.period_range(w.index.min(), w.index.max(), freq='M')
    if len(full) != len(w.index) or not (w.index == full).all():
        raise ValueError('Monthly series has missing months.')
    w = w[UFS]
    if not np.isfinite(w.to_numpy(float)).all() or (w.to_numpy(float) <= 0).any():
        raise ValueError('Monthly consumption must be finite and positive for every state and month.')
    return w


def seasonal_errors(w):
    """Absolute relative error of seasonal persistence, same rule as phase3."""
    return (w - w.shift(12)).abs() / w.clip(lower=1.0)


def origin_inputs(w, err, origin, window):
    """Holdout errors, annual forecast and (if observed) realized annual use."""
    hold = err.loc[origin - window + 1:origin]
    if len(hold) != window or hold.isna().any().any():
        raise ValueError(f'Origin {origin} lacks a complete {window}-month holdout.')
    forecast = w.loc[origin - 11:origin].sum().to_numpy(float)
    nxt = w.loc[origin + 1:origin + 12]
    realized = nxt.sum().to_numpy(float) if len(nxt) == 12 else None
    return hold, forecast, realized


def margin_vector(hold, rule, q, clip):
    if rule == 'none':
        return np.zeros(len(UFS))
    lo, hi = clip
    if rule == 'uniform':
        return np.full(len(UFS), float(np.clip(np.quantile(hold.to_numpy(float).ravel(), q), lo, hi)))
    if rule == 'state':
        return np.clip(np.quantile(hold.to_numpy(float), q, axis=0), lo, hi)
    raise ValueError(rule)


def rule_specs(main=True):
    """(rule, quantile, clip label). The paper rule is uniform, q=0.9, clipped [5%, 30%]."""
    specs = [('none', np.nan, 'none'), ('uniform', PAPER_Q, 'paper'), ('state', PAPER_Q, 'paper')]
    if main:
        specs += [(r, q, 'sweep') for r in ('uniform', 'state') for q in QUANTILES]
    return specs


def clip_of(label):
    return PAPER_CLIP if label == 'paper' else SWEEP_CLIP


def energy_caps(energy, cfg):
    return cfg['base_beta'] * np.asarray(energy, float) / (HOURS * cfg['base_pue'] * cfg['base_utilization'])


def solve_origin(profile, cfg, scenarios, weights, hold, forecast, realized, specs):
    """Solve every spec x scenario x weight; return compact per-plan rows."""
    rows, allocs = [], []
    real_cap = energy_caps(realized, cfg) if realized is not None else None
    for total in scenarios:
        base_x = {}
        for rule, q, clip in specs:
            rho = margin_vector(hold, rule, q, clip_of(clip))
            p = profile.copy()
            p['forecast_energy_mwh'] = forecast
            p['forecast_low_mwh'] = forecast * (1 - rho)
            common = dict(scenario_mw=total, rule=rule, q=q, clip_rule=clip,
                          rho_mean=float(rho.mean()), rho_min=float(rho.min()), rho_max=float(rho.max()))
            try:
                bounds(p, total, cfg)
            except ValueError as exc:
                rows.append(dict(common, weight_id=-1, status='infeasible_bounds', message=str(exc)))
                continue
            for i, wv in enumerate(weights):
                try:
                    r = solve_scalar(p, total, cfg, wv)
                except Exception as exc:  # certificate or solver failure is recorded, never hidden
                    rows.append(dict(common, weight_id=i, status='solver_failure', message=str(exc)[:200]))
                    continue
                x = np.array([r[a] for a in ALLOC])
                row = dict(common, weight_id=i, status='ok', fixed_index=r['fixed_index'], scalar_cost=r['scalar_cost'])
                if rule == 'none':
                    base_x[i] = (x, r['scalar_cost'])
                if i in base_x:
                    x0, cost0 = base_x[i]
                    row['redistributed_mw'] = 0.5 * float(np.abs(x - x0).sum())
                    # Cost of the margin in the planner's own weighted objective (>= 0 up to solver tolerance).
                    row['scalar_cost_increase'] = float(r['scalar_cost'] - cost0)
                if real_cap is not None:
                    over = np.maximum(x - real_cap, 0.0)
                    hit = over > 1e-6 * total
                    row.update(realized_violation=bool(hit.any()), n_states_violated=int(hit.sum()),
                               excess_mw=float(over[hit].sum()),
                               states_violated=';'.join(np.array(UFS)[hit]))
                rows.append(row)
                allocs.append(dict(common, weight_id=i, **dict(zip(ALLOC, x))))
    return pd.DataFrame(rows), pd.DataFrame(allocs)


def origin_job(args):
    """One (window, origin) unit of work, with an integrity-checked checkpoint."""
    path, profile, cfg, scenarios, weights, w, window, origin, main = args
    path = Path(path)
    receipt = path.with_suffix('.sha256')
    if path.exists():
        if not receipt.is_file() or receipt.read_text().strip() != digest(path):
            raise ValueError(f'Checkpoint integrity failure: {path}. Delete it and its .sha256 to recompute.')
        return str(path), True
    err = seasonal_errors(w)
    hold, forecast, realized = origin_inputs(w, err, origin, window)
    specs = rule_specs(main)   # 'none' comes first so every plan has its no-margin pair
    plans, _ = solve_origin(profile, cfg, scenarios, weights, hold, forecast, realized, specs)
    growth = realized / forecast - 1 if realized is not None else np.full(len(UFS), np.nan)
    plans['origin'] = str(origin)
    plans['window'] = window
    plans['realized_growth_median'] = float(np.nanmedian(growth))
    plans['realized_growth_min'] = float(np.nanmin(growth))
    plans['realized_growth_min_uf'] = UFS[int(np.nanargmin(growth))] if realized is not None else ''
    csv_write(plans, path)
    receipt.write_text(digest(path), encoding='ascii')
    return str(path), False


def cluster_bootstrap(frame, value, cluster='origin', n=2000, seed=12345):
    """95% interval of a pooled mean, resampling whole origins (plans within an origin share bounds)."""
    groups = [g[value].to_numpy(float) for _, g in frame.groupby(cluster)]
    if len(groups) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    sums = np.array([g.sum() for g in groups])
    counts = np.array([len(g) for g in groups])
    draws = rng.integers(0, len(groups), size=(n, len(groups)))
    stats = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return float(np.quantile(stats, .025)), float(np.quantile(stats, .975))


def summarize(plans):
    keys = ['window', 'scenario_mw', 'rule', 'q', 'clip_rule']
    out = []
    for k, allg in plans.groupby(keys, dropna=False):
        g = allg[allg.status.eq('ok')].copy()
        if g.empty:
            out.append(dict(zip(keys, k), n_origins=0, n_plans=0,
                            infeasible_origins=int(allg.loc[allg.status.eq('infeasible_bounds'), 'origin'].nunique()),
                            solver_failures=int(allg.status.eq('solver_failure').sum())))
            continue
        g['realized_violation'] = g['realized_violation'].astype(float)
        lo, hi = cluster_bootstrap(g, 'realized_violation')
        total = k[1]
        out.append(dict(zip(keys, k), n_origins=g.origin.nunique(), n_plans=len(g),
                        infeasible_origins=int(allg.loc[allg.status.eq('infeasible_bounds'), 'origin'].nunique()),
                        solver_failures=int(allg.status.eq('solver_failure').sum()),
                        violation_rate=float(g.realized_violation.mean()), violation_ci_low=lo, violation_ci_high=hi,
                        mean_states_violated=float(g.n_states_violated.mean()),
                        excess_mw_mean=float(g.excess_mw.mean()), excess_mw_p95=float(g.excess_mw.quantile(.95)),
                        redistributed_mw_mean=float(g.redistributed_mw.mean()),
                        redistributed_pct_mean=float(100 * g.redistributed_mw.mean() / total),
                        redistributed_mw_median=float(g.redistributed_mw.median()),
                        redistributed_mw_p95=float(g.redistributed_mw.quantile(.95)),
                        redistributed_pct_median=float(100 * g.redistributed_mw.median() / total),
                        scalar_cost_increase_median=float(g.scalar_cost_increase.median()),
                        scalar_cost_increase_p95=float(g.scalar_cost_increase.quantile(.95)), rho_mean_avg=float(g.rho_mean.mean())))
    return pd.DataFrame(out)


def by_origin(plans):
    ok = plans[plans.status.eq('ok') & plans.clip_rule.isin(['none', 'paper'])].copy()
    ok['realized_violation'] = ok['realized_violation'].astype(float)
    return (ok.groupby(['window', 'scenario_mw', 'rule', 'clip_rule', 'origin'], as_index=False)
              .agg(violation_rate=('realized_violation', 'mean'), excess_mw_mean=('excess_mw', 'mean'),
                   rho_mean=('rho_mean', 'first'), realized_growth_median=('realized_growth_median', 'first'),
                   realized_growth_min=('realized_growth_min', 'first'),
                   realized_growth_min_uf=('realized_growth_min_uf', 'first')))


def state_violation_frequency(plans):
    ok = plans[plans.status.eq('ok') & plans.clip_rule.isin(['none', 'paper'])]
    rows = []
    for k, g in ok.groupby(['window', 'scenario_mw', 'rule', 'clip_rule']):
        hits = g.states_violated.fillna('').str.split(';').explode()
        counts = hits[hits.ne('')].value_counts()
        for uf in UFS:
            rows.append(dict(window=k[0], scenario_mw=k[1], rule=k[2], clip_rule=k[3], UF=uf,
                             share_of_plans=float(counts.get(uf, 0) / len(g))))
    return pd.DataFrame(rows)


def present_day(profile, cfg, scenarios, weights, w, reference_rho, window=12):
    """Margins and allocations at the latest origin, where the paper's plans are made."""
    err = seasonal_errors(w)
    origin = w.index.max()
    hold, forecast, _ = origin_inputs(w, err, origin, window)
    uniform = margin_vector(hold, 'uniform', PAPER_Q, PAPER_CLIP)
    state = margin_vector(hold, 'state', PAPER_Q, PAPER_CLIP)
    checks = dict(origin=str(origin), margin_recomputed=float(uniform[0]), margin_phase5=float(reference_rho),
                  margin_reproduced=bool(abs(uniform[0] - reference_rho) <= 1e-12),
                  forecast_max_relative_difference=float(np.max(np.abs(forecast / profile.forecast_energy_mwh.to_numpy(float) - 1))))
    checks['forecast_reproduced'] = bool(checks['forecast_max_relative_difference'] <= 1e-9)
    specs = [('uniform', PAPER_Q, 'paper'), ('state', PAPER_Q, 'paper')]
    plans, allocs = solve_origin(profile, cfg, scenarios, weights, hold, forecast, None, specs)
    margins = pd.DataFrame(dict(UF=UFS, rho_uniform=uniform, rho_state=state))
    for total in scenarios:
        for name, rho in [('uniform', uniform), ('state', state)]:
            margins[f'cap_{name}_{total:g}mw'] = np.minimum(energy_caps(forecast * (1 - rho), cfg), cfg['max_state_share'] * total)
    shift_rows, cross = [], []
    for total in scenarios:
        a = allocs[allocs.scenario_mw.eq(total)]
        xu = a[a.rule.eq('uniform')].sort_values('weight_id')[ALLOC].to_numpy(float)
        xs = a[a.rule.eq('state')].sort_values('weight_id')[ALLOC].to_numpy(float)
        if len(xu) != len(xs) or not len(xu):
            continue
        d = 0.5 * np.abs(xs - xu).sum(axis=1)
        cap_u = margins[f'cap_uniform_{total:g}mw'].to_numpy()
        cap_s = margins[f'cap_state_{total:g}mw'].to_numpy()
        cross.append(dict(scenario_mw=total, n_plans=len(d), redistributed_mw_median=float(np.median(d)),
                          redistributed_mw_p95=float(np.quantile(d, .95)), plans_changed=float(np.mean(d > 1e-6 * total)),
                          state_plans_violating_uniform_bounds=float(np.mean((xs > cap_u + 1e-6 * total).any(axis=1))),
                          uniform_plans_violating_state_bounds=float(np.mean((xu > cap_s + 1e-6 * total).any(axis=1)))))
        for j, uf in enumerate(UFS):
            shift_rows.append(dict(scenario_mw=total, UF=uf, median_uniform_mw=float(np.median(xu[:, j])),
                                   median_state_mw=float(np.median(xs[:, j])),
                                   median_shift_mw=float(np.median(xs[:, j] - xu[:, j])),
                                   p05_shift_mw=float(np.quantile(xs[:, j] - xu[:, j], .05)),
                                   p95_shift_mw=float(np.quantile(xs[:, j] - xu[:, j], .95))))
    return checks, margins, pd.DataFrame(shift_rows), pd.DataFrame(cross), allocs
