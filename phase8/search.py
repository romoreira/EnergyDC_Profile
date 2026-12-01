"""NSGA-II with a feasibility repair: the phase6 search protocol plus one operator.

Crossover and mutation almost never preserve the total-capacity equality, so in
phase5/6 nearly every offspring was infeasible and the search kept its seeded
starting points. Here each infeasible offspring is replaced by its Euclidean
projection onto the feasible set (the closest feasible allocation). Offspring
that are already feasible are left exactly as they are. Objectives, constraints,
population, generations, seeds, sampling and operators are those of phase6.
"""
from __future__ import annotations
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

PHASE6 = Path(__file__).resolve().parent.parent / 'phase6'
if str(PHASE6) not in sys.path:
    sys.path.insert(0, str(PHASE6))
from core import (ALLOC, REGIONS, SCORES, TOTAL_TOL, VARIANTS, bounds, evaluate,  # noqa: E402
                  repair as seeded_repair, validate_allocations)


def _bisect(fun, lo, hi, target, iters=100):
    """Vectorised bisection for a nonincreasing fun(lam) = target (row-wise)."""
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        above = fun(mid) > target
        lo = np.where(above, mid, lo)
        hi = np.where(above, hi, mid)
    return 0.5 * (lo + hi)


def project(V, total, upper, regions, min_share):
    """Euclidean projection of each row of V onto
    {0 <= x <= upper, sum x = total, sum_{i in r} x_i >= min_share*total for every macro-region r}.

    KKT: x_i = clip(v_i - lam + mu_r(i), 0, u_i) with mu_r >= 0 active only for regions at their minimum.
    For a given lam, region r contributes max(m_r, s_r(lam)), so the total is nonincreasing in lam;
    lam is found by bisection, then each deficient region's mu_r by a second bisection.
    """
    V = np.atleast_2d(np.asarray(V, float))
    u = np.asarray(upper, float)
    m = min_share * total
    groups = [np.flatnonzero(regions == r) for r in REGIONS]
    span = np.abs(V).max(axis=1) + u.max() + total + 1.0

    def region_sums(lam):
        X = np.clip(V - lam[:, None], 0.0, u)
        return np.column_stack([X[:, g].sum(axis=1) for g in groups])

    lam = _bisect(lambda l: np.maximum(region_sums(l), m).sum(axis=1), -span, span, total)
    X = np.clip(V - lam[:, None], 0.0, u)
    for g in groups:
        short = X[:, g].sum(axis=1) < m
        if not short.any():
            continue
        Vg = V[short][:, g] - lam[short, None]
        mu = _bisect(lambda q: -np.clip(Vg + q[:, None], 0.0, u[g]).sum(axis=1),
                     np.zeros(short.sum()), np.full(short.sum(), 2 * span.max()), -m)
        X[np.ix_(short, g)] = np.clip(Vg + mu[:, None], 0.0, u[g])
    return X


def feasible_rows(X, total, upper, regions, min_share, tol=2e-8):
    X = np.atleast_2d(X)
    reg = np.column_stack([X[:, regions == r].sum(axis=1) for r in REGIONS])
    return ((X >= -tol * total).all(axis=1) & (X <= upper + tol * total).all(axis=1)
            & (np.abs(X.sum(axis=1) / total - 1) <= TOTAL_TOL)
            & (reg >= min_share * total - tol * total).all(axis=1))


def run_nsga_repaired(profile, baselines, total, seed, variant, cfg):
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.problem import Problem
    from pymoo.core.repair import Repair
    from pymoo.core.sampling import Sampling
    from pymoo.optimize import minimize

    cap, upper, regions = bounds(profile, total, cfg)
    subset = VARIANTS[variant]
    Z = profile[SCORES].to_numpy(float)
    masks = np.array([(regions == r) for r in REGIONS], dtype=float)
    diag = dict(regional_repair_count=0, offspring_seen=0, offspring_repaired=0)

    class SamplingFromBaselines(Sampling):   # identical to phase6
        def _do(self, problem, n_samples, **kwargs):
            rng = np.random.default_rng(seed)
            rows = list(baselines[ALLOC].to_numpy(float))
            while len(rows) < n_samples:
                rows.append(seeded_repair(rng.random(27), total, cap, regions, cfg['min_region_share'],
                                          cfg['max_state_share'], diag))
            return np.asarray(rows[:n_samples])

    class ProjectionRepair(Repair):
        def _do(self, problem, X, **kwargs):
            X = np.array(X, float)
            ok = feasible_rows(X, total, upper, regions, cfg['min_region_share'])
            diag['offspring_seen'] += len(X)
            diag['offspring_repaired'] += int((~ok).sum())
            if (~ok).any():
                X[~ok] = project(X[~ok], total, upper, regions, cfg['min_region_share'])
            return X

    class AllocationProblem(Problem):   # same objectives and constraints as phase6, evaluated row-wise in bulk
        def __init__(self):
            super().__init__(n_var=27, n_obj=len(subset), n_ieq_constr=6, xl=np.zeros(27), xu=upper)

        def _evaluate(self, X, out, *args, **kwargs):
            S = np.asarray(X, float) / total
            raw = np.column_stack([-(S @ Z), (S * S).sum(axis=1)])
            out['F'] = raw[:, subset]
            regional = np.asarray(X, float) @ masks.T
            out['G'] = np.column_stack([np.abs(np.asarray(X, float).sum(axis=1) - total) / total - TOTAL_TOL,
                                        cfg['min_region_share'] * total - regional])

    start = time.perf_counter()
    result = minimize(AllocationProblem(),
                      NSGA2(pop_size=int(cfg['population_size']), sampling=SamplingFromBaselines(),
                            repair=ProjectionRepair(), eliminate_duplicates=True),
                      seed=int(seed), termination=('n_gen', int(cfg['generations'])), verbose=False)
    elapsed = time.perf_counter() - start
    if result.X is None:
        raise RuntimeError(f'No feasible solution: {variant}, {total}, seed {seed}.')
    f = pd.DataFrame(np.atleast_2d(result.X), columns=ALLOC)
    f['scenario_mw'] = total; f['seed'] = seed; f['variant'] = variant
    f['solution_id'] = np.arange(len(f)); f['method'] = 'nsga2_projection_repair'; f['run_seconds'] = elapsed
    f = evaluate(profile, f)
    validate_allocations(profile, f, cfg)
    for k, v in diag.items():
        f[k] = v
    f['repaired_fraction'] = diag['offspring_repaired'] / max(diag['offspring_seen'], 1)
    return f
