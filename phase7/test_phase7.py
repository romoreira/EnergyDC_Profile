"""Unit tests with known answers. Run from the project root: python phase7/test_phase7.py"""
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest as bt
from core import UFS, SCORES

GROUPS = {'North': ['AC', 'AP', 'AM', 'PA', 'RO', 'RR', 'TO'], 'Northeast': ['AL', 'BA', 'CE', 'MA', 'PB', 'PE', 'PI', 'RN', 'SE'],
          'Southeast': ['ES', 'MG', 'RJ', 'SP'], 'South': ['PR', 'RS', 'SC'], 'Central-West': ['DF', 'GO', 'MT', 'MS']}
CFG = dict(base_beta=.05, base_pue=1.3, base_utilization=.7, max_state_share=.3, min_region_share=.05)


def profile():
    region = {u: r for r, us in GROUPS.items() for u in us}
    p = pd.DataFrame(dict(UF=UFS, region=[region[u] for u in UFS], forecast_energy_mwh=1e7, forecast_low_mwh=1e7))
    for c in SCORES:
        p[c] = .5
    p.loc[p.UF.eq('SP'), 'gdp_score'] = 1.0
    return p


def monthly(months=60, growth=0.0):
    idx = pd.period_range('2010-01', periods=months, freq='M')
    base = np.linspace(1e5, 1e6, 27)
    data = {u: base[j] * (1 + growth) ** (np.arange(months) / 12) * (1 + .05 * np.sin(np.arange(months) * 2 * np.pi / 12))
            for j, u in enumerate(UFS)}
    return pd.DataFrame(data, index=idx)


class Tests(unittest.TestCase):
    def test_seasonal_error_zero_for_pure_seasonality(self):
        w = monthly()
        e = bt.seasonal_errors(w).dropna()
        self.assertLess(float(e.to_numpy().max()), 1e-12)

    def test_forecast_is_last_twelve_months(self):
        w = monthly(growth=.03); err = bt.seasonal_errors(w); o = w.index[40]
        hold, f, r = bt.origin_inputs(w, err, o, 12)
        np.testing.assert_allclose(f, w.loc[o - 11:o].sum().to_numpy())
        np.testing.assert_allclose(r, w.loc[o + 1:o + 12].sum().to_numpy())
        self.assertEqual(len(hold), 12)

    def test_margins(self):
        hold = pd.DataFrame(np.tile(np.linspace(0, .2, 27), (12, 1)), columns=UFS)
        u = bt.margin_vector(hold, 'uniform', .9, (.05, .30))
        self.assertTrue(np.allclose(u, np.clip(np.quantile(hold.to_numpy().ravel(), .9), .05, .3)))
        s = bt.margin_vector(hold, 'state', .9, (.05, .30))
        np.testing.assert_allclose(s, np.clip(np.linspace(0, .2, 27), .05, .3))
        self.assertTrue((bt.margin_vector(hold, 'none', np.nan, None) == 0).all())

    def test_violation_and_redistribution(self):
        # Growth makes realized demand larger: no plan may violate; a shrinking series must create violations.
        p = profile(); weights = bt.preference_weights('6_core', 12)
        for growth, expect in [(.05, False), (-.30, True)]:
            w = monthly(months=60, growth=growth); err = bt.seasonal_errors(w); o = w.index[40]
            hold, f, r = bt.origin_inputs(w, err, o, 12)
            scale = 1300 / bt.energy_caps(f, CFG).sum()   # limits sum to 1300 MW: some bind at 1000 MW
            f_scaled, r_scaled = f * scale, r * scale
            plans, _ = bt.solve_origin(p, CFG, [1000.], weights, hold, f_scaled, r_scaled, bt.rule_specs(False))
            ok = plans[plans.status.eq('ok')]
            self.assertEqual(int(ok.rule.eq('none').sum()), 12)
            if growth > 0:
                self.assertEqual(len(ok), 3 * 12)
            else:   # a 30% margin leaves less than 1000 MW of limits: recorded as infeasible, never relaxed
                self.assertTrue(plans[plans.rule.ne('none')].status.eq('infeasible_bounds').all())
            self.assertTrue((ok[ok.rule.eq('none')].redistributed_mw.abs() < 1e-9).all())
            self.assertEqual(bool(ok[ok.rule.eq('none')].realized_violation.any()), expect)

    def test_cluster_bootstrap_bounds(self):
        f = pd.DataFrame(dict(origin=np.repeat(range(10), 5), v=np.r_[np.ones(25), np.zeros(25)]))
        lo, hi = bt.cluster_bootstrap(f, 'v')
        self.assertTrue(0 <= lo <= .5 <= hi <= 1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
