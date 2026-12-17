"""Known-answer tests. Run from the project root: python phase8/test_phase8.py"""
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import search
from logistics import read_snv, logistics_proxy
from core import UFS, SCORES, REGIONS, make_baselines, index_from_raw, objectives

GROUPS = {'North': ['AC', 'AP', 'AM', 'PA', 'RO', 'RR', 'TO'], 'Northeast': ['AL', 'BA', 'CE', 'MA', 'PB', 'PE', 'PI', 'RN', 'SE'],
          'Southeast': ['ES', 'MG', 'RJ', 'SP'], 'South': ['PR', 'RS', 'SC'], 'Central-West': ['DF', 'GO', 'MT', 'MS']}
REG = np.array([{u: r for r, us in GROUPS.items() for u in us}[u] for u in UFS])
CFG = dict(base_beta=.05, base_pue=1.3, base_utilization=.7, max_state_share=.3, min_region_share=.05,
           population_size=40, generations=30)


def exact_projection(v, total, upper, share):
    import osqp
    from scipy import sparse
    A = np.vstack([np.eye(27), np.ones(27), [(REG == r).astype(float) for r in REGIONS]])
    lo = np.r_[np.zeros(27), total, np.full(5, share * total)]; hi = np.r_[upper, total, np.full(5, np.inf)]
    qp = osqp.OSQP(); qp.setup(P=sparse.eye(27, format='csc'), q=-v, A=sparse.csc_matrix(A), l=lo, u=hi,
                               eps_abs=1e-11, eps_rel=1e-11, max_iter=200000, polishing=True, verbose=False)
    return qp.solve().x


class Tests(unittest.TestCase):
    def test_projection_matches_exact_qp(self):
        rng = np.random.default_rng(1)
        for _ in range(25):
            upper = rng.uniform(5, 300, 27); total = 1000.
            if upper.sum() < total or any(upper[REG == r].sum() < 50 for r in REGIONS):
                continue
            v = rng.normal(37, 60, 27)
            x = search.project(v[None, :], total, upper, REG, .05)[0]
            self.assertTrue(search.feasible_rows(x[None, :], total, upper, REG, .05)[0])
            np.testing.assert_allclose(x, exact_projection(v, total, upper, .05), atol=1e-5)

    def test_feasible_rows_are_left_unchanged(self):
        upper = np.full(27, 300.); x = np.full(27, 1000. / 27)
        self.assertTrue(search.feasible_rows(x[None, :], 1000., upper, REG, .05)[0])
        np.testing.assert_allclose(search.project(x[None, :], 1000., upper, REG, .05)[0], x, atol=1e-9)

    def test_repaired_search_moves_beyond_the_seeds(self):
        rng = np.random.default_rng(3)
        p = pd.DataFrame(dict(UF=UFS, region=REG, forecast_low_mwh=rng.uniform(2e6, 4e7, 27)))
        for c in SCORES:
            p[c] = rng.random(27)
        base = make_baselines(p, 1000., CFG)
        f = search.run_nsga_repaired(p, base, 1000., 42, '6_core', CFG)
        self.assertGreater(f.repaired_fraction.iloc[0], .5)          # most offspring needed repair
        b = index_from_raw(objectives(p, base.filter(like='alloc_').to_numpy(float), 1000.))
        self.assertGreater(f.fixed_index.max(), b.max() - 1e-12)     # never worse than the best seed
        seeds = base.filter(like='alloc_').to_numpy(float)
        new = [np.min(np.abs(seeds - x).max(axis=1)) > 1e-6 for x in f.filter(like='alloc_').to_numpy(float)]
        self.assertGreater(np.mean(new), .5)                         # most final plans are not seeds

    def test_snv_parser_and_shared_stretches(self):
        rows = [[None] * 6, ['', '', 'Versao SNV', '', '', ''],
                ['BR', 'UF', 'Codigo', 'Extensão', 'Federal Coincidente', 'Jurisdição', 'Superfície']]
        rows[0] = [None] * 7; rows[1] = [None] * 7
        data = []
        for u in UFS:
            data.append(['101', u, f'101B{u}0010', 10.0, None, 'Federal', 'PAV'])
            data.append(['116', u, f'116B{u}0010', 5.0, None, 'Federal', 'LEN'])     # unpaved: excluded
        data += [['010', 'DF', '010BDF0010', 2.4, '010BDF0010;020BDF0010', 'Federal', 'DUP'],
                 ['020', 'DF', '020BDF0010', 2.4, '020BDF0010;010BDF0010', 'Federal', 'DUP'],   # same stretch
                 ['040', 'SP', '040BSP0010', 7.0, None, 'Estadual', 'PAV']]
        with tempfile.TemporaryDirectory() as t:
            path = Path(t) / 'snv.xlsx'
            pd.DataFrame(rows + data).to_excel(path, header=False, index=False)
            snv = read_snv(path)
            km, stats = logistics_proxy(snv, 'all')
            kf, _ = logistics_proxy(snv, 'federal')
        k = dict(zip(UFS, km)); f = dict(zip(UFS, kf))
        self.assertAlmostEqual(k['DF'], 12.4); self.assertAlmostEqual(k['SP'], 17.0); self.assertAlmostEqual(f['SP'], 10.0)
        self.assertAlmostEqual(k['AC'], 10.0); self.assertEqual(stats['shared_rows_removed'], 1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
