"""Numerical tests with analytic optima and independent indicator checks."""
import unittest
import tempfile
from core import *
from optimizers import solve_scalar,preference_weights
from run_phase6 import cached
from compatibility import migrate_compatible_resume

def synthetic():
    groups={'North':['AC','AP','AM','PA','RO','RR','TO'],'Northeast':['AL','BA','CE','MA','PB','PE','PI','RN','SE'],
        'Southeast':['ES','MG','RJ','SP'],'South':['PR','RS','SC'],'Central-West':['DF','GO','MT','MS']}
    mapping={u:r for r,us in groups.items() for u in us}
    p=pd.DataFrame(dict(UF=UFS,forecast_low_mwh=np.repeat(1e12,27),region=[mapping[u] for u in UFS]))
    for c in SCORES:p[c]=.5
    return p,dict(base_beta=.05,base_pue=1.3,base_utilization=.7,max_state_share=.3,min_region_share=.05)

class NumericalTests(unittest.TestCase):
    def test_equality_is_weak_not_strict(self):
        a=np.array([[.2,.8],[.8,.2]])
        self.assertEqual(coverage(a,a),1);self.assertEqual(coverage(a,a,True),0)
        self.assertEqual(coverage(np.array([[.1,.8],[.8,.1]]),a,True),1)
    def test_hypervolume_matches_direct_union(self):
        p=np.random.default_rng(6).random((10000,2));f=np.array([[.2,.6],[.6,.2],[.7,.7],[.2,.6]])
        expected=np.any(np.all(f[:,None,:]<=p[None,:,:],axis=2),axis=0)
        np.testing.assert_array_equal(hv_hits(f,p),expected)
    def test_known_convex_optimum(self):
        p,c=synthetic();w=np.zeros(8);w[7]=1;r=solve_scalar(p,1000,c,w)
        np.testing.assert_allclose(np.array([r[k] for k in ALLOC])/1000,np.repeat((1-TOTAL_TOL)/27,27),atol=1e-8)
        self.assertAlmostEqual(r['primal_objective'],(1-TOTAL_TOL)**2/27,places=8)
        self.assertLess(abs(r['duality_gap']),1e-7)
    def test_fixed_index_known_bound(self):
        p,c=synthetic();r=solve_scalar(p,500,c,np.full(8,1/8));t=1+TOTAL_TOL
        self.assertAlmostEqual(r['fixed_index'],(3.5*t+1-t*t/27)/8,places=8)
    def test_linear_program_known_optimum(self):
        p,c=synthetic();p['gdp_score']=0.;p.loc[p.UF.eq('SP'),'gdp_score']=1
        w=np.zeros(8);w[0]=1;r=solve_scalar(p,1000,c,w)
        self.assertAlmostEqual(r['alloc_SP_mw'],300,places=6);self.assertLess(abs(r['duality_gap']),1e-7)
    def test_checkpoint_integrity(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'job.csv';cached(p,lambda:pd.DataFrame({'a':[1.]}));p.write_text('a\n2\n')
            with self.assertRaises(ValueError):cached(p,lambda:pd.DataFrame({'a':[3.]}))
    def test_weights_are_positive_repeatable(self):
        for v,ix in VARIANTS.items():
            a=preference_weights(v);np.testing.assert_allclose(a.sum(axis=1),1)
            self.assertTrue(np.all(a[:,ix]>0));np.testing.assert_array_equal(a,preference_weights(v))
    def test_quota_is_redistributed_after_saturation(self):
        # North: almost all regional weight lands on one 1 MW state.
        # The remaining 9 MW must stay in North before global allocation.
        regions=np.array(['North','North']+REGIONS[1:])
        cap=np.array([1.,100.,100.,100.,100.,100.])
        w=np.array([1000.,1e-9,1000.,1000.,1000.,1000.]);diagnostics={}
        x=repair(w,100.,cap,regions,.1,1.,diagnostics)
        self.assertEqual(diagnostics['regional_repair_count'],1)
        self.assertAlmostEqual(x.sum(),100.,places=7)
        self.assertTrue(np.all(x<=cap+1e-8))
        for region in REGIONS:self.assertGreaterEqual(x[regions==region].sum(),10.-1e-8)
        np.testing.assert_array_equal(x,repair(w,100.,cap,regions,.1,1.))
    def test_infeasible_quota_is_not_relaxed(self):
        regions=np.array(REGIONS);cap=np.array([1.,100.,100.,100.,100.])
        with self.assertRaises(ValueError):repair(np.ones(5),100.,cap,regions,.1,1.)
    def test_migration_requires_exact_release_and_scientific_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);out=root/'results';out.mkdir()
            previous={'code':{'core.py':'old'},'inputs':{'profile':'same'},'settings':{'beta':.05}}
            current=dict(previous,code={'core.py':'new'})
            json_write(dict(previous_code=previous['code'],current_code=current['code'],patch='test',reason='test'),root/'patch_release.json')
            changed=dict(current,settings={'beta':.1})
            self.assertFalse(migrate_compatible_resume(previous,changed,out,root))
            self.assertFalse((out/'resume_migration.json').exists())
            self.assertTrue(migrate_compatible_resume(previous,current,out,root))
            self.assertEqual(json.loads((out/'run_manifest.before_regional_fix.json').read_text()),previous)
            self.assertFalse(migrate_compatible_resume(previous,dict(current,code={'core.py':'unknown'}),out,root))

if __name__=='__main__':unittest.main(verbosity=2)
