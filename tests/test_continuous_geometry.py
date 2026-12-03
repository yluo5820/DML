import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from continuous_geometry import search,search_seed,without_timing


class ToyScore:
    def __init__(self,kind='peak'):self.kind=kind;self.reset_cache()
    def reset_cache(self):self.cache={};self.head_evaluations=0
    def query(self,z):
        assert -1<=z<=1
        key='one' if self.kind=='duplicate' else float(z).hex()
        if key not in self.cache:self.cache[key]=True;self.head_evaluations+=1
        value=0. if self.kind in ('flat','duplicate') else -(z-.23)**2
        return {'z':float(z),'action_sha256':key,'score':value,'member_success_logits':[value]*3,'probability':.5}


class ContinuousSearchTests(unittest.TestCase):
    def test_budgets_and_reproducible_search(self):
        for method,n in [('nominal',1),('grid5',5),('uniform37',37),('cem37',37)]:
            a=search(ToyScore(),method,7);b=search(ToyScore(),method,7)
            self.assertEqual(a['score_slots'],n);self.assertEqual(without_timing(a),without_timing(b))
        self.assertNotEqual(search_seed(7),search_seed(8))

    def test_anchor_incumbent_and_adaptive_distribution(self):
        r=search(ToyScore(),'cem37',7)
        self.assertGreater(r['choice']['score'],max(v['score'] for v in r['queries'][:5]))
        last=max(v['score'] for v in r['queries'][:5])
        for step in r['rounds']:
            current=r['queries'][step['incumbent_slot']]['score'];self.assertGreaterEqual(current,last);last=current
            self.assertGreaterEqual(step['distribution_after'][1],.05)
            self.assertEqual(len(step['proposal_slots']),8)

    def test_flat_score_retains_nominal_and_duplicate_slots_count(self):
        for kind in ['flat','duplicate']:
            for method in ['grid5','uniform37','cem37']:
                r=search(ToyScore(kind),method,0);self.assertEqual(r['choice']['z'],0.)
                if kind=='duplicate':self.assertEqual(r['unique_head_evaluations'],1)

    def test_uniform_coverage_contains_old_five(self):
        r=search(ToyScore(),'uniform37',0)
        self.assertEqual([v['z'] for v in r['queries'][:5]],[0.,-1.,-.5,.5,1.])
        np.testing.assert_allclose(sorted(v['z'] for v in r['queries']),np.linspace(-1,1,37),atol=1e-15)

    def test_search_does_not_change_numpy_global_rng(self):
        before=np.random.get_state();search(ToyScore(),'cem37',42);after=np.random.get_state()
        self.assertEqual(before[0],after[0]);np.testing.assert_array_equal(before[1],after[1]);self.assertEqual(before[2:],after[2:])

    def test_fixed_allocation_and_search_settings(self):
        import json,copy
        from run_continuous_geometry import validate
        cfg=json.loads((Path(__file__).resolve().parents[1]/'configs/continuous_geometry_2026-11-01.json').read_text())
        validate(cfg)
        for change in ['cohort','optimizer','training']:
            bad=copy.deepcopy(cfg)
            if change=='cohort':bad['test_seeds'].pop()
            elif change=='optimizer':bad['search']['population']=16
            else:bad['training']['new_updates']=1
            with self.assertRaises(AssertionError):validate(bad)

    def test_full_cohort_early_success_and_paired_statistics(self):
        import json,copy
        from report_continuous_geometry import analyze
        from audit_continuous_geometry import audit_stats
        cfg=json.loads((Path(__file__).resolve().parents[1]/'configs/continuous_geometry_2026-11-01.json').read_text())
        raw=[]
        for i,s in enumerate(cfg['test_seeds']):
            if i==0:raw.append({'seed':s,'eligible':False});continue
            records={m:search(ToyScore(),m,s) for m in ['nominal','grid5','uniform37','cem37']}
            outcomes={'nominal':[float((i+j)%3==0) for j in range(8)],'grid5':[float((i+j)%3==0) for j in range(8)],
                      'uniform37':[float((i+j)%3==0) for j in range(8)],'cem37':[float((i+j)%2==0) for j in range(8)]}
            raw.append({'seed':s,'eligible':True,'search':records,'outcomes':outcomes,'dense_best':{'score':0.}})
        r=analyze(raw,cfg);self.assertTrue(audit_stats(raw,r,cfg)['passed']);self.assertEqual(r['early_success_exclusions'],[30000])
        with self.assertRaises(AssertionError):analyze(raw[:-1],cfg)
        wrong=copy.deepcopy(r);wrong['primary']['difference']+=.1
        with self.assertRaises(AssertionError):audit_stats(raw,wrong,cfg)


if __name__=='__main__':unittest.main()
