"""Statistical leakage, denominator, stream and trace-format guardrails."""
import sys
from pathlib import Path
import unittest
import tempfile
import json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from report_mulligan_pilot import summarize,diagnostics,report
from audit_mulligan_pilot import paired_primary
from mulligan_runtime import seed_for,placement,trace_arrays


class MulliganTests(unittest.TestCase):
    def test_cross_evaluation_does_not_use_its_own_labels(self):
        y=np.zeros((32,32,16));y[:,1,:8]=1;y[:,2,8:]=1
        s=np.zeros((32,32));s[:,1]=1
        r=summarize(y,s,draws=100)
        self.assertEqual(r['primary']['mean'],-.5)
        self.assertEqual(r['primary']['rescues'],0);self.assertEqual(r['primary']['lost_successes'],256)
        self.assertEqual(r['methods']['same_bank_hindsight']['success']['mean'],.5)

    def test_known_improvement_and_source_unit(self):
        y=np.zeros((32,32,16));y[:16,1,:]=1
        r=summarize(y,np.zeros((32,32)),draws=100)
        self.assertEqual(r['primary']['mean'],.5)
        self.assertEqual(r['primary']['rescues'],256);self.assertEqual(r['primary']['lost_successes'],0)
        self.assertEqual(r['primary']['sources_improved'],16);self.assertEqual(r['primary']['sources_tied'],16)

    def test_early_successes_remain_zero_benefit(self):
        r=summarize(np.ones((32,32,16)),np.zeros((32,32)),draws=100)
        self.assertEqual(r['primary']['interval_95'],[0.,0.])
        self.assertEqual(r['methods']['q_k32']['success']['mean'],1.)

    def test_uniform_expected_counts_proposal_multiplicities(self):
        y=np.zeros((32,32,16));y[:,:31,:]=1
        r=summarize(y,np.zeros((32,32)),draws=100)
        self.assertEqual(r['methods']['uniform_expected']['success']['mean'],31/32)

    def test_earlier_slot_ties_and_nested_choices(self):
        y=np.zeros((32,32,16));s=np.zeros((32,32));s[:,3]=1;s[:,7]=1
        r=summarize(y,s,draws=100)
        self.assertEqual(r['critic_choices']['2'],[0]*32)
        self.assertEqual(r['critic_choices']['32'],[3]*32)

    def test_reject_partial_cohort(self):
        with self.assertRaises(AssertionError):summarize(np.zeros((31,32,16)),np.zeros((31,32)))

    def test_independent_streams_and_stable_placements(self):
        a=placement(31000);b=placement(31001)
        self.assertEqual(a,placement(31000));self.assertNotEqual(a,b)
        for p in [a,b]:
            self.assertTrue(-.115<=p['nut_x']<=-.110 and .110<=p['nut_y']<=.225)
        keys=[seed_for('continuation',31000,f,c) for f in range(100,116) for c in range(1,57)]
        self.assertEqual(len(keys),len(set(keys)))
        self.assertNotIn(seed_for('proposal',31000),keys)

    def test_retained_trace_size_and_exact_commands(self):
        record=(np.zeros(23,dtype=np.float32),np.ones(7,dtype=np.float32),1.,True,67,b'a'*32)
        arrays=trace_arrays([record]);self.assertEqual(sum(a.nbytes for a in arrays.values()),159)
        np.testing.assert_array_equal(arrays['actions'][0],record[1]);self.assertEqual(arrays['steps'][0],67)

    def test_independent_primary_and_intervals(self):
        r=np.random.default_rng(81);y=r.integers(0,2,(32,32,16));q=r.normal(size=(32,32))
        reported=summarize(y,q,seed=91,draws=500)
        independent,*_=paired_primary(y,q,draws=500,root=91)
        for key,value in independent.items():np.testing.assert_allclose(value,reported['primary'][key],atol=1e-12,rtol=0)

    def test_conditional_concordance_counts_ties(self):
        y=np.zeros((32,32,16));y[:,1]=1;q=np.zeros((32,32));q[:,1]=1
        member=np.repeat(q[:,:,None],2,axis=2)
        d=diagnostics(y,q,member,np.ones(32,bool));row=d['per_source'][0]
        self.assertEqual(row['q_concordance']['value'],1.)
        self.assertEqual(row['q_concordance']['unequal_outcome_pairs'],31)
        self.assertEqual(row['q_concordance']['outcome_ties'],465)
        self.assertEqual(row['split_repeatability_a_predicts_b']['value'],1.)
        self.assertEqual(d['member_disagreement_sources'],0)

    def test_report_retains_all_early_successes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);ids=list(range(31000,31032))
            (root/'protocol.json').write_text(json.dumps({'source_ids':ids,'bootstrap_seed':91,'bootstrap_draws':100}))
            for source in ids:
                folder=root/'test'/str(source);folder.mkdir(parents=True)
                (folder/'complete.json').write_text(json.dumps({'source':source,'eligible':False,'early_success':True,'sha256':{}}))
            (root/'native-fidelity').mkdir()
            for n in [1,32]:
                for offset in [0,16]:
                    (root/'native-fidelity'/f'n{n}-batch{offset}.json').write_text(json.dumps({'sources':ids[offset:offset+16],'success':[True]*16}))
            result=report(root)
            self.assertEqual(result['eligible_sources'],0)
            self.assertEqual(result['primary']['mean'],0.)
            self.assertIsNone(result['diagnostics']['q_concordance_source_mean'])
            self.assertTrue((root/'evaluation/comparison.png').stat().st_size>1000)


if __name__=='__main__':unittest.main()
