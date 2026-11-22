import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from visual_fullbank_common import representatives,budget_gate,save_candidate,compare_parent,digest
from visual_fullbank_statistics import summarize,concordance
from audit_visual_fullbank import validate_trace
from audit_mulligan_pilot import paired_primary
from visual_fullbank_runtime import relocated_xml,ParentCompatiblePolicy
from unittest.mock import patch
import hashlib


def cfg(n=3):
    return {'source_ids':list(range(n)),'order_checks':[0,1],'candidates':32,'bootstrap_seed':42,'bootstrap_draws':100,
        'scope':'software test','arms':['mulligan_min_q32','foresight_full_prefix_min_risk','fierce_inspired_full_prefix_min_risk','uniform_one_frozen_random_slot','first_proposal'],
        'gate':{'time_safety_multiplier':1.15,'audit_reserve_seconds':1800,'stop_reserve_seconds':300,
                'project_reserve_bytes':100,'project_reserve_inodes':10,'conservative_output_bytes':1000,'conservative_output_inodes':100}}


def locks(c):
    return [{'eligible':True,'choices':{a:0 for a in c['arms']},'native_min_q':np.arange(32,0,-1).tolist(),
             'logits':{name:np.arange(32).tolist() for name in ('foresight','fierce_inspired')}} for _ in c['source_ids']]


def trace_fixture(lanes=16):
    commands=np.zeros((6,7),np.float32);initial=np.zeros(23,np.float32)
    states=np.zeros((6,284),np.float64)
    trace={'inputs':np.zeros((6,23),np.float32),'actions':commands.copy(),'rewards':np.zeros(6,np.float32),
           'success':np.array([False]*5+[True]),'steps':np.arange(61,67,dtype=np.int16),
           'integration_hashes':np.stack([np.frombuffer(bytes.fromhex(digest(s)),np.uint8) for s in states])}
    result={'traces':[{k:v.copy() for k,v in trace.items()} for _ in range(lanes)],'integration':[states.copy() for _ in range(lanes)]}
    meta={'success':[True]*lanes,'terminal_steps':[66]*lanes,'final_state_sha256':[digest(states[-1])]*lanes}
    return commands,initial,result,meta


class FullBankTests(unittest.TestCase):
    def test_inference_preserves_old_batch_and_future_order(self):
        calls=[]
        def fake(_,obs,seeds,n=32,noise=None):
            calls.append((list(obs),list(seeds),noise.copy()))
            return {'commands':np.asarray(obs)[:,None],'noise_sha256':list(seeds)}
        policy=object.__new__(ParentCompatiblePolicy)
        with patch('mulligan_runtime.ReferencePolicy.bank',new=fake):
            result=policy.bank(list(range(16)),list(range(100,116)),n=2,noise=np.arange(32))
        self.assertEqual([len(c[0]) for c in calls],[4,12])
        self.assertEqual(calls[0][1],list(range(100,104)))
        np.testing.assert_array_equal(calls[0][2],np.arange(8))
        np.testing.assert_array_equal(calls[1][2],np.arange(8,32))
        np.testing.assert_array_equal(result['commands'].ravel(),np.arange(16))
        self.assertEqual(result['noise_sha256'],list(range(100,116)))

    def test_asset_relocation_requires_original_full_model_hash(self):
        x='<model gravity="-9.81"><mesh file="/new/a.stl"/></model>'
        expected=x.replace('/new/','/old/')
        h=hashlib.sha256(expected.encode()).hexdigest()
        self.assertEqual(relocated_xml(x,'/new','/old',h,{'a.stl':'hash'}),expected)
        with self.assertRaises(AssertionError):relocated_xml(x.replace('-9.81','-9.8'),'/new','/old',h,{'a.stl':'hash'})
        with self.assertRaises(AssertionError):relocated_xml(x.replace('/new/','/else/'),'/new','/old',h,{'a.stl':'hash'})
        with self.assertRaises(AssertionError):relocated_xml(x,'/new','/old',h,{'a.stl':'hash','b.stl':'hash'})

    def test_cross_evaluation_does_not_select_on_test_half(self):
        c=cfg();y=np.zeros((3,32,16));y[:,0,:8]=1;y[:,1,8:]=1
        r=summarize(y,locks(c),c)
        self.assertEqual(r['methods']['cross_evaluated_selector']['success']['mean'],0)
        self.assertEqual(r['methods']['same_bank_hindsight']['success']['mean'],.5)
        self.assertEqual(r['primary']['mean'],-.5)
        self.assertEqual(r['split_a_choices'],[0]*3);self.assertEqual(r['split_b_choices'],[1]*3)

    def test_primary_matches_independent_original_auditor(self):
        c=cfg(17);rng=np.random.default_rng(5);y=rng.integers(2,size=(17,32,16));ls=locks(c)
        q=rng.normal(size=(17,32))
        for i,l in enumerate(ls):l['choices']['mulligan_min_q32']=int(q[i].argmax());l['native_min_q']=q[i].tolist()
        r=summarize(y,ls,c);independent,*_=paired_primary(y,q,c['bootstrap_draws'],c['bootstrap_seed'])
        self.assertEqual(r['primary'],independent)

    def test_all_equal_banks_keep_all_source_denominators(self):
        c=cfg();y=np.zeros((3,32,16));y[0]=1
        r=summarize(y,locks(c),c)
        self.assertEqual(r['methods']['uniform_expected']['success']['mean'],1/3)
        self.assertEqual(r['primary']['sources_tied'],3)
        self.assertEqual(r['split_a_choices'],[0]*3)
        self.assertEqual(r['diagnostics']['summary']['native']['informative_sources'],0)

    def test_half_swap_preserves_cross_utility(self):
        c=cfg();y=np.random.default_rng(7).integers(2,size=(3,32,16))
        self.assertEqual(summarize(y,locks(c),c)['primary']['mean'],summarize(np.concatenate([y[:,:,8:],y[:,:,:8]],2),locks(c),c)['primary']['mean'])

    def test_uniform_keeps_duplicate_multiplicity(self):
        c=cfg();y=np.zeros((3,32,16));y[:,:31]=1
        self.assertEqual(summarize(y,locks(c),c)['methods']['uniform_expected']['success']['mean'],31/32)

    def test_exact_dedup_does_not_merge_nearby_commands(self):
        a=np.zeros((3,6,7),np.float32);a[2,0,0]=np.nextafter(np.float32(0),np.float32(1))
        self.assertEqual(representatives(a),[0,0,2])

    def test_exact_dedup_preserves_signed_zero_bytes(self):
        a=np.zeros((2,6,7),np.float32);a[1,0,0]=-0.
        self.assertEqual(representatives(a),[0,1])

    def test_concordance_tie_denominators(self):
        r=concordance(np.array([0.,0.,1.]),np.array([0.,1.,1.]))
        self.assertEqual(r,{'value':.75,'unequal_outcome_pairs':2,'outcome_ties':1,'score_ties_on_unequal_pairs':1})

    def test_budget_rejects_time_or_storage_or_inode_failure(self):
        c=cfg();space={'free_bytes':2000,'free_inodes':200}
        self.assertTrue(budget_gate(c,1,10000,space)['passed'])
        self.assertFalse(budget_gate(c,1,10,space)['passed'])
        self.assertFalse(budget_gate(c,1,10000,{'free_bytes':1000,'free_inodes':200})['passed'])
        self.assertFalse(budget_gate(c,1,10000,{'free_bytes':2000,'free_inodes':100})['passed'])

    def test_saved_trace_roundtrip_and_no_overwrite(self):
        cmd,initial,result,meta=trace_fixture()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'trace.npz';save_candidate(path,result,meta)
            with np.load(path,allow_pickle=False) as d:
                self.assertEqual(json.loads(str(d['metadata_json'])),meta)
                self.assertEqual(validate_trace(d,15,cmd,initial,meta,True),6)
            self.assertEqual(compare_parent(result,path),4)
            with self.assertRaises(AssertionError):save_candidate(path,result,meta)

    def test_overlap_rejects_one_changed_action(self):
        _,_,result,meta=trace_fixture()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'trace.npz';save_candidate(path,result,meta)
            result['traces'][0]['actions'][0,0]=1
            with self.assertRaises(AssertionError):compare_parent(result,path)

    def test_trace_rejects_wrong_first_observation(self):
        cmd,initial,result,meta=trace_fixture()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'trace.npz';result['traces'][0]['inputs'][0,0]=1;save_candidate(path,result,meta)
            with np.load(path,allow_pickle=False) as d:
                with self.assertRaises(AssertionError):validate_trace(d,0,cmd,initial,meta,True)

    def test_trace_rejects_missing_first_success_stop(self):
        cmd,initial,result,meta=trace_fixture()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'trace.npz';result['traces'][0]['success'][2]=True;save_candidate(path,result,meta)
            with np.load(path,allow_pickle=False) as d:
                with self.assertRaises(AssertionError):validate_trace(d,0,cmd,initial,meta,True)


if __name__=='__main__':unittest.main()
