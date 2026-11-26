import copy
from pathlib import Path
import unittest
import numpy as np
from visual_fullbank_common import read, digest
from visual_fullbank_pipeline import rollout_pair, pipeline_gate, execution_contract, AsyncFarm
from preflight_mulligan import rollout, compare


class FakeFarm:
    def __init__(self, lanes=2):
        self.pipes=[None]*lanes; self.pending=False; self.steps=[]
    def submit(self,name,args):
        assert not self.pending
        self.pending=True; self.request=(name,args)
    def finish(self):
        assert self.pending
        self.pending=False
        return self.execute(*self.request)
    def call(self,name,args):
        assert not self.pending
        return self.execute(name,args)
    def execute(self,name,args):
        if name=='restore':
            self.steps=[60]*len(self.pipes); self.values=[np.zeros(23,np.float32) for _ in self.pipes]
            self.ends=[None]*len(self.pipes)
            return [v.copy() for v in self.values]
        assert name in ('commands','timed_commands')
        rows=[]
        for i,(commands,full) in enumerate(args):
            if self.ends[i] is None: self.ends[i]=68+int(commands[0,0])+i*5
            trace=[]; states=[]
            for action in commands:
                if self.steps[i]>=self.ends[i] or self.steps[i]>=400: break
                before=self.values[i].copy(); self.steps[i]+=1
                self.values[i][:7]+=action; state=np.array([self.steps[i],self.values[i][0]],np.float64)
                trace.append((before,action.copy(),1.,self.steps[i]>=self.ends[i],self.steps[i],bytes.fromhex(digest(state))))
                if full: states.append(state)
            rows.append(dict(obs=self.values[i].copy(),success=self.steps[i]>=self.ends[i],step=self.steps[i],
                             trace=trace,integration=states,final_state_sha256=digest(np.array([self.steps[i],self.values[i][0]],np.float64)),worker_seconds=.01))
        return rows


class FakePolicy:
    def __init__(self,farms=()): self.calls=[]; self.farms=farms; self.overlapped=False
    def bank(self,obs,seeds):
        self.calls.append((np.array(obs).copy(),list(seeds)))
        self.overlapped |= any(f.pending for f in self.farms)
        commands=np.zeros((len(obs),1,6,7),np.float32)
        for i,seed in enumerate(seeds): commands[i,0,:,:]=float(seed%17)/100
        return dict(commands=commands,choices=np.zeros(len(obs),dtype=int))


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.cfg=read('configs/visual_fullbank_2026-11-26.json')
        self.original=read('configs/visual_fullbank_2026-11-22.json')
    def test_serial_equality_asymmetric_termination_and_reversal(self):
        commands=[np.full((6,7),x,np.float32) for x in (0,18)]
        snapshot={'source':66990}; futures=[100,101]
        serial=[rollout(FakePolicy(),FakeFarm(),snapshot,c,futures,90,True) for c in commands]
        farms=[FakeFarm(),FakeFarm()]; policy=FakePolicy(farms)
        paired,_=rollout_pair(policy,farms,snapshot,commands,futures,90,True)
        reverse,_=rollout_pair(policy,farms,snapshot,commands[::-1],futures,90,True)
        for i in range(2):
            compare(serial[i],paired[i]); compare(serial[i],reverse[1-i])
        self.assertTrue(policy.overlapped)
        self.assertFalse(any(f.pending for f in farms))
    def test_single_candidate_and_compact_traces(self):
        c=np.zeros((6,7),np.float32); snapshot={'source':66991}
        a=rollout(FakePolicy(),FakeFarm(),snapshot,c,[100,101],72,False)
        (b,),_=rollout_pair(FakePolicy(),[FakeFarm(),FakeFarm()],snapshot,[c],[100,101],72,False)
        compare(a,b)
    def test_seed_and_observation_sequence_preserved(self):
        c=np.ones((6,7),np.float32)*30; snapshot={'source':66990}
        serial_policy=FakePolicy(); rollout(serial_policy,FakeFarm(),snapshot,c,[100,101],84,True)
        pipeline_policy=FakePolicy(); rollout_pair(pipeline_policy,[FakeFarm(),FakeFarm()],snapshot,[c,c],[100,101],84,True)
        for old,new in zip(serial_policy.calls,pipeline_policy.calls[::2]):
            np.testing.assert_array_equal(old[0],new[0]); self.assertEqual(old[1],new[1])
        self.assertEqual(len(pipeline_policy.calls),2*len(serial_policy.calls))
    def profile(self):
        return dict(pair_samples=[dict(pair_wall_seconds=5.,serialization_seconds=.2,group_chunks=[20,18]) for _ in range(8)],
                    sources=[dict(source_setup_seconds=1.),dict(source_setup_seconds=2.)],cold_start_seconds=100.)
    def test_gate_charges_startup_once_and_all_repeats(self):
        space={'free_bytes':30*1024**3,'free_inodes':10000}; profile=self.profile()
        a=pipeline_gate(self.cfg,profile,57000,space)
        self.assertTrue(a['passed']); self.assertEqual(a['pair_groups'],2080)
        expected=((5.2*57/18)*2080+256)*1.15+2100
        self.assertAlmostEqual(a['projected_seconds'],expected)
        profile['cold_start_seconds']=10000
        self.assertEqual(pipeline_gate(self.cfg,profile,57000,space)['projected_seconds'],a['projected_seconds'])
        profile['pair_samples'][-1]['pair_wall_seconds']=50
        self.assertFalse(pipeline_gate(self.cfg,profile,57000,space)['passed'])
    def test_gate_storage_time_and_incomplete_profiles(self):
        self.assertFalse(pipeline_gate(self.cfg,self.profile(),100,dict(free_bytes=30*1024**3,free_inodes=10000))['passed'])
        self.assertFalse(pipeline_gate(self.cfg,self.profile(),57000,dict(free_bytes=2**30,free_inodes=10000))['passed'])
        self.assertFalse(pipeline_gate(self.cfg,self.profile(),57000,dict(free_bytes=30*1024**3,free_inodes=7999))['passed'])
        p=self.profile(); p['pair_samples'].pop()
        with self.assertRaises(AssertionError): pipeline_gate(self.cfg,p,57000,dict(free_bytes=30*1024**3,free_inodes=10000))
    def test_no_scientific_or_budget_changes(self):
        self.assertTrue(execution_contract(self.cfg,self.original))
        for key,value in [('source_ids',list(range(67000,67064))),('horizon',300),('inference_batches',[16])]:
            c=copy.deepcopy(self.cfg); c[key]=value
            with self.assertRaises(AssertionError): execution_contract(c,self.original)
        c=copy.deepcopy(self.cfg); c['resources']['wall_seconds']=57600
        with self.assertRaises(AssertionError): execution_contract(c,self.original)
    def test_inflight_request_guard(self):
        farm=object.__new__(AsyncFarm); farm.pending=True; farm.pipes=[]
        with self.assertRaises(AssertionError): farm.submit('restore',[])


if __name__=='__main__': unittest.main()
