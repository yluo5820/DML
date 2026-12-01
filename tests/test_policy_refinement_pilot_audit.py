"""Independent fixtures for irreversible scientific accounting mistakes."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from audit_policy_refinement_pilot import (
    ALLOCATIONS, choices_from_scores, early_source_arrays, exact_rollout,
    summarize_cohort, validate_protocol, verify_bank, verify_queries, verify_trace,verify_source,sha,
)


def bank_fixture():
    commands=np.zeros((18,6,7),np.float32)
    # Two numerically equal commands are distinct byte strings: do not conflate
    # them in the exact replay cache. All18 logical slots still carry mass.
    commands[2,:,0]=np.float32(-0.)
    rows=[dict(slot=i,construction_passed=True,nominal_fallback=False,rejection_reason=None) for i in range(18)]
    return commands,np.array([0,0,2,*([0]*15)]),rows


def trace_fixture(n=7):
    commands=np.zeros((6,7),np.float32)
    inputs=np.zeros((n,23),np.float32);actions=np.zeros((n,7),np.float32)
    inputs[6:]=.25;actions[6:,0]=.1
    integration=np.arange(n*5,dtype=np.float64).reshape(n,5)
    hashes=np.array([list(hashlib.sha256(s.tobytes()).digest()) for s in integration],np.uint8)
    flags=np.zeros(n,bool);flags[-1]=True
    arrays=dict(inputs=inputs,actions=actions,rewards=np.zeros(n,np.float32),success=flags,
                steps=np.arange(61,61+n,dtype=np.int16),integration_hashes=hashes,integration=integration)
    trace={'lane0_'+k:v for k,v in arrays.items()}
    row=dict(success=True,step=60+n,final_state_sha256=hashes[-1].tobytes().hex())
    return trace,commands,row


class PilotAuditTests(unittest.TestCase):
    def test_complete_runner_source_contract_with_synthetic_services(self):
        """Real runner writes records; real auditor checks them, with model/physics doubles only."""
        import run_policy_refinement_pilot as runner
        from test_collect_policy_refinement import FakeEnvironment,IDENTITY
        from test_run_policy_refinement_pilot import Services,Policy,config
        class Environment(FakeEnvironment):
            def snapshot(self):
                return {**super().snapshot(),'model_hash':self.model_hash,'env':{'timestep':self.raw.timestep}}
        class Score:
            def score(self,prefix_path,observation,commands):
                x=commands[:,0,0].copy();features=np.repeat(x[:,None,None],26,1)
                values={'scores_native':x,'scores_foresight':-x,'scores_fierce':x,
                        'native_q_members':np.stack([x,x],1),'predicted_features':features}
                return {**values,'choices':{k:v for k,v in choices_from_scores(values).items() if '_' not in k or k=='neutral_replan'},'receipt':{}}
        class Synthetic(Services):
            def __init__(self,early=None):
                super().__init__(early=early);self.env=Environment(early);self.scorer=Score()
            def rollout(self,farm,snapshot,commands,futures):
                rows=[];traces=[];states=[]
                for future in futures:
                    state=np.arange(30,dtype=np.float64).reshape(6,5)+future
                    digests=np.asarray([list(hashlib.sha256(s.tobytes()).digest()) for s in state],np.uint8)
                    inputs=np.repeat(self.env.observation()[None],6,0)
                    rows.append(dict(success=True,step=66,final_state_sha256=digests[-1].tobytes().hex()))
                    traces.append(dict(inputs=inputs,actions=commands.copy(),rewards=np.zeros(6,np.float32),
                        success=np.array([False]*5+[True]),steps=np.arange(61,67,dtype=np.int16),integration_hashes=digests))
                    states.append(state)
                return dict(rows=rows,traces=traces,integration=states,elapsed=.01,inference_seconds=0.,physics_seconds=.01,
                    queries=0,bank_queries=runner.RecordingPolicy(self.policy).arrays(len(futures)))
        class Heads:
            def normalized(self,a):return a
            def native_q(self,obs,a):
                x=np.rint(a[:,0,0]*100).astype(np.float32);return np.stack([x,x+1],1)
            def verify(self,*args):return {'model_double':0.}
        cfg=config();cfg['order_check_sources']=[8]
        lock={'source_hashes':{'scripts/collect_policy_refinement.py':sha(Path(runner.__file__).with_name('collect_policy_refinement.py')),
                              'scripts/policy_refinement_scoring.py':'synthetic'}}
        with tempfile.TemporaryDirectory() as root:
            for source,role,early in [(8,'fresh',None),(900,'engineering_fresh',None),(9,'fresh',37)]:
                with self.subTest(role=role,early=early):
                    directory=Path(root)/str(source)
                    runner.run_source(source,role,directory,cfg,IDENTITY,Synthetic(early),check_order=True)
                    # These seams are independently tested by controller-screen
                    # and real frozen NumPy-head checks; all file/provenance,
                    # prefix, choices, full outcome/replay logic runs unmocked.
                    with patch('audit_policy_refinement_pilot.verify_construction',return_value={'synthetic':True}),patch(
                            'audit_policy_refinement_pilot.describe_physical_motion',return_value={'synthetic':True}):
                        y,s,r,evidence=verify_source(directory,source,role,cfg,lock,root,Heads())
                    self.assertEqual(y.shape,(18,8));self.assertTrue(y.all())
                    self.assertEqual(evidence['early_success'],early is not None)
                    self.assertEqual(evidence['source'],source)
                    # Missing finalized record cannot be interpreted as done.
                    (directory/'complete.json').unlink()
                    with self.assertRaises(FileNotFoundError):verify_source(directory,source,role,cfg,lock,root,Heads())

    def test_exact_dedup_keeps_signed_zero_and_fallback_multiplicity(self):
        bank,reps,rows=bank_fixture()
        rows[3].update(construction_passed=False,nominal_fallback=True,rejection_reason='bounded inverse failed')
        self.assertEqual(verify_bank(bank,reps,rows),reps.tolist())
        wrong=reps.copy();wrong[2]=0
        with self.assertRaisesRegex(ValueError,'exact command bytes'):verify_bank(bank,wrong,rows)
        bank[3,0,0]=.1
        with self.assertRaisesRegex(ValueError,'explicit nominal'):verify_bank(bank,reps,rows)

    def test_fallback_never_allows_protected_command_change(self):
        bank,reps,rows=bank_fixture();bank[2,0,6]=.1
        with self.assertRaisesRegex(ValueError,'Protected'):verify_bank(bank,reps,rows)

    def test_all_score_ties_choose_earliest_logical_slot(self):
        scores={name:np.zeros(18) for name in ('scores_native','scores_foresight','scores_fierce')}
        choices=choices_from_scores(scores)
        self.assertEqual(choices['neutral_replan'],1)
        self.assertEqual({v for k,v in choices.items() if k!='neutral_replan'},{0})
        scores['scores_foresight'][17]=-1
        choices=choices_from_scores(scores)
        self.assertEqual((choices['foresight'],choices['bend_foresight'],choices['endpoint_foresight']),(17,17,0))

    def test_early_success_requires_raw_first_success_and_full_bank(self):
        flags=np.array([False,False,True]);outcomes=np.ones((18,8),bool)
        scores,reps=early_source_arrays(outcomes,list(range(100,108)),flags)
        self.assertFalse(reps.any());self.assertFalse(scores['scores_native'].any())
        with self.assertRaisesRegex(ValueError,'first early-success'):early_source_arrays(outcomes,range(8),np.array([True,False,True]))
        outcomes[17,7]=False
        with self.assertRaisesRegex(ValueError,'allocated slots'):early_source_arrays(outcomes,range(8),flags)

    def test_trace_first_success_and_exact_commands(self):
        trace,commands,row=trace_fixture()
        self.assertEqual(verify_trace(trace,0,commands,np.zeros(23,np.float32),row),7)
        trace['lane0_success'][2]=True
        with self.assertRaisesRegex(ValueError,'first success'):verify_trace(trace,0,commands,np.zeros(23,np.float32),row)
        trace['lane0_success'][2]=False;trace['lane0_actions'][0,0]=1e-8
        with self.assertRaisesRegex(ValueError,'locked bytes'):verify_trace(trace,0,commands,np.zeros(23,np.float32),row)

    def test_incomplete_failed_rollout_cannot_be_terminal(self):
        trace,commands,row=trace_fixture();trace['lane0_success'][-1]=False;row['success']=False
        with self.assertRaisesRegex(ValueError,'horizon'):verify_trace(trace,0,commands,np.zeros(23,np.float32),row)

    def test_continuation_causal_native_queries_and_paired_seed(self):
        trace,_,_=trace_fixture();source=69100;future=100
        message=json.dumps(('continuation',source,future,1),separators=(',',':')).encode()
        expected=int.from_bytes(hashlib.sha256(message).digest()[:8],'little')%(2**63-1)
        trace.update(query_inputs=np.full((1,1,23),.25,np.float32),query_seeds=np.array([[expected]]),
            query_choices=np.zeros((1,1),np.int64),query_scores=np.zeros((1,1,32),np.float32),
            query_q_members=np.zeros((1,1,32,2),np.float32),query_selected_commands=np.zeros((1,1,6,7),np.float32),
            query_actor_noise_sha256=np.zeros((1,1,32),np.uint8))
        trace['query_selected_commands'][0,0,0,0]=.1
        self.assertEqual(verify_queries(trace,source,[future]),1)
        trace['query_seeds'][0,0]+=1
        with self.assertRaisesRegex(ValueError,'stream identities'):verify_queries(trace,source,[future])
        trace['query_seeds'][0,0]-=1;trace['query_inputs'][0,0,0]=.5
        with self.assertRaisesRegex(ValueError,'query observation'):verify_queries(trace,source,[future])

    def test_replay_compares_arrays_but_not_runtime_duration(self):
        a={'a':np.array([1.]),'receipt_json':np.frombuffer(json.dumps(dict(futures=[100],rows=[{'success':True}],elapsed=1.)).encode(),np.uint8)}
        b=copy.deepcopy(a);r=json.loads(b['receipt_json'].tobytes());r['elapsed']=2.
        b['receipt_json']=np.frombuffer(json.dumps(r).encode(),np.uint8)
        exact_rollout(a,b)
        b['a']=np.array([1.],np.float32)
        with self.assertRaisesRegex(ValueError,'Exact replay'):exact_rollout(a,b)

    def test_source_denominator_and_uniform_logical_mass(self):
        n=32;y=np.zeros((n,18,8),bool);y[0]=True;y[1:,17]=True
        scores={k:np.zeros((n,18)) for k in ('scores_native','scores_foresight','scores_fierce')}
        scores['scores_foresight'][1:,17]=-1
        reps=np.tile(np.r_[np.zeros(17,dtype=int),17],(n,1));reps[0]=0
        early=np.r_[True,np.zeros(31,bool)]
        result=summarize_cohort(ALLOCATIONS['fresh'],y,scores,early,reps,'fresh')
        #31 sources gain17/18; the early success remains a zero-benefit source.
        self.assertAlmostEqual(result['primary']['mean'],31/32*17/18)
        self.assertEqual(len(result['primary']['source_values']),32)
        self.assertEqual(result['primary']['source_values'][0],0)
        self.assertEqual(result['secondary_paired_selectors']['foresight_minus_nominal']['rescues'],31*8)
        with self.assertRaisesRegex(ValueError,'Every allocated source'):
            summarize_cohort(ALLOCATIONS['fresh'][:-1],y[:-1],{k:v[:-1] for k,v in scores.items()},early[:-1],reps[:-1],'fresh')

    def test_protocol_rejects_estimator_and_allocation_drift(self):
        config=json.loads((Path(__file__).resolve().parents[1]/'configs/policy_refinement_pilot_2026-12-01.json').read_text())
        validate_protocol(config)
        config['bootstrap_seed']+=1
        with self.assertRaisesRegex(ValueError,'estimand'):validate_protocol(config)
        config['bootstrap_seed']-=1;config['sources']['fresh'][-1]=69132
        with self.assertRaisesRegex(ValueError,'allocations'):validate_protocol(config)


if __name__=='__main__':unittest.main()
