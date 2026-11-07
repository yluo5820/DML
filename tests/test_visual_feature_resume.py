import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import torch
import fit_visual_local as fit
from resume_visual_local_completion import verify_stopped
from dml_pilot.paper_baselines.feature_resume import completed_prefix,validate_feature,sha


class FeatureResumeTest(unittest.TestCase):
    def arrays(self):
        observed=np.ones((21,256,1408),np.float32)
        progress=np.linspace(0,1,21,dtype=np.float32)
        value=dict(predicted=np.ones((32,26,1408),np.float32),observed=observed.mean(1),remaining=(400-np.arange(41,67,dtype=np.float32))/400,progress=progress,slots=np.arange(32),nominal=np.array(3))
        return observed,progress,value

    def test_only_logged_allocated_prefix_is_reusable(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'log';p.write_text('warning\n'+json.dumps({'stage':'readout_features','source':5,'completed':1})+'\n')
            self.assertEqual(completed_prefix(p,[5,6]),[5])
            with self.assertRaises(ValueError):completed_prefix(p,[6,5])
            p.write_text(json.dumps({'stage':'readout_features','source':5,'completed':2})+'\n')
            with self.assertRaises(ValueError):completed_prefix(p,[5,6])

    def test_corrupt_alignment_or_shared_history_is_rejected(self):
        observed,progress,value=self.arrays()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x.npz';np.savez_compressed(p,**value)
            self.assertEqual(validate_feature(p,observed=observed,progress=progress,slots=list(range(32)),nominal=3),sha(p))
            value['predicted'][1,0,0]+=1;np.savez_compressed(p,**value)
            with self.assertRaises(AssertionError):validate_feature(p,observed=observed,progress=progress,slots=list(range(32)),nominal=3)
            value['predicted'][1,0,0]-=1;value['slots'][0]=31;np.savez_compressed(p,**value)
            with self.assertRaises(AssertionError):validate_feature(p,observed=observed,progress=progress,slots=list(range(32)),nominal=3)

    def test_terminal_file_cannot_mask_a_live_process(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'postfit-features-supervisor.json').write_text(json.dumps({'status':'budget_exhausted','stop_reason':'wall_time_limit','end_utc':'now','supervisor_pid':os.getpid(),'child_pid':os.getpid()}));(p/'continuation_workflow.json').write_text(json.dumps({'state':'failed'}))
            with self.assertRaisesRegex(ValueError,'still live'):verify_stopped(p)

    def test_feature_stage_copies_verified_bytes_without_recomputation(self):
        observed,progress,value=self.arrays()
        class Model:
            def to(self,*args):return self
            def load_state_dict(self,*args,**kwargs):pass
            def eval(self):return self
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);out=root/'fit';(out/'predictor').mkdir(parents=True);data=root/'data';source=data/'sources/5';source.mkdir(parents=True);config=root/'config';config.write_text('{}')
            model=out/'predictor/predictor.pt';torch.save({'model':{}},model);(out/'predictor/complete.json').write_text(json.dumps({'model_sha256':sha(model)}))
            np.savez_compressed(source/'prefix.npz',commands=np.zeros((60,7),np.float32),progress=progress)
            np.savez_compressed(source/'bank.npz',commands=np.zeros((1,32,6,7),np.float32),choices=np.array([3]))
            old=root/'preserved.npz';np.savez_compressed(old,**value);before=old.read_bytes();receipt=root/'reuse.json';receipt.write_text(json.dumps({'protocol_sha256':sha(config),'predictor_sha256':sha(model),'files':[{'source':5,'path':str(old),'sha256':sha(old),'prefix_sha256':sha(source/'prefix.npz'),'bank_sha256':sha(source/'bank.npz')}]}))
            a=SimpleNamespace(output=out,data=data,config=config,reuse_features=receipt,source=root,device='cpu')
            with patch.object(fit,'build_predictor',return_value=Model()),patch.object(fit,'source_rows',return_value=[{'source':5,'role':'test','eligible':True}]),patch.object(fit,'cache',return_value={'encoded':observed,'steps':np.arange(40,61)}),patch.object(fit,'past_risk_features',side_effect=AssertionError('must not recompute')),patch.object(fit,'status'):
                fit.features(a)
            self.assertEqual(old.read_bytes(),before);self.assertEqual((out/'features/5.npz').read_bytes(),before)
            self.assertEqual(json.loads((out/'features/manifest.json').read_text())['sources'][0]['sha256'],sha(old))

if __name__=='__main__':unittest.main()
