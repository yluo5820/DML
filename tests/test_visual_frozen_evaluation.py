"""Frozen-model integrity, no training dispatch, and conservative compute gate."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from run_visual_frozen_evaluation import command, read, sha, throughput, verify_bundle, write


class FrozenEvaluationTests(unittest.TestCase):
    def fixture(self, root):
        old = read(Path('configs/visual_baselines_local_2026-11-06.json'))
        write(root/'training-protocol.json',old)
        (root/'weights.bin').write_bytes(b'fixed checkpoint')
        write(root/'manifest.json',{'files':{n:sha(root/n) for n in ('training-protocol.json','weights.bin')}})
        cfg=copy.deepcopy(old);cfg['sources']['test']=list(range(67000,67128))
        cfg['engineering_sources']=[66990,66991]
        cfg['frozen_training_protocol_sha256']=sha(root/'training-protocol.json')
        cfg['frozen_bundle_manifest_sha256']=sha(root/'manifest.json')
        return cfg

    def test_frozen_bundle_and_new_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);cfg=self.fixture(p);verify_bundle(p,cfg)
            (p/'weights.bin').write_bytes(b'mutated checkpoint')
            with self.assertRaises(AssertionError):verify_bundle(p,cfg)

    def test_no_method_change_or_cohort_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);cfg=self.fixture(p)
            for change in ('horizon','training','overlap','duplicate'):
                bad=copy.deepcopy(cfg)
                if change=='horizon':bad['horizon']=401
                if change=='training':bad['sources']['train']=[]
                if change=='overlap':bad['sources']['test'][0]=65056
                if change=='duplicate':bad['sources']['test'][1]=67000
                with self.subTest(change=change),self.assertRaises(AssertionError):verify_bundle(p,bad)

    def test_only_inference_and_verification_commands(self):
        a=SimpleNamespace(bundle=Path('/bundle'),source=Path('/source'),checkpoint=Path('/checkpoint'),deadline=123)
        for stage in ('prepare','collect','encode','features','lock','native','prediction','execute','audit','contract'):
            cmd=command(a,stage,Path('/out'),Path('/config'))
            self.assertFalse(any(x in cmd for x in ('heads','predictor','calibrate','train','all')))
            self.assertNotIn('fit_visual_local.py',cmd)

    def test_throughput_normalizes_early_success_and_enforces_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);write(p/'data/protocol.json',{'sources':{'test':[1,2]}})
            write(p/'stage-times.json',{k:2 for k in ('collect','encode','features','lock','prediction')})
            write(p/'outcomes/sources/1/candidate-00.json',{'elapsed_seconds':1.,'terminal_steps':[70]*4})
            cfg={'sources':{'test':list(range(128))},'futures':[100,101,102,103]}
            r=throughput(p,cfg,100000)
            self.assertEqual(r['full_horizon_seconds_per_candidate'],34.)
            self.assertTrue(r['passed']);self.assertFalse(throughput(p,cfg,100)['passed'])
            self.assertEqual(r['sources'],128)


if __name__=='__main__':unittest.main()
