import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from continue_visual_local import training_receipt

class ContinuationGateTests(unittest.TestCase):
    def fixture(self,root):
        folder=root/'fit/predictor';folder.mkdir(parents=True);(folder/'predictor.pt').write_bytes(b'preserved-checkpoint')
        (root/'predictor-supervisor.json').write_text(json.dumps({'status':'completed','exit_code':0,'supervisor_exit_code':0}))
        (folder/'complete.json').write_text(json.dumps({'passed':True,'epochs':2,'selection':'final epoch, validation not used for selection','model_sha256':hashlib.sha256(b'preserved-checkpoint').hexdigest()}))
        (folder/'training.jsonl').write_text('{"epoch":1}\n{"epoch":2}\n');return folder
    def test_completed_receipt_requires_all_epochs_and_exact_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=self.fixture(root);cfg={'prediction_training':{'epochs':2}}
            self.assertTrue(training_receipt(root,cfg)['passed'])
            (folder/'predictor.pt').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'checkpoint changed'):training_receipt(root,cfg)
    def test_does_not_continue_failed_or_partial_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=self.fixture(root);cfg={'prediction_training':{'epochs':2}}
            (folder/'training.jsonl').write_text('{"epoch":1}\n')
            with self.assertRaisesRegex(ValueError,'epoch history'):training_receipt(root,cfg)
            (root/'predictor-supervisor.json').write_text(json.dumps({'status':'failed','exit_code':1,'supervisor_exit_code':1}))
            with self.assertRaisesRegex(RuntimeError,'did not complete'):training_receipt(root,cfg)
if __name__=='__main__':unittest.main()
