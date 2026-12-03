"""Protection against label/input mixups in the local fitting driver."""
import sys
import unittest
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from fit_visual_local import predictor_lr,head_loss,decision_logits
from dml_pilot.paper_baselines.fierce_adaptation import ProgressRiskEvaluator
from dml_pilot.paper_baselines.foresight import CausalFailureTransformer

class FitContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def data(self):
        return {'predicted':torch.randn(2,26,1408),'observed':torch.randn(2,21,1408),
                'remaining':torch.full((2,26),.8),'progress':torch.rand(2,21),'success':torch.tensor([0.,1.]),
                'valid':torch.ones(2,26,dtype=torch.bool),'observed_valid':torch.ones(2,21,dtype=torch.bool)}
    def test_risk_and_progress_train_on_different_length_histories(self):
        model=ProgressRiskEvaluator();data=self.data();loss=head_loss(model,'fierce_inspired',data);loss.backward()
        self.assertTrue(torch.isfinite(loss));self.assertGreater(float(model.shared_adapter[-1].weight.grad.abs().sum()),0.)
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.progress.parameters() if p.grad is not None),0.)
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.risk.parameters() if p.grad is not None),0.)
    def test_decision_scores_do_not_read_labels_or_actual_progress(self):
        data=self.data()
        for name,model in [('foresight',CausalFailureTransformer(activation='gelu')),('fierce_inspired',ProgressRiskEvaluator())]:
            model.eval();expected=decision_logits(model,name,data)
            altered=dict(data);altered['success']=torch.full((2,),float('nan'));altered['progress']=torch.full((2,21),float('nan'));altered['observed']=torch.full((2,21,1408),float('nan'))
            np.testing.assert_array_equal(expected,decision_logits(model,name,altered))
    def test_fixed_schedule_boundaries(self):
        settings={'epochs':200,'warmup_epochs':10,'start_lr':2.5e-5,'peak_lr':2e-4}
        self.assertEqual(predictor_lr(0,settings),2.5e-5);self.assertAlmostEqual(predictor_lr(9,settings),2e-4)
        self.assertEqual(predictor_lr(199,settings),0.)
        self.assertTrue(all(0<=predictor_lr(i,settings)<=2e-4 for i in range(200)))
if __name__=='__main__':unittest.main()
