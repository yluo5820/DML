import unittest
import numpy as np
import torch
from dml_pilot.paper_baselines.foresight import CausalFailureTransformer
from dml_pilot.paper_baselines.fierce_adaptation import ProgressRiskEvaluator
from dml_pilot.paper_baselines.numpy_visual_heads import export_state,causal_head,fierce_risk

class IndependentHeadTest(unittest.TestCase):
    def test_full_readout_and_shared_adapter_match_independent_equations(self):
        torch.set_num_threads(1);torch.manual_seed(1903);x=torch.randn(2,26,1408);remaining=torch.rand(2,26);valid=torch.ones(2,26,dtype=torch.bool)
        for model in (CausalFailureTransformer(activation='gelu'),ProgressRiskEvaluator()):
            model.eval()
            if isinstance(model,ProgressRiskEvaluator):
                with torch.no_grad():model.shared_adapter[-1].weight.normal_(0,.01)
                with torch.no_grad():actual=model.predicted_risk(x,remaining,valid).numpy()
                independent=fierce_risk(export_state(model.state_dict()),x.numpy(),remaining.numpy())
            else:
                with torch.no_grad():actual=model(x,valid).numpy()
                independent=causal_head(export_state(model.state_dict()),x.numpy())
            np.testing.assert_allclose(actual,independent,atol=5e-5,rtol=2e-5)
if __name__=='__main__':unittest.main()
