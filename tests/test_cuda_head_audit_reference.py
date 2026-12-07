"""Independent Torch comparison of the backend-specific audit activation."""
import numpy as np
import pytest
import torch

from audit_policy_refinement_cuda import install_cuda_transformer_reference
from audit_policy_refinement_pilot import near
from dml_pilot.paper_baselines import numpy_visual_heads as independent
from dml_pilot.paper_baselines.foresight import CausalFailureTransformer
from dml_pilot.paper_baselines.fierce_adaptation import ProgressRiskEvaluator


@pytest.mark.parametrize('fierce', [False, True])
def test_numpy_cuda_reference_matches_explicit_torch_tanh_ffn(fierce):
    torch.set_num_threads(1)
    torch.manual_seed(20261206)
    model = ProgressRiskEvaluator() if fierce else CausalFailureTransformer(activation='gelu')
    model.eval()
    # Explicit callable disables the optimized path. The independent Torch
    # implementation is used here to test the intended CUDA activation formula.
    for layer in model.modules():
        if isinstance(layer, torch.nn.TransformerEncoderLayer):
            layer.activation = lambda x: torch.nn.functional.gelu(x, approximate='tanh')
            layer.activation_relu_or_gelu = 0
    x = torch.randn(2, 26, 1408)
    remaining = torch.linspace(.9, .8, 26).repeat(2, 1)
    valid = torch.ones((2, 26), dtype=torch.bool)
    with torch.inference_mode():
        expected = (model.predicted_risk(x, remaining, valid) if fierce else model(x, valid)).numpy()
    state = independent.export_state(model.state_dict())
    original_gelu = independent.gelu
    original = install_cuda_transformer_reference(independent)
    try:
        assert independent.gelu is original_gelu  # adapter must remain erf
        def calculate(features):
            return (independent.fierce_risk(state, features, remaining.numpy()) if fierce
                    else independent.causal_head(state, features))
        actual = calculate(x.numpy())
        near(actual, expected, 'Explicit Torch tanh FFN equivalence')
        changed = x.numpy().copy()
        changed[:, 20:] += 10
        np.testing.assert_array_equal(calculate(changed)[:, :20], actual[:, :20])
        corrupt = expected.copy()
        corrupt[0, -1] += .001
        with pytest.raises(ValueError, match='Corruption'):
            near(corrupt, actual, 'Corruption must still fail original tolerance')
    finally:
        independent.causal_head = original
