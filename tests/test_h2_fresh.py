import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_branch_supervision_pilot import fit_model
from run_h2_fresh import allocation, predict


class MatchedBudgetTests(unittest.TestCase):
    def test_stop_reserves_whole_groups_and_charges_shared_prefix_once(self):
        costs = np.full((30, 3), 100)
        one, one_budget = allocation(costs, "one_per_state", 2400, 40, 360, 19)
        paired, paired_budget = allocation(costs, "paired_branches", 2400, 40, 360, 19)
        self.assertEqual(len(one), one_budget["source_count"])
        self.assertEqual(len(paired), paired_budget["source_count"] * 3)
        for choices, budget, width in ((one, one_budget, 1), (paired, paired_budget, 3)):
            for group in budget["groups"]:
                self.assertEqual(group["prefix_transitions"], 40)
            self.assertEqual(budget["transitions_charged"], budget["source_count"] * 40 + len(choices) * 100)
            self.assertLess(budget["unused_transitions"], 40 + width * 360)
        self.assertGreater(one_budget["source_count"], paired_budget["source_count"])

    def test_exported_logits_match_fitted_network(self):
        rng = np.random.default_rng(3)
        data = {"x": rng.normal(size=(8, 3, 126)).astype("float32"),
                "y": rng.integers(0, 2, size=(8, 3)).astype("float32")}
        settings = {"network_hidden": [32, 32], "updates": 2, "batch_size": 4,
                    "learning_rate": .001, "weight_decay": .001}
        pairs = np.array([(i, i % 3) for i in range(8)])
        model, ckpt = fit_model(data, pairs, 101, settings)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "model.npz"
            np.savez_compressed(path, mean=ckpt["mean"], scale=ckpt["scale"],
                **{key: tensor.numpy() for key, tensor in model.state_dict().items()})
            normalized = (data["x"] - ckpt["mean"]) / ckpt["scale"]
            with torch.inference_mode():
                native = model(torch.from_numpy(normalized)).squeeze(-1).numpy()
            np.testing.assert_allclose(predict(path, data["x"], settings), native, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
