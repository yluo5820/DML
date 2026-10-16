"""Checks for metric semantics and branch-bank validation."""

import copy
import unittest

from dml_pilot.metrics import summarize


def bank(state_id, outcomes, scores, episode=None, nominal_index=0):
    return [
        {
            "source_episode_id": episode or state_id,
            "state_id": state_id,
            "candidate_id": f"c{index}",
            "family": "nominal" if index == nominal_index else "perturbation",
            "success": outcome,
            "action_distance": float(index != nominal_index),
            "scores": {"model": score},
            "elapsed_steps": 5,
        }
        for index, (outcome, score) in enumerate(zip(outcomes, scores))
    ]


class DecisionMetricsTest(unittest.TestCase):
    def test_all_success_and_all_failure_banks_remain_in_utility(self):
        rows = (
            bank("all_success", [True, True], [0.2, 0.8])
            + bank("all_failure", [False, False], [0.8, 0.2])
            + bank("mixed", [False, True], [0.2, 0.8])
        )
        result = summarize(rows, bootstrap_repetitions=0)
        self.assertEqual(result["n_states"], 3)
        self.assertEqual(result["informative_state_fraction"], 1 / 3)
        self.assertEqual(result["baselines"]["nominal"], 1 / 3)
        self.assertEqual(result["baselines"]["random"], 0.5)
        self.assertEqual(result["baselines"]["hindsight_best"], 2 / 3)
        model = result["scorers"]["model"]
        self.assertEqual(model["selection_success"], 2 / 3)
        self.assertEqual(model["informative_pair_accuracy"], 1.0)
        self.assertEqual(model["empirical_selection_regret"], 0.0)
        self.assertIsNone(model["difference_vs_nominal_ci95"])

    def test_ties_prefer_nominal_and_give_half_pair_credit(self):
        rows = bank("s", [True, False], [0.5, 0.5], nominal_index=1)
        result = summarize(rows)
        model = result["scorers"]["model"]
        self.assertEqual(model["selection_success"], 0.0)
        self.assertEqual(model["informative_pair_accuracy"], 0.5)
        self.assertIsNone(model["difference_vs_nominal_ci95"])
        self.assertIn("fewer than two", result["bootstrap"]["interval_unavailable_reason"])

    def test_ties_between_non_nominal_candidates_use_candidate_id(self):
        rows = bank("s", [False, True, False], [0.0, 1.0, 1.0])
        self.assertEqual(summarize(list(reversed(rows)))["scorers"]["model"]["selection_success"], 1.0)

    def test_pair_accuracy_gives_states_equal_weight(self):
        # The first state contributes 3 correct pairs, the second 4 wrong pairs.
        rows = bank("a", [True, False, False, False], [1.0, 0.0, 0.0, 0.0])
        rows += bank("b", [True, True, False, False], [0.0, 0.0, 1.0, 1.0])
        result = summarize(rows, bootstrap_repetitions=0)
        self.assertEqual(result["n_informative_pairs"], 7)
        self.assertEqual(result["n_informative_states"], 2)
        self.assertEqual(result["scorers"]["model"]["informative_pair_accuracy"], 0.5)
        self.assertEqual(result["scorers"]["model"]["pooled_informative_pair_accuracy"], 3 / 7)

    def test_bootstrap_resamples_episodes_not_pairs_or_states(self):
        # Many dependent states still comprise just two independent episodes.
        rows = []
        for index in range(20):
            rows += bank(f"good{index}", [False, True], [0.0, 1.0], episode="good")
            rows += bank(f"bad{index}", [True, False], [0.0, 1.0], episode="bad")
        result = summarize(rows, bootstrap_repetitions=1000, seed=7)
        model = result["scorers"]["model"]
        self.assertEqual(result["n_source_episodes"], 2)
        self.assertEqual(model["difference_vs_nominal"], 0.0)
        self.assertEqual(model["difference_vs_nominal_ci95"], [-1.0, 1.0])
        self.assertEqual(result, summarize(list(reversed(rows)), bootstrap_repetitions=1000, seed=7))

    def test_no_informative_pairs_is_unavailable_not_zero_accuracy(self):
        result = summarize(bank("s", [True, True], [1.0, 0.0]))
        self.assertEqual(result["informative_state_fraction"], 0.0)
        self.assertIsNone(result["scorers"]["model"]["informative_pair_accuracy"])
        self.assertIsNone(result["scorers"]["model"]["pooled_informative_pair_accuracy"])

    def test_collection_cost_keeps_overhead_separate(self):
        rows = bank("s", [True, False], [1.0, 0.0])
        rows[0]["collection_transition_cost"] = 8
        result = summarize(rows)
        self.assertEqual(result["cost"], {"elapsed_steps": 10, "collection_transition_cost": 13})

    def test_invalid_banks_are_rejected(self):
        base = bank("s", [True, False], [0.8, 0.2])
        variants = []
        duplicate = copy.deepcopy(base)
        duplicate.append(copy.deepcopy(duplicate[0]))
        variants.append(("duplicate", duplicate))
        no_nominal = copy.deepcopy(base)
        no_nominal[0]["family"] = "policy"
        variants.append(("missing nominal", no_nominal))
        two_nominal = copy.deepcopy(base)
        two_nominal[1]["family"] = "nominal"
        variants.append(("two nominal", two_nominal))
        collision = copy.deepcopy(base)
        collision[1]["source_episode_id"] = "other"
        variants.append(("state collision", collision))
        score_keys = copy.deepcopy(base)
        score_keys[1]["scores"] = {"different": 0.2}
        variants.append(("score keys", score_keys))
        uneven = base + bank("other", [True], [0.5])
        variants.append(("unequal banks", uneven))
        for name, rows in variants:
            with self.subTest(name=name), self.assertRaises(ValueError):
                summarize(rows)

    def test_nonfinite_or_malformed_values_are_rejected(self):
        for invalid_score in (float("nan"), float("inf"), -float("inf"), "0.5", True):
            with self.subTest(score=invalid_score), self.assertRaises(ValueError):
                summarize(bank("s", [True, False], [invalid_score, 0.2]))
        for field, value in (
            ("success", 1), ("action_distance", -1), ("action_distance", float("nan")),
            ("elapsed_steps", 0.5), ("elapsed_steps", -1), ("collection_transition_cost", 1),
        ):
            rows = bank("s", [True, False], [0.8, 0.2])
            rows[0][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                summarize(rows)
        with self.assertRaises(ValueError):
            summarize([])
        with self.assertRaises(ValueError):
            summarize(bank("s", [True], [0.8]), bootstrap_repetitions=-1)


if __name__ == "__main__":
    unittest.main()
