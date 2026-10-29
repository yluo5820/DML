# Constructive critic: fresh-cohort result

All 128 allocated source episodes are included. Gates and model weights were locked before fresh collection.

| Method | Success | Replacement | Rescued / lost | Gain vs nominal (95% paired interval) |
|---|---:|---:|---:|---:|
| nominal | 61.7% | 0.0% | 0 / 0 | — |
| uniform_random_expected (expected) | 63.3% | 66.7% | 12.3333 / 10.3333 | +1.6 pp [-3.6, +6.8] |
| diffusion_loss | 67.2% | 73.4% | 17 / 10 | +5.5 pp [-2.3, +13.3] |
| bce_ungated | 60.2% | 71.9% | 11 / 13 | -1.6 pp [-9.4, +5.5] |
| bce_gated | 62.5% | 52.3% | 8 / 7 | +0.8 pp [-4.7, +6.2] |
| pairwise_ungated | 60.9% | 73.4% | 11 / 12 | -0.8 pp [-8.6, +6.2] |
| pairwise_gated | 61.7% | 44.5% | 8 / 8 | +0.0 pp [-6.2, +6.2] |
| hindsight_observed | 83.6% | 21.9% | 28 / 0 | — |

Primary comparison: gated pairwise critic versus nominal. Comparisons versus random choice, diffusion loss and matched BCE, plus ranking diagnostics, are in `result.json`.

There are 49 nominal failures, 28 with a successful alternative, and 52 mixed-outcome candidate banks.

Uniform random is the exact expected result under the observed three-candidate bank. Hindsight uses outcome labels and is an opportunity bound, not an executable method.

Intervals describe uncertainty across source episodes for these fixed fits and single realized candidate continuations. Ensemble spread is a heuristic penalty, not calibrated confidence. The experiment tests a constructive prototype on one policy/task/condition; it does not establish algorithmic originality, equal-cost data efficiency or transfer to unseen candidate families.
