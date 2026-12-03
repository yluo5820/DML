# Full candidate-bank mechanism diagnostic

All 128 inspected starting sources; 32 fixed candidates and 16 paired futures per eligible source. This is a post-result diagnostic, not a fresh confirmatory cohort.

| Method | Terminal success | Difference versus native [95% source interval] |
|---|---:|---:|
| mulligan_min_q32 | 80.86% | +0.00 pp [+0.00, +0.00] |
| foresight_full_prefix_min_risk | 80.47% | -0.39 pp [-2.34, +1.27] |
| fierce_inspired_full_prefix_min_risk | 79.39% | -1.46 pp [-3.22, -0.15] |
| uniform_one_frozen_random_slot | 80.57% | -0.29 pp [-1.61, +1.03] |
| first_proposal | 80.18% | -0.68 pp [-2.73, +1.17] |
| uniform_expected | 80.24% | -0.62 pp [-1.60, +0.27] |
| cross_evaluated_selector | 81.74% | +0.88 pp [-0.20, +2.20] |
| same_bank_hindsight | 83.79% | +2.93 pp [+1.51, +4.64] |

The opposite-half selector uses privileged outcomes; same-bank hindsight is optimistic. Neither is a deployable method or a known oracle. Futures remain nested within sources. Full rescues/losses, concordance/tie denominators and repeatability are in results.json.

Foresight is an independent reconstruction and FIERCE-inspired is an adaptation; unequal training/input histories prevent a causal paradigm ranking. All original models, choices and results remain preserved.
