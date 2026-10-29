# Exploratory action-utility results

All 256 fresh states and 768 candidate outcomes completed. Frozen hashes, nominal replays, saved outcomes, all paired success intervals, rescues and lost successes passed independent checks.

Primary predictive GRU selection: **62.89% versus 57.03% nominal**, a **+5.86 percentage-point** difference (paired 95% interval **+0.39 to +11.33**). There were **32 rescues and 17 lost successes**. This is an exploratory single-task result, conditional on fixed trained ensembles.

The temporal GRU achieved 62.50%. Predictive minus temporal is +0.39 points, interval −1.56 to +2.34: auxiliary prediction still has no established advantage.

| Score | Ungated success | Gated success | Rescues / lost (ungated) | Concordance |
|---|---:|---:|---:|---:|
| diffusion_loss | 57.81% | 57.42% | 21 / 19 | 0.560 |
| RND | 58.59% | 56.64% | 28 / 24 | 0.560 |
| logpZO | 57.03% | 57.03% | 0 / 0 | 0.500 |
| state_mlp | 57.03% | 57.03% | 0 / 0 | 0.500 |
| action_mlp | 61.72% | 58.59% | 31 / 19 | 0.621 |
| action_gru | 62.50% | 58.98% | 34 / 20 | 0.625 |
| predictive_gru | 62.89% | 59.38% | 32 / 17 | 0.634 |

Uniform random expected success: 55.99%. Realized hindsight best: 78.13%. There are 116 mixed-outcome banks out of 256. State MLP and logpZO tie across actions by construction. Their zero selection gain does not invalidate their use as alarms.

Interpretation: some naturally trained action-conditioned scores can make useful choices, but higher natural prediction performance alone does not guarantee action sensitivity. These seven heterogeneous methods do not establish a general rank reversal. The supervision and dataset differences from the initial report remain. Gating trades fewer interventions for smaller gains; thresholds were calibrated for detection, not decision utility.

No further round is launched: the immediate priority is incorporating these complete results into the presentation. Paired interventional supervision and held-out intervention-family transfer remain future experiments.
