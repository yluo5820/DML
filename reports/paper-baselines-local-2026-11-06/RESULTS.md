# Local baseline implementation diagnostic

All 16 allocated sources; four paired futures per selected executable prefix. Independent audit passed.

| Arm | Success | Difference vs native nominal | Rescues / losses |
|---|---:|---:|---:|
| mulligan_min_q32 | 82.81% | +0.00 pp | 0 / 0 |
| foresight_full_prefix_min_risk | 84.38% | +1.56 pp | 1 / 0 |
| fierce_inspired_full_prefix_min_risk | 82.81% | +0.00 pp | 2 / 2 |
| uniform_one_frozen_random_slot | 81.25% | -1.56 pp | 0 / 1 |
| first_proposal | 81.25% | -1.56 pp | 0 / 1 |

This is a small implementation diagnostic, not a paper-scale reproduction or a superiority claim. The uniform arm is one fixed random proposal per source; no full-bank hindsight is estimated. Native min-Q is also the nominal controller. Input modalities and training supervision differ.

Paired source-bootstrap intervals and all source counts are retained in results.json. Repeated futures are nested within sources. Near-tied score choices, if any, are listed in verification.json; numerical fragility is not hidden.
