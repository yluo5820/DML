# Local baseline implementation diagnostic

All 128 allocated sources; four paired futures per selected executable prefix. Independent audit passed.

| Arm | Success | Difference vs native nominal | Rescues / losses |
|---|---:|---:|---:|
| mulligan_min_q32 | 81.25% | +0.00 pp | 0 / 0 |
| foresight_full_prefix_min_risk | 79.88% | -1.37 pp | 5 / 12 |
| fierce_inspired_full_prefix_min_risk | 80.47% | -0.78 pp | 8 / 12 |
| uniform_one_frozen_random_slot | 81.25% | +0.00 pp | 11 / 11 |
| first_proposal | 80.27% | -0.98 pp | 7 / 12 |

This is a small implementation diagnostic, not a paper-scale reproduction or a superiority claim. The uniform arm is one fixed random proposal per source; no full-bank hindsight is estimated. Native min-Q is also the nominal controller. Input modalities and training supervision differ.

Paired source-bootstrap intervals and all source counts are retained in results.json. Repeated futures are nested within sources. Near-tied score choices, if any, are listed in verification.json; numerical fragility is not hidden.
