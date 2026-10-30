# Paired supervision pilot results

Complete cohort: 64 allocated test episodes, 64 eligible at step 40, 0 early successes; eight paired futures each.

Primary comparison is P (BCE plus action-difference loss) versus B (BCE on identical branch data).

| Method | Success | Difference versus nominal | 95% interval | Rescues / lost futures |
|---|---:|---:|---|---|
| F | 61.72% | +0.59 pp | [-7.81, +9.18] | 75 / 72 |
| N | 60.16% | -0.98 pp | [-9.57, +7.81] | 72 / 77 |
| B | 60.16% | -0.98 pp | [-9.57, +7.81] | 75 / 80 |
| P | 60.16% | -0.98 pp | [-9.57, +7.81] | 75 / 80 |
| nominal | 61.13% | +0.00 pp | [+0.00, +0.00] | 0 / 0 |
| uniform_expected | 58.09% | -3.05 pp | [-7.30, +1.41] | 51.2 / 66.8 |
| always_minus_full | 60.16% | -0.98 pp | [-9.57, +7.81] | 75 / 80 |
| development_constant | 61.13% | +0.00 pp | [+0.00, +0.00] | 0 / 0 |
| realized_hindsight | 83.98% | +22.85 pp | [+17.19, +28.91] | 117 / 0 |
| split_half_simulator | 72.66% | +11.52 pp | [+5.66, +17.97] | 74 / 15 |

Primary P minus B: **+0.00 percentage points**, 95% source-cluster interval **[+0.00, +0.00]**.

F is frozen; N is nominal-label adaptation with common branch-based checkpoint selection. The three adapted arms share architecture and initialization. Uniform outcomes and corresponding rescue/loss counts are expectations. Realized hindsight is optimistic; split-half simulator selection uses disjoint futures.

Source-level details, per-member behavior, action-difference errors and concordance are in results.json and raw_predictions.json. These intervals do not include variation from retraining on a new adaptation cohort.
