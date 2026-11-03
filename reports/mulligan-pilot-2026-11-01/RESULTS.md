# Frozen Mulligan candidate-bank pilot

All 32 allocated sources included; 0 verified early successes. Futures are nested within source.

Primary: cross-evaluated outcome selector minus native min-Q, K=32.

Difference: +3.91 pp; 95% source interval [0.2, 8.4]. Rescues/lost successes: 24/4.

| Method | Success | Gain versus uniform expected [95% interval] |
|---|---:|---:|
| first_proposal | 83.79% | -1.12 pp [-3.20, +0.76] |
| uniform_expected | 84.91% | +0.00 pp [+0.00, +0.00] |
| q_k1 | 83.79% | -1.12 pp [-3.20, +0.76] |
| q_k2 | 82.62% | -2.29 pp [-4.72, -0.31] |
| q_k4 | 83.40% | -1.51 pp [-3.90, +0.70] |
| q_k8 | 86.52% | +1.61 pp [-2.88, +8.03] |
| q_k16 | 86.13% | +1.22 pp [-3.77, +7.92] |
| q_k32 | 85.35% | +0.44 pp [-4.59, +7.14] |
| cross_evaluated_selector | 89.26% | +4.35 pp [+0.16, +10.83] |
| same_bank_hindsight | 90.82% | +5.91 pp [+1.31, +12.52] |

The outcome selector uses privileged disjoint-future labels. Same-bank hindsight is optimistically selected on evaluation outcomes. Neither is deployable or a known true optimum. This one-decision diagnostic is distinct from full native policy evaluation. Independent delivery audit still required.

Within-state concordance (source mean): 0.49432465540301; Q-member disagreement: 22/32 eligible sources. Pair/tie denominators and half-split repeatability are in results.json.

Separate native whole-episode fidelity: N1=84.38%, N32=81.25%, 32 fresh resets each.

Discounted autonomous continuation reward is reported for eligible sources only. It does not reproduce human-intervention penalties or the full IQL/DIVL training target.
