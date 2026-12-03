# Fresh paired geometry evaluation

Complete allocation: 128 sources, 128 eligible, 0 early successes. Five corrections × eight paired futures per eligible source.

Frozen development-selected updates: {'absolute': 250, 'object_centered': 100}. Both retain all three members and use the same selection rule; no new fitting or test selection.

| Method | Success | Difference vs nominal | 95% source interval | Rescued / lost futures |
|---|---:|---:|---|---:|
| absolute | 61.43% | +2.83 pp | [-3.22, +9.08] | 162.00 / 133.00 |
| object_centered | 67.19% | +8.59 pp | [+2.73, +14.36] | 189.00 / 101.00 |
| nominal | 58.59% | +0.00 pp | [+0.00, +0.00] | 0.00 / 0.00 |
| uniform_expected | 55.78% | -2.81 pp | [-5.53, -0.02] | 96.40 / 125.20 |
| always_minus_full | 59.57% | +0.98 pp | [-5.67, +7.71] | 182.00 / 172.00 |
| development_constant | 58.59% | +0.00 pp | [+0.00, +0.00] | 0.00 / 0.00 |
| same_bank_hindsight | 78.61% | +20.02 pp | [+15.62, +24.61] | 217.00 / 12.00 |
| per_future_hindsight | 83.50% | +24.90 pp | [+20.31, +29.59] | 255.00 / 0.00 |
| split_half_simulator | 70.00% | +11.40 pp | [+6.87, +16.21] | 153.97 / 37.20 |

**Primary object-centered minus absolute: +5.76 pp [+1.27, +10.25].** Rescues: 113; lost successes: 54.

Uniform and split-half counts are expectations. Split-half averages every balanced 4/4 partition with actions evaluated only on the opposite half. Same-bank hindsight chooses a single action using the same eight futures; per-future hindsight can choose separately after each outcome. Both are optimistic controls.

Action-effect errors, concordance/tie denominators and all three members are in results.json. Intervals treat sources, not the 1,024 nested futures, as independent units.

One task, policy, decision step and correction family; no continuous-search or task-generalization claim.
Rule developed after viewing reused development data, frozen before this fresh cohort.
Same training budget and selection criterion; selected updates differ between arms.
Empirical action values use eight futures and are noisy; ranking metrics condition on unequal empirical means.
Split-half simulator uses privileged branch outcomes; hindsight controls are optimistic, not deployed methods.
Secondary intervals are not multiplicity-adjusted; the primary comparison is fixed.
