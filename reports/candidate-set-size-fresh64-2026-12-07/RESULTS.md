# Fresh64 candidate-size replication: verified results

**Increasing candidate availability did not establish a benefit for the three learned selectors.** The privileged opposite-half selector increased slightly, while uniform selection worsened. The larger opportunity suggested by the old 32-state pilot was not reproduced at the same magnitude. These findings concern a fixed refinement bank and ranking rules, not adaptive optimization.

All 64 fresh sources 69200–69263, eight paired futures per candidate and all 24 balanced expansion orders are included. There were no early successes. Futures and expansion orders are averaged within each source: the statistical sample is **64 sources**, not 512 futures or 1,536 paths. This prespecified secondary uses the same cohort as the relative-head parent experiment; it is not an additional independent experiment. The 40 retrospective training sources and previous 32-state curve are not pooled.

![Fresh64 candidate-size curve](candidate-size-curve.png)

## Success by logical candidate count

| Slots | Nominal | Native | Foresight | FIERCE-inspired | Uniform expected | Privileged opposite-half |
|---|---:|---:|---:|---:|---:|---:|
| 2 | 85.74% | 85.74% | 85.74% | 85.74% | 85.74% | 85.74% |
| 6 | 85.74% | 83.94% | 82.71% | 84.23% | 84.03% | 87.45% |
| 10 | 85.74% | 83.59% | 81.61% | 83.76% | 83.69% | 87.73% |
| 14 | 85.74% | 83.45% | 81.20% | 83.59% | 83.54% | 87.99% |
| 18 | 85.74% | 83.40% | 81.64% | 83.79% | 83.46% | 88.09% |

Nominal and neutral replan were exactly identical executable commands on every source, so K=2 gives one distinct motion. Mean distinct executable counts at K=2/6/10/14/18 were 1.000, 4.945, 8.891, 12.836, 16.781. Deduplication shares simulation only; logical-slot weights remain in uniform selection.

## Full18 minus small6

Paired 95% intervals resample complete sources (10,000 draws, seed 2026120701). All secondary intervals are unadjusted. Positive means more success with 18 slots.

| Selector | Change (pp) | Paired 95% interval (pp) | Sources improved / worsened / tied |
|---|---:|---:|---:|
| Nominal | +0.00 | [+0.00, +0.00] | 0 / 0 / 64 |
| Native critic | -0.54 | [-4.15, +3.08] | 7 / 6 / 51 |
| Foresight reconstruction | -1.07 | [-4.49, +2.10] | 9 / 7 / 48 |
| FIERCE-inspired | -0.44 | [-3.76, +2.29] | 7 / 8 / 49 |
| Uniform expected | -0.57 | [-1.12, -0.08] | 4 / 19 / 41 |
| Privileged opposite-half | +0.63 | [+0.00, +1.71] | 3 / 0 / 61 |

All three learned-selector size contrasts include zero. The privileged increase is only +0.63 pp, with an interval touching zero; it is not a demonstrated reliable gain. Uniform decreases by −0.57 pp [−1.12,−0.08], consistent with adding many less useful alternatives, but this is one unadjusted secondary contrast. It does not establish that every added motion is harmful.

## Relation to the earlier pilot and research question

The old 32-state curve showed a +5.08 pp privileged increase from six to eighteen slots [−0.20,+11.72]; the fresh cohort shows +0.63 pp [0,+1.71]. Neither interval excludes zero. Nominal success also differs (69.14% old versus 85.74% fresh), so an informal cross-cohort contrast is not a matched test of changed task difficulty. Preserve both cohorts rather than selecting the more favorable one.

On the full fresh bank, 24/64 sources have unequal observed candidate-average success; 35 are uniformly successful and five uniformly unsuccessful. There are action effects to explain, but little measured average improvement over a strong nominal policy. The parent relative-improvement head likewise does not establish a utility gain. The next mechanistic question is how to preserve good nominal actions while recognizing useful changes on the subset where choices matter. The current data cannot uniquely attribute the limitation to representation, target, data quantity, continuation recovery or candidate support.

The privileged selector chooses using four futures and evaluates on the other four, then reverses the halves. It uses unavailable outcome labels, is not deployable and is not a true oracle. It neither calibrates detector failure probabilities nor bounds all possible search headroom. The curves vary available fixed candidates; they do not compare adaptive search against equal-cost nonadaptive coverage.

## Verification and reproduction

The unchanged Linux parent auditor passed all 64 states, model/source identities, locks, controller reconstruction, exact replay/order and outcome checks. The local download matches all 3,285 parent raw-file hashes. The independent secondary auditor then enumerated all 24 paths and verified complete IDs, provenance, exact deduplication, held-out selection halves, all source numerators/denominators, bootstrap intervals, rescue/loss counts and K18 reproduction of parent choices/utilities. The rendered figure was visually inspected. No new rollouts, fitting or selection occurred.

[Parent findings](../relative-refinement-2026-12-06/RESULTS.md) · [Complete results and per-source records](results.json) · [Independent secondary verification](verification.json) · [Frozen protocol](protocol.json) · [Preparation and commands](README.md) · [Original32 findings](../candidate-set-size-2026-12-07/RESULTS.md).

Parent audit SHA256: `dbfedac9a5189f6f8b49a11ede3c8a4957bdda3d492207de5d62e1230b6d2f56`. Results SHA256: `f222a8415fc049eb21a76501ec020f03082589b67119359bf5cf7add7fabfc2e`.
