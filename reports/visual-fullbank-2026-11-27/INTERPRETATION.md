# Full candidate-bank findings — verified December 1, 2026

All 128 states are complete. Both cluster and local full audits passed, and independent recomputation reproduced every arm, paired interval, rescue/loss count, concordance and split-repeatability diagnostic. The local results and raw predictions match the cluster outputs byte-for-byte.

**The tested intervention offers limited average selection benefit, with action-sensitive cases concentrated in 27/128 states. This does not yet isolate a single mechanism behind the small learned-method differences.**

At step 60 of the same frozen Square-Narrow controller, each state supplies 32 original actor-generated six-command candidates. Execute each candidate, then resume the same native N32 controller to first success or step 400. Sixteen paired continuation streams per candidate give 65,536 continuations. Every scorer faces the same bank and subsequent controller; only the selected candidate differs. All 128 states were eligible, with zero early-success exclusions.

This expands the earlier four-future selected-candidate evaluation on the same previously inspected sources. It is a post-result mechanism diagnostic, not a fresh confirmation or a causal comparison of paper paradigms. All 2,288 overlapping continuations reproduce exactly and are not pooled as new independent evidence.

| Selection rule | Success | Difference vs native, pp [95% source interval] | Rescues / losses vs native | Improved / worsened / tied states |
|---|---:|---:|---:|---:|
| Native Mulligan min-Q32 | 80.86% | +0.00 [+0.00, +0.00] | 0 / 0 | 0 / 0 / 128 |
| Foresight reconstruction | 80.47% | -0.39 [-2.34, +1.27] | 35 / 43 | 6 / 6 / 116 |
| FIERCE-inspired adaptation | 79.39% | -1.46 [-3.22, -0.15] | 27 / 57 | 4 / 10 / 114 |
| One frozen random candidate | 80.57% | -0.29 [-1.61, +1.03] | 38 / 44 | 8 / 8 / 112 |
| First proposal | 80.18% | -0.68 [-2.73, +1.17] | 38 / 52 | 6 / 10 / 112 |
| Uniform expected over all 32 | 80.24% | -0.62 [-1.60, +0.27] | Expected mixture; not a realized choice | 10 / 16 / 102 |
| Privileged opposite-half selector | 81.74% | +0.88 [-0.20, +2.20] | 42 / 24 | 8 / 7 / 113 |
| Optimistic same-bank hindsight | 83.79% | +2.93 [+1.51, +4.64] | 71 / 11 | 21 / 0 / 107 |

Rescues and losses count paired continuation outcomes out of 2,048 source–future positions for each realized selector, not 2,048 independent sources. Uniform expected averages all 32 choices, retaining candidate multiplicity. Its expected net effect is reported without pretending it is one realized policy. The native rule takes the minimum across critic members for each candidate, then chooses the candidate with the highest such value.

The primary comparison is the privileged opposite-half selector minus native: **+0.88 pp [−0.20, +2.20]**, comprising 42 rescues and 24 losses; 8 states improve, 7 worsen and 113 tie. This selector chooses using eight futures and is evaluated on the other eight, then reverses the halves. It is neither deployable nor a true oracle. The interval does not establish an improvement over native and lies below the predeclared 5 pp practical scale for this particular finite-label procedure. It does not bound an unknown true oracle.

The same selector exceeds uniform expected by **+1.50 pp [+0.38, +2.78]**. Relative to Foresight it gains **+1.27 pp [−0.24, +3.27]**, and relative to FIERCE-inspired **+2.34 pp [+0.83, +4.30]**. These are secondary comparisons on an inspected cohort. The FIERCE-inspired adaptation underperforms native here; this is not a finding about the published FIERCE system because the reconstruction, inputs and training histories are not matched.

Of the 128 states, **89 succeed for every candidate/future and 12 fail for every candidate/future**. The remaining **27 have unequal candidate-average outcomes** and paired candidate outcome differences. Thus 101/128 (78.9%) have no observed leverage for this one candidate replacement within this sampled bank. These are observed finite-bank outcomes, not proof of zero true action effects.

| Conditional ordering diagnostic | Source-average concordance [95% interval] | Informative states | Unequal-outcome pairs | Outcome ties | Score ties among unequal pairs |
|---|---:|---:|---:|---:|---:|
| Native critic | 55.23% [47.82, 62.53] | 27 | 7641 | 55847 | 0 |
| Foresight reconstruction | 54.74% [47.41, 61.85] | 27 | 7641 | 55847 | 5 |
| FIERCE-inspired adaptation | 46.91% [39.69, 54.48] | 27 | 7641 | 55847 | 9 |
| Outcome half A ranks half B | 64.33% [58.17, 70.68] | 23 | 6169 | 57319 | 1548 |
| Outcome half B ranks half A | 62.10% [56.99, 67.44] | 25 | 6686 | 56802 | 2065 |

Concordance compares candidate pairs within a state, excludes pairs tied in measured outcome, and gives half credit to score ties. The means average informative states equally; 496 candidate pairs per state are dependent, not separate samples. Outcome-half ordering is partly repeatable, while none of the three learned concordance intervals excludes 50%. Repeatability therefore suggests some usable action signal in the variable states, without showing that the current scores reliably capture it.

All main intervals resample the 128 sources (10,000 draws, frozen seed 2026112201), keeping their sixteen futures nested. Conditional concordance intervals resample only informative sources with the frozen seed+1. All uncertainty is conditional on the frozen models, candidates, task and observed continuation bank. Secondary intervals are not multiplicity-adjusted.

The optimistic same-bank selector reaches 83.79%, a **+2.93 pp** empirical gap over native, but selects and evaluates using the same outcomes. It can overstate the benefit of choosing by true expected utility and is not a rigorous upper bound on it. Higher Q or risk-score separation alone remains insufficient evidence of execution benefit.

The mechanism program now has evidence for two coexisting issues: most sampled states show no observed candidate-choice effect, and action ordering on the remaining states is only weakly reflected in the learned scores. The records cannot yet separate candidate coverage, intervention timing, recovery by the continuation controller, finite-label noise and scorer information. The appropriate next design would vary intervention timing or candidate construction while keeping scorer comparisons paired; no new experiment has been launched.

Execution: the second half ran December 1, 05:42:27–08:29:40 Eastern (2h47m13s). Together the two successful jobs used 19,988 GPU-seconds (5h33m08s); including the prior failed gates, cumulative usage is 20,407 seconds (5h40m07s), below the authorized cap. No scientific settings, models or checks changed.

Local verification checked 65,536 continuations and 10,600,351 trace steps, exact old-future agreement, both full reverse-order banks, all source/model/archive hashes and pre-action locks. The independent NumPy critic error was 5.56e-7 at most, within the original tolerance. All 137 internal links resolve within the local run.

Artifacts: [all-arm results](verified/RESULTS.md), [full statistics](verified/results.json), [raw outcomes and predictions](verified/raw_predictions.json), [scientific verification](verified/verification.json), [execution verification](verified/shard-verification.json), [independent secondary verification](secondary-verification.json), [queue and Slurm receipt](status-20261201102730.json).
