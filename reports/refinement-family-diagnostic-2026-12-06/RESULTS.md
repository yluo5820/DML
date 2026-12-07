# Within-family ranking and between-family selection

Verified exploratory analysis of the completed refinement pilot, December 6, 2026. Prior pilot outcomes were already known. No new rollouts, scores, model fitting, or changes to the original primary comparison.

**The largest observed selection loss is within the endpoint-shift bank. Choosing better between two score-selected family winners recovers less.** This motivates testing the action ranking itself; it does not establish why the ranking is weak or prove that a deployable gate cannot help.

## What is held fixed

All 32 fresh states, 18 logical slots and eight paired futures per state are retained. Nominal and neutral replan remain available in each family. For each scorer, keep its highest-ranked endpoint-family candidate and highest-ranked bend-family candidate. Choosing the best-scored of these two exactly reproduces its original union choice. The outcome gate instead chooses between those same two using four futures, evaluates on the other four, then swaps halves. The within-family reference applies the same split procedure to all candidates in one family. Every outcome-informed choice is privileged and unavailable at deployment.

## Fresh-cohort success

Nominal: **177/256 = 69.14%**. The 256 positions are eight futures nested within 32 source states.

| Selector | Original learned union | Outcome gate over its two winners | Optimistic choice over its two winners | Outcome choice over all 18 |
|---|---:|---:|---:|---:|
| Native critic | 175/256 (68.36%) | 185/256 (72.27%) | 189/256 (73.83%) | 202/256 (78.91%) |
| Foresight reconstruction | 181/256 (70.70%) | 187/256 (73.05%) | 191/256 (74.61%) | 202/256 (78.91%) |
| FIERCE-inspired | 174/256 (67.97%) | 181/256 (70.70%) | 185/256 (72.27%) | 202/256 (78.91%) |

The optimistic column selects and evaluates using the same eight labels; it is deliberately biased upward. The other outcome references select and evaluate on disjoint halves. Neither is a true oracle or a guarantee of achievable utility.

## Where the observed gains arise

Each cell is a paired percentage-point difference with its 95% source-bootstrap interval. All new comparisons are exploratory and unadjusted for multiplicity.

| Selector | Better choice between its two winners | Better choice within endpoint family | Better choice within bend family |
|---|---:|---:|---:|
| Native critic | +3.91 [-1.95, +11.72] | +13.28 [+4.30, +24.22] | -1.95 [-4.30, +0.00] |
| Foresight reconstruction | +2.34 [-0.39, +6.25] | +12.11 [+1.16, +24.61] | +1.17 [-3.52, +7.42] |
| FIERCE-inspired | +2.73 [-1.56, +8.99] | +11.33 [+2.34, +22.66] | +3.91 [-1.56, +10.94] |

Endpoint learned success is 65.23% native, 66.41% Foresight and 67.19% FIERCE-inspired; the shared endpoint outcome reference reaches 78.52%. Bend learned success is 73.83%, 70.70% and 67.97%, respectively; its outcome reference reaches 71.88%. A noisy four-label selector can underperform a learned selector, as it does for native bends; this negative comparison remains included.

For the family gate, native rescues/losses are 16/6 (3 improved, 2 worsened, 27 tied sources); Foresight 7/1 (3/1/28); FIERCE-inspired 10/3 (2/1/29). The two family winners have unequal observed success counts on 6, 9 and 9 sources respectively. Native has two identical-executable shortlists; the other scorers have none. Every source remains included, including the uninformative banks.

## Implication

Changing only how we compare the two family winners leaves the remaining endpoint alternatives inaccessible. The present data therefore favor investigating within-family action ranking before spending more computation maximizing the same score. They also preserve a possible family interaction: native bends perform better than the native union. That secondary observation needs fresh replication, not promotion to a winning primary on these same states.

This is a localization of observed performance loss, not an additive causal decomposition. Information, supervision, candidate support and target mismatch remain alternatives. The native critic has a discounted/backed-up training target; disagreement with terminal success is not automatically a bug. Four-label selection noise affects all privileged comparisons. The original Foresight-minus-uniform primary remains +2.13 pp [−1.82, +6.73], inconclusive.

## Development and verification

All eight development states remain separate. Nominal, the learned union and every two-winner gate achieve 100%. Native endpoint-only selection is 87.5%; its outcome reference is 100%. These development outcomes are not pooled with the fresh cohort.

The independent auditor reconstructs scalar candidate choices, disjoint selection/evaluation halves, every executed binary outcome, all method rates, paired rescues/losses, source counts and source-bootstrap intervals. It authenticates 200 consumed raw files against the passed parent audit and exactly reproduces all original family/union choices and split references. All **1,099 checks** passed. **22 focused/regression tests** passed, and three deliberately corrupted reports were rejected.

An initial verification pass emitted spurious floating-BLAS warnings despite matching finite results. The final verifier keeps success counts and bootstrap multiplicities in integer arithmetic until the last division; it passes without those warnings or changed criteria. Both receipts remain in the ignored run directory.

[Protocol](protocol.json) · [All source records and contrasts](results.json) · [Independent verification](verification.json) · [Negative controls](negative-control-verification.json) · [Reproduction instructions](README.md) · [Next experiment specification](NEXT_EXPERIMENT.md)
