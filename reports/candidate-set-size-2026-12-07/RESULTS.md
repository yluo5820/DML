# Candidate-set size and action-selection utility

**More available refinements increase the observed outcome-informed reference, while the learned selectors show small, mixed changes.** This is an exploratory reuse of the completed refinement banks. It adds no simulator trials, model training or fresh validation, and leaves the original pilot primary unchanged.

![Candidate-set size curve](candidate-size-curve.png)

## What the curve measures

For the same 32 states and eight paired futures, expose each selector to 2, 6, 10, 14 or 18 logical candidate slots. Nominal and neutral replanning remain available throughout. Each four-candidate block adds endpoint and bend refinements with both signs at one axis/radius. Average over all 24 permutations of the four blocks, first within each source and then across the 32 sources. This equals averaging all distinct subsets at each size; no ordering or subset is selected using outcomes or scores.

Every subset balances families and signs. Axes and radii are balanced across the subset average, not necessarily within each small subset. Size therefore means balanced availability from this particular bank, not arbitrary random actions or a pure change in optimizer compute. The 24 orders and eight futures are repeated measurements, not additional independent states.

## Success rates

Percentages are expected over the declared subset distribution. A fractional expected number of successes is possible at intermediate sizes. Nominal is 177/256 = 69.14% at every size.

| Logical candidates | Native critic | Foresight | FIERCE-inspired | Uniform expected | Privileged outcome selector |
|---:|---:|---:|---:|---:|---:|
| 2 | 69.14% | 69.14% | 69.14% | 69.14% | 69.14% |
| 6 | 70.31% | 68.95% | 68.07% | 68.72% | 73.83% |
| 10 | 69.21% | 68.88% | 67.58% | 68.63% | 76.63% |
| 14 | 68.85% | 69.43% | 67.77% | 68.60% | 78.12% |
| 18 | 68.36% | 70.70% | 67.97% | 68.58% | 78.91% |

At size 2 the neutral command is byte-identical to nominal in every recorded state, so all curves coincide. The average numbers of distinct executable chunks at sizes 2/6/10/14/18 are **1.00/4.93/8.86/12.79/16.72**. Rejected constructions and duplicates retain their original logical weight; uniform means uniform over logical slots, not unique commands. No sources or failed refinements were filtered.

## Does expansion from 6 to 18 help?

These are paired changes in percentage points, with 95% source-bootstrap intervals (10,000 draws, seed 2026120701). All comparisons are exploratory and unadjusted for multiplicity. The figure shows point estimates without intervals to match the presentation preference; uncertainty remains part of the interpretation.

| Selector | Change, percentage points | 95% interval | Improved / worsened / tied sources |
|---|---:|---|---|
| Nominal | +0.00 | [+0.00, +0.00] | 0 / 0 / 32 |
| Native critic | -1.95 | [-6.35, +1.17] | 4 / 3 / 25 |
| Foresight reconstruction | +1.76 | [-2.83, +6.74] | 3 / 4 / 25 |
| FIERCE-inspired | -0.10 | [-5.18, +4.10] | 5 / 5 / 22 |
| Uniform expected | -0.14 | [-0.88, +0.62] | 4 / 9 / 19 |
| Opposite-half outcome selector (privileged) | +5.08 | [-0.20, +11.72] | 4 / 2 / 26 |

Every 6-to-18 interval includes zero, including the privileged reference. The rising reference and mostly flat learned curves are descriptive patterns, not proof of a reliable marginal benefit from increasing candidate count. The full-bank privileged-versus-nominal comparison remains the original pilot finding; it is not replaced by this new contrast.

## Interpretation for the project

The outcome-informed reference rises from 73.83% at six slots to 78.91% at eighteen. Native selection changes from 70.31% to 68.36%, Foresight from 68.95% to 70.70%, and FIERCE-inspired from 68.07% to 67.97%. Uniform expected success stays near 68.6–68.7%. Thus the observed opportunity depends on finding particular refinements rather than a general improvement in the average candidate, and the learned selectors do not consistently exploit the expanded availability.

This supports keeping candidate construction and evaluator usefulness as separate experimental questions. It does not prove score exploitation, that smaller banks are better, or that a specific representation/training target causes the pattern. It also does not establish adaptive-search advantage, global optimality, computational savings, or GTDynamics superiority over another generator. No new relative or absolute head appears here: those heads used these states for training and require the separate fresh evaluation.

The privileged reference maximizes success count on futures 100–103 and evaluates on 104–107, then reverses the halves. Evaluation labels never choose their own candidate. Four selection labels are noisy: the reference is neither a deployable selector nor a true oracle or upper bound. Bootstrap intervals resample complete source records after averaging paths and futures; inference remains conditional on this task, motion bank and recorded future panel.

## Reproduction and verification

All 32 original fresh source IDs (69100–69131) and their eight futures remain included; the eight development sources are excluded. There were no early successes in the actual cohort; the computational rule retains them with utility one when present. The analysis authenticates 160 consumed raw files against the passed full parent audit, checks exact executable-command equivalence and duplicate outcomes/scores, and reproduces all six full-bank utility vectors and the original learned choices.

An independent implementation enumerates all 24 paths and reconstructs selection, cross-evaluation, source totals, intervals, contrasts and rescue/loss counts from raw data. It does not call the producer for statistical computation. **47 focused/regression tests pass**, and three actual-result corruptions (mean, uniform denominator, subset) are rejected. See [verification](verification.json), [negative controls](negative-controls.json) and [validation](validation.json). The PNG was visually inspected; SVG and PDF export the same figure.

[Frozen protocol](protocol.json) · [Complete results and per-source traces](results.json) · [PNG](candidate-size-curve.png) · [SVG](candidate-size-curve.svg) · [PDF](candidate-size-curve.pdf)

The subset rules were recorded before calculating these curves and before examining any fresh-64 outcomes. Prior pilot findings were already known, so this is not retrospective preregistration. Apply the same rules to the fresh cohort later as a separate secondary analysis; do not change its frozen primary or tune subset rules based on these curves.
