# Continuous-correction pilot: verified findings and interpretation

**The frozen geometry score supports useful corrections in this setting, but this pilot does not establish that adaptive CEM improves on the five-point selector or equal-budget uniform coverage.** The primary CEM-minus-Grid-5 estimate is +2.34 percentage points, with a paired 95% interval of [−1.17, +6.64]. These results neither establish equivalence nor support an adaptive-search advantage.

ICE job 6760425 completed successfully at **16:50:23 Eastern on November 1, 2026**, after **22 minutes 14 seconds**, using 32 CPUs and no GPU. Local independent validation passed. All **64 fresh sources 30000–30063** were included and eligible; there were no early-success exclusions. The run executed 1,344 main continuations in 168 distinct source/action banks, plus 12 engineering/order-check continuations. Identical selected commands shared outcomes across methods; no source or method record was removed.

## What changed, and what stayed fixed

The same frozen object-centered score (update 100, all three members) evaluated a scalar correction to one eight-command chunk at step 40 of the Panda Can task. The correction changes only world-x position, follows the same temporal envelope, and stays within the previously specified ±1 cm amplitude. The same diffusion policy then continues to the original deadline. This is continuous optimization of **one correction parameter**, not optimization of the complete action chunk.

Grid-5 chooses among the original five amplitudes. Uniform-37 evaluates 37 evenly spaced amplitudes. CEM-37 uses the five anchors and 32 adaptive proposals. Every method choice was locked before simulation outcomes were collected. No model was retrained or selected, and no simulator feedback guided search. Eight paired future streams were used per selected distinct action.

## Execution outcomes

| Method | Success, 95% source interval | Gain versus nominal, paired 95% interval | Rescued / lost futures versus nominal | Score slots per source |
|---|---|---|---:|---:|
| Nominal policy | 56.05% [46.88, 65.04] | Reference | 0 / 0 | 1 |
| Grid-5 | 67.97% [59.38, 76.17] | +11.91 pp [3.32, 20.70] | 116 / 55 | 5 |
| Uniform-37 | 70.12% [62.11, 77.73] | +14.06 pp [6.84, 21.88] | 121 / 49 | 37 |
| CEM-37 | 70.31% [62.30, 77.93] | +14.26 pp [6.64, 22.27] | 123 / 50 | 37 |

| Prespecified comparison | Gain, paired 95% interval | Rescued / lost futures | Improved / worsened / tied sources |
|---|---|---:|---:|
| **CEM − Grid-5 (primary)** | **+2.34 pp [−1.17, +6.64]** | **32 / 20** | **9 / 6 / 49** |
| CEM − Uniform-37 | +0.20 pp [−1.95, +2.15] | 15 / 14 | 8 / 5 / 51 |
| CEM − Nominal | +14.26 pp [6.64, 22.27] | 123 / 50 | 34 / 15 / 15 |

The unit of uncertainty is **64 independent source episodes**, with eight futures nested within each source—not 512 independent samples. Rescues/losses count matched source–future outcomes. Intervals use the frozen 10,000-draw paired source bootstrap and condition on the fitted ensemble and the prespecified optimizer random stream. Secondary intervals are unadjusted. The baseline rate differs from the earlier geometry experiment because this is a new cohort; the cohorts are not pooled.

## What the search actually did

| Diagnostic over 64 sources | Grid-5 | Uniform-37 | CEM-37 |
|---|---:|---:|---:|
| Changed executable action versus Grid-5 | 0 | 22 | 25 |
| Selected amplitude outside the original five values | 0 | 22 | 25 |
| Selected a correction boundary | 44 | 39 | 39 |
| Members prefer different actions in the queried set | 29 | 32 | 32 |
| Total score slots | 320 | 2,368 | 2,368 |
| Mean logit gain versus Grid-5 | 0 | 0.003389 | 0.003459 |
| Mean sigmoid-score gain versus Grid-5 | 0 pp | 0.0558 pp | 0.0571 pp |
| Mean measured success gain versus Grid-5 | 0 pp | 2.15 pp | 2.34 pp |
| Mean gap to the 1,001-point score sweep, logits | 0.003528 | 0.000140 | 0.000070 |
| Maximum gap to that sweep, logits | 0.048055 | 0.001302 | 0.000914 |

Nominal used 64 score slots. There were no duplicate slots within any method's queried set, so within-method unique action evaluations equal the slot counts. Across-method reuse and the later dense diagnostic do not change the declared method budgets. The dense diagnostic used 64,064 additional score queries **after choices were locked**; it never selected an executed action.

The sigmoid-score differences are model outputs, not independently calibrated causal probabilities. Their squared errors against the eight-future measured differences are 0.018225 for Uniform-37 and 0.026275 for CEM-37. These are descriptive, noisy selected-action effect errors, not independent evidence of one training method's superiority. Grid-5's self-relative error is zero by construction. Mean standard deviation across member logits at the chosen action is 0.27545 for Grid-5, 0.27797 for Uniform-37 and 0.27815 for CEM-37; it is not a calibrated uncertainty estimate.

Disagreement means members pick different winners **within the common method query set**. We did not execute separate member-selected actions or run independent member optimizers. Therefore these counts do not establish which member is correct or that an uncertainty gate would improve execution.

## Implications for the mechanism program

1. **Useful correction is supported in this restricted setting.** All three score-based selectors outperform the nominal policy on their paired comparisons. Losses remain substantial: CEM rescues 123 futures but loses 50 nominal successes. This is not a safety guarantee or a result about repeated interventions.
2. **Continuous queries are functioning and sometimes change decisions.** CEM changes 25/64 selected commands. It optimizes the learned scalar score close to the dense diagnostic's maximum. That confirms the intended mechanism is being exercised; it is not evidence of a true action-value optimum.
3. **Extra search has not established extra execution benefit.** The primary interval includes zero, and the equal-budget CEM-versus-uniform difference is only +0.20 points with an interval spanning harm and benefit. We should not attribute the gain over nominal to adaptivity. CEM's slightly smaller score gap is also insufficient for that claim.
4. **The five-point selector already captures much of this score's preference.** The extra mean score gain is small, and both denser methods still choose a boundary in 39/64 sources. This suggests limited additional room *under this learned score and correction family*; it does not measure all physically available improvements or justify widening the bounds after seeing these outcomes.
5. **This does not settle the novelty question.** Critic-guided search remains established prior work. The result provides a diagnostic endpoint for the current mechanism sequence, not a new optimizer contribution. Before scaling or adding a method, resolve the specific gap relative to the closest papers, as recorded in `RESEARCH_PROGRESS.md`. No follow-up experiment was launched.

## Verification and preserved artifacts

The independent audit checked the complete allocation, all selected outcome banks and exact-action deduplication, pre-action locks, frozen model/input identities, the source archive against revision `9213c36b745b1ff516897526803fa6ec40a7774e`, command/replay/order checks, every search and sweep encoding, NumPy-head reproduction, CEM random draws and elite updates, and paired intervals/rescues/losses. It covered **69,184 search/sweep query records**; maximum independent member-logit discrepancy was **1.952e−6**, within the predeclared tolerance. A separate raw-record calculation reproduced the choice, disagreement, score-cost and effect-error diagnostics.

The original model-bundle manifest remains `2bda16343348deca3e5be3b156541ef73a49f410231a2a8653062a3316151049`. The downloaded run, archived source and all source traces are preserved in `runs/continuous-geometry-2026-11-01-cluster`. The cluster output and frozen checkout were not changed.

- [Original numerical report](RESULTS.md), [comparison figure](comparison.png), [machine-readable results](results.json), [raw predictions and outcomes](raw_predictions.json).
- [Independent audit](independent-verification.json), [independent diagnostics](diagnostic-verification.json), [cluster artifact verification](verification.json).
- [Scheduler accounting](slurm-final.txt), [frozen protocol and completion receipts](completion-receipts/), [launch](launch.json), [continuation](continuation.json).

Only final method choices were simulated. The pilot does not establish success versus intermediate search budget, superiority across optimizer random seeds, task transfer, full-dimensional correction, or general immunity to score exploitation.
