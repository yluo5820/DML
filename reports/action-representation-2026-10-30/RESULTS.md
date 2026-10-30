# Matched action-representation study: verified development results

**Relative coordinates improved small-subset target fitting, but did not establish better intervention decisions.** The representation comparison controls capacity, information, physical scale and the initial input-output function. In the full development experiment, relative inputs modestly reduce selection action-difference error; both ensembles still achieve 59.375% descriptive selection success, below nominal 62.891%. No old test data or new simulator outcomes were used.

## What changed and what stayed matched

For each of the three frozen temporal parents, both heads receive its nominal-history embedding, the nominal xyz chunk, and candidate xyz information. Absolute input uses (A−training mean)/0.01 m; relative input uses (A−A0)/0.01 m. Both also receive the normalized nominal chunk, so the representations are information-equivalent. Their first layers are transformed to give equivalent initial predictions. Each head has **11,457 trainable parameters**, with identical hidden widths, loss, optimizer settings, batch-order prefixes and stopping rule within each phase. The frozen parent is shared within each seed pair.

These new common-context MLP heads differ from the earlier end-to-end GRU. Only the new absolute-versus-relative comparison isolates the coordinate parameterization. This does not establish that explicit relative inputs improve the old GRU by themselves. Equal capacity does not mean identical numeric weights in different coordinate systems: the initial weights implement the same function through a change of basis.

Equal optimizer settings also do not imply identical function-space updates or regularization after a change of coordinates. The main comparison therefore measures the effect of parameterization under the specified AdamW recipe. The 16-state check removes weight decay and fixes update counts; its remaining differences are the coordinate-dependent optimizer trajectory and the identical clipping rule applied in each parameterization.

## Fixed 16-state training-only fitting check

The first 16 training IDs were fixed before fitting. Both representations received 2,000 full-batch updates at lr 1e-3, weight decay zero, with the same unit-weight BCE plus action-difference objective. No selection labels or early stopping were used in these fits. Main-study heads were reset afterward; none of these fitted weights were transferred.

| Parent/head seed | Absolute final difference-MSE | Relative final difference-MSE |
|---|---:|---:|
| 11 | 0.00300723 | 0.00001247 |
| 22 | 0.00224302 | 0.00001235 |
| 33 | 0.00240096 | 0.00010703 |
| Mean across three members | 0.00255040 | 0.00004395 |

Zero-effect MSE on these 16 sources is 0.09619141. Both representations fit the noisy empirical targets much more closely than zero, and relative coordinates reduce final mean error by a factor of about 58.0 within the same update budget. This demonstrates a parameterization/optimization effect in this fitting check, not better expressivity or generalization. One absolute-member update clipped its gradient; no relative-member update did. Clipping rules were identical.

## Full 128-training / 32-selection comparison

The main fits reset to their matched initial functions and use the original main training recipe: lr 1e-4, weight decay 1e-3, batch 16 sources, maximum 50 epochs, patience 8, minimum selection difference-MSE including epoch zero. These settings differ from the deliberate 16-state fitting stress check but are identical across representations within the main comparison.

| Metric | Absolute | Relative |
|---|---:|---:|
| Training difference-MSE | 0.10383309 | 0.10227060 |
| Selection difference-MSE | 0.11893226 | 0.11854945 |
| Selection predicted effect RMS | 0.001493 | 0.011268 |
| Selection pair concordance | 0.4344 | 0.4433 |
| Descriptive selected success | 0.593750 | 0.593750 |

**Primary development difference, relative minus absolute: −0.00038281 MSE**, a 0.32% reduction from the absolute ensemble. Lower is better. The selection zero-effect comparator is 0.11889648. There is no confirmatory interval: these same 32 states selected the checkpoints, and this is exploratory development using a reused selection set.

Predicted effect RMS rises from 0.149 to 1.127 percentage points on selection, still much smaller than the noisy empirical effect RMS of 34.481 points. Concordance is 43.44% versus 44.33%, over 28 informative sources and 211 unequal-mean action pairs. Four empirical all-action-tie states stay in the success analysis. There are no score ties on the informative pairs.

Absolute choices are 3 nominal, 28 full negative-x and 1 full positive-x. Relative chooses full negative-x at all 32 states. Both have 152/256 successful nested futures, against nominal 161/256; equal totals do not imply identical choices. These futures are not 256 independent source episodes. These descriptive selection outcomes cannot establish deployment utility.

| Seed | Absolute selected epoch | Relative selected epoch | Absolute selection MSE | Relative selection MSE |
|---|---:|---:|---:|---:|
| 11 | 4 | 49 | 0.11916561 | 0.11855901 |
| 22 | 4 | 49 | 0.11886398 | 0.11844800 |
| 33 | 2 | 36 | 0.11877801 | 0.11865158 |

All three relative members improve the selected error descriptively. Their selected epochs are much later, so the main comparison includes the interaction of parameterization and the common early-stopping rule, not an equal realized-update budget. The fitting check above does hold update counts equal. No main-study gradients reached the clip threshold in either representation. All members remain in the ensembles.

## Interpretation and next decision

The small-subset experiment rules out an inability of these new heads to fit those 16 empirical banks. It does not rule out harder optimization or insufficient representation for the full training set. Full-training difference-MSE remains close to the zero-effect comparator, so it would be premature to describe the remaining problem as purely generalization or to attribute it uniquely to hidden state.

Explicit relative inputs provide a useful conditioning mechanism in this setting, but that improvement is not sufficient for useful action choices under the main recipe. Do not expand rollout collection or add adaptive search solely because the fitting curve looks better. The next narrow question is whether the same full-data heads can fit action effects under a fixed, matched update budget, separating early stopping/training budget from development generalization. This is a proposed next check, not an additional run in this study. Later policy-improvement claims still require a separately frozen fresh evaluation.

## Verification and resources

All 12 planned fits completed in 5.76 seconds on one local CPU thread, under a ten-minute supervisor cap. No GPU, new simulator job or background monitor was needed. The source revision is recorded in launch.json and its frozen bundle remains unchanged.

Five engineering tests verify information/physical-scale equivalence, nominal zero, equal capacity and initial functions, change-of-basis chain-rule gradients, original objective and gradient parity, history guards, and training-only phase isolation. Independent audit reconstructed features from the original arrays and parent models, checked training-only normalizers and complete IDs, verified all 12 saved models, frozen source/config/input/checkpoint hashes, matched initial resets, checkpoint minima and common batch schedules. It recomputed every final metric using a separate NumPy MLP implementation, including choices and pair denominators. The old test data were not loaded.

- [Fixed protocol](PROTOCOL.md)
- [Complete member and ensemble results](results.json)
- [Independent verification](independent-verification.json)
- [Engineering tests](engineering-checks.log)
- [Launch and completion record](launch.json)
- [Fitting and selection figure](comparison.png)

Raw checkpoints, histories, cached features and predictions: `runs/action-representation-2026-10-30/fit`. The former paired-supervision and loss-strength results are preserved.
