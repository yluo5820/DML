# Geometry-aware pilot: verified development results

**Object-centering improves the matched ensemble on the existing development set, with substantial seed variation and remaining overfitting.** At the frozen endpoint it lowers action-effect error by 16.8% and raises pair-ranking accuracy from 55.6% to 62.9%. One of three seeds has worse effect error and selected success. The final geometry error is only slightly below the zero-effect comparator. This is promising exploratory evidence, not a validated policy-improvement result.

## What was matched

Both heads receive the same frozen nominal-history context, direct current object/gripper positions, nominal chunk xyz and candidate residual xyz. The control uses absolute positions; the geometry arm subtracts object position from gripper and nominal plan positions while retaining the object world anchor. Candidate-to-object vectors follow from nominal-to-object plus the unchanged residual. This is object-centered translation in world axes, without rotation into an object frame.

The normalized coordinates are related by an invertible linear map. A matching first-layer weight transform makes initial predictions equivalent. Both heads have exactly **11,841 trainable parameters**, the same three seeds, 1 cm physical scales, objective, optimizer and **2,000 full-batch updates**. Their function classes match; differences reflect parameterization under the optimizer. There is no new sensor or privileged simulator state. The recorded observations already contain relative poses, which earlier heads accessed only through their frozen context.

Both new arms have six extra direct position coordinates and 384 more parameters than historical context-only heads. Comparisons with those older heads would mix information-access, capacity and initialization changes. Only the two new arms are the matched geometry comparison.

## Primary result at the fixed endpoint

| Metric at update 2000 | Absolute control | Object-centered |
|---|---:|---:|
| Training action-difference MSE | 0.00115448 | 0.00030696 |
| Development action-difference MSE | 0.14224082 | 0.11832221 |
| Training pair concordance | 99.91% | 100.00% |
| Development pair concordance | 55.62% | 62.90% |
| Development predicted effect RMS | 21.11% | 27.14% |
| Development BCE | 2.2416 | 1.9021 |
| Descriptive development selected success | 60.94% | 67.97% |

**Primary development difference, object-centered minus absolute: -0.02391861 MSE**, or 16.82% lower than the matched control. The zero-effect reference is 0.11889648: geometry reaches 0.11832221, only about 0.48% below it. This qualifies the improvement over the learned control.

Concordance equally weights informative sources, then unequal empirical action pairs within each source. Training uses 116 informative sources / 911 pairs; development uses 28 / 211. Twelve training and four development all-action-tie sources remain in error and success metrics. There are no final ensemble score ties on informative pairs. Eight future outcomes estimate noisy action means, not true action values.

The ensemble retains all three members and averages success logits. All six fits completed before development evaluation. No checkpoints or members were selected. The 32 development states have been reused, so no confirmatory interval, significance claim or independent-test utility claim is attached.

## Choices, gains and losses

| Development choices | Nominal | −full | −half | +half | +full |
|---|---:|---:|---:|---:|---:|
| Absolute | 5 | 11 | 5 | 4 | 7 |
| Object centered | 5 | 8 | 5 | 4 | 10 |

Development selected success is **156/256 nested futures (60.94%)** for absolute and **174/256 (67.97%)** for geometry, versus nominal **161/256 (62.89%)**. Geometry is descriptively +7.03 percentage points over the matched control and +5.08 over nominal. These are 32 source banks with eight futures each, not 256 independent source episodes.

| Locked-choice comparison | Rescued futures | Lost successes | Sources improved / worse / tied |
|---|---:|---:|---:|
| object_centered_minus_absolute | 29 | 11 | 8 / 3 / 21 |
| object_centered_minus_nominal | 34 | 21 | 11 / 6 / 15 |
| absolute_minus_nominal | 29 | 34 | 11 / 8 / 13 |

These counts decompose the same audited fixed choices. They are descriptive reused-development outcomes, not extra independent trials. No loss is omitted.

## Every seed and the complete learning curves

| Seed | Absolute train MSE | Geometry train MSE | Absolute dev MSE | Geometry dev MSE | Absolute dev success | Geometry dev success |
|---|---:|---:|---:|---:|---:|---:|
| 11 | 0.00182475 | 0.00047122 | 0.16960999 | 0.10007511 | 57.81% | 63.67% |
| 22 | 0.00155539 | 0.00049054 | 0.18081218 | 0.15253916 | 61.72% | 70.70% |
| 33 | 0.00166421 | 0.00053551 | 0.15321609 | 0.20356208 | 69.14% | 63.28% |

Geometry improves development effect error and selected success for seeds 11 and 22, but worsens both for seed 33. Pair concordance rises for all three, illustrating that calibration, pair ranking and selected utility are different metrics. All three members remain included. No fit reached the gradient-clipping threshold.

The archived curves are better earlier than at the final endpoint. For example, at predetermined updates 100/250 the geometry ensemble has MSE 0.09881/0.09973 and descriptive success 75.00%/76.17%. These are curve observations only: neither checkpoint replaces the frozen update-2000 primary result. Both arms continue reducing training error while development error rises later. This suggests a future validation-based stopping rule merits a separately frozen protocol, not a retrospective change to this result.

## Interpretation and next decision

This pilot provides a concrete positive development signal for explicitly object-centered translations under matched information, capacity, initial functions and training. It does not prove that physical geometry generally solves action ranking, that the model is invariant to scene changes, or that the apparent success gain survives fresh episodes. Only one correction axis and task were studied.

The next useful step is to freeze a common checkpoint-selection rule using the existing development data, retain both arms and every member, and evaluate on a genuinely fresh paired cohort on the cluster. That would test whether the representation advantage and intervention gains survive independent evaluation. Its data allocation and resource budget need a separate protocol. No further variant, selected checkpoint, fresh evaluation or cluster job is launched in this study.

## Verification and artifacts

All six fits finished in 6.53 seconds on one local CPU thread, using existing simulation data, under a ten-minute cap. Frozen revision: `aba1f64fac61aeba8ece68d87bcb4e161317d8d8`. No old test outcomes were loaded.

Four engineering checks passed: information recovery and relative-block translation behavior; matched parameter counts, initial functions and gradient chain rule; observation layout and causal guards; and parity of the reused fixed-budget trainer. Physical frame reconstruction agrees with recorded observations within 1.8e-8 m. The independent audit uses a manual quaternion transform, reconstructs contexts from original parents, independently builds geometry features, verifies initial seeds/weights and all input/source/checkpoint hashes, checks six exact update counts and all 54 snapshots, and recomputes every checkpoint/ensemble metric with NumPy. The comparison figure was visually inspected.

- [Frozen protocol](PROTOCOL.md)
- [Comparison figure](comparison.png)
- [Complete metrics](results.json)
- [Independent verification](independent-verification.json)
- [Choice decomposition](descriptive-choice-decomposition.json)
- [Engineering checks](engineering-checks.log)
- [Launch record](launch.json)

Raw features, means, weights, training receipts and predictions remain in `runs/geometry-aware-2026-11-01/fit`. Earlier experiments and fixed bundles are unchanged.
