# Fixed-budget full-training study: verified results

**The relative-action head can fit the full training banks and learns different actions across states, but its strong training ranking does not transfer to development.** This resolves the previous uncertainty about whether the full training targets could be fitted under the chosen capacity. It does not identify a unique cause of the generalization gap or establish improved deployment success.

## Matched comparison and fixed endpoint

Six fits: two representations × three original seeds, using the existing 128 training sources and 32 development sources. Each head has 11,457 trainable parameters, the same frozen nominal-history context, information and 1 cm scales. Initial predictions are equivalent by a first-layer change of basis. Each receives exactly 2,000 full-batch updates with AdamW lr 1e-3, zero weight decay, clip norm 5 and BCE plus unit-weight action-difference loss. No parent, feature normalizer or policy is retrained.

The endpoint is update 2000 for every fit. All six training receipts were sealed before accessing development outcomes. Nine predetermined checkpoints per fit were evaluated afterward; none was selected. All three members remain in each logit ensemble. The prior early-stopped study is preserved. This recipe changes learning rate, regularization, batching and duration relative to that main study, so historical changes cannot be attributed only to removing early stopping.

## Final ensemble results

| Metric at update 2000 | Absolute | Relative |
|---|---:|---:|
| Training action-difference MSE | 0.01524775 | 0.00159159 |
| Development action-difference MSE | 0.12868607 | 0.15519272 |
| Training concordance | 93.82% | 99.81% |
| Development concordance | 56.08% | 49.66% |
| Training predicted effect RMS | 26.69% | 30.93% |
| Development predicted effect RMS | 14.97% | 23.34% |
| Development BCE | 2.1306 | 1.9411 |
| Descriptive development selected success | 68.36% | 63.67% |

**Primary training contrast, relative minus absolute: -0.01365616 MSE.** Relative final training error is about 9.58 times smaller. Zero-effect MSE is 0.10391235 on training and 0.11889648 on development. Both final development errors exceed the zero-effect comparator. This is evidence of fitting empirical training effects without reliable transfer, not a failure to reduce training error.

Concordance gives each informative source equal weight, then averages its action pairs with unequal empirical success means. Training has 116 informative sources and 911 unequal-mean pairs; development has 28 and 211. Twelve training and four development all-action-tie sources are excluded only from concordance, and retained in error/success metrics. No predicted-score ties occur on informative pairs at the final ensemble endpoint. These are noisy eight-future action estimates, not true optimal-action labels.

## The negative-x collapse is not fixed by the architecture

| Final development choices (32 states) | Nominal | −full | −half | +half | +full |
|---|---:|---:|---:|---:|---:|
| Absolute | 0 | 18 | 2 | 1 | 11 |
| Relative | 4 | 14 | 5 | 5 | 4 |

The prior relative model chose full negative-x on all 32 development states. Under this fixed-budget recipe it chooses full negative-x on 14, and uses all five options. On training it also uses all five options. Thus that collapse is not an unavoidable restriction of this head/input parameterization. A varied choice distribution alone does not demonstrate correct rankings: relative development concordance is only 49.66%.

Descriptive development selected success is **175/256 nested futures (68.36%)** for absolute and **163/256 (63.67%)** for relative, against nominal **161/256 (62.89%)**. These are only 32 source states, not 256 independent episodes. The apparent +5.47 and +0.78 percentage-point gains are exploratory summaries on reused development data; no confirmatory interval, checkpoint/member selection or held-out utility claim is made. The relative-minus-absolute descriptive success difference is −4.69 points.

The fixed curves show development action-effect error initially declining and later rising while training error keeps falling. The report retains the predetermined endpoint; an attractive earlier checkpoint is not substituted. Development BCE also becomes large, indicating poor probability predictions alongside the ranking gap.

## Every member at the fixed endpoint

| Representation / seed | Training MSE | Development MSE | Development concordance | Descriptive development success |
|---|---:|---:|---:|---:|
| absolute-11 | 0.01582001 | 0.12559628 | 55.25% | 65.62% |
| relative-11 | 0.00138716 | 0.17087246 | 51.09% | 61.72% |
| absolute-22 | 0.01574568 | 0.14406420 | 55.64% | 63.67% |
| relative-22 | 0.00304120 | 0.16773635 | 54.36% | 60.55% |
| absolute-33 | 0.02057222 | 0.13183051 | 54.90% | 66.80% |
| relative-33 | 0.00157692 | 0.18414176 | 50.71% | 58.98% |

Each of the three relative members fits training effects better than its matched absolute member, and each has worse final development action-difference MSE. One gradient update clipped in absolute seeds 11 and 22; none clipped in absolute 33 or any relative fit. The threshold and optimizer settings were identical. Equal settings in different coordinate systems still imply different function-space updates; this is the intended parameterization comparison.

## What this changes in the research program

We now have a concrete training–development gap under a fixed recipe, with enough fitting capacity to reproduce the empirical training rankings. Continuing to train longer is not supported as the remedy. The result does not prove that the whole intervention-supervision approach fails, or distinguish sparse state coverage from noisy eight-future labels or insufficient score-visible information.

The next proposed diagnostic should examine the reliability of action-effect labels across existing continuation halves and coverage in the available input representation. That can inform whether a subsequent controlled experiment needs more distinct states, more futures per state, or different accessible state features. It should remain separate from a new optimizer or a broader candidate space. This report launches no follow-up or fresh test. Any later utility claim requires a newly frozen evaluation.

## Verification and resource use

All six planned fits completed in 6.33 seconds on one local CPU thread, under a ten-minute supervisor cap. The expensive simulation data were reused; no GPU or new rollouts were needed. Frozen source revision: `c29e0fc1b65ac4f4957e8cb856bd4fdb13518c58`.

Six engineering checks passed, including exact parity of the new loop with the previous full-batch trainer on a short synthetic case, fixed-endpoint retention and preservation of initial states. The independent audit reconstructed features from raw arrays and original parent models, verified training-only normalizers, causal inputs, initial-function equivalence, complete IDs, source/config/input/weight hashes, all six 2,000-update receipts and all 54 snapshots. It recomputed all checkpoint and ensemble metrics through a separate NumPy forward pass and checked saved predictions. The old test set was not loaded.

- [Frozen protocol](PROTOCOL.md)
- [Comparison figure](comparison.png)
- [All checkpoint/member metrics](results.json)
- [Independent verification](independent-verification.json)
- [Training completion receipt](training_complete.json)
- [Engineering checks](engineering-checks.log)
- [Launch record](launch.json)

Raw weights, training receipts and predictions remain in `runs/action-fixed-budget-2026-10-31/fit`. Earlier studies are unchanged.
