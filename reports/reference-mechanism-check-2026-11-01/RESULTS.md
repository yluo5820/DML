# Reference check and existing-data mechanism diagnostics

Completed November 1, 2026. **No new model training, checkpoint selection, or simulator outcomes were used.** All diagnostic analyses are exploratory because these Can cohorts have already been inspected. Original primary results and artifacts are preserved.

## What this changes

The next question should be **whether a fixed proposal mechanism supplies useful alternatives, and whether its score selects them**. It should precede a larger custom-model sweep.

- Mulligan has a usable, unusually detailed public release. Its reported records are independently reproducible. A native policy rerun is still pending.
- Our geometry score carries useful within-state action information; a purely state-difficulty explanation is insufficient for this comparison.
- CEM already nearly maximizes our learned scalar score. More optimizer iterations alone are therefore an unpromising first intervention, although this does not identify the true physical optimum.
- The current data do not establish whether the remaining limitation is proposal headroom, score alignment, or finite-outcome uncertainty. They do not establish optimizer-induced harm.
- The proposed first experiment is a frozen Mulligan candidate-bank audit, described in [NEXT_EXPERIMENT.md](NEXT_EXPERIMENT.md). Our custom model remains a secondary mechanism case.

## 1. Mulligan: what was actually verified

Official source: [Mulligan repository, pinned revision](https://github.com/ankile/mulligan/tree/bc42da1fe42274e41b59e6d5c84d4fceb7ad5ef8). The source checkout is unchanged. The [reproduction guide](https://github.com/ankile/mulligan/blob/bc42da1fe42274e41b59e6d5c84d4fceb7ad5ef8/docs/reproduce.md) distinguishes rebuilding a figure, recounting public records, rerunning a policy, and repeating collection.

**Completed: public-record recounting.** The unmodified official verifier passed all **4,109 checks**, with no failed or skipped checks. It verified 110 published points, real evaluation/collection accounting, and 440 simulation checkpoint evaluations. Full per-state simulation recounting was enabled. The verifier completed in 128.6 seconds using an isolated download cache; no robot policy was executed.

Our separate numerical implementation then verified all **64 mainline simulation result points**, comprising **320 seed/arm records** backed by **290 distinct Parquet files**. Some release entries share files; they are not independent new experiments. It checked file hashes, success counts, episode lengths, fixed-state coordinates, all five training seeds, and reproduced the published means and Student-t intervals to 1e-12 under the release's documented rounding convention. It also calculated all 16 paired N=32-minus-N=1 contrasts below.

| Task | Round | Data-collection arm | N=1 success | N=32 success | Difference, percentage points [paired 95% interval] |
|---|---:|---|---:|---:|---:|
| Square-Narrow | 0 | Baseline | 73.123% | 70.797% | −2.325 [−2.681, −1.969] |
| Square-Narrow | 0 | Mulligan | 81.500% | 79.028% | −2.472 [−3.764, −1.181] |
| Square-Narrow | 1 | Baseline | 84.855% | 85.730% | +0.875 [+0.073, +1.677] |
| Square-Narrow | 1 | Mulligan | 93.380% | 93.525% | +0.145 [−0.527, +0.817] |
| Square-Narrow | 2 | Baseline | 91.785% | 92.233% | +0.448 [−0.489, +1.384] |
| Square-Narrow | 2 | Mulligan | 95.393% | 95.280% | −0.112 [−0.348, +0.123] |
| Square-Narrow | 3 | Baseline | 93.900% | 94.895% | +0.995 [+0.154, +1.836] |
| Square-Narrow | 3 | Mulligan | 95.682% | 96.430% | +0.747 [+0.323, +1.172] |
| Square-Broad | 0 | Baseline | 50.892% | 49.030% | −1.862 [−2.772, −0.952] |
| Square-Broad | 0 | Mulligan | 54.225% | 52.556% | −1.669 [−2.761, −0.577] |
| Square-Broad | 1 | Baseline | 64.387% | 63.225% | −1.163 [−1.422, −0.904] |
| Square-Broad | 1 | Mulligan | 72.841% | 71.744% | −1.097 [−1.592, −0.602] |
| Square-Broad | 2 | Baseline | 71.072% | 70.575% | −0.497 [−1.582, +0.589] |
| Square-Broad | 2 | Mulligan | 82.152% | 82.363% | +0.211 [−0.280, +0.701] |
| Square-Broad | 3 | Baseline | 78.459% | 78.551% | +0.093 [−0.453, +0.638] |
| Square-Broad | 3 | Mulligan | 86.031% | 86.352% | +0.321 [−0.008, +0.650] |

These intervals use **five paired training-seed differences on fixed evaluation grids**, not millions of independent state-level replicates. They are exploratory, unadjusted across the 16 contrasts. This table concerns the released actors with/without deployed critic selection; it is not a comparison of the Mulligan collection strategy against baseline collection. The paper already reports N=1/N=32 behavior and search-budget studies; mixed reranking effects are not our novel discovery. See [Mulligan, Appendix J.6](https://arxiv.org/html/2610.05882v1#A10.SS6).

**Fidelity limits:** N=32 is evaluated using the released DIVL head; N=1 uses its parent IDQL agent. We verified parent lineage from pinned manifests and identical evaluation placements, but have not yet compared checkpoint actor tensors or executed either policy. Released policy/reset randomness is not a matched counterfactual continuation. Per-state outcome switches in the audit are therefore not single-intervention causal rescues/losses. Native results reflect repeated selection throughout an episode, unlike our earlier one-chunk Can intervention.

The source specifies an eight-step diffusion prediction horizon and six-step executed/scored prefix, two-Q minimum aggregation, and argmax over policy samples. Its training target uses discounting, implicit value backups and intervention penalties. Those Q values are **not claimed to equal a calibrated probability of terminal success under a particular fixed continuation**. Sources: [pinned implementation](https://github.com/ankile/mulligan/blob/bc42da1fe42274e41b59e6d5c84d4fceb7ad5ef8/mulligan/agents/idql.py), [pinned recipes](https://github.com/ankile/mulligan/blob/bc42da1fe42274e41b59e6d5c84d4fceb7ad5ef8/configs/sim/recipes.json).

A native rerun needs a separate supported environment: Python ≥3.12, the released Torch/robotics pins, MuJoCo 3.3.7 and robosuite 1.5.2. The lightweight record verifier succeeded in our Python 3.10 analysis environment; this does not prove native runtime compatibility. No unsupported substitution into the original Can environment was made.

## 2. Existing Can data: state difficulty versus action effects

Both frozen geometry-study ensembles were evaluated on all **128 sources 29000–29127**, with five corrections and eight paired futures per source/action. No early-success exclusions occurred. The original raw-data hashes, original aggregate statistics and all source IDs were checked.

| Diagnostic | Absolute inputs | Object-centered inputs |
|---|---:|---:|
| Pooled branch-outcome AUROC, descriptive | 0.6021 | 0.7007 |
| Within-state pair concordance | 0.6001 [0.5359, 0.6626] | 0.7196 [0.6654, 0.7721] |
| Nominal-relative action-effect MSE | 0.10093 | 0.08592 |
| Source-average selected success | 61.43% | 67.19% |
| Logit variation attributable to source means | 89.75% | 87.57% |
| Source-by-action residual association, Pearson | 0.1912 | 0.3675 |

Concordance averages within-source pair accuracies over the **119 informative sources**; 878 unequal-outcome pairs contribute, 402 outcome-tied pairs do not, and there are zero score ties on contributing pairs. Score ties would receive half credit. Utility retains all 128 allocated sources. Pooled branch-outcome AUROC repeats each action's score across its eight outcomes; it is **not natural-rollout failure AUROC**, and it is not an independent-sample significance test.

The exploratory paired concordance difference is **+0.1195 [0.0632, 0.1783]**. Effect MSE changes by **−0.01500 [−0.02423, −0.00611]**. These are consistent with the already reported source-average success difference of **+5.76 pp**; the original result and interval remain authoritative. The new diagnostic resampling gives [1.37, 10.25] pp using its own frozen bootstrap stream.

Large between-source score variance is not evidence of a defective decision rule. Adding any source-only offset to every candidate score leaves within-source argmax unchanged. The test suite demonstrates that such an offset can change pooled AUROC without changing a single action. Here, however, geometry improves both pooled discrimination and within-state ranking: **these two models do not demonstrate a detection/decision metric reversal**.

The simplest “the score only recognizes difficult states” explanation is weakened. This does not identify whether geometry helps through conditioning, implicit regularization, optimization dynamics, or another learning effect. The geometry representation is the previously documented invertible reparameterization, not new information.

## 3. Are the action effects repeatable, and is there remaining headroom?

For every one of the 70 directed four/four future splits, choose the best action using one half and score it using the other. Average within source before forming intervals.

| Privileged diagnostic | Gain over nominal, percentage points [95% source interval] |
|---|---:|
| Same-half selection and evaluation | +21.84 [17.43, 26.38] |
| Opposite-half evaluation | +11.40 [6.88, 16.23] |
| Same-bank hindsight using all eight futures | +20.02 [15.53, 24.61] |

The drop from same-half to opposite-half evaluation shows why noisy-bank maxima exaggerate available improvement. The opposite-half result nevertheless supports **repeatable useful differences among the existing five actions**. It uses privileged simulator outcomes and is neither a deployable method nor a proven upper bound.

The opposite-half selector exceeds geometry by **+2.81 pp [−1.02, +6.90]**, an unresolved difference. This does not establish that geometry has exhausted the action family: four-future selection can itself miss the best action. The mean across split-specific source/action interaction correlations is 0.682, a descriptive repeatability measure. None of the 70 partitions is treated as a new independent source.

The paired-future variance estimate contributes about **0.02425** to action-effect MSE; the zero-effect comparator's MSE is 0.10077. Finite-label noise is material, but subtracting an estimated noise term is not a proof about a model's training cause or the reliability of each individual action ranking.

## 4. Does more scalar optimization solve the remaining issue?

The separate frozen continuous pilot contains all **64 sources 30000–30063**. Only the final selected commands have simulator outcomes; the 1,001-point sweep contains scores only.

| Comparison | Measured success difference [95% source interval] |
|---|---:|
| CEM-37 minus Grid-5 | +2.34 pp [−1.17, +6.64] |
| Uniform-37 minus Grid-5 | +2.15 pp [−0.78, +5.86] |
| CEM-37 minus Uniform-37 | +0.20 pp [−1.95, +2.15] |

CEM changes 25/64 choices, retains a boundary amplitude on 39/64, and has a mean learned-logit gap of only **0.000070** to the dense score sweep. Its mean logit increment over Grid-5 is 0.003459. The mean sigmoid-output increment is 0.000571; these outputs are not established calibrated causal success probabilities. CEM versus Grid-5 rescues 32 paired futures and loses 20.

The predicted-output increment minus measured increment is −2.29 pp [−6.58, +1.22]. This does **not** demonstrate the optimistic selection bias expected from harmful exploitation of score errors; nor does it establish underconfidence. Existing evidence mainly weakens the explanation that CEM failed to maximize this particular scalar score. We still lack physical outcomes across the full response curve and cannot estimate utility at unexecuted intermediate search budgets.

## 5. What do the fitting curves say?

We checked all 54 saved checkpoint hashes and recomputed all nine updates for both three-member ensembles from saved predictions. Initial functions agree within 1e-6. The original development-only rule still selects absolute/update250 and geometry/update100. Nothing was reselected.

| Representation | Training effect MSE: update0 → update2000 | Development MSE: update0 → selected → update2000 |
|---|---:|---:|
| Absolute | 0.10394 → 0.00115 | 0.11899 → 0.10879 → 0.14224 |
| Object-centered | 0.10394 → 0.00031 | 0.11899 → 0.09881 → 0.11832 |

More fitting eventually improves training error while worsening development error. Geometry learns a useful signal earlier in this run, but these curves cannot distinguish optimization conditioning from a representation-dependent generalization effect. Simply extending training is not the first justified change. These development data were already used for selection and provide no new confirmatory evidence.

![Exploratory existing-data diagnostics](diagnostics.png)

## Verification, limits and artifacts

- [Pre-analysis scope](PROTOCOL.md), [official execution receipt](mulligan-execution.json), [official verification](mulligan-official-verification.json), [independent reference recount](mulligan-independent-verification.json).
- [Diagnostic numbers and input hashes](diagnostics.json), [independent scalar/statistical checks](diagnostics-independent-verification.json), [seven synthetic statistical checks](statistical-checks.log), [figure PDF](diagnostics.pdf).
- The independent checks use brute pair enumeration for AUROC/concordance, a different sum-of-squares identity, bitmask future partitions, separately implemented source-bootstrap calculations and raw-outcome rescues/utility. Extra paired concordance and selector-minus-geometry contrasts are explicitly exploratory additions, not new primary endpoints.
- A local audit initially failed while hashing its own filename because it received a string rather than a Path. The one-line path conversion fixed report writing; both logs are retained. The official source, downloaded records and original experiment artifacts were unchanged. An undefined-correlation edge case was also handled explicitly and tested; it does not affect the nondegenerate observed cohorts.
- Diagnostic intervals use 10,000 source-bootstrap draws, seed 2026110109; they are unadjusted across analyses and conditional on frozen models. The Mulligan intervals instead use five training-seed differences. These uncertainty units must not be conflated.

No cross-task, full-action-space, novel-optimizer, or unique-mechanism claim follows. A failed next pilot remains useful if it identifies a measurement limitation. No new cluster job, training run, goal or monitor was created.
