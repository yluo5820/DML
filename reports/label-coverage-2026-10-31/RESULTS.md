# Label reliability and state coverage: verified existing-data diagnosis

**The labels are noisy but contain repeatable action information. The tested distance measures do not show a large development-to-training shift. Yet nearby feature states often have different action effects.** These findings point toward weak cross-state predictability at the present density and representation, without uniquely distinguishing sparse coverage, missing information or contact-sensitive dynamics.

No models were fitted or changed. The analysis uses the same 128 training and 32 reused development banks, five prescribed corrections and eight paired futures. Original test outcomes were not loaded. All nine feature views and both neighbor counts are retained. The preceding fixed-budget experiment remains unchanged.

## 1. Action labels repeat across independent continuation halves

For each source, enumerate all 35 balanced 4/4 partitions and evaluate both directions. Choose an action using only one half, then measure its gain over nominal on the opposite half. Average these dependent comparisons inside the source before cohort summaries or bootstrapping. This privileged selector uses simulator outcomes at the query state; it is not the learned critic, a deployable intervention method or a true optimum.

| Reliability diagnostic | Training (128 sources) | Development (32 sources) |
|---|---:|---:|
| Opposite-half gain (percentage points) | 12.66 | 9.52 |
| Same-half apparent gain (percentage points) | 22.08 | 21.00 |
| Selection optimism (percentage points) | 9.43 | 11.48 |
| Exact selected-action agreement (%) | 59.80 | 47.59 |
| Either half ties an action pair (%) | 56.18 | 59.66 |
| Strict sign agreement when both nonzero (%) | 84.29 | 84.22 |
| Estimated variance / observed squared effects (%) | 24.62 | 18.57 |
| Opposite-half pair concordance (%) | 74.349 | 73.149 |
| Median eight-future effect SE (percentage points) | 16.366 | 12.500 |
| Half correlation after action-mean removal | 0.596 | 0.689 |

The source-bootstrap 95% interval for opposite-half gain is **[+8.30,+17.29] percentage points** on training and **[+3.21,+17.19]** on development. The corresponding means are +12.66 and +9.52 points. These exploratory intervals reflect the existing source cohorts; the overlapping partitions are not treated as independent samples and cohorts are not pooled.

Exact preferred-action agreement is lower than pair-ranking agreement because many empirical half estimates tie. Concordance uses 116 training and 28 development sources with at least one informative half comparison, excludes evaluation-half tied pairs, and gives prediction ties half credit. There are 53,129 / 12,365 repeated directed unequal-target pair comparisons and 13,865 / 3,329 prediction ties (training/development). Strict sign agreement uses 19,632 / 4,518 unordered pair-partition cases where both halves are nonzero. These are repeated diagnostic denominators, not independent observations. All 128/32 sources remain in gain and error summaries.

Action-effect correlation persists after subtracting each action’s across-source half-specific mean: about 0.596 training and 0.689 development, averaged over partitions. This supports state-specific repeatable structure beyond a single common correction bias. It does not show that the current score-visible features capture that structure.

## 2. Finite-future noise matters, but does not account for all observed effect variation

For each correction, compute paired success differences per future, then estimate variance of the eight-future mean as sample variance divided by eight. Pairing is essential because candidate and nominal continuations share random streams. The mean estimated variance is 0.02557809 training and 0.02207729 development; observed mean squared effects are 0.10391235 and 0.11889648. Their differences, 0.07833426 and 0.09681920, estimate the true effect second moment under the stated independence assumptions.

Thus finite-future variance contributes an estimated 25% / 19% of observed squared effects on average. This is not a per-label confidence score or a variance decomposition across hidden states. Individual effect standard errors remain large: medians 16.37 / 12.50 percentage points. Zero sample variance occurs for 145/512 training and 40/128 development correction labels; eight identical draws do not establish zero population uncertainty. The audit verifies the variance estimate both from paired samples and from exhaustive balanced-half disagreement.

The same-half selection advantage exceeds opposite-half advantage by 9.43 / 11.48 points. This illustrates finite-sample selection optimism for this four-future selector; it is not an estimate of the exact optimism of the separately trained eight-future critic.

## 3. Development states are not broadly farther away under these metrics

Raw views use training-only standardization. Frozen context/common-input views retain their original model scales. Distances are RMS Euclidean. Training references exclude the query state (127 neighbors available), while development has 128 references; this small asymmetry favors development proximity. The empirical training 95th percentile is a descriptive threshold, not a calibrated OOD test.

| View | Median 1-NN distance ratio (dev/train LOO) | Dev above train 1-NN p95 | Median mean-5-NN ratio | Dev above train mean-5-NN p95 |
|---|---:|---:|---:|---:|
| raw_current_plus_nominal | 1.161 | 3/32 | 1.109 | 3/32 |
| raw_history_plus_nominal | 1.064 | 2/32 | 1.068 | 2/32 |
| nominal_xyz | 1.030 | 2/32 | 1.101 | 2/32 |
| context_11 | 0.936 | 1/32 | 0.976 | 2/32 |
| context_22 | 0.956 | 3/32 | 1.066 | 2/32 |
| context_33 | 1.177 | 1/32 | 1.125 | 2/32 |
| common_11 | 0.998 | 1/32 | 1.043 | 0/32 |
| common_22 | 1.060 | 1/32 | 1.075 | 1/32 |
| common_33 | 1.063 | 1/32 | 1.071 | 2/32 |

Nearest-distance median ratios range from 0.936 to 1.177, and only 1–3 of 32 development states exceed each view’s training nearest-distance 95th percentile. This gives little support to a severe broad distance shift as the sole explanation of the critic’s gap. It does not establish dense coverage of decision boundaries, physical-state equivalence or sufficient observability.

No exact train/train or development/train duplicates occur in any tested view. The raw history view omits ten training-constant coordinates; none drifts on development. Depending on view, 5–26 development states have some coordinate outside the training range, but only about 2.4–4.5% of coordinate entries do. High-dimensional range violations alone are therefore not evidence that those entire states are out of distribution.

## 4. Feature proximity does not reliably preserve action effects

Fixed 1/5-neighbor mean-effect transfer uses only training labels; training queries exclude themselves. This is a descriptive smoothness probe, not a tuned new method. Baselines are zero effects (MSE 0.10391235 training / 0.11889648 development) and the training action-wise mean (0.10183690 training LOO / 0.11861444 development). No view or k is selected for deployment.

| View | Train LOO 1-NN MSE | Train LOO 5-NN MSE | Dev 1-NN MSE | Dev 5-NN MSE | Dev noise-corrected 1-NN MSE | Dev noise-corrected 5-NN MSE |
|---|---:|---:|---:|---:|---:|---:|
| raw_current_plus_nominal | 0.166382 | 0.107905 | 0.191895 | 0.128848 | 0.146415 | 0.101490 |
| raw_history_plus_nominal | 0.192383 | 0.109054 | 0.241821 | 0.127275 | 0.193080 | 0.099971 |
| nominal_xyz | 0.225037 | 0.117368 | 0.162842 | 0.116084 | 0.110491 | 0.088274 |
| context_11 | 0.167603 | 0.121340 | 0.238037 | 0.130693 | 0.190883 | 0.103531 |
| context_22 | 0.178833 | 0.123204 | 0.270264 | 0.141543 | 0.222168 | 0.114473 |
| context_33 | 0.205658 | 0.119797 | 0.198975 | 0.145981 | 0.152414 | 0.118814 |
| common_11 | 0.160065 | 0.112874 | 0.238037 | 0.125454 | 0.188511 | 0.097754 |
| common_22 | 0.189331 | 0.113796 | 0.214111 | 0.124312 | 0.165527 | 0.096670 |
| common_33 | 0.195129 | 0.116077 | 0.213257 | 0.115166 | 0.161203 | 0.087460 |

All nine 1-neighbor development predictors and all nine 5-neighbor training-LOO predictors are worse than the action-mean comparator. Seven of nine 5-neighbor development views are also worse. The nominal-xyz and common-input-33 views show small descriptive advantages; all views are retained and neither is promoted as a selected method.

Subtracting estimated target and neighbor-mean Monte Carlo variance leaves substantial mismatch. This suggests that noisy labels alone do not explain the poor agreement between neighboring states under these feature metrics. The subtraction assumes independent streams across sources, retains signed estimates and is not proof of irreducible ambiguity. Nearest neighbors may still be too far apart along contact-sensitive dimensions, or the metric may miss the relevant geometry.

| View | Distance–absolute-model error Spearman | Distance–relative-model error Spearman |
|---|---:|---:|
| raw_current_plus_nominal | -0.346 | -0.297 |
| raw_history_plus_nominal | -0.271 | -0.318 |
| nominal_xyz | -0.221 | -0.121 |
| context_11 | -0.228 | -0.180 |
| context_22 | -0.086 | -0.198 |
| context_33 | 0.326 | 0.287 |
| common_11 | -0.183 | -0.132 |
| common_22 | -0.184 | -0.067 |
| common_33 | -0.010 | 0.109 |

The error–distance associations have mixed signs (absolute −0.346 to +0.326; relative −0.318 to +0.287). With only 32 development sources and several descriptive views, they do not support a consistent “farther states cause the errors” explanation. No significance tests or favorable-view selection were used.

## Interpretation and next proposed step

The intervention family contains repeatable within-snapshot effects. The unresolved step is learning a state-to-action-effect relation that transfers. This is the distinction between estimating success at a restored simulator snapshot and predicting it from the score-visible history. Strong same-state label reliability does not guarantee smoothness or identifiability in a chosen representation.

The strongest next small study is a matched test of task-relevant state–action geometry: for example, explicit gripper-to-object and planned-action-to-object relationships using the already available observations, with an information/capacity-matched control. This is a hypothesis to test, not a demonstrated fix. The current evidence gives less reason to spend the next budget solely on more futures per existing state; more distinct states may still be needed to resolve contact-sensitive regions. Use the geometry study to inform that collection decision. No new training, representation change or simulation is launched by this diagnostic.

## Verification and artifacts

Analysis took 0.89 seconds locally using existing arrays and records, under a ten-minute cap. Frozen revision: `0d607f4d8ee0ac269b0d2c8d84ed1155f10dbd5a`. Five synthetic checks passed. All 160 original receipts, 6,400 branch outcomes, bank inputs, candidate/future ordering, compact arrays and immutable input identities were checked. The independent audit enumerated all 70 directed half splits, reconstructed source gains and bootstrap intervals, checked the variance identity, rebuilt all nine distance matrices and neighbor errors, and verified the six frozen models against prediction arrays. No old test outcomes were loaded.

- [Protocol](PROTOCOL.md)
- [Comparison figure](comparison.png)
- [Full numerical results](results.json)
- [Independent audit](independent-verification.json)
- [Engineering checks](engineering-checks.log)
- [Launch record](launch.json)

Per-source effects, uncertainty estimates, distances, neighbor identities and errors are preserved under `runs/label-coverage-2026-10-31/analysis`. Earlier results and models are unchanged.
