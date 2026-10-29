# Constructive critic: completed fresh-test result

**October 29 follow-up:** [Training and data diagnosis, proposal alignment, and the next experiment](../constructive-critic-diagnosis-2026-10-29/README.md). The follow-up finds severe training-to-test generalization failure and clarifies that the hindsight opportunity below is based on single realized continuations, not verified differences in expected action quality.

**The proposed gated pairwise critic did not improve success in this experiment.** It and the original policy both succeeded in 79 of 128 fresh test situations (61.7%). The paired gain is 0.00 percentage points, with a 95% episode-bootstrap interval of **−6.25 to +6.25 points**. This is no demonstrated improvement, not proof that the methods are equivalent.

The full workflow finished at **23:24:46 Eastern on October 28**, 53 minutes 28 seconds after the allocation started. It used 16 CPU cores and no GPU. Training, validation selection, fresh collection, baseline scoring and reporting all completed; the supervisor recorded exit code zero. The eight-hour limit was a ceiling, not the actual application runtime.

## Complete comparison

Every method below uses the same three policy-generated candidates in all 128 episodes, seeds 9000–9127. Random selection is an exact expectation over this observed bank; its counts are expected values, not another sampled rollout. Hindsight uses outcome labels and is not deployable.

| Method | Success | Replacements | Rescued failures / lost successes | Gain vs nominal, percentage points (95% paired interval) |
|---|---:|---:|---:|---:|
| Original policy | 79/128 = 61.7% | 0 | 0 / 0 | Reference |
| Uniform random, expected | 81 equivalent = 63.3% | 85.33 expected | 12.33 / 10.33 | +1.56 [−3.65, +6.77] |
| Diffusion loss | 86/128 = 67.2% | 94 | 17 / 10 | +5.47 [−2.34, +13.28] |
| Binary-only critic, ungated | 77/128 = 60.2% | 92 | 11 / 13 | −1.56 [−9.38, +5.47] |
| Binary-only critic, gated | 80/128 = 62.5% | 67 | 8 / 7 | +0.78 [−4.69, +6.25] |
| Pairwise critic, ungated | 78/128 = 60.9% | 94 | 11 / 12 | −0.78 [−8.59, +6.25] |
| **Pairwise critic, gated: primary method** | **79/128 = 61.7%** | **57** | **8 / 8** | **0.00 [−6.25, +6.25]** |
| Hindsight opportunity bound | 107/128 = 83.6% | 28 | 28 / 0 | Not an executable comparison |

The gated pairwise critic's other prespecified comparisons are:

| Reference | Pairwise-minus-reference gain, percentage points | 95% paired interval |
|---|---:|---:|
| Uniform random expectation | −1.56 | [−6.77, +3.39] |
| Diffusion loss | −5.47 | [−12.50, +1.56] |
| Matched gated binary-only critic | −0.78 | [−4.69, +3.13] |

Diffusion loss has the highest success point estimate among executable methods in this cohort, but its interval versus nominal includes zero. No multiplicity-adjusted significance claim is made for the secondary comparisons.

## What the result means

The proposed gate was active: it replaced 57 of 128 nominal chunks (44.5%). The null result therefore is not an always-abstain solution. Its eight rescues were exactly offset by eight lost successes. Relative to ungated pairwise selection, gating reduced replacements from 94 to 57, removing four harmful switches but also three rescues, for one additional success overall.

There was realized outcome diversity: 28 of the 49 nominal failures had a successful alternative in the recorded continuation. Thus the negative result cannot be explained by every recorded candidate being unsuccessful. The learned score did not reliably identify those observed opportunities. Repeated continuation seeds are still needed to establish whether the differences represent stable advantages in success probability.

Both validation-selected critics achieved 36/64 successes versus 31/64 for the nominal action. The binary-only threshold was 0.5 and the pairwise threshold was 1.0, with disagreement penalty 1.0. Those validation gains did not carry over convincingly to the fresh test cohort. Neither thresholds nor weights were changed after seeing these results.

The diagnostics again distinguish recognizing difficult situations from selecting better actions:

| Score | Natural failure AUROC | Within-situation pair accuracy on 52 informative banks |
|---|---:|---:|
| Diffusion loss | 0.538 | 0.558 |
| Binary-only critic | 0.655 | 0.462 |
| Pairwise critic | 0.637 | 0.490 |

These are descriptive point estimates, not a new confirmed H1 result. The pairwise objective provides no demonstrated advantage over the matched binary-only objective here. One task, policy, friction condition, intervention point and realized continuation per candidate remain substantial limits. Intervals reflect episode variation conditional on the fixed fitted ensembles; they do not include training-data or fitting uncertainty. This study does not establish equal-cost branch-label efficiency or transfer to unseen intervention families.

The experiment now provides a complete constructive-method result, including a negative outcome, rather than only an off-the-shelf detector comparison. Further method changes should use development data and a new held-out evaluation. This 128-episode test should not become an iterative model-selection set.

## Verification and artifacts

- Training used 256 situations/768 branch labels; validation used 64 situations. The original, previously inspected cohorts were explicitly reclassified as development data for this study.
- All 96 newly collected training, 32 new validation and 128 fresh test episodes are present. All 256 nominal replay checks are exact. Each cohort has 16 complete reverse-order bank checks, and every source snapshot matches its recorded hash.
- Local verification checked 1,145 recorded input-file hashes, all seven declared evaluation-file hashes, the protocol, the development data, six model checkpoints and the frozen gate receipt. It reconstructed the development/test features and labels from saved sources.
- Reloaded models reproduced every action decision exactly. Cross-platform float32 logit differences were below 0.000009; this numerical tolerance is separate from the exact simulator replay checks.
- All reported decisions, success/rescue/loss counts and paired bootstrap intervals were recomputed. A separate read-only review independently confirmed the statistics. No additional fitting or test-based tuning was performed.

The [verification receipt](verification.json) and [verification script](verify_download.py) document these checks. The untouched generated [result](cluster-results/evaluation/result.json), [report](cluster-results/evaluation/README.md), [model selection](cluster-results/models/selection.json), [training summary](cluster-results/models/fit_summary.json), and [supervisor completion record](cluster-results/supervisor_status.json) are retained alongside the report. Full downloaded snapshots, trajectories, model weights and prediction arrays remain in `runs/ice-constructive-critic-2026-10-28/`; their hashes are retained in the versioned receipts.

Slurm accounting was still showing `RUNNING` during controller delays at the first post-completion checks, despite the saved workflow and supervisor completion records. A direct check on the allocated node confirmed that both experiment processes had exited and the disposable environment had been removed; see the [cleanup receipt](cleanup.json). Application completion is established by those records and verified final artifacts; final scheduler accounting must be distinguished from the application runtime above.
