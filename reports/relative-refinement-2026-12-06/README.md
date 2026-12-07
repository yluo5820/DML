# Relative-improvement scorer and fresh comparison

**Current access:** unavailable at approximately **09:44 Eastern on December 7** because the shared SSH control socket has expired. The job's current state and ETA cannot be verified. Last verified at08:14: job **7603107** was pending, with an08:51:52 backfill forecast; that forecast is now stale. Lost access does not imply job failure. Reconnect in the user's terminal with `bash /Users/yluo/.local/bin/ice-connect`. [Access check](access-check-20261207-0944.json) · [Last verified scheduler receipt](status-20261207-0814.json).

**Submitted:** December6 at21:46:14Eastern. Code is fixed at `07adc9ba220dd510659316c40900e2f5b3a1aea5`. One compatible GPU,12 CPUs,64 GiB,12 hours across `coc-gpu,ice-gpu`. Both heads and all64 fresh states are frozen. [Launch receipt](launch.json) · [Continuation record](continuation.json).

## Deployable intervention

The frozen learned policy still supplies the nominal six-command chunk at step 60 and resumes after the chosen chunk. GTDynamics and the verified controller conversion produce the same endpoint shifts and path bends as the completed pilot: eight translation-only variants per family, at 2.5/5 mm requested RMS, plus nominal and neutral replan. No task, timing, motion-size, continuation or physical-gate change is introduced.

The new head learns **improvement relative to executing nominal**, from paired candidate/nominal outcomes in the existing data. Let phi(s,a) be the mean of the frozen world model's predicted feature vectors for steps 61–66. A source-balanced ridge fit predicts

`relative(s,a) = w_relative · ((phi(s,a) − phi(s,nominal)) / scale)`.

The target is the average paired terminal-success difference, `mean_f[Y(s,a,f) − Y(s,nominal,f)]`. This fits new weights under a paired loss; it is not subtraction of nominal from an existing detector score. Nominal has exactly zero predicted improvement. Choose the maximum over all 18 logical slots, keeping earliest-slot ties; if no alternative exceeds zero, retain nominal. Scores are unbounded regression estimates and are not clipped or claimed to be calibrated probabilities.

The feature map already depends on pre-action history and the candidate through a frozen learned action-conditioned predictor. No actual post-action observation, future outcome or family ID enters the new head. Only the small ridge head is fitted; the actor, encoder, dynamics predictor and original critics/detectors remain frozen.

## Matched control and data separation

A second ridge head uses the same feature map, unique executable rows, source weights, scaler and candidate bank to predict absolute terminal success. It has an unpenalized intercept; the relative head has no intercept. This compares the paired/nominal-centered learning objective with an absolute-success objective, not a claim that changing a label alone is causal. Original native, Foresight-reconstruction and FIERCE-inspired selectors remain intact, including their family-restricted versions.

All 40 previously inspected pilot states (69000–69007 and 69100–69131) are explicitly reclassified as **retrospective development for this new model**. Their original results are preserved and are never counted as fresh evidence for the new head. Eight source-heldout folds select ridge strength from the fixed grid 1e-6,1e-4,1e-2,1 using heldout prediction MSE; the scaler is fitted only on each training fold. Exact ties prefer stronger regularization. Refit on all 40 after this fixed selection. Each source has equal total training weight, divided among its distinct executable candidates; repeated futures estimate labels, not additional independent training states. No informative-state filtering or utility-based tuning occurs.

The only new test cohort is **69200–69263: 64 fresh states × 8 paired futures 100–107**. The trained model, recipe, inputs and evaluation protocol are hash-frozen before submission. All 64 states, early successes and nominal fallbacks remain allocated. Deduplicate only bit-identical executable commands; logical-slot multiplicity remains in uniform expectations.

## Comparisons

Primary: relative-improvement selector minus nominal success, averaged within source then across 64 sources. Key secondary: relative-improvement minus matched absolute-success selector. Also report both learned heads versus original native/Foresight/FIERCE, native bend-only versus native union and nominal, all family restrictions, uniform expected, and the original Foresight-minus-uniform comparison. Keep rescues/lost successes, improved/worsened/tied sources, nominal-retention and out-of-range regression predictions, conditional concordance, and fixed query/planning costs. Bootstrap 10,000 source resamples,seed 2026120604; futures remain nested within sources.

Privileged opposite-half outcome selection and same-bank hindsight remain separately labeled diagnostics. They do not count as deployable performance. No new gate, optimizer, model selection or threshold tuning is permitted after fresh outcomes are available. Negative or inconclusive results are valid; 64 states do not guarantee precision for a small gain.

## Execution and verification

The exact full-horizon resource equations project 10.65 hours including engineering and a 30-minute audit reserve, before setup, using the prior allocated-node profile. The new 12-hour allocation ceiling includes setup; the prior experiment's eight-hour budget and outputs are separate and unchanged. Observed old science averaged 205.55 seconds/source, suggesting 3.65 science hours for 64 states, but that average does not replace the conservative launch gate. Node engineering must remeasure the complete new pipeline and fit the full cohort plus reserve before science.

Storage projections are 8.38 GiB / 4,598 inodes conservatively; pre-submission quota checks found 12.83 GiB / 7,448 inodes available. Request a 12 GiB output budget and 6,000 inodes, with 1 GiB / 512 inode reserves. Reuse immutable archived dependencies; install environment/caches only in job-owned node temporary storage. Preserve all existing artifacts. After upload, live quota still had 12.70 GiB and 7,433 inodes available. No existing artifacts were deleted.

At 08:14 Eastern on December 7, Slurm predicts the existing queued job will start at 08:51:52 today. This existing-job backfill estimate supersedes earlier hypothetical new-submission probes for ETA purposes; it remains subject to change. No shortened cohort or resource modification was made.

Verification covers source/training disjointness, raw development hashes, independently reconstructed feature means/paired labels/ridge equations, portable inference, complete source IDs, pre-action locked scores/choices, native-controller conversion, exact replay/order, duplicate commands and all fresh outcome statistics. CUDA Transformer FFNs use the explicitly verified tanh GELU reference for the pinned Torch 2.11.0+cu128 path; the FIERCE adapter retains erf GELU. Original numerical/physical criteria are unchanged.

[Training protocol](training-protocol.json) · [Evaluation configuration](../../configs/relative_refinement_2026-12-06.json) · [Previous diagnostic](../refinement-family-diagnostic-2026-12-06/RESULTS.md)

## Local readiness

Both frozen heads selected lambda 1 from the prespecified grid. The relative heldout MSE is 0.034809 versus 0.034821 for predicting zero improvement: a weak development signal, not evidence of a fresh utility gain. Training took 8.94 seconds. The independent audit reconstructs raw training features, paired labels, source weights, scaling and ridge normal equations. All 40 development banks pass candidate-order, duplicate-command, nominal-zero and declared-input checks.

[Model manifest](model-manifest.json) · [Cross-validation](cv-results.json) · [Training audit](training-independent-audit.json) · [Inference engineering](inference-engineering.json) · [Independent inference audit](inference-independent-audit.json) · [Integration tests](local-tests.json) · [Runtime/storage checks](runtime-storage.json).

The observed-workload estimate is 4–6 hours after actual allocation for setup, collection and node audit, with download and independent verification afterward. The 12-hour request preserves the conservative complete-cohort gate. The08:14 scheduler snapshot implied12:52–14:52Eastern node results if its forecast held, but access was lost before that start could be verified. Do not treat this as a current ETA; actual allocation and engineering/runtime/audit checks must be confirmed after reconnection. No duplicate or fallback run was launched.

The [fresh64 candidate-size secondary analysis](../candidate-set-size-fresh64-2026-12-07/README.md) is fixed before outcomes. It reuses the full banks only after parent verification, adds no trials, and leaves the relative-head primary and matched-absolute comparison unchanged.
