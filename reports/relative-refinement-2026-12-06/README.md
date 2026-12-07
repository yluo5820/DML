# Relative-improvement scorer and fresh comparison

**Collection complete; verification pending.** All **64/64** fresh states finished at **12:06:57 Eastern on December7**. Original GPU job7603107 exited at12:10:29 after its final audit raised `Raw run changed during audit`. The audit's own warnings were routed to `logs/workflow.log` inside the tree it checks. A controlled reproduction confirms this failure mechanism; the original before-inventory was not saved, so it does not establish the full original changed-file list. No audit checks are waived.

**Recovery:** CPU-only job **7619371** started at **12:40:04 Eastern**, rerunning the exact frozen auditor with reports/logs outside the preserved raw run, in the pinned Linux environment. It requests2CPUs,16GiB,45minutes; even the full retry fits within the original cumulative12-hour ceiling. No new trials, training, model/protocol or numerical-tolerance changes. All original failure records remain intact. The full PAX download is underway. [Failure/status receipt](status-20261207-1236.json) · [Diagnosis](audit-recovery-diagnosis-20261207.json) · [Audit recovery launch](audit-recovery-launch-20261207.json). No fresh findings are certified yet.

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

Actual allocation began at08:25:56Eastern on December7. The allocated-node full-horizon runtime gate passed:9.83hours projected including reserve against11.57hours remaining. The storage gate projects8.24GB and4,262inodes within the usable allocation. A09:47live quota check still leaves11.29GiB and5,893inodes. No shortened cohort or resource modification was made.

Verification covers source/training disjointness, raw development hashes, independently reconstructed feature means/paired labels/ridge equations, portable inference, complete source IDs, pre-action locked scores/choices, native-controller conversion, exact replay/order, duplicate commands and all fresh outcome statistics. CUDA Transformer FFNs use the explicitly verified tanh GELU reference for the pinned Torch 2.11.0+cu128 path; the FIERCE adapter retains erf GELU. Original numerical/physical criteria are unchanged.

[Training protocol](training-protocol.json) · [Evaluation configuration](../../configs/relative_refinement_2026-12-06.json) · [Previous diagnostic](../refinement-family-diagnostic-2026-12-06/RESULTS.md)

## Local readiness

Both frozen heads selected lambda 1 from the prespecified grid. The relative heldout MSE is 0.034809 versus 0.034821 for predicting zero improvement: a weak development signal, not evidence of a fresh utility gain. Training took 8.94 seconds. The independent audit reconstructs raw training features, paired labels, source weights, scaling and ridge normal equations. All 40 development banks pass candidate-order, duplicate-command, nominal-zero and declared-input checks.

[Model manifest](model-manifest.json) · [Cross-validation](cv-results.json) · [Training audit](training-independent-audit.json) · [Inference engineering](inference-engineering.json) · [Independent inference audit](inference-independent-audit.json) · [Integration tests](local-tests.json) · [Runtime/storage checks](runtime-storage.json).

Collection finished at12:06:57Eastern, close to the measured forecast. The original final audit reached its final whole-run hash-stability guard and stopped, so the earlier verified-results estimate is conditional on recovery. A predecessor CPU audit took532seconds including setup; the fresh64 standalone audit is tentatively10–20minutes after its12:40start, followed by download verification and independent statistics. There is no passed final audit yet. The original GPU job used13,473seconds; a full45-minute CPU rerun would bring cumulative allocation to16,173seconds, below43,200seconds. The original run will retain its failure status alongside the separate recovery evidence.

The [fresh64 candidate-size secondary analysis](../candidate-set-size-fresh64-2026-12-07/README.md) is fixed before outcomes. It reuses the full banks only after parent verification, adds no trials, and leaves the relative-head primary and matched-absolute comparison unchanged.
