# Local completion of the three literature baselines

This is the active implementation goal authorized November 6. Mulligan uses the released native actor/critic. Foresight is an independent visual implementation with declared assumptions. The third method is explicitly **FIERCE-inspired**, not a reproduction of the missing Cosmos/Robometer evaluator or policy-training system. No positive result is required for completion.

## What is already verified

- Released Mulligan source/checkpoints, public-record checks, fresh native pilot, and local MPS full-horizon/order/replay checks were completed previously. See [native pilot](../mulligan-pilot-2026-11-01/INTERPRETATION.md).
- Completed H200 visual engineering was downloaded and independently audited; this is supporting evidence, not a local scientific result. See [receipt audit](../paper-baselines-2026-11-03/gpu-engineering-receipt-audit.json).
- The actual 11.76 GB V-JEPA 2-AC checkpoint is local, SHA256 `0b5e3c4bf77a473cd8c61d32fbd87b28cdbba043fb3b8267f3b8bcfb1d5b9e6b`. The pinned upstream source is `204698b45b3712590f06245fbfba32d3be539812`.
- Full local Apple-GPU engineering passed with the 1,012,173,952-parameter frozen encoder and 305,220,992-parameter predictor, float32 and no implicit CPU fallback. Three optimizer steps, exact temporal/candidate-order checks and readout gradients passed. Later microbatch-two steps took 7.09 and 6.41 seconds. These updates used engineering labels and did not create scientific models.
- The first local full-model engineering run imported the original separate FIERCE-inspired heads before the shared residual adapter was added. Its readout pass does **not** validate that later adapter. The shared adapter has separate CPU gradient/causality tests and will be exercised in real fitting.
- New collector engineering passed two full natural episodes and exact uninstrumented and instrumented replay on reserved sources 61990–61991. Images and native progress labels do not change the recorded physics or policy inputs. Engineering outputs stay excluded from fitting and estimates.

## Frozen small diagnostic

The machine-readable [configuration](../../configs/visual_baselines_local_2026-11-06.json) declares all source IDs, stages and choices before scientific collection. Square-Narrow uses the released seed-1 round-1 DIVL actor and N32 min-Q controller, one decision at step 60 and deadline 400. It is a shared task for implementation testing, not a recreation of Foresight's LIBERO table or FIERCE's policy-learning results.

Fresh independent sources are training 65000–65031, validation 65032–65039, calibration 65040–65055 and test 65056–65071. Natural train/validation/calibration episodes run to success or deadline. Test collection stops at step 60; outcomes wait until models and all choices are locked. Early successes remain in allocated test utility, are excluded only from conditional step-60 metrics, and are never replaced.

The action bank contains 32 native actor proposals, each six executable 7D controls. Every selector sees the same prefix and bank. Arms are native min-Q (also nominal), Foresight full-prefix minimum risk, FIERCE-inspired full-prefix minimum risk, one presampled uniform random slot, and the first proposal. Only the union of locked selected executable prefixes is run, with four paired continuation streams 100–103 and exact command deduplication. The uniform arm is a single random draw per source, **not** the exact full-bank uniform expectation. No hindsight estimate is available from unexecuted proposals.

### Data and learning

Actual RGB is recorded at steps 40–68, with exact per-command alignment. Inference slices only 40–60. The frozen full encoder supplies normalized 256-by-1408 tokens. The freshly initialized full action predictor uses 200 epochs on one fixed eight-transition window (52–60) per eligible training source, teacher-forced plus two-step autoregressive normalized L1. Microbatch two, gradient accumulation over all eligible sources, AdamW, fixed warm-up/cosine schedule, final epoch retained. Validation is recorded, not used to retune this schedule. This is small-data fitting; 200 epochs here is not the paper's data budget.

Risk history contains 20 causal one-step predictions for steps 41–60 plus six candidate-conditioned autoregressive predictions for 61–66. Each past prediction uses at most eight actual past frames. Candidate predictions use the actual prefix and known proposal only; future realized RGB, future policy outputs and terminal labels are never inputs. Spatial tokens are averaged for the causal readouts. Selection uses the final token's failure score, with earlier-slot exact ties. This full-prefix ranking is our transfer adapter, not an asserted native paper decision rule.

Both readouts use the documented 1408→256, two-layer/four-head causal Transformer with 1024-wide feed-forward blocks, GELU and dropout 0.1. They fit for 300 Adam epochs; the minimum validation terminal-failure BCE checkpoint is retained, ties earlier. Terminal labels are weighted equally within an episode and then across episodes. Foresight's unspecified early-detection weighting is not invented.

The FIERCE-inspired version adds observed-history progress, remaining-horizon input to predicted risk, and a shared trainable residual visual adapter (LayerNorm, 1408→256→1408 GELU, initially identity). Sharing allows progress supervision to affect the risk representation. Progress sees **only 21 actual frames**, not fictitious observations in candidate futures. Native physical reach/grasp/lift/hover stage rewards, with success=1, supply privileged **training labels only**, replacing unavailable Robometer supervision. Risk BCE plus progress MSE coefficient 1 is fixed before data. No elapsed-time pseudo-progress, fabricated preference pairs or paired-risk labels are used. The frozen foundation encoder is unchanged. This does not implement Cosmos, RBM1M pretraining, LoRA or SAC/RLPD.

Foresight's band uses training-success reference mean/scale and success-only calibration residual maxima at the fixed decision query, alpha 0.1. Insufficient calibration sources yield an explicitly unbounded band, not a forced finite threshold. Strictly above-band scores alarm; boundary ties do not. The adaptation fits a positive-affine logit calibration on the calibration split; a single-class split retains identity with an explicit unfitted status. Positive affine calibration cannot change candidate rankings.

### Interpretation and completion gate

Report all arms, source-average success, paired differences, rescues/losses and denominators. The 16 allocated test sources are the sampling units; four futures are nested. Native state/value inputs, visual inputs and progress supervision differ, so a ranking alone cannot isolate a paradigm's causal contribution. This small diagnostic establishes runnable interfaces and tests selected actions; it is neither a calibrated headroom estimate nor a claim of paper-scale accuracy, task transfer or superiority.

Completion still requires fitted/calibrated artifacts, real blind candidate choices and continuation outcomes, independent audit, reproducible local commands, and updated progress. A successful synthetic/unit or engineering pass alone is insufficient. Preserve every attempted artifact. Models, data and code identities are recorded; scientific collection uses an isolated source snapshot so ongoing development cannot change a running job.

### Numerical execution convention

An engineering comparison found 2.38e-7 maximum float32 MPS readout differences between batch-32 and batch-one inference. This is batch-shape arithmetic, not evidence of cross-candidate information flow. Candidate feature/scoring inference therefore uses a canonical batch of one, including nominal calibration scores. Reverse-order repeat scoring must match **exactly** at that fixed layout; exact replay/action checks remain unchanged. Training still uses its declared accumulated/full batches. This implementation convention was fixed before any visual fitting or held-out outcomes.

### Current run status

All 72 source records and all 1,512 encoded pre-decision frames passed independent integrity/alignment checks. The full predictor completed all 200 epochs at 23:10 Eastern November 6, in approximately 9h45m, before its original 01:26 cutoff. Its final checkpoint and complete training log passed [an independent completion check](predictor-completion-audit.json). Fitting code remains frozen at `2726ee8`; the continuation runner has started feature extraction for the readouts. Held-out action choices, outcomes and final verification remain pending.

The visual predictor receives the seven **recorded executable controller commands**, after native actor denormalization, with no test-fitted action transformation. This action interface, the per-controller-step image sampling and constant-zero auxiliary state tokens are declared reconstruction choices. Native actor/critic preprocessing retains its released normalization.

The first complete accumulated training epoch passed with finite training/validation losses in 115 seconds, supporting a rough six-to-eight-hour predictor estimate. Fixed split labels are train 25 success/7 failure, validation 5/3 and calibration 15/1; these counts were inspected after protocol freeze and training launch and did not change any choice. The calibration split's single observed failure limits empirical calibration assessment. Held-out test outcomes are still unknown.

The RGB collector's saved snapshots also passed exact continuation-worker compatibility checks on both excluded engineering sources: four workers reproduced the recorded full command continuations and two six-command prefixes reproduced in reverse branch order. This check used CPU physics and already recorded controls; it generated no new policy futures or held-out outcomes.

A local continuation runner will wait on the existing live predictor process, verify its full 200-epoch final artifact, then advance through the fixed feature/readout/calibration/locking stages, the trained-predictor gate, paired execution and independent audit. It cannot restart training, retry a failed stage or expand its budgets. Even a passed automated audit leaves final interpretation and delivery pending.

At 00:11 Eastern November 7, the original post-fit time guard stopped feature extraction with 68/72 complete files. All 68 passed integrity/alignment checks and were copied byte-for-byte into `completion-attempt2`; only sources 65068–65071 require further feature computation. [The recorded execution amendment](execution-amendment.json) gives this separate continuation 90 additional minutes for post-fit stages. No model, training schedule, scientific configuration, source, candidate, outcome rule or verification tolerance changed. The complete original attempt remains preserved.
