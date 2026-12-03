# Independent visual reconstruction: assumptions and claim boundaries

The user authorized proceeding with Foresight and explicitly authorized a custom, paper-inspired FIERCE reconstruction on November 3. Author artifacts are helpful but no longer a dependency for this engineering work. Original paper specifications remain preserved in `paper-specifications.json`; the choices below belong to our implementation.

## Foresight: retained structure and declared choices

| Item | Implementation choice | Reason / limitation |
|---|---|---|
| Visual representation | Official frozen V-JEPA 2-AC ViT-Giant encoder; explicit public `vjepa2-ac-vitg.pt`; strict weight loading; record full checkpoint hash | Retains the stated backbone. Avoids the pinned hub loader's localhost URL. |
| Image preprocessing | RGB uint8; 256×256 bilinear antialiased resize; ImageNet channel normalization | No random image augmentation in engineering. Agentview orientation was inspected; one unrecorded first-draw warm-up precedes recorded images. Geometry is recomputed on separate MuJoCo data; live physics is unchanged. |
| Frame encoding | Each observed image is duplicated into a two-frame clip, encoded independently, then token-wise LayerNorm | Follows upstream AC training, avoids encoding future frames into earlier queries. Foresight does not fully specify this alignment. |
| Prediction context | Up to eight real observed frames, without invented left padding; one known executable command per context position | Eight predictor input frames may require a ninth image as the final training target. Short prefixes remain short. |
| Predictor | Fresh 24-layer / width-1024 / 16-head upstream AC predictor, 256 spatial tokens per frame, 1408 output features | Retains the stated scale. Eight encoded frames use 16 pre-tubelet positions in the upstream constructor. |
| State/extrinsics | Upstream state inputs are constant zero vectors; extrinsics disabled | Keeps the intended image/action interface. The zero-token bias can be learned; no privileged state or unknown future state is supplied. |
| Engineering actions | Native Square-Narrow seven-dimensional commands, one control step at 20 Hz; record actual executed commands and timestamps | A simulator/interface check on a convenient released policy, **not** a LIBERO replication. No policy action rescaling or old Can checkpoint substitution. |
| Training alignment | One-step teacher-forced next-latent L1 plus two-step autoregressive L1, both on normalized features | Mirrors the released upstream loss. Autoregressive context uses its own first prediction; next real image is only a detached target. |
| Causal failure head | Stated 1408→256 projection, two layers, four attention heads, FF1024, dropout .1; choose GELU; sinusoidal position; pre-norm | GELU, default PyTorch initialization and normalization epsilon are reconstruction choices. |
| Terminal labels | Uniform query weighting within an episode, then equal episode weighting for initial reconstruction | The paper's unspecified early-detection weighting is not guessed or tuned on test outcomes. This difference must appear in any eventual result. |
| Candidate use | Not part of native monitoring validation; a separate frozen adapter must represent **all** commands in a proposed chunk | The per-command interface rejects a chunk rather than silently scoring only its first command. The autoregressive full-chunk adapter is implemented and unit-tested for branch/order isolation and sensitivity to the final command; real visual/GPU selection validation remains pending. |
| Calibration | Band algebra implemented; scale estimator, time alignment and alpha selection must be locked with the data protocol | No calibrated-coverage or detection-performance claim from these engineering tests. |

The scientific recipe will retain the paper's 200 predictor epochs and 300 detector epochs as the intended starting specification, subject to measured feasibility **before** a run is frozen. Engineering uses a physical microbatch of two and three optimizer steps solely to measure cost and exercise gradients. It does not silently substitute three steps for scientific training. Effective batch size, accumulation, training splits and checkpoint rules must be frozen with the eventual scientific protocol.

For native reproduction, the main LIBERO table requires the paper's pi0-FAST policy setting. A new Square-Narrow diagnostic is a different task, even with the same visual architecture. Native monitoring validation and common-task action selection will be separate result claims. The existing published-record recount and fresh native Mulligan checks remain intact.

## FIERCE-inspired shared-vision adaptation

**Display name: “FIERCE-inspired progress–risk evaluator (our adaptation).”** Do not abbreviate a result row to “FIERCE” or present it as the authors' checkpoint.

The first implementation deliberately shares the frozen V-JEPA visual backbone and action-predictor interface with our Foresight reconstruction. This controls one representation difference when studying the added feedback signals. It is a substantive departure from the paper's Cosmos observation/language encoder, not an equivalent replacement claimed on architectural grounds.

- Observed-history progress: its own two-layer causal visual head. It never receives the current candidate prediction.
- Predicted-history failure risk: a separate two-layer causal head, with an explicit learned embedding of the remaining horizon fraction. It receives past/current action-conditioned predictions.
- Implemented objectives: masked progress regression, preference ranking, episode-normalized terminal-failure loss, matched-pair risk ranking, and stop-gradient dynamics loss. Loss masks must certify usable supervision; unknown labels and partially executed prefixes are not converted to negative labels.
- The paper's potential-based progress / risk / terminal reward expression remains separately implemented and tested. No SAC/RLPD policy refinement has been run or claimed.
- This initial adaptation omits general RBM1M/Robometer pretraining, language conditioning, Cosmos and LoRA. It is consequently task-specific. Dense progress supervision and coefficients have **not** yet been assigned for a scientific run. Engineering uses explicitly synthetic labels only to test gradients; elapsed time is not silently declared physical progress.

The adaptation is useful for a component-transfer experiment, but a loss or success-rate difference cannot establish why the full published FIERCE system works. We will report supervision and compute differences and retain the native Mulligan critic's value semantics instead of calling it a failure probability.

## Engineering gate and next scientific gate

Engineering IDs **61990–61991** are reserved and excluded from all future train/validation/calibration/test estimates. The first GPU allocation is bounded at **two hours, one H200, eight CPUs, 64 GiB**, including setup. It checks exact replay with rendering enabled/disabled, exact pixel replay, strict pretrained weight loading, frame locality, full-size predictor forward/backward/optimizer behavior, exact causal masking, both readout gradients, memory and step time. No scientific performance is estimated and no fitted engineering weights are promoted to models.

The public backbone file is approximately 11.76 GB. It and the environment live in job-owned temporary storage; persistent outputs contain images, commands, source/model hashes, logs and verification only. No old artifacts are deleted. Local and cluster engineering attempts are separate, never overwritten.

After the gate, freeze a fresh visual-data protocol: policy/task/camera, whole-episode split IDs, candidate chunk encoding, complete versus truncated command masks, training/validation/calibration roles, progress supervision, loss weights, compute/storage estimates and source-level evaluation. The released Square-Narrow policy is the practical initial common-task candidate because its actor and critic already passed native checks; the existing Can state-only datasets are unsuitable. No test-set retuning or favorable-source filtering is allowed.

Sources: [Foresight paper](https://arxiv.org/html/2606.23085v1), [pinned V-JEPA source](https://github.com/facebookresearch/vjepa2/tree/204698b45b3712590f06245fbfba32d3be539812), [FIERCE paper](https://arxiv.org/html/2609.18651v1), [FIERCE release repository](https://github.com/ar-mine/FIERCE).


## November 6 local diagnostic specification

The local completion goal now has a frozen [small diagnostic protocol](../../configs/visual_baselines_local_2026-11-06.json) and [detailed interpretation boundaries](../paper-baselines-local-2026-11-06/README.md). This adds the native Square-Narrow data splits, native physical-stage progress labels (training supervision only), shared residual visual adapter, fixed training schedules, decision-point calibration and full-six-command transfer rule. It resolves those choices for this explicitly scoped adaptation without claiming they are recovered author settings. Canonical batch-one inference removes batch-shape-dependent MPS roundoff from the execution contract. All prior engineering/scientific records remain preserved; no old result is relabeled as a visual method result.


### Explicit differences from specified paper settings

The current pilot retains predicted-latent tokens, as specified in Foresight Equation 7. Some departures are deliberate diagnostic choices, not missing author details: the paper fits its predictor on all non-test splits, while this pilot uses training sources only; the paper estimates the band mean from successful calibration rollouts, while this pilot uses a separate training-success reference. The paper's time-varying alarm uses a greater-than-or-equal boundary; this fixed-query diagnostic uses the already declared strict-above convention. These differences limit any reproduction or coverage claim and do not change candidate ranking. The running protocol remains frozen. [Foresight, Sections 4 and Appendices 7–9](https://arxiv.org/html/2606.23085v1).

Rechecked November 6: [Foresight's project page](https://haoranzhangumich.github.io/Forsight_web/) still marks code TBD, and [FIERCE's repository](https://github.com/ar-mine/FIERCE) still contains a preparation README only. These observations support retaining the explicitly independent/custom labels; no author contact or new artifact dependency was introduced.
