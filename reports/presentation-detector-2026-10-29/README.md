# Thursday morning detector experiment — launched 29 October 2026

The approved run started at 01:08:50 Eastern, on six local CPU workers. The ICE SSH connection responds but repeated scheduler queries timed out, so this uses the authorized local fallback. The Mac is on AC power and is kept awake only while the bounded supervisor is active.

The first 28 completed episodes averaged 13.18 seconds. The initial estimate is approximately one hour of collection plus training, scoring, and validation: **main results around 02:30–03:30 Eastern**. This is an estimate from early throughput, not a completion guarantee. The supervisor's hard cutoff is **07:08:50 Eastern**.

## What this experiment tests

Can a detector trained to predict the consequences of a proposed action identify future task failures better than an otherwise matched temporal detector?

This is **natural-rollout failure detection**. It does not measure a new policy's success, prove action-ranking capability, or reproduce the full FIERCE system. The earlier intervention experiment is retained as an illustrative framework demo.

All new runs use the frozen official Can Diffusion Policy on Panda, with the already validated 0.07 grip-friction multiplier. The image/GIF work is secondary and will not change this numerical experiment.

## Complete comparison

| Method | Inputs and mechanism | Training information | Role |
|---|---|---|---|
| State-only MLP | Two recent observations and elapsed time | New success/failure episodes | Does the current situation already explain risk? |
| Action-conditioned MLP | Same observations plus the proposed eight-action chunk | Same new episodes | Does the pending action add information? |
| Action-conditioned GRU | Causal history of observations and proposed chunks | Same new episodes | Does temporal context help? |
| **Predictive GRU** | Matched temporal model; also predicts the observation change after the executed chunk | Same new episodes plus observed transitions as auxiliary targets | Proposed prototype; primary comparison against the preceding GRU |
| Expected diffusion loss | Denoising error of the frozen policy on its pending proposal | Existing policy training | Diff-DAgger score adaptation |
| RND | Prediction error against a fixed random target network, conditioned on observation/action | Existing success-only rollout training | FAIL-Detect released network and score-wrapper adaptation |
| logpZO | Flow-based observation novelty score | Existing success-only rollout training | FAIL-Detect released network and score-wrapper adaptation |

MLP means a small feed-forward neural network. GRU means a recurrent network that remembers earlier inputs. Future observations are **training targets only**; model inference receives pre-action information only. Causality and matched GRU initialization are covered by executable tests.

The two GRU variants use identical architectures, initializations, data, optimizer, and stopping rules; the predictive auxiliary loss is the deliberate difference. Each supervised variant has three training initializations, seeds 11/22/33. The three logits are averaged for its reported ensemble.

The released RND/logpZO weights are the existing local **600-update** variants, trained on 59 successful nominal-friction rollouts and selected using 20 successful validation rollouts. They are not the larger 10,000-update cluster variants. Their input adaptation uses 46 low-dimensional observation features, and RND consumes the eight executed action slots. Their training budget and access to failure labels differ from our supervised models; the matched GRU comparison is the clean test of predictive supervision.

STAC/Sentinel is not included in the frozen core comparison. It remains part of the earlier pilot. FIERCE and Foresight are conceptual references, not reproduced numerical baselines in this run.

## Reading guide

1. **Foresight — closest conceptual reference for the new predictive detector.** Read the method overview to understand why representations of action consequences can help a causal failure detector. Our small low-dimensional model replaces its world-model representation machinery; it is not an official implementation or checkpoint evaluation.
   [Paper](https://arxiv.org/abs/2606.23085)

2. **FAIL-Detect — source of RND and logpZO.** Read the two-stage picture: turn policy inputs/outputs into an uncertainty or novelty score, then calibrate alarms using successful executions. RND is the random-target prediction-error baseline; logpZO is the released flow-based score. The released logpZO wrapper used here returns a squared transformed-observation norm, not an exact log likelihood. We evaluate fixed decision times, not the paper's complete sequential monitoring system.
   [Paper](https://arxiv.org/abs/2503.08558) · [Code](https://github.com/CXU-TRI/FAIL-Detect)

3. **Diff-DAgger — source of expected diffusion loss.** Read how the diffusion objective supplies an uncertainty signal and how the full paper uses that signal to request expert help. This run uses the scoring component, not its interactive DAgger training loop. The score adapter was checked numerically against the released loss implementation.
   [Paper](https://arxiv.org/abs/2410.14868) · [Code](https://github.com/sean1295/DiffDAgger)

4. **FIERCE — reference for using a learned detector to improve a policy afterward.** Its progress and failure evaluator provides feedback during reinforcement learning, and the final deployed specialist no longer needs that evaluator. This is relevant to the next policy-improvement stage. The linked repository currently contains only a placeholder README; we cannot call tonight's experiment a full reproduction.
   [Paper](https://arxiv.org/html/2609.18651v1) · [Repository status](https://github.com/ar-mine/FIERCE)

5. **Diffusion Policy — policy background, optional if already familiar.** This is the frozen action generator and continuation controller.
   [Paper](https://arxiv.org/abs/2303.04137)

## Dataset and evaluation

- Training: 1,024 independent episodes, seeds 20000–21023.
- Model selection: 128 episodes, seeds 22000–22127.
- Alarm calibration: 128 episodes, seeds 23000–23127.
- Fresh test: 256 episodes, seeds 24000–24255.
- Total: 1,536 episodes; no candidate branching is needed for this detection study.
- Predeclared evaluation times: control steps 40, 80, and 120, corresponding to 2, 4, and 6 seconds.
- Primary metric: failure AUROC at step 40.
- Primary contrast: predictive GRU minus matched action-conditioned GRU, with a paired episode-bootstrap interval.
- Secondary: average precision, observed failure recall and false alarms at a calibration-set 10% false-alarm target, and uncalibrated Brier scores for the supervised probability models.

Only still-active episodes are eligible at each pre-action checkpoint. Episodes that already completed successfully are listed as exclusions with coverage counts, not silently dropped. Thus later-time results are conditional on still being active.

Models use validation-based early stopping. The test cohort starts only after learned checkpoints and existing baseline hashes have been frozen. The inference program and development inputs are hash-checked at evaluation. The 2,000 bootstrap repetitions resample episodes; they quantify test-cohort uncertainty conditional on the trained ensembles.

## Deliverables and execution record

The presentation deliverable is a compact image or GIF of the branching setup, a detector comparison figure/table, and a brief statement of what the results establish. Additional Square/Lift images are optional illustrations, not evidence of detector generalization.

- [Approved frozen protocol](../../configs/presentation_detector_2026-10-29.json)
- [Workflow implementation](../../scripts/run_presentation_detector.py)
- [Detector implementation](../../scripts/presentation_detector.py)
- [Causality and fitting tests](../../tests/test_presentation_detector.py)
- Local run directory: runs/presentation-detector-2026-10-29.
- Collector source is archived from e86c1e9; the new workflow and detector files are copied into that immutable bundle and separately hashed.
- Five focused tests passed; real RND, logpZO, and diffusion-loss inference passed using an old engineering episode before launch.

No performance result is claimed until the allocated test cohort is complete and verified.

## Prepared illustration and final audit

The [three-panel Can illustration](demo/can-branching-demo.png) uses actual MuJoCo rendering of a saved state and the original pilot's recorded branch actions (seed 4004). Nominal continuation fails by 20 s; the alternative succeeds at 6.1 s. The example was selected after seeing those earlier outcomes and is explicitly labeled illustrative. It does not use the new detector test cohort or establish another performance result.

Both rendered trajectories reproduce the saved observations within a maximum absolute difference of 2.39 × 10⁻⁷, below the fixed 10⁻⁵ rendering-replay tolerance, and preserve the original terminal outcomes. Rendering itself leaves simulator integration state unchanged. The [receipt](demo/receipt.json) records the source snapshot and branch-file hashes. Individual stills are available in the same folder.

The [independent report helper](../../scripts/report_presentation_detector.py) is prepared to check all four complete cohorts, archived source and frozen artifact hashes, test collection after model freezing, every milestone's eligibility, rank-statistic AUROCs, and paired bootstrap intervals. It will generate the report and comparison figure only after the workflow is complete. These additions do not alter the frozen running bundle.

## Authorized continuation through 07:00 Eastern

The user has authorized autonomous analysis, presentation preparation, and scientifically justified follow-up experiments after the initial run finishes. The existing 15-minute heartbeat now continues beyond the initial experiment's completion. At completion it will create a presentation-preparation goal if none is active, or reuse the active goal. It will preserve a continuation record outside the frozen source bundle.

The first priority is to validate the original complete cohort and preserve a usable presentation packet: report, seven-method comparison figure/table, defensible conclusions with uncertainty, an editable slide deck with speaker notes and references, and the actual-simulation illustration. Negative and inconclusive findings remain valid presentation results. The original primary comparison remains fixed.

A follow-up may be launched without another confirmation only when it answers a worthwhile question connected to the proposal and its conservative estimate, including setup and queue time, finishes collection, training, and evaluation by **06:15 Eastern on October 29**. The final **07:00 Eastern** deadline reserves at least 45 minutes for validation and presentation assembly. Each round must record its rationale, fixed protocol, seed allocations, comparison, selection rule, resource plan, and estimated duration before launching. Changes motivated by the initial results require a separate fresh held-out cohort and are labeled exploratory; all attempted variants are reported.

Use the same heartbeat for subsequent rounds and avoid duplicate goals or monitors. Keep completed artifacts if an optional round fails or times out. Sync the presentation packet and supporting documentation/code through the private remote. The monitor stops after the final presentation delivery or a terminal blocker, rather than after the first completed numerical result. This authorization does not change the initial frozen protocol or its existing supervisor configuration.

## Evaluation recovery at 02:53 Eastern

All 1,536 episodes and all 12 selected model checkpoints completed. At 02:44, the scorer stopped after RND/logpZO inference because a NumPy query index made the diffusion-loss seed a NumPy integer, which PyTorch's generator rejected. No final test metrics had been saved.

Evaluation restarted at **02:53:20 Eastern**, with a one-hour supervisor cutoff at **03:53:20**, within the original budget. Monitor the same top-level status files and `runs/presentation-detector-2026-10-29/logs/evaluation-recovery-001.log`. The original failed status files and log remain under `evaluation-recovery-001/original-*`.

The recovery evaluator is a separate copy whose only change is converting the existing diffusion-loss seed to a Python integer. Its value and random draws are unchanged. A full scoring smoke check passed on calibration seed 23000, including the NumPy query index that triggered the error; no test data were used for that check. All data, selected models, and the original frozen source are preserved, and the recovery verifies their hashes before scoring. No training or model selection is repeated.

The audit helper also verifies the exact one-line source difference and recovery provenance. See [recovery receipt](evaluation-recovery.json), [smoke receipt](recovery-smoke.json), and [continuation status](continuation_status.json). The expected completion remains within the original 02:30–03:30 estimate, but evaluation must finish and pass the independent audit before claims are made.

## Verified completion and initial presentation packet (03:50 Eastern)

Recovered evaluation completed at 03:09:09. The independent audit passed for all 256 test episodes, all frozen references and the exact one-line recovery patch. See [RESULTS.md](RESULTS.md), [PRESENTATION_BRIEF.md](PRESENTATION_BRIEF.md), the editable [initial slides](presentation/DML-initial-results.pptx), and [speaker notes](presentation/speaker-notes.md). All ten exported slides were re-imported, rendered and visually inspected; native charts and tables pass the package checks. The initial packet is preserved before any optional follow-up.

The active continuation goal now prepares a fresh same-state action-utility evaluation under the fixed protocol in `configs/presentation_action_utility_2026-10-29.json`. Launch and completion records will be separate from the initial experiment. Private Git synchronization is pending because the shared ICE SSH session expired; local commits and work continue.
