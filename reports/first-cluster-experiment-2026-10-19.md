# First ICE experiment: training adequacy and detector selection

Status checked October 21, 2026: the experiment is complete. H200 training job **6390332** completed all six fits in 01:06:29 (1.1081 GPU-hours). After CPU job **6390541** hit its time limit during final scoring, CPU continuation **6411190** completed in 00:22:11 with zero GPUs. Both validation selection rules chose diffusion loss, which achieved 57.8% test success versus the original policy's 53.9%; the gain's paired 95% interval spans zero. The executable evaluation protocol is in `configs/ice_experiment.json`; configuration choices were saved before final-test collection. See [results and execution receipts](ice-first-experiment-2026-10-19/README.md) for the full comparison and interpretation.

## Question and motivation

Does the mismatch between predicting policy failures and choosing useful alternative actions persist after more adequate detector training, on fresh episodes?

The local hard-Can pilot produced 13 nominal failures in 32 episodes and successful alternatives in nine of those failures. Diffusion-loss selection succeeded on 18/32 episodes; the three RND fits succeeded on 14–15/32, versus 19/32 for the original action. RND had better failure AUROC than diffusion loss in this small cohort. This is a preliminary observation, not an established ranking reversal. All learned fits received only 600 updates; the flow-model validation losses were still improving. Longer training addresses a concrete limitation before expanding the task or architecture.

See the [completed pilot report](can-friction-baselines-2026-10-16/README.md) and its frozen protocol. The already-inspected seeds 4000–4031 remain pilot evidence and engineering regression cases, not the new final test.

## Fixed task and execution architecture

- Keep the released, frozen Can Diffusion Policy, its EMA weights, normalization and 100-step DDPM sampler. Do not retrain the robot policy in this experiment.
- Keep native MuJoCo/robosuite, friction multiplier 0.07, a single source at control step 40, eight executed actions and the same 400-step episode deadline.
- Keep all six candidates in `recovery_v1`, including both additional policy samples, the two translations and the gripper edit. Keep every sampled source, including all-fail or all-success banks.
- Run simulation and policy inference on CPU. Run RND and logpZO training on one H200. Existing CPU scoring can consume GPU-trained weights after a checked CPU export.
- Cache natural trajectories and branch outcomes once, then score the same data with every detector. Preserve source-episode grouping and common continuation randomness.

The CPU adapter, CUDA training port, resumable optimizer checkpoints and expanded evaluation protocol are implemented. CPU and actual CUDA checks passed, including exact same-device resume. Existing `cluster/bootstrap.sbatch` and `cluster/pilot.sbatch` remain legacy BC-RNN smoke scripts. Current launchers are `cluster/train_baselines.sbatch` and the CPU-only `cluster/compare_baselines.sbatch`.

## Data and separation

| Purpose | Episodes / seeds | Use |
|---|---|---|
| Detector fitting | Existing successful episodes among 1000–1059 (59 episodes) | Same nominal-friction, positive-only training data as the pilot |
| Training validation | Existing 1060–1079 (20 successful episodes) | Select checkpoints by the detector's own validation objective |
| Fresh alarm calibration | 64 episodes, 6000–6063 | Set thresholds from successful hard-condition episodes only |
| Detector-selection validation | 64 episodes, 7000–7063 | Natural outcomes plus six branches per source; select configurations |
| Final evaluation | 128 episodes, 8000–8127 | Collect and evaluate only after configuration choices are recorded and frozen |

These new ranges are reservations in a draft plan, not collected data. Keep them out of debugging. Use previously inspected development episodes for engineering checks. Never rebalance by selecting failures, drop an episode because no candidate succeeds, or change the physics/bank after inspecting the new final test. Record episodes that terminate before the fixed query time rather than silently replacing them.

This totals 192 new branch sources, 1,152 candidate outcomes and 64 additional calibration rollouts. Nominal replay and candidate-order checks add simulation work beyond these counts. The cohort sizes are a modest initial budget, not a power guarantee; 128 test episodes still have limited precision.

## Training comparison

Train the released RND and flow/logpZO adaptations with seeds 11, 22 and 33. Start fresh with the same batch size 8, Adam learning rate 1e-4, episode-uniform sampling, frozen normalizer and original architecture. Use FP32 initially, without mixed precision or TF32, to keep the numerical port easy to audit.

Use one training trajectory per method and seed, with budgets at 600, 3,000 and 10,000 updates: 4,800, 24,000 and 80,000 sample presentations. Preserve the best positive-validation checkpoint available **within each budget**. Keep validation windows and flow-validation random draws fixed. Never use hard-condition failure or branch labels to fit these positive-only detectors.

Report training curves, selected update, runtime, memory, and all three random seeds. Treat seeds as replicates, not configurations to cherry-pick. If 10,000 updates still does not stabilize validation, report that limitation; do not call this a reproduction of the original paper's training schedule. More updates on the same small dataset may overfit and are not a substitute for broader data.

Keep expected diffusion loss (100 common noise draws) and STAC (eight samples per time, one overlapping future slot) unchanged. LogpZO and STAC remain monitoring baselines; their native inputs do not rank arbitrary actions at the same state.

## Evaluation and the main comparison

1. Report natural failure AUROC, average precision, and detection/false-alarm counts at the fixed step-40 prefix. Keep the existing successful-episode calibration rule targeting 10% false alarms; report its finite sample resolution and achieved test rate.
2. For RND and diffusion loss, report selected-action success, paired improvement over nominal and random choice, rescues, lost successes, and informative-pair accuracy. Include hindsight headroom. Bootstrap by episode, never by individual candidate.
3. On selection-validation episodes, choose among RND at the three training budgets and unchanged diffusion loss in two ways: highest natural failure AUROC, or highest selected-action success. Average the RND validation metric across its three fitted seeds. Use a predeclared tie order: diffusion loss, then RND with the smaller training budget. Keep logpZO and STAC outside this candidate-selection comparison.
4. Freeze both choices before final collection. Evaluate both on the same final episodes; retain all three RND seed results and their average if RND is chosen. Compute the paired difference in selected-action success with episode-level uncertainty. Report the extra 64 × 6 validation branch-label budget required by utility-based selection.

The primary contrast is the final utility difference between the two selection rules. Agreement, no improvement, or wide uncertainty are valid results. Four configurations across two candidate-capable families cannot establish a universal relationship between detector rankings and control utility.

Single-continuation binary outcomes remain a limitation of this first comparison. Before broader claims, add separately specified continuation-RNG replicates on a uniformly selected subset; that needs an engine extension and must not be represented as already supported.

## First allocation and practical budget

The live inspection confirmed account `coc`, QoS `coc-ice`, H200s in `ice-gpu`, a 16-hour GPU partition limit, and a QoS limit of 960 GPU-minutes per job. `ice-cpu` is available with an 18-hour partition limit. Python 3.11.7, Git and rsync are available on the login host. The proposed parent directory is writable; the DML checkout is absent. Shared-filesystem free space is not a verified personal quota.

Propose **one H200, two CPUs, 16 GiB host memory, at most four hours** for the first training allocation. Run preflight and training sequentially in that allocation to avoid a second queue wait just for a smoke test. This is a spending cap, not a runtime forecast. Stop if preflight fails. A short measured profile must project all six fits, validation and checkpoint writes within the remaining wall time with at least 20% headroom; otherwise exit and revise the resource plan before proceeding. Save resume state regularly and before termination.

For collection, use a separate CPU allocation with four single-thread workers and initially at most six hours. Use disjoint episode shards and one writer per output. Profile a development shard first; the Mac timings do not establish ICE throughput. The existing shard-combination and replay machinery can be reused, but CPU allocation guards and submission scripts need to be added. Scoring should also run on CPU first so GPU time is spent on training.

## Required implementation and acceptance checks

1. Add explicit device handling to `scripts/train_can_baselines.py`: models, batches, flow noise/times and validation generators on the intended device; record CUDA/driver versions, deterministic settings, timing and memory. Keep the simulator's CPU restriction intact.
2. Add atomic resumable training state: model, optimizer, step, sampler and Torch RNG state, best-within-budget checkpoints, and manifest identity. Verify that an interrupted/resumed fit reproduces an uninterrupted fit on the same device. Existing best-weight files are insufficient for exact continuation.
3. Check CPU/GPU forward losses, risk scores and gradients on identical fixed tensors and random draws, including the released flow padding helper. Set and record numerical tolerances before research evaluation. Verify frozen RND targets, finite scores, and CPU reload of GPU-trained weights. Do not expect CPU and CUDA stochastic trajectories to be bit-identical.
4. Install the pinned diffusion/baseline stack into a separate DML environment, including CUDA-enabled PyTorch and robomimic. Validate dependency imports and asset/source hashes. The old bootstrap installs neither the full baseline stack nor CUDA by default.
5. Generalize the evaluator and auditor to accept explicit split manifests, training budgets and a separate detector-selection phase. The Oct16 auditor has hardcoded cohort assumptions. Require complete cohorts, no split overlap and locked selection choices before final evaluation.
6. Re-run fresh-reset restore, nominal replay and reversed candidate-order checks on the cluster CPU backend. Require exact within-host replay as in the existing adapter; investigate failures instead of relaxing tolerances to get a passing run. Cross-platform trajectories need not match the Mac bit-for-bit.

## Code and asset synchronization

Keep local development as the source of truth. The local repository currently has no remote. A private bare Git repository on ICE can serve as the synchronization remote, with a separate checkout at `/storage/ice1/9/8/yluo432/dml-pilot`; this avoids requiring a new hosting service. Create it during setup, push tested commits, and check out a fixed revision before each job. Never update a checkout while its jobs are running.

Git excludes datasets, weights, upstream checkouts and run outputs. Transfer the approximately 3.8 MiB existing natural-rollout training dataset separately with a file-hash manifest; verify pinned public assets using `configs/diffusion_assets.json` and the existing fetcher. Preserve the original manifest and data hashes. Do not transfer the Mac virtual environment or reuse VLM's environment. Retain logs, resolved dependencies, code revision, Slurm accounting, all checkpoint-selection traces and result hashes with each run. Reserve space for model/optimizer states and budget checkpoints; check personal quota before setup.

The first scientific deliverable is a training-budget comparison plus the two frozen detector-selection choices, followed by their fresh test evaluation. Results use the home directory and disposable compute-node environments because the main storage quota is nearly full; the user approved this layout. A private Git remote now exists on ICE. Each queued phase uses its own fixed checkout, so evaluation changes cannot alter the training job's source.
