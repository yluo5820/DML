# First ICE training allocation

The authorized allocation is one H200 for at most four hours, including setup,
correctness checks and profiling. Its scientific work is RND/logpZO training
with seeds 11, 22 and 33 and checkpoints selected within budgets of 600, 3,000
and 10,000 updates. The robot policy and simulator behavior are unchanged.

## Local validation

- 35 unit tests passed, including interruption/resume with stochastic losses,
  dropout, optimizer state, validation traces and multiple budget exports.
- Real released RND and logpZO architectures passed interrupted/resumed versus
  uninterrupted training checks through the production training loop on CPU.
  Both also passed checkpoint reload and score checks. See `cpu-preflight.json`.
- The CPU preflight used only two profiling updates and an unrestricted local
  engineering deadline. Its `passed` status does **not** verify CUDA or promise
  that the full experiment fits four hours on CPU. CUDA checks and a 100-update
  throughput profile run inside the H200 allocation before research training.
- Numerical tolerances are fixed before running CUDA: loss/score rtol 1e-4,
  atol 1e-5; gradient rtol 3e-3, atol 1e-5. Same-device resume requires exact
  equality, including optimizer and random-generator state.

## Storage and reproducibility

The input bundle contains 203 hash-checked files and two pinned source trees.
Code synchronizes through a private bare Git repository on ICE. The compute
checkout is pinned to a commit; source must not be updated under queued jobs.
Main ICE storage had about 2.4 GiB free under the user's quota, so the user
approved a disposable compute-node environment and persistent results under
`~/dml-runs`. A completed fit releases optimizer state but retains all budget
weights. Budget directories hard-link the same exported files to avoid copies.

The job stops before full training if numerical/replay checks fail or measured
training plus validation/checkpoint writes cannot fit the remaining time with
20% headroom. Signals and the internal deadline preserve incomplete training
state. There is no automatic second GPU allocation.

H200 job **6390332** completed at revision
`64387342951464d3c70dd145dc593f4c7417cdf0`. Automatic Slurm requeue was explicitly
disabled after submission (the scheduler initially defaulted it on); future
launchers include `--no-requeue`. Total elapsed time was **01:06:29**, or
**1.1081 GPU-hours**, including setup and preflight. All six RND/logpZO fits
(seeds 11/22/33) completed 10,000 updates and exported the three budget checkpoints.
CUDA loss/score/gradient parity, CPU export/reload, and exact same-device resume
checks passed. See [CUDA receipt](cluster-results/receipts/preflight-6390332.json)
and [training status](cluster-results/training/status.json).

The CPU follow-through has a separate frozen checkout and a success dependency
on training. It requests four CPU cores, 16 GiB, six hours and **zero GPUs**.
It collects fresh calibration/validation episodes, evaluates all budgets,
locks both configuration choices, and only then collects the final test.
The final artifact is `comparison/result.json` with a readable summary and
per-budget reports. Failed or incomplete training prevents this phase from
running. A failed dependency cancels the CPU job instead of leaving an orphan.

## Progress checked October 19, 2026

CPU job **6390541**, at revision `d3171d84ae85f1749fac52f58adf8dc20fabc279`,
was accepted with `afterok:6390332`, no requeue, and cancellation on invalid
dependency. It completed all 64 calibration, 64 validation and 128 final-test
episodes, including the candidate branches. It then stopped during final scoring
at the configured pre-walltime TERM signal after **05:57:36** (Slurm `FAILED`,
exit 143:0). This was a CPU time-limit stop; GPU training had already succeeded.

CPU continuation **6411190** uses the same frozen revision, saved cohorts and
locked selection, with four CPU cores, zero GPUs, a one-hour cap and no requeue.
It was observed **RUNNING**. Completed validation scoring is reused; unfinished
final scoring is recomputed. The full local suite passes **39 tests**,
including selection-before-test and score-integrity checks. See
[submission receipt](submission.json) and [workflow test log](workflow-tests.txt).

Both validation selection rules chose **diffusion loss**. Its validation failure
AUROC was 0.505 and candidate-selection success was 60.9%; RND's seed-averaged
values ranged from 0.435–0.466 and 34.9–42.2% across training budgets. Thus the
pilot's ranking mismatch did not reproduce in this selection cohort. Because
both rules chose the same configuration, their final paired contrast will be
zero by construction. The full per-method test results are still pending and
must be reported without retuning the frozen choices. See the
[selection receipt](cluster-results/comparison/selection.json).

The final remote artifact will be
`/home/hice1/yluo432/dml-runs/can-training-2026-10-19/comparison/README.md`,
with `result.json` alongside it. It did not exist at this progress check.
