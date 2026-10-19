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

H200 job **6390332** was accepted and queued at revision
`64387342951464d3c70dd145dc593f4c7417cdf0`. Automatic Slurm requeue was explicitly
disabled after submission (the scheduler initially defaulted it on); future
launchers include `--no-requeue`. No GPU results are available yet.

The CPU follow-through has a separate frozen checkout and a success dependency
on training. It requests four CPU cores, 16 GiB, six hours and **zero GPUs**.
It collects fresh calibration/validation episodes, evaluates all budgets,
locks both configuration choices, and only then collects the final test.
The final artifact is `comparison/result.json` with a readable summary and
per-budget reports. Failed or incomplete training prevents this phase from
running. A failed dependency cancels the CPU job instead of leaving an orphan.

## Submitted workflow

CPU job **6390541**, at revision `d3171d84ae85f1749fac52f58adf8dc20fabc279`,
was accepted with `afterok:6390332`, no requeue, and cancellation on invalid
dependency. The latest observed states are training pending for priority and
comparison pending for dependency. The full local suite passes **39 tests**,
including selection-before-test and score-integrity checks. See
[submission receipt](submission.json) and [workflow test log](workflow-tests.txt).

No new cluster results exist yet. The final remote artifact will be
`/home/hice1/yluo432/dml-runs/can-training-2026-10-19/comparison/README.md`,
with `result.json` alongside it. GPU checks remain mandatory inside the job.
