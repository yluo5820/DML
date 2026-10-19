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

Submission status and the exact synchronized revision are recorded separately
in the submission receipt once Slurm accepts the job. Fresh CPU cohorts and
the detector-selection comparison follow the experiment plan; this allocation
does not yet establish detector effectiveness.
