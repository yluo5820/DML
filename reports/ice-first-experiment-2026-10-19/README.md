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

## Completed results checked October 21, 2026

CPU job **6390541**, at revision `d3171d84ae85f1749fac52f58adf8dc20fabc279`,
was accepted with `afterok:6390332`, no requeue, and cancellation on invalid
dependency. It completed all 64 calibration, 64 validation and 128 final-test
episodes, including the candidate branches. It then stopped during final scoring
at the configured pre-walltime TERM signal after **05:57:36** (Slurm `FAILED`,
exit 143:0). This was a CPU time-limit stop; GPU training had already succeeded.

CPU continuation **6411190** used the same frozen revision, saved cohorts and
locked selection, with four CPU cores, zero GPUs, a one-hour cap and no requeue.
It **COMPLETED** successfully (exit 0:0) in **00:22:11** on October 19.
Completed validation scoring was reused; unfinished final scoring was recomputed.
No additional GPU time was used. The full local suite passes **39 tests**,
including selection-before-test and score-integrity checks. See
[submission receipt](submission.json) and [workflow test log](workflow-tests.txt).

Both validation selection rules chose **diffusion loss**. Its validation failure
AUROC was 0.505 and candidate-selection success was 60.9%; RND's seed-averaged
values ranged from 0.435–0.466 and 34.9–42.2% across training budgets. Thus the
pilot's ranking mismatch did not reproduce in this selection cohort. Because
both rules chose the same configuration, their final paired contrast is
zero by construction. This is not evidence that the two selection criteria
are generally equivalent. See the
[selection receipt](cluster-results/comparison/selection.json).

The 128 fresh test episodes contain 768 candidate continuations. All episode
IDs are present, no queries were omitted, all 128 nominal replays are exact,
and all four reverse-order bank checks passed. Downloaded per-budget reports
match their saved SHA-256 receipts, and the locked selection is unchanged.

| Action choice | Test success | Failure AUROC |
|---|---:|---:|
| Original policy action | 53.9% (69/128) | — |
| Uniform random candidate (expected over bank) | 38.3% | — |
| Diffusion loss | 57.8% (74/128) | 0.539 |
| RND, 600 updates | 37.8% | 0.538 |
| RND, 3,000 updates | 41.7% | 0.533 |
| RND, 10,000 updates | 46.1% | 0.526 |
| Best candidate in hindsight | 86.7% (111/128) | — |

RND values average all three training seeds, without choosing a seed on the
test set. STAC monitoring AUROC is 0.541; logpZO seed-averaged AUROC is
0.494/0.531/0.498 at the three budgets. These observation/distribution monitors
are not used to rank arbitrary alternative actions.

Diffusion loss rescued 17 original failures but lost 12 original successes.
Its net gain is **3.9 percentage points**, with a paired episode-bootstrap
95% interval of **−3.9 to +11.7 points**: improvement over the original policy
is not established. Alternative actions succeeded in **42 of 59 original
failures**, so the candidate bank does contain substantial recovery opportunity.
The hindsight result uses observed outcomes and is not a deployable selector.

The pipeline now works end to end. The larger study did not reproduce the
pilot's seed-averaged detector-ranking reversal, and the primary frozen-choice
comparison is uninformative because both criteria selected the same method.
Longer RND training improved action-selection success while its mean monitoring
AUROC decreased slightly; that descriptive trend is not a significance claim.
A useful next analysis is to inspect harmful interventions and missed recoveries
on the development/validation data, then specify a new evaluation before further
testing. This experiment remains one task, one friction shift and one realized
continuation per candidate.

See [final result](cluster-results/comparison/result.json) and the complete
per-budget reports under `cluster-results/comparison/test-scores-*`. The original
generated reports retain a legacy limitation phrase about a "CPU training
budget"; their metadata and CUDA receipt correctly record H200 training and CPU
evaluation. Downloaded reports are preserved unchanged for hash verification.

The final remote artifact is
`/home/hice1/yluo432/dml-runs/can-training-2026-10-19/comparison/README.md`,
with `result.json` alongside it.
