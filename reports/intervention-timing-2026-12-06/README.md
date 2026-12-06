# Intervention timing in Square-Narrow

Completed December 6, 2026. **Simulator-informed selection improved observed
success by 1.56 percentage points over the native choice at both decision
times.** The earlier-minus-later difference was **0.00 percentage points**
with a paired 95% interval of **[−4.69, +4.17]**.

## Question and protocol

Does intervening at step 36 offer more improvement over the native policy
choice than intervening at step 60? The earlier full-bank diagnostic found
candidate-dependent mean outcomes on 27 of 128 sources at step 60. This
experiment checks timing while holding the policy and candidate construction
fixed. It complements the structured-refinement study, which changes candidate
construction at a fixed time. [Earlier full-bank findings](../visual-fullbank-2026-11-27/INTERPRETATION.md)

- The paired cohort consists of 24 fresh episode seeds, 70200–70223. Engineering
  seeds 70198 and 70199 were excluded. Both timing conditions used each seed.
- At each eligible decision, the released Square-Narrow Mulligan actor
  generated 32 six-command chunks. The evaluated bank contained the native min-Q choice and
  15 randomly ordered alternatives. Each candidate had eight paired futures
  under the frozen N32 continuation policy, with terminal success evaluated by
  step 400. The protocol allows up to 6,144 candidate continuations.
- The simulator-informed rule picked a candidate with four futures and measured
  it on the other four, then swapped halves and averaged. The 95% interval
  resamples whole episode seeds with 10,000 paired bootstrap draws.

## Results

| Selector | Step 36 success | Step 60 success |
|---|---:|---:|
| Native min-Q choice | 75.52% | 78.65% |
| Uniform expected choice | 74.35% | 79.36% |
| Simulator-informed, evaluated on separate futures | 77.08% | 80.21% |
| **Simulator-informed gain over native** | **+1.56 pp** | **+1.56 pp** |

The primary contrast is the step-36 gain minus the step-60 gain. Four episode
pairs favored the earlier time, three favored the later time, and 17 were tied
on this contrast. Candidate-average outcomes varied across the bank on 10
episode seeds at step 36 and six at step 60. Those counts are descriptive.

The pilot found no clear advantage from the earlier timing. The interval
allows a gain or loss of several percentage points, so the data leave timing
equivalence unresolved. Since both conditions use the same terminal deadline,
the timing contrast includes differences in task phase and time left for
recovery. The simulator-informed selection is a diagnostic of candidate
opportunity under this evaluation. This study keeps training data and the
policy fixed. The [equal-label pilot](../branch-supervision-pilot-2026-10-28/README.md)
addresses the proposal's branching-supervision hypothesis directly.

## Reproduction and provenance

- Experimental implementation: commit `9d1ce49`. The [frozen protocol](../../INTERVENTION_TIMING.md)
  and [runner](../../scripts/run_intervention_timing.py) specify source IDs,
  seeds, action selection, and trace verification.
- Runtime: Ubuntu on WSL 2, NVIDIA GeForce RTX 3080, with the Mulligan source
  pinned to `bc42da1fe42274e41b59e6d5c84d4fceb7ad5ef8`. The
  [checkpoint fetcher](../../scripts/fetch_mulligan_inputs.py) verifies the pinned
  public weights against their release hashes.
- The local [engineering receipt](local-preflight.json) records exact replay
  and a conservative runtime estimate. The scientific runner repeated the
  engineering checks, then verified every source pair before writing
  [results.json](results.json). The primary mean and interval were separately
  recomputed from the 24 paired differences saved in that JSON.
- The checkout contains the summary and preflight receipt. Snapshots, choice
  locks, and rollout traces remain in the local WSL run archive at
  `/var/tmp/dml-3080.K03JzD/science-job.6alDHT/results`. Preserve that archive
  separately to enable a trace-level audit.
