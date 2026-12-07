# Intervention timing in Square-Narrow

The full study completed December 6, 2026, with 128 distinct episode pairs.
The step-36 improvement over native minus the step-60 improvement was
**−0.39 percentage points [95% paired interval −1.76, +0.88]**.
See the [follow-up and combined estimates](#follow-up-and-combined-estimates)
and [comparison figure](comparison.png).

In the initial 24-episode run, **simulator-informed selection improved observed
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

- Experimental implementation: commit `9d1ce49`. The [frozen protocol](PROTOCOL.md)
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
- The checked-in cohort summaries and preflight receipt preserve the
  episode-paired estimates. Snapshots, choice locks, and rollout traces
  are held separately for trace-level audit.

## Follow-up and combined estimates

The same frozen protocol was run on two disjoint follow-up cohorts with 48
seeds (70400–70447) and 56 seeds (70448–70503). Both ran on the RTX 3080 under
WSL 2 and passed collection verification. The replication took 2 h 56 m 29 s.
The extension took 4 h 17 m 21 s. See the [48-episode receipt](replication-48.json)
and [56-episode receipt](extension-56.json).

| Cohort | Gain at step 36 | Gain at step 60 | Earlier minus later, pp [95% paired interval] |
|---|---:|---:|---:|
| Initial 24 | +1.56 pp | +1.56 pp | 0.00 [−4.69, +4.17] |
| Replication 48 | 0.00 pp | 0.00 pp | 0.00 [−2.08, +2.08] |
| Extension 56 | +0.22 pp | +1.12 pp | −0.89 [−2.46, +0.45] |
| **Pooled follow-up 104** | **+0.12 pp** | **+0.60 pp** | **−0.48 [−1.80, +0.72]** |
| **Pooled all 128** | **+0.39 pp** | **+0.78 pp** | **−0.39 [−1.76, +0.88]** |

Gains are measured relative to native selection at the corresponding time.
The pooled success rates weight each cohort by its episode count. Intervals
resample the concatenated episode-pair differences with 10,000 draws and
seed 20261206. The [combined receipt](combined-summary.json) records both
pooled estimates, and the individual receipts retain every paired difference.

The separate cohorts and pooled results give no clear evidence that moving
the decision earlier improved selection. The 104 follow-up episodes narrow
the range of plausible effects relative to the initial pilot. Their interval
still includes zero and applies to the specified Square-Narrow policy,
candidate bank, selection rule, and two intervention times.
