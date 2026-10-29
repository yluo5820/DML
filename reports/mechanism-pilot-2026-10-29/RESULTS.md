# First mechanism pilot — independent audit

Status: **COMPLETE**.

This is a bounded execution-contract and geometric diagnostic on four allocated development states. Counts below are descriptive; future streams within a state are paired and nested.

## Source coverage

| Phase | Source | Status | Eligible |
|---|---:|---|---|
| preflight | 27000 | complete | True |
| preflight | 27001 | complete | True |
| pilot | 27010 | complete | True |
| pilot | 27011 | complete | True |
| pilot | 27012 | complete | True |
| pilot | 27013 | complete | True |

## Discovery and fresh evaluation

Candidate order: nominal, minus_full, minus_half, plus_half, plus_full. Each complete discovery count has denominator 8.

| Source | Five discovery successes | Selected | Fresh nominal | Fresh chosen | Rescues | Lost successes |
|---:|---|---|---:|---:|---:|---:|
| 27010 | 6/8, 2/8, 0/8, 8/8, 8/8 | plus_half | 6/8 | 8/8 | 2 | 0 |
| 27011 | 0/8, 0/8, 0/8, 0/8, 0/8 | nominal | 0/8 | 0/8 | 0 | 0 |
| 27012 | 7/8, 6/8, 8/8, 5/8, 7/8 | minus_half | 6/8 | 5/8 | 1 | 2 |
| 27013 | 5/8, 4/8, 5/8, 7/8, 6/8 | plus_half | 6/8 | 7/8 | 1 | 0 |

Across 4 completed eligible source states: 4 rescues and 2 lost successes. Equal-source mean nominal success fraction 0.562; chosen 0.625; paired difference +0.062. Observed source differences range from -0.125 to +0.250. This range is descriptive, not a confidence interval.

## Every fresh paired outcome

1 = success, 0 = failure. If nominal was selected, the same nominal execution supplies both columns.

| Source | Stream | Nominal | Chosen |
|---:|---:|---:|---:|
| 27010 | 100 | 0 | 1 |
| 27010 | 101 | 1 | 1 |
| 27010 | 102 | 1 | 1 |
| 27010 | 103 | 1 | 1 |
| 27010 | 104 | 1 | 1 |
| 27010 | 105 | 0 | 1 |
| 27010 | 106 | 1 | 1 |
| 27010 | 107 | 1 | 1 |
| 27011 | 100 | 0 | 0 |
| 27011 | 101 | 0 | 0 |
| 27011 | 102 | 0 | 0 |
| 27011 | 103 | 0 | 0 |
| 27011 | 104 | 0 | 0 |
| 27011 | 105 | 0 | 0 |
| 27011 | 106 | 0 | 0 |
| 27011 | 107 | 0 | 0 |
| 27012 | 100 | 1 | 0 |
| 27012 | 101 | 0 | 0 |
| 27012 | 102 | 1 | 0 |
| 27012 | 103 | 1 | 1 |
| 27012 | 104 | 1 | 1 |
| 27012 | 105 | 1 | 1 |
| 27012 | 106 | 1 | 1 |
| 27012 | 107 | 0 | 1 |
| 27013 | 100 | 0 | 0 |
| 27013 | 101 | 1 | 1 |
| 27013 | 102 | 1 | 1 |
| 27013 | 103 | 1 | 1 |
| 27013 | 104 | 0 | 1 |
| 27013 | 105 | 1 | 1 |
| 27013 | 106 | 1 | 1 |
| 27013 | 107 | 1 | 1 |

## Frozen temporal score diagnostic

Scores are negative mean failure logits. Higher is ordered first; ordering is descriptive and was not used for selection.

- preflight 27000: minus_full (1.346958), minus_half (1.344735), nominal (1.342562), plus_half (1.340009), plus_full (1.336847). Inference independently recomputed: True.
- preflight 27001: minus_full (-0.191052), minus_half (-0.218582), nominal (-0.250356), plus_half (-0.283183), plus_full (-0.316442). Inference independently recomputed: True.
- pilot 27010: minus_full (1.831233), minus_half (1.826675), nominal (1.822383), plus_half (1.817949), plus_full (1.813457). Inference independently recomputed: True.
- pilot 27011: minus_full (0.829582), minus_half (0.807823), nominal (0.786294), plus_half (0.765288), plus_full (0.744022). Inference independently recomputed: True.
- pilot 27012: minus_full (0.534831), minus_half (0.526813), nominal (0.519767), plus_half (0.512039), plus_full (0.504220). Inference independently recomputed: True.
- pilot 27013: minus_full (1.163073), minus_half (1.130977), nominal (1.098301), plus_half (1.063111), plus_full (1.024667). Inference independently recomputed: True.

## Cost accounting

| Phase | Saved trajectories | Completed attempts | All attempt receipts / cap | Terminal control steps | Terminal seconds | Recorded source-prefix steps (minimum) |
|---|---:|---:|---:|---:|---:|---:|
| preflight | 8 | 8 | 8 / 8 | 459 | 20.85 | 80 |
| pilot | 216 | 216 | 216 / 224 | 42388 | 1915.71 | 160 |

These seconds sum recorded rollout wall times across workers; they are not job elapsed time. Source preparation, scoring, startup, resets, restart prefixes and unfinished work are additional costs.

## Evidence limits

- Four allocated development source episodes at most; repeated future streams are nested within sources.
- All outcome comparisons are descriptive. No population gain, statistical significance, or population 95% interval is claimed.
- The empirical discovery winner is a privileged diagnostic, not a deployable selector. Frozen temporal scores do not select it.
- Choice-before-evaluation evidence is the hashed collector control flow and the saved choice receipt; no independent append-only event log exists. Filesystem modification times are not used as proof.
- Success and termination labels are checked against saved receipts and lengths; no simulator is rerun to independently adjudicate task success.
- Future policy seeds are recomputed from query receipts. Environment Python/NumPy seed schedules are recomputed from frozen code/protocol; individual environment draws were not logged.
- Full future policy predictions and per-step controller goals were not saved. Their prediction-digest and maximum-goal-error receipts cannot be reconstructed from trajectory arrays alone.
- Source-prefix control steps are accounted separately. Restarted prefixes and unfinished attempts may have unrecorded time or steps.

Raw artifact hashes, seed matrices, matrix coverage, recovery diffs and individual audit checks are in `verification.json` and `results.json`.
