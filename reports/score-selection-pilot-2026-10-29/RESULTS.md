# Prospective frozen-score selection pilot

Status: **COMPLETE**.

Primary comparison: frozen-score selection versus nominal. Secondary: score versus uniform and uniform versus nominal. All comparisons are descriptive, with future streams nested in source episodes.

The score chooses one action per source before outcomes. The uniform control independently chooses a new action per source/stream, including nominal. No discovery rollouts select actions.

## Source coverage

| Phase | Source | Status | Eligible |
|---|---:|---|---|
| preflight | 27100 | complete | True |
| preflight | 27101 | complete | True |
| pilot | 27110 | complete | True |
| pilot | 27111 | complete | True |
| pilot | 27112 | complete | True |
| pilot | 27113 | complete | True |
| pilot | 27114 | complete | True |
| pilot | 27115 | complete | True |
| pilot | 27116 | complete | True |
| pilot | 27117 | complete | True |

## Source-level results

| Source | Score choice | Paired streams | Nominal successes | Score successes | Uniform successes | Score rescues / lost vs nominal |
|---:|---|---:|---:|---:|---:|---|
| 27110 | minus_full | 8 | 8/8 | 8/8 | 8/8 | 0 / 0 |
| 27111 | minus_full | 8 | 8/8 | 8/8 | 8/8 | 0 / 0 |
| 27112 | minus_full | 8 | 8/8 | 8/8 | 5/8 | 0 / 0 |
| 27113 | minus_full | 8 | 8/8 | 8/8 | 8/8 | 0 / 0 |
| 27114 | minus_full | 8 | 6/8 | 8/8 | 4/8 | 2 / 0 |
| 27115 | minus_full | 8 | 3/8 | 5/8 | 3/8 | 3 / 1 |
| 27116 | minus_full | 8 | 8/8 | 0/8 | 7/8 | 0 / 8 |
| 27117 | minus_full | 8 | 3/8 | 7/8 | 5/8 | 5 / 1 |

Completed eligible source states: **8**; paired streams: **64**. These are distinct sample sizes.

| Comparison | Candidate successes | Baseline successes | Difference | Rescues | Lost successes | Observed source difference range |
|---|---:|---:|---:|---:|---:|---|
| score_vs_nominal | 52/64 | 52/64 | +0.0000 | 10 | 10 | [-1.000, +0.500] |
| score_vs_uniform | 52/64 | 48/64 | +0.0625 | 12 | 8 | [-0.875, +0.500] |
| uniform_vs_nominal | 48/64 | 52/64 | -0.0625 | 7 | 11 | [-0.375, +0.250] |

Ranges describe these source states; they are not confidence intervals. Equal-source averages are used. No hypothesis test or population claim is made.

## Every paired outcome

Format: candidate ID, success (1/0). Identical choices at the same source/stream share one execution.

| Source | Stream | Nominal | Score | Uniform |
|---:|---:|---|---|---|
| 27110 | 100 | nominal, 1 | minus_full, 1 | nominal, 1 |
| 27110 | 101 | nominal, 1 | minus_full, 1 | plus_half, 1 |
| 27110 | 102 | nominal, 1 | minus_full, 1 | nominal, 1 |
| 27110 | 103 | nominal, 1 | minus_full, 1 | minus_half, 1 |
| 27110 | 104 | nominal, 1 | minus_full, 1 | minus_full, 1 |
| 27110 | 105 | nominal, 1 | minus_full, 1 | nominal, 1 |
| 27110 | 106 | nominal, 1 | minus_full, 1 | minus_half, 1 |
| 27110 | 107 | nominal, 1 | minus_full, 1 | plus_half, 1 |
| 27111 | 100 | nominal, 1 | minus_full, 1 | plus_full, 1 |
| 27111 | 101 | nominal, 1 | minus_full, 1 | nominal, 1 |
| 27111 | 102 | nominal, 1 | minus_full, 1 | minus_full, 1 |
| 27111 | 103 | nominal, 1 | minus_full, 1 | minus_half, 1 |
| 27111 | 104 | nominal, 1 | minus_full, 1 | minus_half, 1 |
| 27111 | 105 | nominal, 1 | minus_full, 1 | plus_full, 1 |
| 27111 | 106 | nominal, 1 | minus_full, 1 | plus_half, 1 |
| 27111 | 107 | nominal, 1 | minus_full, 1 | minus_full, 1 |
| 27112 | 100 | nominal, 1 | minus_full, 1 | plus_full, 0 |
| 27112 | 101 | nominal, 1 | minus_full, 1 | plus_half, 0 |
| 27112 | 102 | nominal, 1 | minus_full, 1 | minus_full, 1 |
| 27112 | 103 | nominal, 1 | minus_full, 1 | minus_full, 1 |
| 27112 | 104 | nominal, 1 | minus_full, 1 | nominal, 1 |
| 27112 | 105 | nominal, 1 | minus_full, 1 | minus_full, 1 |
| 27112 | 106 | nominal, 1 | minus_full, 1 | plus_half, 0 |
| 27112 | 107 | nominal, 1 | minus_full, 1 | nominal, 1 |
| 27113 | 100 | nominal, 1 | minus_full, 1 | minus_full, 1 |
| 27113 | 101 | nominal, 1 | minus_full, 1 | plus_full, 1 |
| 27113 | 102 | nominal, 1 | minus_full, 1 | minus_half, 1 |
| 27113 | 103 | nominal, 1 | minus_full, 1 | plus_half, 1 |
| 27113 | 104 | nominal, 1 | minus_full, 1 | plus_full, 1 |
| 27113 | 105 | nominal, 1 | minus_full, 1 | plus_full, 1 |
| 27113 | 106 | nominal, 1 | minus_full, 1 | minus_full, 1 |
| 27113 | 107 | nominal, 1 | minus_full, 1 | plus_full, 1 |
| 27114 | 100 | nominal, 0 | minus_full, 1 | minus_full, 1 |
| 27114 | 101 | nominal, 1 | minus_full, 1 | minus_half, 0 |
| 27114 | 102 | nominal, 0 | minus_full, 1 | nominal, 0 |
| 27114 | 103 | nominal, 1 | minus_full, 1 | plus_full, 0 |
| 27114 | 104 | nominal, 1 | minus_full, 1 | nominal, 1 |
| 27114 | 105 | nominal, 1 | minus_full, 1 | plus_half, 0 |
| 27114 | 106 | nominal, 1 | minus_full, 1 | minus_full, 1 |
| 27114 | 107 | nominal, 1 | minus_full, 1 | minus_full, 1 |
| 27115 | 100 | nominal, 0 | minus_full, 1 | plus_full, 0 |
| 27115 | 101 | nominal, 0 | minus_full, 0 | plus_full, 0 |
| 27115 | 102 | nominal, 0 | minus_full, 1 | plus_full, 1 |
| 27115 | 103 | nominal, 1 | minus_full, 0 | plus_full, 0 |
| 27115 | 104 | nominal, 1 | minus_full, 1 | plus_half, 1 |
| 27115 | 105 | nominal, 1 | minus_full, 1 | plus_full, 0 |
| 27115 | 106 | nominal, 0 | minus_full, 0 | nominal, 0 |
| 27115 | 107 | nominal, 0 | minus_full, 1 | minus_half, 1 |
| 27116 | 100 | nominal, 1 | minus_full, 0 | plus_half, 1 |
| 27116 | 101 | nominal, 1 | minus_full, 0 | minus_full, 0 |
| 27116 | 102 | nominal, 1 | minus_full, 0 | nominal, 1 |
| 27116 | 103 | nominal, 1 | minus_full, 0 | minus_half, 1 |
| 27116 | 104 | nominal, 1 | minus_full, 0 | plus_half, 1 |
| 27116 | 105 | nominal, 1 | minus_full, 0 | plus_full, 1 |
| 27116 | 106 | nominal, 1 | minus_full, 0 | plus_full, 1 |
| 27116 | 107 | nominal, 1 | minus_full, 0 | plus_full, 1 |
| 27117 | 100 | nominal, 0 | minus_full, 1 | minus_full, 1 |
| 27117 | 101 | nominal, 0 | minus_full, 1 | plus_half, 0 |
| 27117 | 102 | nominal, 1 | minus_full, 1 | plus_half, 0 |
| 27117 | 103 | nominal, 1 | minus_full, 1 | plus_half, 0 |
| 27117 | 104 | nominal, 0 | minus_full, 1 | plus_half, 1 |
| 27117 | 105 | nominal, 0 | minus_full, 1 | minus_full, 1 |
| 27117 | 106 | nominal, 1 | minus_full, 0 | minus_half, 1 |
| 27117 | 107 | nominal, 0 | minus_full, 1 | minus_full, 1 |

## Frozen scores

Negative mean failure logits, ordered highest first. Choices are independently reconstructed; model inference is independently recomputed unless explicitly disabled.

- preflight 27100: minus_full (1.474695), minus_half (1.472456), nominal (1.470211), plus_half (1.467999), plus_full (1.465769). Inference recomputed: True.
- preflight 27101: minus_full (1.549616), minus_half (1.544307), nominal (1.538983), plus_half (1.533645), plus_full (1.527861). Inference recomputed: True.
- pilot 27110: minus_full (1.597637), minus_half (1.596034), nominal (1.594426), plus_half (1.592857), plus_full (1.591394). Inference recomputed: True.
- pilot 27111: minus_full (1.031033), minus_half (1.018314), nominal (1.008871), plus_half (1.000463), plus_full (0.992095). Inference recomputed: True.
- pilot 27112: minus_full (0.815855), minus_half (0.814333), nominal (0.812712), plus_half (0.809639), plus_full (0.808348). Inference recomputed: True.
- pilot 27113: minus_full (1.282730), minus_half (1.277967), nominal (1.273183), plus_half (1.268409), plus_full (1.264760). Inference recomputed: True.
- pilot 27114: minus_full (1.128311), minus_half (1.114092), nominal (1.099503), plus_half (1.084147), plus_full (1.068754). Inference recomputed: True.
- pilot 27115: minus_full (0.246546), minus_half (0.237117), nominal (0.227903), plus_half (0.220785), plus_full (0.214121). Inference recomputed: True.
- pilot 27116: minus_full (1.535019), minus_half (1.533993), nominal (1.532959), plus_half (1.531919), plus_full (1.531493). Inference recomputed: True.
- pilot 27117: minus_full (0.611936), minus_half (0.596079), nominal (0.580175), plus_half (0.564224), plus_full (0.548844). Inference recomputed: True.

## Recorded costs

| Phase | Saved trajectories | Completed attempts | All attempts / cap | Terminal control steps | Rollout seconds | Prefix steps minimum |
|---|---:|---:|---:|---:|---:|---:|
| preflight | 8 | 8 | 8 / 8 | 1368 | 64.79 | 80 |
| pilot | 167 | 167 | 167 / 192 | 21768 | 1035.65 | 320 |

Rollout seconds sum measured wall times across workers and are not elapsed job time. Setup, scoring, resets and repeated prefixes are additional costs.

## Limits

- Eight allocated development source episodes at most. Future streams are paired and nested within sources, not independent source episodes.
- Comparisons are descriptive. No population gain, significance, or population confidence interval is claimed.
- The score rule fixes one argmax correction per source; the uniform control draws a new correction independently for each source/stream, including nominal. Its observed rate is a realized stochastic-control result, not an exact uniform expectation.
- Only the distinct candidates needed by the three rules at each source/stream are executed; identical choices share execution. No five-way outcome oracle or discovery selection is used.
- This prospective development study follows the earlier geometric pilot. Geometry and checkpoints are held fixed; it is not a final confirmatory test or a continuous-optimizer comparison.
- Selection-before-evaluation evidence consists of frozen control flow, choice/input hashes and a local ordered event log. The log is not an externally timestamped or tamperproof chronology.
- Success and termination labels are checked against saved receipts and lengths. The simulator is not rerun to independently adjudicate success.
- Future policy seed keys are independently recomputed. Individual environment random draws, full future predictions and per-step controller goals were not saved; those aspects additionally rely on frozen code and runtime receipts.
- Source-prefix steps are accounted separately. Restarted prefixes and unfinished attempts may have unrecorded extra time or steps.

Complete raw artifact hashes and check results are in `verification.json`; seed schedules and machine-readable outcomes are in `results.json`.
