# Relative-improvement selection: fresh64 results

**Verified and independently cross-checked.**

The relative-improvement head achieved **84.5703%** terminal success versus **85.7422%** for the unchanged nominal policy. The primary paired difference was **−1.171875 percentage points (pp), 95% source-bootstrap interval [−6.4453125, +3.515625]**. Its difference from the matched absolute-success head was **+0.390625 pp [−4.6875, +5.46875]**. These data do not establish a positive learned advantage over nominal or over the matched absolute objective.

The intervention remains centered on the frozen policy: a six-command chunk at step 60 is selected from small endpoint shifts and path bends around nominal, then the same policy resumes. The relative head is trained on paired improvement over nominal using predicted features. Nominal has score zero; an alternative must exceed zero to replace it. Only the small ridge head was fitted. This is a fixed-bank selector comparison, with no adaptive search or superiority claim about a published end-to-end Foresight/FIERCE system.

## Cohort and statistical unit

Exactly **64 allocated fresh source states (69200–69263), each with 8 paired futures (100–107)** are included. There were **0 early successes**. All sources and nominal fallbacks remain allocated. The 40 previously inspected states, including the old32, are development only and are never pooled into this evaluation. Futures estimate within-source success; the independent unit is the source, not the 512 source–future positions.

Success and differences are averaged within source, then equally across sources. Intervals are percentile source-bootstrap intervals from 10,000 draws, seed 2026120604, with paired futures kept nested. They are conditional on the frozen models, candidate bank and observed futures. Secondary intervals are not multiplicity-adjusted. All interval values in tables below are percentages or percentage points as labeled.

## Primary and specified secondary comparisons

| Comparison | Difference, pp [95% interval] | Rescues / losses | Sources improved / worse / tied |
|---|---:|---:|---:|
| Relative − nominal (primary) | -1.1719 [-6.4453, 3.5156] | 14 / 20 | 6 / 5 / 53 |
| Relative − absolute (key secondary) | +0.3906 [-4.6875, 5.4688] | 21 / 19 | 6 / 6 / 52 |
| Relative − native | +1.1719 [-3.3203, 6.0547] | 19 / 13 | 5 / 5 / 54 |
| Relative − Foresight | +2.9297 [-3.1250, 9.1797] | 36 / 21 | 7 / 7 / 50 |
| Relative − FIERCE-inspired | +0.7812 [-4.1016, 5.6641] | 20 / 16 | 8 / 5 / 51 |
| Native path-bend − native union | +0.7812 [-3.9062, 5.2734] | 12 / 8 | 3 / 1 / 60 |
| Native path-bend − nominal | -1.5625 [-6.0547, 1.9531] | 8 / 16 | 5 / 4 / 55 |
| Foresight − uniform expected (original secondary) | -1.8229 [-6.4887, 2.2569] | not applicable | 15 / 9 / 40 |

Rescues are positions where the comparator failed and the selected rule succeeded; losses reverse that pairing. Source changes compare the eight-future means. Uniform expected is fractional and has no realized binary rescue/loss count.

## All methods and family restrictions

The union contains 18 logical slots: nominal (0), neutral replan (1), eight endpoint variants (2–9), and eight path bends (10–17). Each family restriction retains nominal and neutral plus its eight variants, for 10 logical slots. Variants use requested 2.5 or 5 mm RMS translations. Bit-identical executable commands are evaluated once and mapped back to their logical slots; uniform expectations retain logical-slot multiplicity. Exact score ties use the earliest slot.

Neutral replan is a construction control and is executable-identical to nominal throughout this cohort. The two starred methods use outcome labels and are privileged diagnostics. Opposite-half selection chooses using four futures and evaluates on the other four, then swaps halves; it is finite-label cross-evaluation, not an oracle or a deployable policy. Same-bank hindsight selects and evaluates on the same eight outcomes and is optimistic.

### Union (18 logical slots)

| Method | Success, % [95% interval] | Δ nominal, pp [95% interval] | Rescue / loss | Sources + / − / = |
|---|---:|---:|---:|---:|
| Nominal policy | 85.7422 [77.5391, 92.9736] | +0.0000 [0.0000, 0.0000] | 0 / 0 | 0 / 0 / 64 |
| Neutral replan | 85.7422 [77.5391, 92.9736] | +0.0000 [0.0000, 0.0000] | 0 / 0 | 0 / 0 / 64 |
| Relative-improvement head | 84.5703 [75.7812, 92.3828] | -1.1719 [-6.4453, 3.5156] | 14 / 20 | 6 / 5 / 53 |
| Matched absolute head | 84.1797 [75.7812, 91.7969] | -1.5625 [-5.0781, 1.1719] | 10 / 18 | 6 / 5 / 53 |
| Native critic | 83.3984 [74.6094, 91.4062] | -2.3438 [-8.2031, 2.9297] | 14 / 26 | 5 / 6 / 53 |
| Foresight reconstruction | 81.6406 [72.8516, 89.8438] | -4.1016 [-9.1797, 0.3906] | 13 / 34 | 5 / 7 / 52 |
| FIERCE-inspired | 83.7891 [75.1953, 91.6016] | -1.9531 [-6.6406, 1.9531] | 10 / 20 | 4 / 8 / 52 |
| Uniform expected | 83.4635 [75.6291, 90.7227] | -2.2786 [-4.5030, -0.3147] | not applicable | 4 / 19 / 41 |
| Opposite-half selection* | 88.0859 [80.2734, 94.9219] | +2.3438 [0.0000, 5.4688] | 12 / 0 | 3 / 0 / 61 |
| Same-bank hindsight* | 89.4531 [81.6406, 95.7031] | +3.7109 [1.1719, 7.0312] | 19 / 0 | 10 / 0 / 54 |

Relative − matched absolute within this bank: **+0.3906 [-4.6875, 5.4688] pp**.

### Endpoint only (10 logical slots)

| Method | Success, % [95% interval] | Δ nominal, pp [95% interval] | Rescue / loss | Sources + / − / = |
|---|---:|---:|---:|---:|
| Nominal policy | 85.7422 [77.5391, 92.9736] | +0.0000 [0.0000, 0.0000] | 0 / 0 | 0 / 0 / 64 |
| Neutral replan | 85.7422 [77.5391, 92.9736] | +0.0000 [0.0000, 0.0000] | 0 / 0 | 0 / 0 / 64 |
| Relative-improvement head | 85.5469 [76.9531, 93.1641] | -0.1953 [-5.0781, 4.2969] | 15 / 16 | 7 / 3 / 54 |
| Matched absolute head | 79.6875 [70.7031, 88.4766] | -6.0547 [-11.7188, -0.9766] | 11 / 42 | 3 / 9 / 52 |
| Native critic | 80.4688 [71.2891, 88.8672] | -5.2734 [-11.3281, 0.0000] | 10 / 37 | 2 / 10 / 52 |
| Foresight reconstruction | 82.2266 [73.6328, 90.2344] | -3.5156 [-8.0078, 0.7812] | 11 / 29 | 3 / 8 / 53 |
| FIERCE-inspired | 81.4453 [72.6562, 89.6484] | -4.2969 [-9.5703, 0.3906] | 11 / 33 | 4 / 10 / 50 |
| Uniform expected | 83.5938 [75.7612, 90.7812] | -2.1484 [-4.1992, -0.2539] | not applicable | 4 / 16 / 44 |
| Opposite-half selection* | 88.0859 [80.2734, 94.9219] | +2.3438 [0.0000, 5.4688] | 12 / 0 | 3 / 0 / 61 |
| Same-bank hindsight* | 89.2578 [81.4453, 95.7031] | +3.5156 [0.9766, 6.8359] | 18 / 0 | 9 / 0 / 55 |

Relative − matched absolute within this bank: **+5.8594 [0.1953, 12.1094] pp**.

### Path-bend only (10 logical slots)

| Method | Success, % [95% interval] | Δ nominal, pp [95% interval] | Rescue / loss | Sources + / − / = |
|---|---:|---:|---:|---:|
| Nominal policy | 85.7422 [77.5391, 92.9736] | +0.0000 [0.0000, 0.0000] | 0 / 0 | 0 / 0 / 64 |
| Neutral replan | 85.7422 [77.5391, 92.9736] | +0.0000 [0.0000, 0.0000] | 0 / 0 | 0 / 0 / 64 |
| Relative-improvement head | 83.9844 [75.3906, 91.7969] | -1.7578 [-4.6875, 0.1953] | 2 / 11 | 1 / 4 / 59 |
| Matched absolute head | 84.1797 [75.7812, 91.7969] | -1.5625 [-5.0781, 1.1719] | 10 / 18 | 6 / 5 / 53 |
| Native critic | 84.1797 [75.0000, 92.1875] | -1.5625 [-6.0547, 1.9531] | 8 / 16 | 5 / 4 / 55 |
| Foresight reconstruction | 83.5938 [74.8047, 91.6016] | -2.1484 [-6.8359, 1.7578] | 12 / 23 | 7 / 6 / 51 |
| FIERCE-inspired | 84.7656 [76.1719, 92.5781] | -0.9766 [-5.6641, 3.1250] | 12 / 17 | 5 / 5 / 54 |
| Uniform expected | 83.7891 [75.8594, 91.0742] | -1.9531 [-4.0820, -0.1562] | not applicable | 6 / 13 / 45 |
| Opposite-half selection* | 88.0859 [80.2734, 94.9219] | +2.3438 [0.0000, 5.4688] | 12 / 0 | 3 / 0 / 61 |
| Same-bank hindsight* | 89.4531 [81.6406, 95.7031] | +3.7109 [1.1719, 7.0312] | 19 / 0 | 10 / 0 / 54 |

Relative − matched absolute within this bank: **-0.1953 [-3.1250, 3.1250] pp**.

## Both learned heads versus original selectors

These supplementary paired comparisons use the same source bootstrap and remain unadjusted secondary summaries.

| Bank | Comparison | Difference, pp [95% interval] | Rescue / loss | Sources + / − / = |
|---|---|---:|---:|---:|
| Union | relative − native | +1.1719 [-3.3203, 6.0547] | 19 / 13 | 5 / 5 / 54 |
| Union | relative − foresight | +2.9297 [-3.1250, 9.1797] | 36 / 21 | 7 / 7 / 50 |
| Union | relative − fierce | +0.7812 [-4.1016, 5.6641] | 20 / 16 | 8 / 5 / 51 |
| Union | absolute − native | +0.7812 [-4.6875, 6.6406] | 23 / 19 | 6 / 5 / 53 |
| Union | absolute − foresight | +2.5391 [-1.7578, 7.4219] | 24 / 11 | 4 / 3 / 57 |
| Union | absolute − fierce | +0.3906 [-3.5156, 4.6875] | 18 / 16 | 8 / 5 / 51 |
| Endpoint only | relative − native | +5.0781 [0.1953, 10.5469] | 34 / 8 | 9 / 2 / 53 |
| Endpoint only | relative − foresight | +3.3203 [-1.1719, 8.2031] | 29 / 12 | 6 / 3 / 55 |
| Endpoint only | relative − fierce | +4.1016 [-1.3672, 9.9609] | 35 / 14 | 10 / 3 / 51 |
| Endpoint only | absolute − native | -0.7812 [-5.4688, 3.7109] | 18 / 22 | 6 / 5 / 53 |
| Endpoint only | absolute − foresight | -2.5391 [-7.4219, 1.3672] | 5 / 18 | 1 / 3 / 60 |
| Endpoint only | absolute − fierce | -1.7578 [-7.6172, 3.9062] | 24 / 33 | 8 / 7 / 49 |
| Path-bend only | relative − native | -0.1953 [-4.6875, 4.6875] | 15 / 16 | 4 / 6 / 54 |
| Path-bend only | relative − foresight | +0.3906 [-3.9062, 5.4688] | 19 / 17 | 4 / 7 / 53 |
| Path-bend only | relative − fierce | -0.7812 [-5.8594, 4.4922] | 17 / 21 | 5 / 7 / 52 |
| Path-bend only | absolute − native | +0.0000 [-4.2969, 4.4922] | 14 / 14 | 4 / 4 / 56 |
| Path-bend only | absolute − foresight | +0.5859 [-2.9297, 4.6875] | 13 / 10 | 3 / 4 / 57 |
| Path-bend only | absolute − fierce | -0.5859 [-5.0781, 4.1016] | 14 / 17 | 5 / 4 / 55 |

## Nominal retention and regression scores

Counts below refer to all 64 sources. Logical retention selects slot 0; executable retention also counts any slot that maps to nominal bytes.

| Bank | Selector | Logical nominal / 64 | Nominal executable / 64 |
|---|---|---:|---:|
| Union | Nominal policy | 64 | 64 |
| Union | Neutral replan | 0 | 64 |
| Union | Relative-improvement head | 11 | 11 |
| Union | Matched absolute head | 0 | 0 |
| Union | Native critic | 3 | 3 |
| Union | Foresight reconstruction | 0 | 0 |
| Union | FIERCE-inspired | 3 | 3 |
| Endpoint only | Nominal policy | 64 | 64 |
| Endpoint only | Neutral replan | 0 | 64 |
| Endpoint only | Relative-improvement head | 11 | 11 |
| Endpoint only | Matched absolute head | 0 | 0 |
| Endpoint only | Native critic | 5 | 5 |
| Endpoint only | Foresight reconstruction | 0 | 0 |
| Endpoint only | FIERCE-inspired | 3 | 3 |
| Path-bend only | Nominal policy | 64 | 64 |
| Path-bend only | Neutral replan | 0 | 64 |
| Path-bend only | Relative-improvement head | 30 | 30 |
| Path-bend only | Matched absolute head | 0 | 0 |
| Path-bend only | Native critic | 9 | 9 |
| Path-bend only | Foresight reconstruction | 0 | 0 |
| Path-bend only | FIERCE-inspired | 15 | 15 |

Regression scores are unbounded estimates, neither clipped nor claimed to be calibrated probabilities. Relative score zero is an exact nominal reference, not a fitted intervention threshold.

| Head | Score range | Outside natural label range | Sources with out-of-range scores |
|---|---:|---:|---:|
| Relative-improvement head | [-0.0080916457, 0.00074906414] | 0 / 1152 outside [-1, 1] | 0 / 64 |
| Matched absolute head | [-0.06580285, 1.2786512] | 144 / 1152 outside [0, 1] | 8 / 64 |

## Conditional concordance diagnostics

Within each source, compare only candidate pairs with unequal empirical success counts; score ties receive half credit. Then average source concordances over informative sources. The reported diagnostic bootstrap resamples informative sources, not candidate pairs. This conditional subset is never used to filter the performance cohort. Half-to-half rows use privileged outcome labels and do not measure deployable scoring.

| Bank | Score | Concordance, % [95% interval] | Informative / allocated sources | Unequal pairs | Outcome ties | Score ties on unequal pairs |
|---|---|---:|---:|---:|---:|---:|
| Union | Relative-improvement head | 49.4279 [41.2095, 57.6383] | 24 / 64 | 1690 | 8102 | 0 |
| Union | Matched absolute head | 48.5677 [40.7275, 56.4665] | 24 / 64 | 1690 | 8102 | 0 |
| Union | Native critic | 45.8426 [37.0604, 54.6222] | 24 / 64 | 1690 | 8102 | 0 |
| Union | Foresight reconstruction | 52.8038 [44.3135, 61.4036] | 24 / 64 | 1690 | 8102 | 0 |
| Union | FIERCE-inspired | 46.7685 [37.3647, 56.1255] | 24 / 64 | 1690 | 8102 | 0 |
| Union | Half A orders half B* | 80.3714 [72.1810, 87.9131] | 23 / 64 | 1391 | 8401 | 310 |
| Union | Half B orders half A* | 81.6201 [74.3695, 88.5496] | 21 / 64 | 1433 | 8359 | 352 |
| Endpoint only | Relative-improvement head | 51.1081 [43.1252, 58.8788] | 20 / 64 | 498 | 2382 | 0 |
| Endpoint only | Matched absolute head | 47.4474 [37.6718, 57.1713] | 20 / 64 | 498 | 2382 | 0 |
| Endpoint only | Native critic | 46.2417 [34.5167, 58.1266] | 20 / 64 | 498 | 2382 | 0 |
| Endpoint only | Foresight reconstruction | 53.7880 [42.3230, 65.9452] | 20 / 64 | 498 | 2382 | 0 |
| Endpoint only | FIERCE-inspired | 50.1403 [37.9554, 62.4195] | 20 / 64 | 498 | 2382 | 0 |
| Endpoint only | Half A orders half B* | 84.4405 [76.3425, 91.5556] | 18 / 64 | 417 | 2463 | 83 |
| Endpoint only | Half B orders half A* | 81.6660 [73.3928, 89.2552] | 19 / 64 | 431 | 2449 | 97 |
| Path-bend only | Relative-improvement head | 51.8045 [40.6178, 63.0445] | 20 / 64 | 476 | 2404 | 0 |
| Path-bend only | Matched absolute head | 46.4931 [35.1351, 57.4917] | 20 / 64 | 476 | 2404 | 0 |
| Path-bend only | Native critic | 46.1480 [35.9914, 56.2534] | 20 / 64 | 476 | 2404 | 0 |
| Path-bend only | Foresight reconstruction | 45.7899 [34.2126, 57.7562] | 20 / 64 | 476 | 2404 | 0 |
| Path-bend only | FIERCE-inspired | 50.0263 [39.0276, 61.1831] | 20 / 64 | 476 | 2404 | 0 |
| Path-bend only | Half A orders half B* | 76.2112 [66.7736, 85.0877] | 19 / 64 | 392 | 2488 | 113 |
| Path-bend only | Half B orders half A* | 79.1964 [69.8839, 88.1077] | 17 / 64 | 380 | 2500 | 101 |

In the union bank, 24/64 sources have unequal candidate success counts; 35 sources succeed on all candidate–future positions and 5 fail on all. Relative-head conditional concordance is approximately 0.494, consistent with weak ordering information in this cohort.

## Observed costs and fixed budgets

The full-bank experiment scores 18 candidate chunks per head with canonical candidate batch size 1. The frozen policy uses 32 actor candidates per policy query. Each source has 11 recorded prefix/decision policy queries. Family-restricted results reuse the full bank; their isolated latency was not measured. Native inverse construction retains its fixed 80-iteration, 4,800-model-call, 120-second budget per attempted conversion; the planner retains its 80-iteration limit. These are construction-model calls, not additional scientific futures.

| Recorded quantity across 64 sources | Total | Mean/source | Median/source | Range/source |
|---|---:|---:|---:|---:|
| Source wall time, s | 11813.369 | 184.584 | 179.418 | 105.666–297.715 |
| Prefix, s | 104.081 | 1.626 | 1.407 | 1.377–14.588 |
| Construction + scoring, s | 8056.258 | 125.879 | 103.663 | 81.052–251.875 |
| Outcome evaluation, s | 3652.532 | 57.071 | 45.479 | 21.132–117.038 |
| Native continuation queries | 29513.000 | 461.141 | 359.500 | 171.000–952.000 |
| Construction model calls | 384516.000 | 6008.062 | 4565.500 | 2978.000–17448.000 |
| Unique executable chunks | 1074.000 | 16.781 | 17.000 | 15.000–17.000 |

Construction fallbacks: **14 logical slots** across the fresh cohort. Timing includes full-bank data collection; outcome time includes recorded replay/order checks. Construction and scoring were measured together, so this report does not infer separate learned-head latency or deployable speedups.

Original GPU job 7603107 used **13,473 s** and failed after collection at the final whole-run hash-stability guard. CPU audit job 7619371 used **735 s**, completing **2026-12-07 12:52:19 EST**. Together they used **14,208 s (3 h 56 m 48 s)** of the 43,200-second cumulative ceiling. Collection finished at 12:06:57 EST. The original failed workflow remains preserved.

## Verification and preserved failure

The original final audit raised `Raw run changed during audit` after its own warnings were appended to `logs/workflow.log` inside the audited tree. A controlled reproduction established that mechanism; the original before-inventory was not retained, so the complete original changed-file set is not claimed. The original failed status was not rewritten.

A separate CPU-only recovery reran the exact frozen auditor in the pinned Linux environment, with audit reports/logs outside the raw tree. It passed without any new scientific trials or changes to models, protocol, data, or numerical criteria. The recovery before/after inventories match. All **3,285** downloaded raw files exactly match the passed audit inventory.

Passed parent audit SHA-256: `dbfedac9a5189f6f8b49a11ede3c8a4957bdda3d492207de5d62e1230b6d2f56`.

The audit reconstructs the recorded head equations, choices, causal locks, controller conversion, replay/order checks and statistics. Frozen encoder/predictor assets are hash-bound, not independently reimplemented. File locks and timestamps support recorded causal ordering, not tamper-proof attestation. The final training audit checks frozen arrays, ridge equations, heldout allocation/loss aggregation and regularization selection; its `independent_raw_files_checked` is 0 and it does not independently refit individual CV folds. The earlier training evidence remains separate.

This local report builder rechecks the hashes of every raw record it reads, validates choice/score/outcome consistency and renders the passed parent statistics. Exact planner equations were checked in the pinned Linux audit; no exact macOS planner rerun is claimed. The embedded `statistics.scientific_verification_complete=false` correctly describes the narrower statistics-only subroutine. Full audit completion and local download authentication are recorded separately in `results.json.verification`.

A separate local statistical recomputation also passed; its receipt SHA-256 is `bf93ac1f42cac4509c75a6fb6f4c9dfef63471a84a53bb663d05532aa2faea4d`. The complete receipt is embedded in `results.json`.

## Interpretation for policy-centered refinement

The learned relative objective kept nominal on 11/64 union-bank sources, rescued 14 nominal failures and lost 20 nominal successes, improving six source means and worsening five. The net result is six fewer successful source–future positions than nominal. This does not establish a useful improvement from learning paired relative utility; nor does the small positive difference from the matched absolute head distinguish the two objectives at this precision.

The bank contains some candidate opportunity: privileged opposite-half selection reaches 88.0859%, and optimistic same-bank hindsight reaches 89.4531%. Those diagnostics use outcome labels unavailable to deployment and do not establish a learned policy gain. Their modest gains and the many equal-outcome sources help explain why success against uniform alone would be insufficient evidence. The relevant criterion remains whether a frozen, pre-action selector improves the policy's own nominal action on fresh sources.

Family restrictions describe the same frozen outcomes, with no post-hoc family choice, gate, threshold, optimizer or model tuning. Native path-bend selection is +0.78125 pp versus native union but −1.5625 pp versus nominal; both intervals include zero. This cohort supports an inconclusive result for deployable learned improvement, with material uncertainty in either direction.

## Reproduction and artifacts

[Point-estimate comparison](comparison.png) · [Vector comparison](comparison.svg) · [Full statistics and verification](results.json) · [Per-source choices, scores and outcomes](raw_predictions.json) · [Report builder](build_report.py) · [Artifact hashes](artifact-manifest.json)

The plot intentionally shows point success percentages without visible confidence intervals; all reported intervals remain in this document and `results.json`. It includes all ten methods in all three banks and labels privileged diagnostics.

Run the standalone builder with the pinned Python environment (NumPy and Matplotlib), passing the unchanged raw run and audit receipts:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /path/to/pinned/python build_report.py \
  --raw-run /path/to/preserved/relative-refinement-2026-12-06 \
  --audit /path/to/passed/independent-audit.json \
  --download-verification /path/to/local-download-verification.json \
  --independent-statistics /path/to/passed/independent-statistics.json \
  --output /path/to/report
```

Omitting `--independent-statistics` creates an explicitly pending staging report. The builder writes only to the report output directory and never changes experiment inputs. `results.json` records exact input hashes, environment versions, the builder hash and verification scopes.
