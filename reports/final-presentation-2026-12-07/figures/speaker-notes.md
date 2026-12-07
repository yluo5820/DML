# Scientific figure notes

These are standalone figure exports for an outline, not a slide deck. Values are from the committed reports at `fbfa1d60f33f60fc74cd366d70365b5919ea9622`. Confidence intervals are intentionally absent from figure graphics; exact source values and intervals are retained in `chart-data.json`. No new experiments, training, bootstrap run or statistical audit was performed.

## H3 transfer: Can

Both families use the same 128 Can sources and four paired futures. Marginal point rates are nominal 66.40625% in both families; absolute 69.140625% / 65.4296875%; object-centered 75.5859375% / 63.671875% for familiar pulse / held-out bend.

- Familiar pulse, centered − absolute: +6.445312 pp [+2.539062, +10.742188].
- Held-out bend, centered − absolute: -1.757812 pp [-6.054688, +2.343750].
- Paired change in advantage, held-out − familiar: -8.203125 pp [-14.257812, -2.343750].

Candidate opportunity also changed. Privileged split-half selection gains over nominal:

- Familiar pulse: +8.333333 pp [+3.971354, +13.281250].
- Held-out bend: +3.515625 pp [+0.781250, +6.510417].

The paired advantage drop supports failure to retain the familiar-family advantage in this setting; it does not isolate scorer generalization from candidate opportunity. The split-half procedure has finite labels and is unavailable at deployment. The source report supplies paired-contrast intervals, not marginal success-rate intervals; none were fabricated or newly estimated for this figure.

## Actor bank: Square-Narrow

The 128 states are previously inspected sources, so this is a mechanism diagnostic rather than fresh confirmation. Each has 32 original actor proposals and 16 paired futures, yielding 65,536 bank continuations and 2,048 source–future positions per realized selector. Futures and candidates are not independent source units.

Composition is derived from `diagnostics.per_source`: 89 all-success sources, 12 all-failure sources and 27 with unequal candidate means. Thus 101/128 (78.90625%) have no observed outcome difference across the sampled candidate/future bank; finite observations do not prove zero true action effects.

| Selector | Success, % [95% source interval] | Difference vs native |
|---|---:|---:|
| Native critic | 80.859375 [74.511719, 86.964111] | +0.000000 pp [+0.000000, +0.000000] |
| Foresight reconstruction | 80.468750 [73.828125, 86.669922] | -0.390625 pp [-2.343750, +1.269531] |
| FIERCE-inspired | 79.394531 [72.656250, 85.743408] | -1.464844 pp [-3.222656, -0.146484] |
| Privileged opposite-half | 81.738281 [75.390625, 87.696533] | +0.878906 pp [-0.195312, +2.197266] |

The privileged selector chooses using eight futures and evaluates on the other eight, then swaps. Its +0.87890625 pp advantage over native has an interval spanning zero; it is neither deployable nor a true oracle. Foresight is a reconstruction and FIERCE an adaptation; this is not a ranking of the published systems. Source bootstrap: 10,000 draws, seed 2026112201; secondary intervals are unadjusted and conditional on the frozen models and observed bank.

## Relative-improvement selector: fresh64

These are 64 fresh Square-Narrow states with eight nested futures and 18 logical intervention slots. Neither the 40 development states nor the earlier 32-state cohort is pooled into the result.

| Selector | Success, % [95% source interval] |
|---|---:|
| nominal | 85.742188 [77.539062, 92.973633] |
| relative | 84.570312 [75.781250, 92.382812] |
| absolute | 84.179688 [75.781250, 91.796875] |

Primary relative − nominal: **-1.171875 pp [-6.445312, +3.515625]**. Key secondary relative − matched absolute: **+0.390625 pp [-4.687500, +5.468750]**.

The relative head rescues 14 nominal failures and loses 20 nominal successes: net −6/512 = −1.171875 pp. Six sources improve, five worsen, and 53 tie. Neither primary nor matched-control interval establishes a positive learned advantage. The same fixed policy resumes after the chosen six-command chunk; only the small ridge head was trained. Full audit and independent local recomputation passed; their exact bindings remain in the source report.

Old native/Foresight/FIERCE selector rates and their source intervals remain in `chart-data.json` for backup. They are deliberately omitted from the three-row main figure. Source bootstrap: 10,000 draws, seed 2026120604, futures nested; secondary intervals unadjusted.

## Reading across figures

These are distinct experiments, source cohorts, intervention banks and tasks. Their absolute success rates must not be interpreted as a cross-task or cross-study leaderboard. The intended through-line is whether pre-action scoring selects a beneficial replacement for the policy's nominal behavior within each matched experiment.
