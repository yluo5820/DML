# Saved-trajectory geometry diagnostic

No new simulation or model fitting was performed.

| Source | Eef minus can x/y/z at source (mm) | Finger-joint difference (mm) | Nominal successes | Negative-x successes |
|---:|---|---:|---:|---:|
| 27110 | +4.9/+1.8/+16.8 | 79.4 | 8/8 | 8/8 |
| 27111 | +0.1/-0.5/+28.7 | 78.5 | 8/8 | 8/8 |
| 27112 | +10.6/+2.4/+16.5 | 79.4 | 8/8 | 8/8 |
| 27113 | +1.2/+0.5/+15.7 | 79.4 | 8/8 | 8/8 |
| 27114 | +12.2/+1.3/+23.1 | 79.4 | 6/8 | 8/8 |
| 27115 | +13.7/+17.0/+53.4 | 79.4 | 3/8 | 5/8 |
| 27116 | +5.5/+7.9/+10.9 | 67.5 | 8/8 | 0/8 |
| 27117 | +7.9/+18.4/+34.1 | 79.4 | 3/8 | 7/8 |

## Concentrated harm at source 27116

This is an outcome-selected diagnostic example. It has the lowest end-effector height relative to the can and the smallest finger-joint difference at the intervention among these eight sources. That is consistent with intervening further into the approach/closing process, but phase was not independently varied or labeled.

The physical observations and integration traces diverge after the first corrected command, within the eight-step intervention. The first eight observations are identical across all eight future streams within each action, so the initial physical change does not depend on which future policy stream was selected.

At 16 steps after the source (absolute step 56), the nominal can height ranges 0.9291–0.9464m and its distance from the end effector ranges 12.0–12.1mm. Under the negative-x correction, can height is 0.8603–0.8626m, while end-effector height is 0.9450–0.9595m and separation is 127.3–150.6mm.

The corrected can reaches at most 0.8921–0.9045m over its continuations, compared with nominal maxima of 1.0567–1.0984m. Its finger-joint difference at step 56 shrinks to 3.7–5.6mm while nominal remains 49.4–49.4mm.

These traces are consistent with losing sustained object transport after a small initial lift. They do not identify the precise contact/slip/collision mechanism. The intervention leaves the first eight orientation and gripper commands unchanged; later motion includes the base policy reacting to its changed history.

## Interpretation across the cohort

The same world-x residual has heterogeneous effects at states with different geometry. Source-level success totals were unchanged or higher at seven sources and lower at one; individual lost successes also occurred in two of the sources with net improvement. The all-source table and raw paired metrics retain that heterogeneity. The causal reason for the between-state differences is not isolated here. A phase or geometry gate would be a new hypothesis; no threshold is selected from this cohort.

[Existing-trajectory figure](geometry.png) · [Numerical metrics and hashes](geometry.json)

## Limits

- All analysis uses saved arrays only: no environment creation, replay, simulation, policy query or fitting.
- Source27116 was chosen for illustration after seeing its harm; all eight sources and all eight nominal/score streams are analyzed.
- Plot stream 100 is the first predeclared evaluation stream, not a selected best/worst rollout.
- Finger joint difference is qpos_left minus qpos_right, not an independently calibrated fingertip gap.
- The object-relative observation vector is in the gripper frame; world metrics use separate world object and eef positions.
- Contact forces/contact identity are unavailable. Separation and height traces can suggest loss of object transport but cannot establish a precise contact, slip or collision cause.
- The eight initial intervention actions are fixed. Subsequent policy actions respond to the changed history, so later trajectory differences include policy feedback.
