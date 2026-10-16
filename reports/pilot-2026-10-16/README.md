# Can pilot: pipeline works; candidate outcomes are not informative yet

**Decision:** proceed with the project, using this implementation as the local
foundation. Refine the intervention protocol before training detectors or scaling
collection. This run validates the machinery but does not test H1-H3.

## Measured results

| Quantity | Result |
| --- | --- |
| Environment | Native MuJoCo Can / Panda, low-dimensional observations |
| Frozen policy | Official robomimic Can PH BC-RNN |
| Intervention | One native control step at 20 Hz |
| Source states | 50, drawn from 22 source episodes |
| Executed candidate outcomes | 200: four per state |
| Nominal replay | All 50 passed; maximum checked difference exactly 0.0 |
| Reversed candidate-order checks | First five states passed, all four candidates |
| Rejected snapshots / incomplete attempts | 0 / 0 |
| All-success candidate banks | 45 |
| All-failure candidate banks | 5 |
| Mixed-outcome banks | **0 / 50** |
| Nominal / random / hindsight-best selection success | **90% / 90% / 90%**, with equal state weighting |
| Natural source-episode success | **21 / 22**, a different sampling unit from the row above |
| Collection time | 126.98 seconds on the local Mac CPU, excluding initial backend loading |
| Simulator transitions | 2,699 natural + 13,959 candidate + 4,504 validation = 21,162 |

All five all-failure states came from the same unsuccessful source episode.
There are 22 independent episode groups here, not 50 independent episodes or 200
independent action trials. The retained source times were 22 at step 40, 21 at
step 80, five at step 120, and one each at steps 160 and 200. Successful episodes
often finish before later source times; this fixed-time sampling rule is not a
balanced sample of manipulation phases.

No state had a successful alternative when its nominal branch failed. Therefore
no scorer can outperform nominal selection on this particular realized bank.
Pairwise action accuracy is **undefined**, because there are no unequal-outcome
pairs. The constant and distance controls tie at 90% utility; this is not evidence
that they are good action scorers. Their zero observed paired differences and
zero-width bootstrap intervals do not establish that interventions never matter
in the wider task distribution.

## What was actually executed

At each source, the nominal action was queried once. The snapshot was captured
after that query, preserving the recurrent policy state and continuation RNG.
The candidate bank contained nominal, x translation adjustments of -0.3 and +0.3
in normalized controller units, and a gripper-command sign reversal. Values were
clipped to action bounds and distances measured afterward. These units are not
centimeters, and the three alternatives were perturbations rather than independent
policy samples.

Each candidate was executed for one control step, followed by the same frozen
BC-RNN until task success or the common 400-step episode deadline. The reference
was an uninterrupted nominal continuation. Replaying the snapshot had to match
its entire checked action, observation and integration-state trace, as well as
outcome and termination. Every state passed with exactly zero observed error.

The backend also passed independent serialization tests around steps 0, 20, 60,
and 99, plus a complete continuation from step 90. Those tests preserved the
same traces across candidate-order reversal and reset-then-restore. The evidence
is in `backend_validation.json`; the collector's 50-state checks are in
`audit.json`.

## Interpretation and next experiment

This is a useful engineering result: state restoration, action substitution,
continuation, data storage, accounting and analysis all work on an actual robot
simulator. It is also a clear stop signal for scaling the current candidate rule.
The successful continuation policy can often recover from a one-step change,
and the sampled decisions provide no observed action-choice headroom.

The next development experiment should vary **intervention duration and source
timing**. A genuine action-chunk policy is the cleanest way to restore the
proposal's intended interface. Alternatively, a separately labeled sustained
intervention on BC-RNN can diagnose sensitivity, but it must not be presented as
an ordinary pending BC-RNN chunk. Sample around contact/grasp transitions using
prespecified, causally available state criteria, and retain the full sampled
population rather than keeping only mixed-outcome states.

Use a small severity/duration pilot to find a useful regime, then freeze its
recipe and collect fresh source episodes. Only then fit the first compact
action-conditioned scorers and compare validation criteria. The current pilot
must remain development data; it cannot become the final test set after tuning.

## Software and reproducibility

The implementation commit is recorded in `audit.json`; the source-file digest,
checkpoint SHA256, resolved configuration and runtime versions are in
`manifest.json`. The initial implementation commit is `c99f452`. The main stack
is Python 3.10.13, NumPy 1.26.4, PyTorch 2.5.1, robomimic 0.3.0, robosuite 1.4.1
and MuJoCo 2.3.7 on macOS ARM CPU with one PyTorch thread.

Compatibility adaptations are explicit: two missing legacy configuration fields
are supplied without changing weights; the native robosuite environment uses the
checkpoint settings because the old robomimic wrapper imports `mujoco_py`.
Rendering is disabled, so the optional `egl_probe` dependency is unused. This is
an empirically checked compatibility setup, not a reproduction of the original
model-zoo simulator version or its published success estimate.

Nineteen unit tests cover decision metrics, source clustering, ties, incomplete
collection costs, corruption rejection and resume behavior. The deterministic
fixture supplies software tests only; the measurements above come from Can.
`resume_validation.json` records the separate completed-run resume check.

The full local run, including all snapshots and compressed trajectories, is
under `runs/can-pilot/` (about 5.24 MB). It is ignored by Git. This directory
retains compact summary, manifest and audit evidence in the repository. No
cluster allocation was requested or used for these measurements.
