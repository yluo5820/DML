# Equal-label branch-supervision pilot

Completed locally on October 28, 2026. This is an **exploratory follow-up** on
already-inspected evaluation episodes, not a new confirmatory test. The protocol
and runner were committed as `17ed5b6` before fitting. No new GPU job or simulator
rollout was needed. Model fitting and evaluation took about 3.5 seconds, excluding
data transfer and preparation.

## Why this experiment

Choosing among action candidates is the experimental interface, not a proposed
new search algorithm. The research question tested here is whether a limited
outcome-label budget is better spent on multiple actions from the same situation
or on one action from more independent situations. This is a small first test of
the proposal's H2; validation by failure AUROC versus decision utility also gives
an exploratory H1 check.

The candidate set contains **only three unmodified samples of the frozen policy**:
the original proposal and its two additional samples. Manually shifted and
gripper-modified actions are excluded from fitting, selection and primary testing.

## Controlled design

All three arms use the same 126-input, 32/32-hidden-unit MLP, binary success loss,
300 AdamW updates, batch size 16 and optimization settings. Features are the
pre-action observation history and eight executed actions; candidate identity,
future observations, outcomes and two unexecuted prediction slots are excluded.
Scaling uses each fit's training inputs only, under the same normalization rule.
There is no special pairwise loss: the main experiment isolates data allocation.

| Arm | Labeled situations | Actions per situation | Training labels |
|---|---:|---:|---:|
| Natural only | 48 | Original proposal | 48 |
| One per state | 48 | One policy candidate | 48 |
| Paired branches | 16 | All three policy candidates | 48 |

The second and third arms each contain exactly 16 examples of each candidate ID.
Assignments are randomized without looking at outcomes. All three allocation
seeds and three network initialization seeds are retained and averaged; no best
seed is selected. Natural-only repeats the same three fitted models across the
allocation dimension and is not treated as nine independent training samples.

Fitting uses episodes 7000–7047; arm selection uses 7048–7063; evaluation uses
8000–8127. The original held-out test is never used for training. Because its
results had already been inspected in the earlier study, this new analysis is
explicitly exploratory. The 16 selection episodes supply 48 additional common
validation labels beyond each model's 48 training labels.

The primary contrast was fixed as paired-branches minus one-per-state test
action-selection success. The secondary contrasts are paired minus natural and
utility-selected arm minus monitoring-selected arm. Choices were saved to
`selection.json` before evaluating the new fitted models' test outcomes.

## Results

Values average all allocation/initialization combinations. These averages do not
represent an ensemble voting controller; each fitted scorer chooses separately.

| Arm | Validation failure AUROC | Validation action success | Test failure AUROC | Test action success |
|---|---:|---:|---:|---:|
| Natural only | 0.745 | 50.0% | 0.527 | 56.8% |
| One per state | 0.802 | 63.9% | 0.545 | 58.7% |
| Paired branches | 0.657 | 52.1% | 0.495 | 56.0% |

The primary paired-minus-one-per-state contrast is **−2.69 percentage points**,
with a paired episode-bootstrap 95% interval of **−6.77 to +1.04 points**.
This pilot does **not establish a benefit from paired data**. It also does not
establish that pairing is generally harmful: only 16 labeled situations enter
each paired fit, and the test is small and reused. Both validation criteria
selected the one-per-state arm, so the H1 selection contrast is zero by
construction. The high validation AUROCs did not carry over to the test set;
16 selection episodes give unstable estimates.

## Policy-only diagnostic

| Existing action choice | Test success |
|---|---:|
| Original policy proposal | 53.9% |
| Uniform random choice among three policy samples (expected) | 58.3% |
| Diffusion-loss selection | 57.8% |
| Hindsight-best of the three samples | 82.0% |

There are 64 mixed-outcome banks and 36 recoverable original failures. Diffusion
loss's informative-pair accuracy within these policy-only banks is **48.4%**,
versus 65.9% in the earlier six-candidate evaluation. These metrics use different
candidate pairs and informative-state populations; the difference is an ablation
diagnostic, not a standalone significance test.

The supplemental diffusion-loss minus random-choice contrast is **−0.52 points**,
with an episode-bootstrap interval of **−6.51 to +5.48 points**. The best new
training arm, one-per-state, exceeds random choice by only **0.35 points**
(interval **−3.21 to +3.82 points**). Neither establishes useful selection beyond
this random policy-sample control.

This changes the interpretation of the original pilot: the favorable comparison
with random choice over six candidates partly reflected the candidate set,
which included hand-designed modifications. It did not establish that diffusion
loss ranks plausible policy samples effectively. The observed random-choice
advantage over the original sample is also uncertain; random resampling is not
proven to improve expected performance.

## Budget, integrity and limits

- Equal label count and optimizer updates do not mean equal simulator time.
  Fitted continuation transitions were 10,007 for natural-only, 9,128–9,456 for
  one-per-state and 7,675–8,703 for paired branches. Prefix, replay and snapshot
  costs are additional; no exact transition-budget advantage is claimed.
- Five targeted contract tests passed: balanced allocations, source counts,
  label-independent sampling, exclusion of unexecuted/future information from
  features, tie behavior, AUROC direction and rescue accounting.
- Cached final-test scores match the original experiment's saved SHA-256
  receipts. The runner verifies complete candidate banks, original-action replay
  labels, pre-action source identity, matching action tensors and split disjointness.
- Bootstrap intervals quantify episode uncertainty conditional on the fitted
  models and allocations. They do not establish population uncertainty across
  training datasets, tasks or candidate generators.
- This is one fixed query time, friction condition and task, with one realized
  continuation per candidate. More data, repeated continuations and stronger
  outcome predictors are needed before broad claims.

## Recommended overnight follow-up

The useful next experiment is a **fresh candidate-family control**, keeping the
original policy and scorers fixed. Freeze a protocol before collecting 64 new
source episodes; execute the same six candidates once, then evaluate both the
three-policy-sample bank and the full bank on exactly those sources. Report
diffusion-loss and RND performance relative to uniform random choice *within
each bank*, within-state pair accuracy, original-action success, and hindsight
opportunity. Include matched-state uncertainty and retain all outcomes.

This can test whether the apparent discrimination in the mixed bank persists
among natural policy alternatives, rather than confusing rejection of synthetic
changes with useful action selection. It is an initial H3-related robustness
check on existing scorers, not evidence of transfer after branch-supervised
training. The current tiny H2 pilot should not be expanded with repeated tuning
on the old test set.

Expected resources: CPU-only collection and scoring, likely a few hours based
on the previous cluster run, with scheduling time uncertain. The fresh follow-up
has **not been submitted**. The exploratory pilot above is already complete.

## Artifacts and reproduction

- [Frozen protocol](protocol.json), [input hashes](inputs.json),
  [validation choices](selection.json), [complete results](result.json),
  [supplemental random-choice comparisons](random-choice-comparisons.json).
- Runner: `scripts/run_branch_supervision_pilot.py`; supplementary diagnostic:
  `scripts/analyze_policy_only_control.py`.
- Raw downloaded data stays under ignored `runs/ice-cached-scores/` and
  `runs/ice-cached-contexts/`; weights stay under
  `runs/branch-supervision-pilot-2026-10-28/`.
- Reproduction needs the same cached inputs and a new output/checkpoint path;
  the runner refuses to overwrite a completed result.
