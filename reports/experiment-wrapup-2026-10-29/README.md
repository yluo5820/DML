# Experiment presentation packet

**Current version: [four slides for three minutes](THREE_MINUTE_OUTLINE.md).** This replaces the longer outline for the user's presentation. The earlier material below is retained as reference only. No additional slides are needed.

Prepared October 29, 2026, at the user's requested stopping point. This packet contains an updated outline and copy for an existing PowerPoint, not a newly authored slide deck. It covers methods, setup, baselines, initial results and implications, without the overall background.

- [Slide outline and presenter notes](SLIDE_OUTLINE.md): nine main slides and four optional backup slides.
- [Clean slide copy](SLIDE_COPY.txt): only titles and on-slide content; table columns are tab-separated for pasting.
- [Research progress](../../RESEARCH_PROGRESS.md): current status and study history. Experiment work is paused.

## Suggested section order

1. Simulation and intervention protocol.
2. Failure prediction baselines and unequal training data.
3. Natural early prediction results and the matched auxiliary-supervision comparison.
4. Exploratory policy-sample action selection.
5. A defined correction family and the directional ranking problem.
6. Matched paired-supervision protocol.
7. Latest learned-selection null result.
8. Privileged simulator controls showing useful corrections exist.
9. Initial findings, limits and remaining questions.

Backup slides cover the earlier critic and mechanism pilots, all seven gated/ungated selection methods, all latest controls, and paper references with adaptation limits. For a shorter section, omit the small-pilot detail in slide 5 and move the baseline table to backup; preserve the distinct natural-prediction, policy-sampling and structured-correction cohorts.

## Figures ready for insertion

| Slide | PNG | Vector PDF | Interpretation |
|---|---|---|---|
| 1 | [Simulation sequence](figures/can_branching_illustration.png) | — | Actual earlier outcome-selected example; retain caption |
| 3 | [Early detection](figures/early_failure_prediction.png) | [PDF](figures/early_failure_prediction.pdf) | AUROC and episode-bootstrap intervals |
| 4 | [Policy-sample selection](figures/exploratory_policy_samples.png) | [PDF](figures/exploratory_policy_samples.pdf) | All seven ungated gains and paired intervals |
| 5 | [Correction map](figures/correction_family.png) | [PDF](figures/correction_family.pdf) | Prescribed command changes, not measured trajectories |
| 7–8 | [Paired-supervision comparison](figures/paired_supervision_comparison.png) | [PDF](figures/paired_supervision_comparison.pdf) | Paired gains against nominal with source-cluster intervals |

## Evidence boundaries

The natural-prediction study has 256 test episodes. The exploratory policy-sample study uses a separate 256-state cohort and one realized future per candidate. The latest correction study has 64 independent test states with eight nested futures each. These are separate experiments; their absolute success rates are not a training progression.

The latest P/B models choose identically on all 64 observed states. The resulting zero empirical difference and zero-width bootstrap interval do not prove population equivalence. Split-half simulator selection uses privileged test-state rollouts on disjoint selection and evaluation futures. Realized hindsight is an optimistic comparison that reuses outcomes for selection.

The numerical claims come from previously audited results. Their result-file hashes and this packet's output hashes are recorded in [manifest.json](manifest.json). The original frozen run bundles, earlier slide decks and raw experiment outputs remain unchanged. Paper names and links were checked against the primary arXiv records. There was no new experiment, model selection or retraining for this packet.
