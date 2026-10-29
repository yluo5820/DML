# Presentation brief: verified initial results

## A concise opening
Our project asks whether a detector that predicts natural robot failures can also judge alternative actions at the same state. Those are different capabilities. We built a reproducible branching simulator, then evaluated seven fixed scores on a fresh natural-rollout cohort. The first results show modest early supervised prediction, much easier late detection, and no established benefit from our auxiliary future-state prediction objective.

## Evidence-supported points
- The branching demo is operational: restore one state, replace one 0.4-second action chunk, resume the same frozen policy, and measure success. The illustrated rescue is selected for explanation, not an estimate of average improvement.
- All 1,536 planned natural episodes finished, including all 256 fresh test seeds. There were 97 test failures and 159 successes.
- At 2 seconds, supervised AUROCs are approximately 0.62–0.64. The tested diffusion-loss, RND and logpZO adaptations are approximately 0.50–0.52. These groups receive different data and supervision; this does not establish a superior architecture or outperform the original papers.
- The matched predictive-versus-temporal comparison is +0.56 AUROC percentage points, with a paired 95% interval of −1.45 to +2.46. We do not establish an auxiliary-prediction benefit.
- At 4 seconds, a state-only model reaches 0.957 AUROC on all 256 episodes. This motivates a direct action-utility test: state discrimination alone cannot rank actions at an unchanged state.
- At 6 seconds, 144 episodes have already succeeded, leaving 112 active episodes. That change in population is explicit; no test episodes are missing.

## How this fits the proposal
H1 is an evaluation question: do rankings under natural failure prediction agree with rankings under same-state action utility? The initial natural results and operational demo supply the two prerequisites. A fresh frozen-detector branching comparison is the next direct test. H2 compares paired-branch supervision with independent intervention labels under matched resources. H3 tests transfer to an action-change family absent from branch training. Neither H2 nor H3 is established by these initial results. The matched predictive auxiliary-loss comparison is a preliminary supervised-model study, not the proposed paired-label H2 experiment.

## Likely questions
**Why can a separate score improve a policy?** A sampled imitation policy optimizes its training objective, which need not equal success in the shifted execution condition. An evaluator can help only when alternatives have different outcomes and its ranking captures that difference. Improvement is an empirical question. An actually optimal policy under the same information, objective and available choices would leave no such gain; detectors may still support abstention, handoff or options outside that policy.

**Is this beam search?** Selecting among a small candidate bank is a simple inference mechanism. Our intended contribution is evaluating which failure scores are useful for that decision, and whether interventional labels change that utility. Candidate search itself is not claimed as a novel algorithm.

**Is this FIERCE or Foresight?** No. We use their ideas as references. Our low-dimensional GRU and auxiliary next-state loss are component adaptations, with no official-method reproduction claim. The reading guide details the differences.

**Why is training short?** Twelve small low-dimensional models trained in about 27 seconds. Collecting the 1,536 simulated episodes took roughly 80 minutes, and scoring plus a documented evaluation-only repair added time. Short model fitting does not imply only a few trajectories were used.

**What does the uncertainty mean?** Intervals resample complete test episodes and condition on the trained three-member ensembles. They do not measure variation across new policy training runs or tasks. Thresholds target a pointwise 10% calibration false-alarm rate, not an anytime guarantee.

## Ready files
- `presentation/DML-initial-results.pptx`: ten editable slides, embedded speaker notes, native data tables and charts.
- `presentation/speaker-notes.md`: notes and direct paper links.
- `RESULTS.md`: full numerical report and caveats.
- `detector-comparison.png` and `.pdf`: shareable scientific comparison figure.
- `demo/can-branching-demo.png`: actual simulation image sequence, explicitly illustrative.

Any follow-up results should be appended as exploratory evidence, preserving the original primary result above.

## Completed exploratory action-utility follow-up

All 256 fresh states and 768 candidate outcomes completed. Predictive GRU selected success was 62.89% versus 57.03% nominal, +5.86 percentage points (paired 95% interval +0.39 to +11.33), with 32 rescues and 17 lost successes. Temporal GRU achieved 62.50%; their difference remains inconclusive. Random expected success was 55.99% and realized hindsight 78.13%. See ../presentation-action-utility-2026-10-29/RESULTS.md for all seven gated/ungated methods and limitations. Use presentation/DML-presentation-results.pptx and speaker-notes-final.md for the completed talk. This supports initial action utility in one fixed task; paired-label supervision and generalization remain future work.
