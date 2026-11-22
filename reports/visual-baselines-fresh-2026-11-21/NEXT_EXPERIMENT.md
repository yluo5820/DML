# Proposed diagnosis: useful alternatives versus useful scores

November 22, 2026. **Planning only: no new training, collection, allocation or goal is launched.** This is a new experiment proposal, not an amendment to the completed frozen evaluation.

## Evidence and question

The current 128-source test establishes no terminal-success advantage of either frozen visual selector over native Mulligan. It does not establish equal prediction quality, equivalence of the published methods, or absence of useful unselected proposals. Only the selected union of candidates has outcomes. All five selected arms have identical paired outcome vectors on 112 sources; that is not a measurement of all 32 candidates.

The separate earlier full-bank pilot already found a privileged, opposite-half outcome-selector advantage of +3.91 pp over native min-Q, concentrated in four of 32 sources. This weakens a universal claim that action choice at step 60 cannot matter. Its small cohort and different evaluation prevent substituting it for the missing outcomes in the new comparison.

## First proposed experiment

Complete the **entire existing 128-source, 32-candidate bank** using **16 paired futures per candidate**, while preserving all recorded inputs, scores, choices and models. This is 65,536 candidate continuations in total (before exact executable-command deduplication), four times the earlier 32-source full-bank pilot. Reuse the already verified 2,288 selected continuations only if the frozen command/RNG/backend contracts match exactly; otherwise preserve them separately and resolve the implementation contract before execution. Do not replace or overwrite the completed run.

All 128 sources are included; no filtering to the 16 states with visible differences or the sources where visual scores disagree. Existing data/score reuse avoids repeating expensive visual feature generation. Treat this as an explicitly **post-result mechanism diagnostic** on an inspected cohort, not a new untouched confirmation.

For each source, use futures 100–107 to choose the empirically best proposal and evaluate it on 108–115, then reverse the halves. Compare this outcome-assisted selector with native min-Q, both frozen visual choices, uniform-over-all-32 expected utility, and first proposal. The ordinary learned choices remain locked before new outcomes. This finite-label selector has privileged simulator information and is not a deployable method or a true oracle.

Primary: source-average opposite-half outcome selector minus native min-Q terminal success, matching the earlier diagnostic. Prespecify the two visual gaps and uniform comparison as secondary. Retain all allocated sources, rescues/losses, full-bank action-effect distributions, within-source score/outcome concordance and denominators, split-half repeatability and source-cluster uncertainty. The prior 5 pp practical scale is the planning reference; freeze the reporting/precision plan before collection. Do not stop or expand according to a favorable significance result.

## Interpretation rules

| Observed pattern | Supported inference | Remaining limitation / next question |
|---|---|---|
| Disjoint-future outcome selector reliably beats learned choices | The bank contains useful alternatives that the current learned selectors miss | Does the missing information arise in predicted features, the readout/training target, or decision use? |
| Outcome selector improves over uniform but not native | Native already captures much of this measured selection opportunity | Visual models may still lag; this is not evidence that actions do not matter |
| Outcome effects are reproducible but no practically useful gain over native is resolved | Limited improvement opportunity at this decision point is plausible | Finite-label selection may still miss rare better candidates; report precision rather than declaring zero headroom |
| Apparent action preferences fail to repeat across halves | Available labels do not resolve stable action differences | Do not diagnose either scorer failure or absent headroom from this null |

If the full-bank diagnostic identifies missed predictable differences, the next mechanism test should hold candidate data, representation, model capacity and fitting budget fixed while testing the relevant supervision/decision hypothesis. Earlier paired-loss and geometry experiments remain evidence: merely adding a pairwise loss has already failed in another setting, while geometry helped under a matched recipe. Neither automatically explains the visual result. If the opportunity is small, a separately frozen decision-time or commitment-duration study is more informative than optimizing a ranking rule on almost equivalent choices.

## Scaling, prediction and actor–critic connection

Larger evaluation cohorts improve precision; they do not improve models trained on only 32 sources. The present visual-minus-native intervals already limit large average gains in this exact frozen setup. A later **fresh confirmation**, provisionally 256 sources, should be sized from the full-bank source-level variability and a declared practical effect/precision target before launch, rather than repeated until a difference appears. Increasing training data is a distinct study and needs a new held-out test.

Measure monitoring discrimination and within-state action discrimination separately. Natural-rollout AUROC asks whether difficult trajectories receive higher risk; action selection asks whether the score correctly orders alternatives at the same state. The completed test primarily evaluates the latter through execution. Foresight's paper studies monitoring, whereas FIERCE's full pipeline uses evaluator feedback during policy learning; this static ranking test is an explicit component adaptation.

For binary terminal success and a fixed remaining horizon/continuation policy, the ideal action-conditioned success predictor is a finite-horizon action-value function. The relevant intervention quantity is its difference from nominal. Scoring candidates is already connected to actor–critic/value-based selection; the research contribution sought here is an experimentally supported explanation of which information survives the change from monitoring to counterfactual action evaluation, and how to use it. No new actor-training loop is required for the proposed diagnosis.

## Resource boundary

This is not the earlier CPU-only Can experiment. Square physics runs on CPUs, but the native controller and large visual models use GPU inference. The completed fresh evaluation spent approximately 51 minutes in visual encoding/features and 25 minutes in selected-action execution. The earlier 16-lane full-bank engineering trace also spent more time in inference than physics. The proposed 65,536-continuation bank is roughly 29 times the completed selected-only continuation count; wall time will depend on verified batching, horizon lengths and CPU/GPU throughput. Obtain a measured engineering/time/storage gate before requesting a fixed bounded allocation; do not promise that the previous runtime scales only with the number of states.

Sources: [current results](INTERPRETATION.md), [earlier full-bank diagnostic](../mulligan-pilot-2026-11-01/INTERPRETATION.md), [mechanism program](../contribution-decision-2026-11-01/MECHANISM_PLAN.md), [seven-score replication](../action-utility-replication-2026-11-02/README.md), [Foresight](https://arxiv.org/html/2606.23085v1), [FIERCE](https://arxiv.org/html/2609.18651v1), [action-value definition](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html#value-functions).
