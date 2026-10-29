# Why the frozen score favors negative x

## Assessment

**No implementation or normalization discrepancy was found in the tested pipeline. The strongest working explanation is that natural-rollout training has not sufficiently constrained the score's response to changing an action while holding history fixed.** The data show different learned directional preferences across ensemble members, substantial redundancy between action and observation features, and limited early failure-prediction generalization. They do not identify a unique training cause or establish a remedy.

This investigation used existing data and frozen checkpoints only. It performed numerical checks, score inference, input derivatives and saved-trajectory analysis. It did not fit a model, query the policy, instantiate a simulator, collect new outcomes, select a new checkpoint, or alter either pilot. Hypothetical corrected scores on old natural inputs are diagnostic probes, not new action-effect evaluations.

## Implementation and normalization

The independent audit checked raw histories, action slots and feature construction across all **1,536 natural episodes**. It reconstructed normalization from **15,096 training prefixes** and matched all saved means/scales, checkpoint tuples and actual model buffers exactly for all three members. It also reproduced every saved score for the **12 pilot states**.

The action correction changes only the current query's eight x coordinates. Executed coordinates, correction sign, physical units and slots `[1:9]` agree. Observation history, time, rotations and gripper are unchanged. Encoder hooks confirm exactly one normalization. No sign reversal, double normalization, checkpoint mix-up, wrong feature order or action/history mismatch was found.

The action-x standard deviations are **65.6–69.4 mm**; none hit the 10 mm normalization floor. The maximum correction is **0.1455 standardized units**. All tested candidate action coordinates remain inside global training marginal ranges. This excludes an obvious scaling explosion; it does not prove that corrected actions have adequate support conditional on their histories.

The relative-command view is more informative: the full correction shifts the chunk's mean x by **−5.625 mm**, versus a **7.044 mm** training standard deviation for mean commanded x minus current gripper x at step 40. That is approximately **0.80 standard deviations** of this scalar. The corrected pilot values remain within its observed range. Neither marginal check establishes conditional in-distribution status or conclusive out-of-distribution status.

Local input gradients agree with independently computed centered finite differences to less than **3 × 10⁻¹²** in double precision. Float32 versus float64 forward differences are below **5 × 10⁻⁷**, much smaller than the recorded selection margins. These checks validate the score's numerical response, not the true success-probability derivative.

Details: [normalization audit](NORMALIZATION.md), [normalization evidence](normalization.json), [score-response evidence](response.json).

## Why negative x, and why disagreement?

The ensemble's score argmax is the full negative-x correction at all **12 pilot inputs**. For the four geometric states this was diagnostic only; the eight prospective states executed the score-selection rule, making that rule behaviorally equivalent to a constant relative correction on that cohort. The preference is widespread, but not globally constant or hardcoded. On **256 existing natural-test histories**, the five-point score probe produced:

| Predictor | Full negative-x choices | Full positive-x choices |
|---|---:|---:|
| Member 11 | 175/256 | 71/256 |
| Member 22 | 250/256 | 5/256 |
| Member 33 | 140/256 | 108/256 |
| Mean-logit ensemble | 218/256 | 31/256 |

The remaining choices were nominal or half-scale corrections. The three members disagreed about the highest-scored correction on **135/256 histories**. Their nominal-risk outputs correlate **0.803–0.893**, while their negative-correction score changes correlate **0.533–0.697**. Agreement on ordinary risk is therefore incomplete evidence about agreement on action changes.

Member 22 has the strongest systematic negative-x preference. At harmful pilot state 27116, the three members' predicted score gains for that correction are approximately **+0.00495, +0.01001 and −0.00878**. Their mean is **+0.00206**: the selected action reflects averaging conflicting responses. This is not an arithmetic or sign error, nor does it prove that one member is defective.

Changing the diagnostic aggregation from mean logits to mean success probabilities still chooses full negative x on **219/256 histories**, with only five argmax changes overall. This retrospective sensitivity check does not establish a better aggregation rule; no alternative is selected or evaluated as a remedy. The ensemble is not a calibrated uncertainty estimator, and disagreement does not supply a validated abstention threshold.

![Frozen member response curves](member_response.png)

Curves connect the five evaluated score points, relative to nominal. Different panels use different vertical scales. They describe score sensitivity only; they are not physical success curves. The broader 256-history probe has no new corrected-action outcomes and adds no evidence about the prevalence of harm.

## What the training evidence supports

The detector is trained to predict **terminal failure on natural policy rollouts**. It observes one proposed action chunk at each realized history, with no paired alternative-action outcome target. The tested use asks a different question: which modified chunk is better at that same history?

At step 40, mean commanded x and current gripper x have correlation **0.9953**; correlations between the eight x command slots have median **0.9980**. Consequently, action and observation inputs carry highly redundant position information. Different learned feature combinations can produce similar natural predictions while responding differently when only the action is changed. This is consistent with weakly constrained intervention sensitivity, not a proof that natural data can never support useful rankings.

There is no strong simple training association that “negative x means success” at this decision time: action-x/failure correlation is only **0.0313**, and its single-feature AUROC is **0.5169**. The explanation cannot be reduced to that marginal correlation.

Natural failure prediction at step 40 also generalizes imperfectly: the ensemble's AUROC is **0.7892 on training, 0.7227 on selection, and 0.6322 on the previously evaluated test cohort**. Checkpoint selection minimized episode-averaged BCE across steps 40, 80 and 120. Later test AUROCs are 0.9363 and 0.9876, but those are conditional on different still-active cohorts. They do not describe prediction quality at step 40, and their difference cannot be attributed to time alone.

All three members selected checkpoints at epochs **20–23**, then stopped after 12 stale selection epochs. Later training loss continued improving while selection loss worsened. Thus late overfitting is visible and early stopping already mitigated it. The records do not support simply training longer; intermediate checkpoints were not retained, so we cannot claim that another stopping point would fix action rankings. The existing evidence also does not isolate sample count, model capacity or optimizer behavior as the cause.

Details, per-member metrics, loss weights and relative-command percentiles: [training diagnosis](TRAINING.md), [training evidence](training.json).

## Why the harmful action mattered physically

The same correction has different consequences across the eight prospective states. Source 27116 began closer to the can and with more-closed finger joints than the other seven states. Its eight-step correction leaves rotation and gripper commands unchanged, but changes the physical trajectory from the first command.

At absolute step 56, nominal continuations keep the can approximately **12 mm** from the gripper. Corrected continuations have **127–151 mm** separation: the can has returned near its initial height while the gripper moves upward. This is consistent with losing sustained object transport after a small initial lift. Contact forces are unavailable, so an exact slip, collision or contact mechanism is unresolved. Subsequent policy actions also react to the changed history.

This state was selected for diagnosis after observing its harm. The analysis includes all eight states and all 128 saved nominal/score trajectories; the figure uses the same first evaluation stream, 100, for every state. No phase threshold or geometry gate is selected.

[Saved-trajectory figure](geometry.png) · [Geometry analysis](GEOMETRY.md) · [Geometry evidence](geometry.json)

## Research decision

Retain this frozen model as a natural-failure baseline; do not treat its action argmax as an established improvement mechanism. The implementation checks have narrowed the next question to what information and supervision make action comparisons reliable, with representation and generalization still relevant alternatives.

A useful next controlled study would test paired action-effect or relative-advantage supervision with a matched architecture and explicit data-cost comparison. A representation change, such as relative rather than absolute commands, should be an isolated factor rather than silently bundled into a new method. Such a study needs a separately frozen protocol and fresh evaluation. More epochs, member removal, a score-margin gate, changed normalization or a phase gate are not validated fixes from this analysis. No CEM, training or new simulator experiment was launched.

The original prospective result remains **52/64 versus 52/64, with ten rescues and ten lost successes**. This diagnosis neither removes the losses nor turns the old cohorts into a new held-out test.

## Reproduction and verification

Four scripts reproduce the respective audits using existing inputs: `scripts/diagnose_score_normalization.py`, `scripts/diagnose_score_training.py`, `scripts/diagnose_score_response.py`, and `scripts/diagnose_score_geometry.py`. Run from the project root with `PYTHONPATH=src .venv/bin/python <script>`.

Each numerical report records its inputs and checks. Run `scripts/verify_score_diagnosis.py` last to verify their consistency and recheck the two original pilot audits. [verification.json](verification.json) records the final script/artifact hashes and cross-report consistency checks. Both figures were visually inspected. The original runs, weights and evaluation reports are preserved.
