# Implementation and normalization audit

Status: **PASSED** for the checks below. Existing artifacts only; no simulation, training or model selection.

Independently checked raw history/action alignment and feature construction for 1536 original episodes across all four splits. Observation histories match the prior/current saved observations exactly; executable xyz/gripper values match policy slots [1:9]. Failure labels are 1 for failure.

Reconstructed training-only normalization from 15096 valid prefixes through step120 without calling the production normalizer. All 127 means/scales, auxiliary delta scales, checkpoint tuples, actual state buffers and loaded model buffers match exactly for seeds11/22/33. The relevant frozen-training and current code ASTs agree.

The eight action-x standard deviations range from 0.065623 to 0.069403 m; none hit the 0.01 floor. The largest tested correction is 0.145476 standardized units (maximum over all slots/candidates; differences across source rounding are negligible).

For all 12 pilot states, only the current query’s eight x coordinates change. Nominal and unaffected history/orientation/gripper/time are exact. Recorded executed xyz matches the independently reconstructed sine correction. Encoder hooks verify exactly one normalization, and all saved member logits and ensemble reductions reproduce exactly.

Sources with any x candidate coordinate outside the global training marginal range: {'mechanism-pilot-2026-10-29': 0, 'score-selection-pilot-2026-10-29': 0}. Full action-z summaries and the five nearest training observation contexts at step40 are in normalization.json. These are descriptive support checks, not proof of joint or conditional support.

No sign flip, slot-order error, action/history mismatch, wrong normalizer, duplicate normalization, checkpoint mixup or correction-unit discrepancy was found in these tests. This shifts attention toward what the frozen score learned and whether its natural-rollout objective constrains intervention rankings; it does not by itself prove the training explanation.

The normalizer summarizes all valid natural queries through step120, while the failure loss is evaluated at steps40/80/120. That is the implemented training design. No alternate normalization is selected or evaluated as a remedy here.

Exact checks, cohort counts, per-source measurements and input hashes: [normalization.json](normalization.json).
