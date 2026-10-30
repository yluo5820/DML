# Loss-strength development pilot: completed

Increasing the added loss weight from 1 to 32 did not improve the ensemble’s selection-set action-difference MSE under the fixed training protocol. Difference-only training did not improve it either. These are development results on reused training/selection data, not fresh-test performance or proof that all optimization changes would fail.

## Matched comparison

| Objective | Ensemble selection difference-MSE ↓ | Predicted effect RMS | Selected epochs (11 / 22 / 33) | Choices (zero / −1 / −0.5 / +0.5 / +1) |
|---|---:|---:|---|---|
| bce | 0.11882507 | 0.468 pp | 9 / 48 / 21 | 0 / 31 / 0 / 0 / 1 |
| weight1 | 0.11883053 | 0.462 pp | 9 / 37 / 27 | 0 / 32 / 0 / 0 / 0 |
| weight32 | 0.11889746 | 0.584 pp | 49 / 0 / 1 | 0 / 30 / 0 / 0 / 2 |
| difference_only | 0.11897979 | 0.863 pp | 27 / 0 / 2 | 0 / 32 / 0 / 0 / 0 |

Primary development contrast, weight32 minus weight1: **+0.00006692 MSE** (lower is better). A zero-effect predictor has selection MSE **0.11889648**. No inferential claim or confidence interval is assigned to this selected development comparison. The 32-source selection set is reused for checkpoint selection.

The original BCE and unit-weight controls reproduce their prior selected epochs in every member, with maximum parameter difference 4.40e-6. All three members are retained. In the stronger-loss variants, member 22 selects epoch zero, and member 33 selects epoch one or two. Member 11 adapts further, but its individual improvement does not justify discarding the other members.

## All member fits

| Objective / member | Selected training difference-MSE | Selected selection difference-MSE | Last epoch |
|---|---:|---:|---:|
| bce / 11 | 0.10361578 | 0.11873401 | 17 |
| bce / 22 | 0.10226472 | 0.11886905 | 50 |
| bce / 33 | 0.10362384 | 0.11886909 | 29 |
| weight1 / 11 | 0.10359644 | 0.11874032 | 17 |
| weight1 / 22 | 0.10230188 | 0.11888151 | 45 |
| weight1 / 33 | 0.10355821 | 0.11887209 | 35 |
| weight32 / 11 | 0.10162240 | 0.11831072 | 50 |
| weight32 / 22 | 0.10330112 | 0.11925285 | 8 |
| weight32 / 33 | 0.10379262 | 0.11903221 | 9 |
| difference_only / 11 | 0.10035740 | 0.11858352 | 35 |
| difference_only / 22 | 0.10330112 | 0.11925285 | 8 |
| difference_only / 33 | 0.10369828 | 0.11902428 | 10 |

## What this resolves

The difference-loss gradient is connected and correct in the preceding numerical audit. Its raw strength is small at the parent models, but simply increasing its coefficient under the existing normalization, architecture and stopping rule is not sufficient here. Even the selected training fits remain close to the zero-effect comparator. This does not identify representation as the unique cause: optimization schedule, checkpoint selection, state coverage, target noise and hidden state remain possible contributors.

The next controlled question is whether explicit relative-action inputs improve target fitting and selection-set ranking while matching model capacity and loss. A small training-only fitting check should precede that comparison, so inability to fit and inability to generalize are distinguishable. Preserve the current policy, correction map and old test result. Any modified model needs a separately frozen fresh evaluation before a success-gain claim.

## Execution and verification

The ICE test-only scheduling probe forecast October 30 at 12:20:39 Eastern, about twelve hours after the check. No real Slurm job was submitted. The prespecified local fallback used one CPU thread and completed all 12 fits in **5.46 seconds**; the supervisor completed normally within its ten-minute cap. Engineering smoke fits remain separate and are not used for model selection.

Independent verification reloaded all selected checkpoints through the original detector implementation, recomputed selection metrics with NumPy, checked full 128/32 source inclusion, input/source/checkpoint hashes, unchanged normalization, minimum-loss selection, all common batch-order prefixes, and reproduction of the original B/P controls. The old test data were not loaded.

- [Fixed protocol](PROTOCOL.md)
- [Launch/resource record](launch.json)
- [Full numerical results](results.json)
- [Independent verification](independent-verification.json)
- [Preceding gradient and target diagnosis](../paired-supervision-diagnosis-2026-10-30/README.md)

Full checkpoints and histories: `runs/loss-strength-2026-10-30-local/fit`. Frozen source revision: `5e557c3` (full identity in launch.json). No new research monitor or goal was created because this bounded run completed during the active session.
