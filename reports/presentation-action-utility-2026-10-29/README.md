# Exploratory natural-detector action-utility follow-up

The verified initial natural-rollout results are preserved in `../presentation-detector-2026-10-29`. They do not establish that the scores can rank alternative actions. This follow-up directly evaluates that missing capability, using the same frozen models and a fresh cohort.

## Fixed design
- 256 fresh episode seeds 25000–25255; same Can/Panda task, frozen Diffusion Policy, friction multiplier 0.07 and 400-step deadline.
- One source state at step 40. Three policy-generated candidates: nominal, policy_sample, policy_sample_2. Execute one eight-step chunk, then resume the same policy.
- Four supervised detector ensembles, diffusion loss, RND and logpZO. No new training, model selection or threshold tuning.
- Primary comparison: predictive GRU ungated selected success minus nominal success, paired episode bootstrap, 2,000 replicates.
- All seven ungated and gated selectors; gates reuse original calibration thresholds. Nominal-first ties. State MLP and logpZO are action-invariant controls.
- Uniform-random expected success and realized-hindsight comparisons; rescues, lost successes, informative banks, within-state concordance and action distances. Hindsight is based on realized continuations, not true success probabilities.
- This entire round is exploratory, prompted by the initial natural test findings. It does not replace the original primary comparison or test cross-task/held-out-action-family generalization.

## Resources and launch
Local six-worker CPU run, 16 shards of 16 episodes. The engineering replay (previously used seed 4004) passed exact replay and order checks and processed 1,808 transitions in 81.1 seconds. A slower planning rate of 0.0625 seconds/transition bounds the all-failure collection at approximately 85 minutes, plus 20 minutes scoring and 15 minutes setup/verification. Launch was permitted because this two-hour bound fit before 06:15.

Frozen source revision: `337d868a9266228227e6c1aab2e89a75116370e9`. First launch at 03:56:56 failed before collecting any episodes when numerical processes could not open shared memory under tool restrictions. The same source and inputs restarted with local process permission at **03:58:27 Eastern**; prior logs are preserved in `launch-attempt-001`. See `retry-002.json`. Six collectors were healthy at 04:00. Estimated completion is **05:30–06:00 Eastern**; absolute cutoff **06:15**, with collection stopping by 05:55 to reserve scoring time. The presentation deadline remains 07:00.

Run: `runs/presentation-action-utility-2026-10-29`. Monitor `supervisor_status.json`, `workflow_status.json`, `logs/workflow-retry-002.log` and `logs/collect-*.log`. Do not change the frozen collector-source.

## Preflight and audit requirements
The engineering preflight ran all seven methods, verified finite scores, changed future proposals without affecting inputs, changed future model padding without changing current scores, and checked exact state-only/logpZO candidate ties. See `preflight.json`. The production scorer requires exact cohort inclusion, nominal replay, reversed-order checks, snapshot checksums and unchanged frozen inputs. An independent audit of saved outcomes, choices and paired intervals is required before numerical presentation claims.

No follow-up result is claimed until the full cohort passes these checks. The initial presentation remains usable if this optional run does not finish. Private Git sync remains pending the previously reported ICE connection renewal; local history is saved.
