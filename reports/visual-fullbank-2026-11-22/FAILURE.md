# Runtime gate stopped the full-bank attempt

ICE job **7244941** started November 23, 2026 at **19:18:15 Eastern**, then stopped at **19:21:42**. It used **3 minutes 27 seconds**. Slurm reports FAILED because the workflow deliberately stops when the whole-cohort time/storage gate rejects the allocation.

**No scientific results were collected: 0 of 128 states ran.** The earlier overnight completion estimate is withdrawn. No replacement job is queued by this check.

## What passed

- Both excluded engineering sources, with 16 simulator lanes and the frozen 4+12 inference layout.
- Exact original model fingerprints after asset-path relocation; pinned asset bytes and unchanged snapshot/controller/RNG restore checks.
- Native reference action and Q parity, with zero recorded discrepancy.
- Six complete reversed-order candidate pairs: 96 engineering continuations exactly reproduced, with all per-step inputs, actions, rewards, success, step, integration states and hashes checked.
- All 16 prior four-future engineering overlaps matched exactly.
- Storage: approximately **56.48 GiB and 10,608 inodes** free at the gate.

## Why collection stopped

The frozen estimator takes the slowest measured engineering candidate, scales its elapsed-plus-write time to the full remaining horizon, and applies that rate to all 4,160 candidate groups (128 banks plus two complete order repeats). It adds a 15% margin and 35 minutes of reserves.

| Quantity | Recorded value |
|---|---:|
| Slowest normalized 16-future candidate | 25.48 seconds |
| Conservative full-cohort projection | 34.45 hours |
| Time remaining in original allocation | 15.91 hours |
| First measured rollout: inference / physics | 2.66 / 6.22 seconds |
| Later measured rollouts: physics | 1.55–1.84 seconds |

The first unusually slow physics measurement is consistent with startup overhead or a transient slowdown, but the records do not isolate its cause. The estimator magnifies that cost by treating it as recurring full-horizon work. This is a planning projection, **not evidence that the complete experiment actually needs 34 hours**.

Even a sensitivity calculation that excludes the first measurement and ignores all file-writing costs still projects **17.96 hours** under the same conservative formula. That calculation is diagnostic only; it does not replace the frozen gate or justify ignoring it. The earlier 7–10-hour forecast came from older average timings and was not validated for this execution plan.

## Preservation and next decision

All approximately 33 MiB of output, plus Slurm stdout/stderr, are preserved locally in `runs/visual-fullbank-2026-11-22-attempt1-failed`. A checksum comparison found no differences from the remote output. The [independent failure audit](attempt1-failure/independent-failure-audit.json) checks all staged input identities, fixed code archives, engineering arrays and old overlaps, and reproduces the gate calculation exactly. This audit verifies the failed attempt's records; it is not a completed scientific evaluation.

A revised execution/resource plan is required before resubmission. The next engineering work should time startup separately from sustained stepping, record repeat timings and actual full-horizon execution, and assess CPU allocation before deciding whether the same experiment can fit. Any new plan must retain all 128 states, all candidates/futures, frozen models and exact checks, preserve this attempt, and account for the 207 GPU-seconds already used. No automatic retry, extra allocation or scientific change was made.
