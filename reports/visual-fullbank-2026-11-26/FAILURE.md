# Stopped at the full-cohort runtime gate

Job **7353925** started November 26 at **23:55:28 Eastern** and ended at **23:59:00**, after **212 seconds**, with Slurm FAILED / exit 1. It stopped intentionally at the frozen runtime gate. **No scientific collection began: 0/128 sources.** This is an execution-budget result, not evidence about detector utility.

CUDA native parity, exact whole-model identity after asset-path rebasing, and all recorded engineering replay checks passed. The download and independent failure audit verify 520 staged input files across 130 source sets; all parent/frozen bundle hashes; both code archives; 96 exact full-horizon engineering continuations against the old serial reference; six reversed candidate pairs; 16 overlaps with the older four-future records; 64 warm-up lane prefixes; and 10,571 full integration-state hashes. No numerical tolerance was changed.

| Quantity | Verified value |
|---|---:|
| Conservative complete-cohort projection | 16.20191 hours |
| Remaining at gate | 15.82596 hours |
| Shortfall | 22.557 minutes |
| Maximum normalized candidate-pair time | 22.98108 seconds |
| Storage available | 35.41 GiB / 12,453 inodes |
| GPU time used, first + second attempts | 207 + 212 = 419 seconds |
| Unused original 16-GPU-hour allowance | 57,181 seconds |

The timing formula recomputes exactly: `(22.98107965218757 × 2080 + 1092.304998651147) × 1.15 + 2100 = 58326.89327648149 seconds`, versus 56973.47364401817 seconds remaining. All eight predeclared pair samples, including repeats, entered the maximum. Startup was measured separately, and one conservative first-step/setup allowance per source was retained. Storage was not the blocker.

The overlap itself is working: in the limiting pair, policy inference occupied 6.8125 of 7.1383 wall seconds (95.4%), with only 0.2154 seconds spent waiting for simulator responses. Measured inference time per group query rose from about 0.151 seconds in the first sample to about 0.200 seconds in the limiting later sample. This stage includes host work and transfers; these records cannot identify GPU clocks, scheduling, or another specific cause. The earlier historical estimate did not establish the actual node speed. The conservative projection is not an observed 16-hour experiment runtime.

All approximately 47 MB of output records are preserved in `runs/visual-fullbank-2026-11-26-attempt2-failed`, with Slurm receipts copied separately. Checksum comparison found no regular-file differences; only the local receipts directory timestamp changed when the extra Slurm receipt directory was added. Original outputs remain on ICE.

The hourly active-chat monitor is stopped because the job is finished. No background automation or automatic retry was created. Another execution/resource plan is required before resubmission. Do not lower the safety margin, discard slow timing samples, shrink the cohort, reinterpret the cutoff as a result, or spend beyond the original allowance silently. Any next plan must account for the 419 GPU-seconds already consumed.

Receipts: [independent failure audit](attempt2-failure/independent-failure-audit.json), [timing breakdown](attempt2-failure/timing-breakdown.json), [preservation record](attempt2-failure/preservation.json), [scheduler and logs](status-2026-11-27-0023.json).
