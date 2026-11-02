# Local Apple-GPU feasibility check — November 1, 2026

Status: **completed and independently verified**. Short inference checks and full-horizon reversed-order replay passed. The approved cluster job 6768594 remains queued and unchanged. No scientific sources have been collected locally.

## Purpose and scope

The user authorized a small local GPU benchmark to determine whether avoiding the cluster queue could yield earlier results. This is execution planning, not a scientific comparison. It uses only the previously saved engineering source 30990 at step 60, two preassigned proposal slots, and continuation streams 100–115. The original scientific cohort, released models, native policy, normalization, precision and deterministic settings remain unchanged. The saved source prefix was generated on CPU; these checks do not verify a complete MPS-native source-generation pipeline or replace the allocated-node gate.

Hardware: Apple M4 Pro, 14 CPU cores, 24 GiB unified memory. Existing pinned runtime: PyTorch 2.11.0; Apple MPS inference with explicit CPU fallback disabled. MuJoCo physics remains on CPU.

## Completed short check

| Simultaneous continuation lanes | Actor proposals per lane | Warm policy-query time | Native API discrepancy | Repeated commands/Q |
|---|---:|---:|---:|---|
| 1 | 32 | 0.124 s | 0 | Exact |
| 4 | 32 | 0.652–0.655 s | 0 | Exact |
| 16 | 32 | 2.490–2.519 s | 0 | Exact |

Each layout used one initial call and two timed warm repeats. Native API comparisons used the same device and batch layout. Three continuation decisions in each short 16-lane rollout took about 7.7–7.8 seconds, including physics. Forward/reversed candidate order reproduced all recorded commands, causal observations, rewards, success flags, and simulator integration vectors exactly through step 84. This does not establish CPU/MPS trajectory identity.

All seven model-file hashes were checked. Independent float64 NumPy critic evaluation agreed within the unchanged atol 5e-5 / rtol 2e-5; the largest absolute discrepancy was 4.223e-7. The original BLAS implementation emitted floating-point warnings despite finite matching outputs. A separate finite-value audit and explicit einsum contraction calculation reproduced all 1/4/16-lane critic banks without those warnings, with the same maximum error. Original logs are preserved; checks were not relaxed.

The short benchmark completed in approximately 63 seconds. The largest sampled GPU-driver allocation was 1.10 GiB, and parent-process peak RSS was 1.21 GiB. These counters exclude a complete, non-overlapping system memory accounting and must not be added together. The full extension sampled a maximum sum of process-tree RSS of 9.20 GiB. Shared pages can be counted in multiple processes; this is not unique physical memory, and it must not be added to the GPU-driver counter. No out-of-memory failure occurred.

## Full-horizon timing and conclusion

With 32 sources × 32 proposals and 16 futures batched together, a full-length continuation needs 56 new policy queries after the forced six-action prefix. At the measured 16-lane latency, main inference alone would take about 40 hours if every bank reaches step 400; adding 20% gives about 48 hours before other overhead. This is a full-length workload scenario, not a cohort runtime estimate: early stopping, deduplication and early source success can reduce work. The 1-lane scenario is about 32 inference-hours, but changing batching would require fresh numerical and execution verification. No batch-layout change has been made.

The two preassigned proposals and their reversed-order repeats each required all 56 policy queries. Some lanes succeeded earlier, but at least one lane in each batch reached step 400, keeping the fixed 16-lane batch active. Measured batch times were **150.55, 163.80, 181.92 and 188.10 seconds**. Policy inference accounted for 98.3–98.7% of these times. Sustained timings became slower during the test; no causal attribution to thermals or another process has been established.

Extrapolating those observed times to 32 sources × 32 distinct proposal banks gives **42.82–53.50 hours** for main continuations. The conservative scenario uses the slowest measured batch, a 20% margin and 40 minutes of allowance: **64.87 hours**. This is a capacity-planning scenario from one excluded engineering source, not a precise cohort ETA. Early-completed sources, duplicate chunks and all-successful batches could reduce work. Compression, environmental load and long-duration performance could change it in either direction. Nothing here establishes that every source has this duration.

**Decision:** retain the submitted cluster job and do not start the full scientific cohort locally. An Apple-GPU fallback works numerically on these checks, but there is no credible measured case that it will beat the current tentative cluster wait plus execution. Smaller local engineering pilots can benefit. For this implementation, accelerating physics alone would address less than 2% of the measured rollout time; policy inference is the bottleneck. The H200 full-horizon/runtime gate still has to pass on allocation, and no GPU completion-time claim is inferred from the Mac benchmark.

The full extension finished in about 11½ minutes, within its fixed 12-minute deadline. Exact observations, executed commands, rewards, success flags and integration states matched for both forward/reversed pairs. The independent saved-array audit verified 11,194 integration-state hash records across the unique stored short/full runs (overlapping time prefixes are not independent data), all replay arrays, source/model/code identities, native bank choices and finite NumPy critic predictions. Raw logs and archived benchmark sources are retained. This does not replace the complete two-source CUDA engineering gate, verify task performance, or authorize mixing CPU/MPS/CUDA scientific outcomes.

## Records

- Short benchmark: `runs/mulligan-pilot-2026-11-01-preflight/mps-benchmark-001`.
- Full timing/replay extension: `runs/mulligan-pilot-2026-11-01-preflight/mps-full-timing-001`.
- Launch receipts and original logs sit beside those directories.
- Both runs have process-group deadlines; the full extension is bounded at 12 minutes.
