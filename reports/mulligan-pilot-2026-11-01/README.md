# Mulligan native proposal-bank pilot — November 1, 2026

Status: **completed and independently verified on November 3, 2026**. ICE job 6768594 ran 11:01:55–12:38:10 Eastern. All 32 sources, 1,024 distinct proposals and 16,384 continuations are preserved locally. Node and local audits passed. The prespecified privileged opposite-half selector minus native critic K32 result is **+3.91 pp [95% source interval +0.20,+8.40]**, with gains concentrated in four sources. Start with the [interpretation](INTERPRETATION.md), [full results](results.json), [independent audit](independent-verification.json), and [secondary verification](secondary-verification.json). Historical launch and queue notes below are preserved.

## Mechanism question

Does native critic selection leave useful actor-generated alternatives unselected, or is the recoverable improvement small within the proposal bank? The primary comparison is a privileged opposite-half outcome selector versus native min-Q selection, not a new algorithm claim or a calibrated-failure-probability test.

Use the released Square-Narrow round1 **baseline collection** cell, training seed1, DIVL head and its identical parent IDQL actor. This is a native HiL-IDQL/DIVL decision-mechanism pilot, not reproduction of Mulligan's human collection campaign or its five-training-seed benchmark.

## Frozen scientific plan

- All 32 fresh sources **31000–31031**, fixed-time snapshot at step 60; native first-success stopping and step 400 deadline.
- Engineering IDs **30990–30991**, excluded from every scientific estimate. No replacements chosen from engineering outcomes.
- One coherent bank of 32 actor samples per eligible source, six executable actions per proposal. Random slot order is independently fixed before outcomes. K=1,2,4,8,16,32 share nested bank prefixes.
- Execute every distinct command prefix on 16 paired continuation streams **100–115**, then resume the same N32 controller. Preserve proposal multiplicities for uniform expected utility.
- Primary: select by successes on futures100–107, evaluate on108–115; reverse, then average directions within each source. Compare with the frozen min-Q K32 choice. Exact earlier-slot ties.
- All 32 sources remain in the denominator. Early success contributes success1 and benefit0; no harder replacement. Eight-future groups are nested within source, not 512 independent contexts.
- Paired bootstrap:10,000 draws, seed2026110121; practical comparison scale5pp. Report rescues/lost successes and uncertainty even for negative results. No test tuning, checkpoint/member selection or new variants.
- Secondary: uniform expected, first proposal, nested critic K curve, explicitly optimistic same-bank hindsight, Q-member disagreement, conditional pair concordance/ties, split-half repeatability and discounted autonomous reward. The critic's training target includes discounts/backups/intervention penalties; a utility gap does not establish calibration error for that target.
- Separate native N1/N32 whole-episode checks use the same 32 fresh placements, one episode per controller/source. They are not pooled with the one-decision comparison.

Full scientific specification: [approved experiment](../reference-mechanism-check-2026-11-01/NEXT_EXPERIMENT.md). Machine-readable protocol: `configs/mulligan_pilot_2026-11-01.json`.

## Execution checks and evidence limits

Pinned reference revision: `bc42da1fe42274e41b59e6d5c84d4fceb7ad5ef8`.
DIVL revision: `cfde1ce3b7d40de46995fc8b335708f46c817442`.
IDQL parent revision: `e4c8346e99eddb0e6e59dfee58a3cbdd9d160368`.
All seven released files matched pinned hashes; actor tensors and statistics matched exactly. The native runtime uses its unchanged lockfile (MuJoCo3.3.7, robosuite1.5.2, Torch2.11; Linux cu128).

Eleven software checks cover future-split leakage, source-level intervals, early-success denominators, duplicate proposal weights, ties, stream separation, conditional ranking counts, and exact retained-command formatting. The first excluded short replay passed. The current local check additionally passed live-versus-restored state equality, two-observation/two-sample native API parity, and independent NumPy critic prediction (maximum error 2.60e-7). These do not establish GPU or full-horizon replay; those remain mandatory on the allocated node.

The final audit independently verifies full cohort inclusion, archives against frozen Git revisions, released model files, pre-action choices, causal inputs, action normalization, NumPy critic predictions, exact stored replay/order traces, native fidelity traces and all source-bootstrap intervals. Its NumPy tolerance is fixed at atol 5e-5 / rtol 2e-5; recorded executed commands and same-device replay remain exact. No result is delivered as final until a verified local download passes the audit.

## Resources, storage, and stopping

Approved maximum: **one H200, 32 CPUs, 64 GiB,8hours**, including runtime setup and engineering. Physics uses16 simulator workers and batched GPU inference. At most 16,384 main continuations, plus engineering/order checks and 64 native fidelity episodes. The runtime gate projects the whole fixed workload with 20% margin and a 40-minute allowance for overhead/verification. If it cannot fit, stop before scientific collection and report the constraint; do not silently shrink any allocation.

Runtime, Python/packages and public checkpoint downloads live on job-owned compute-node temporary storage. Persistent outputs retain every causal float32 observation/command, reward, success, step and integration-state digest; full integration vectors on engineering, full source snapshots/prefix traces, reversed-order replay traces, and frozen choice receipts. Data are losslessly compressed.

Source 31000–31015 outputs live in home;31016–31031 in a new project-storage bank directory linked from home. Download with **symlink dereferencing** (`rsync -L`). Home reserve 512 MiB; project reserve 256 MiB. The separate [cache cleanup](../storage-review-2026-11-01/SUMMARY.md) recovered 3.88 GiB without removing research artifacts. Do not delete older outputs to make room.

No automatic scientific follow-up is authorized under the pilot monitor. Repairs must preserve the protocol and prior data and remain within the original eight-GPU-hour budget. Do not edit healthy frozen code or change unrelated jobs. A scheduling test-only probe is not a submitted job; consult launch.json for the actual ID and allocation state.

## Launch and monitoring

[Launch receipt](launch.json) and [scheduler snapshot](submission-status.txt) verify the actual submission. The submitted job currently has no assigned start time. An earlier test-only probe for this resource request suggested Monday November 2 around 12:09 Eastern; it is a provisional queue estimate, not an allocation or a promise of results. Planning window: up to eight hours after allocation, with a measured runtime estimate after the GPU engineering gate.

Remote fixed checkout: `/storage/ice1/9/8/yluo432/dml-mulligan-pilot-2026-11-01`. Main output: `/home/hice1/yluo432/dml-runs/mulligan-pilot-2026-11-01`. Second-half banks: `/storage/ice1/9/8/yluo432/dml-mulligan-banks-2026-11-01`. Download with symlink dereferencing. The original fixed checkout remains unchanged when subsequent documentation is synced.

Monitor `finish-dml-mulligan-pilot` checks every 30 minutes, stays quiet on unchanged healthy progress, and reports actual start, material failure/action required, and verified completion. It must stop after completed delivery or a terminal scientific/execution blocker. No goal or automatic follow-up experiment was created. Current usable SSH session is VLM's `benchmarks/.local/ice.sock`; DML's normal helper can be used after its socket is restored.

## Local Apple-GPU benchmark — November 1, 21:45 Eastern

The user requested a local alternative to the queue. A bounded engineering-only benchmark on the M4 Pro passed exact native API, independent critic and full-horizon reversed-order replay checks. The measured full workload scenario is about 43–54 hours locally, about 65 hours with margin/allowance, based on one excluded source. This supports retaining job 6768594; no scientific collection or cluster configuration changed. See [benchmark details](LOCAL_GPU_BENCHMARK.md). The GPU compute-node gate and final scientific audit remain required.
