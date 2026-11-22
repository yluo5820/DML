# Fresh evaluation of three frozen paper-based baselines

**Verified complete — November 22, 2026:** ICE job 7235351 ran from 08:34:14 to 10:09:26 Eastern (1h 35m), exit 0. All 128 fresh sources and 2,288 selected-action continuations passed node and independent local audits. The full 10.80 GB logical output is downloaded and checksum-matched. Native Mulligan: **416/512 (81.25%)**; Foresight reconstruction: **409/512 (79.88%)**; FIERCE-inspired adaptation: **412/512 (80.47%)**; fixed random: **416/512**; first proposal: **411/512**. Neither visual selector demonstrates an advantage in this test. [Interpretation and limitations](INTERPRETATION.md), [complete results](results.json), [completion receipt](completion.json).

Authorized November 21, 2026 after the completed local diagnostic. This compares the released Mulligan/DIVL controller, an independent Foresight visual reconstruction, and a FIERCE-inspired progress/risk adaptation. The latter two use our full-prefix minimum-risk ranking adapter. It is not a full-paper reproduction or an isolated causal comparison of paradigms.

## Frozen comparison

- 128 fresh sources **67000–67127**, excluded engineering **66990–66991**. The previous 16 test sources stay separate; no pooling, replacements or filtering.
- Native Square-Narrow, one choice at step 60, deadline 400. Each method sees the same 32 actor-generated six-command candidates. Native min-Q is also nominal. Controls are first proposal and one independently presampled uniform slot per source.
- Four paired continuation streams **100–103** per distinct selected executable prefix, with identical-command deduplication. Resume the same frozen native N32 controller. All choices lock before any scientific continuation. Early successes remain in all allocated-source denominators.
- All existing predictor/readout/calibration weights and development records are reused unchanged. **No training, recalibration, model selection or optimizer retuning.** Original training uses 32 sources, validation 8, calibration 16; one calibration failure limits calibration assessment.
- Report all five arms, both visual-minus-native source-average terminal-success contrasts, paired source-bootstrap intervals (10,000 draws, seed 2026112101), rescues/lost successes, improved/worsened/tied sources and changed executable choices. The sampling unit is 128 sources; futures are nested. Inspect score margins and independent float64-choice disagreements. No full-bank hindsight or full-bank uniform expectation is available.
- Evaluation uses canonical batch-one float32 CUDA, TF32 disabled. The previous MPS pilot remains separate. Exact within-backend replay/order and independent NumPy score tolerances are unchanged. Two fixed scientific order-check sources are 67000 and 67064.

## Execution and storage

One H200, 8 CPUs, 64 GiB, **eight hours total including setup and engineering**. No automatic retries or extra allocation. Models/source are staged in a new fixed checkout and a hash-verified 3.62 GB input bundle. Project quota was checked: approximately 65.6 GiB and 17,088 inodes free before staging. Home has only about 1.45 GiB; scientific output therefore uses project storage. Environments and the public 11.76 GB foundation checkpoint use job-owned temporary node storage. No earlier artifact is deleted.

The job first performs exact RGB/physics replay and a full two-source end-to-end CUDA engineering evaluation using the trained models. Independent NumPy heads/native critic and exact saved state/action/order checks must pass. A conservative measured gate extrapolates to all 128 sources, normalizes continuation cost to the full remaining horizon, assumes five distinct choices per source, adds 50% margin and a 30-minute audit reserve. If the full cohort does not fit, the job stops before scientific collection and reports the constraint; it never shrinks the cohort.

Raw RGB/source snapshots, all candidate scores, selected commands, full continuation traces, source/model hashes, code archives, package versions, engineering and Slurm receipts are retained. Independent audit and the supplemental source/future/trace-contract audit run on node. Completion requires both, followed by a local download and audit. Use `rsync -aL` to dereference links when downloading. A final source directory alone is not completion.

## Artifacts and commands

- Frozen protocol: `configs/visual_baselines_fresh_2026-11-21.json` (also `protocol.json` here).
- Bundle: `runs/visual-baselines-fresh-2026-11-21-inputs`; manifest SHA256 `c105d8ac5b329cb9ea472e40e550acab48a71a610e85636a927a01f36e5c4c49`.
- Runner: `scripts/run_visual_frozen_evaluation.py`; launcher: `cluster/visual_frozen_evaluation.sbatch`.
- Old diagnostic and assumptions: [local report](../paper-baselines-local-2026-11-06/README.md), [reconstruction assumptions](../paper-baselines-2026-11-03/RECONSTRUCTION_ASSUMPTIONS.md).
- Actual job ID, source revision, paths and submission time are in `launch.json`. `continuation.json` records the completed state.

Local validation before submission: 28 visual/regression tests passed, including frozen-model mutation rejection, cohort isolation and budget rejection; all 304 prior selected traces passed the additional exact execution-contract audit. CUDA engineering was an allocation-time gate; it subsequently passed on the allocated H200 before scientific collection.

## Submission history

**Submitted: ICE job 7235351 at 23:31:41 Eastern November 21.** All 489 files (3.62 GB) passed remote hash verification before submission. Fixed source revision is `aad77492861ee941991c00d45c901ca52e255123`. The updated default `ice-login` shared connection works. Storage is sufficient and no cleanup was performed. The job was pending with no actual start estimate immediately after submission; the earlier test-only scheduler check projected November 23 at 16:01 Eastern, which is provisional. Expected runtime is roughly 3–5 hours after allocation, refined by actual engineering throughput, with an eight-hour total cap. Exact receipts are in `submission-receipts/` and [launch.json](launch.json).

## Retrieval and local verification after completion

Check `workflow_status.json`, `supervisor_status.json`, engineering logs, `throughput.json`, and both `evaluation/audit/verification.json` and `evaluation/audit/execution-contract.json`. Download only into a new ignored local directory, preserving all engineering and scientific records. The output references frozen inputs through symlinks, so dereference them:

```sh
rsync -aL -e 'ssh -o BatchMode=yes -o ConnectTimeout=15' \
  ice-login:/storage/ice1/9/8/yluo432/dml-runs/visual-baselines-fresh-2026-11-21/ \
  runs/visual-baselines-fresh-2026-11-21-cluster/
```

Use the pinned local reference environment with `PYTHONPATH=src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` to run `scripts/audit_visual_local.py` against the downloaded `evaluation/data`, `evaluation/fit`, and `evaluation/outcomes`, the frozen fresh-evaluation config, and a **new** local audit output directory. Also rerun `scripts/audit_visual_execution_contract.py` and `scripts/audit_visual_native_banks.py` with the matching inputs. Verify the archived source against fixed revision `aad77492861ee941991c00d45c901ca52e255123` and all original input/model hashes before promoting results. Numerical near-ties remain disclosed; failed audits must be investigated rather than weakened.
