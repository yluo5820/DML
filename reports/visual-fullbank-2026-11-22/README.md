# Full candidate-bank mechanism diagnostic

Authorized November 22, 2026: execute every fixed candidate on all 128 previously inspected states, after runtime and storage checks. **Submitted as ICE job 7244941 at 17:40:52 Eastern**, from fixed revision `7685c8cf01cc46d98051cc206bb21e48c87fc2c1`. The initial actual job status is pending with no scheduled start. A prior test-only estimate suggested November 24 at 10:24 Eastern; this is not a reservation. Details are in [launch.json](launch.json). This is a post-result diagnostic, not an untouched confirmatory cohort.

Latest check, **November 23 at 20:05 Eastern**: the job started at 19:18:15 and stopped at 19:21:42 after its time gate failed. CUDA native parity, prior-trace agreement and reverse-order replay passed; storage passed. **No scientific collection began: 0/128 states run.** The gate projected 34.45 hours conservatively against 15.91 hours remaining. The earlier completion ETA is withdrawn. All outputs are preserved and independently checked locally; see [failure diagnosis](FAILURE.md). No replacement job has been launched.

## Question and fixed experiment

Do the frozen candidate banks contain repeatably useful alternatives that the current selectors miss, or is the measured selection opportunity limited at this decision point?

- All sources **67000–67127**; excluded engineering **66990–66991**. No replacements or favorable-source filtering.
- Reuse the original Square-Narrow step-60 snapshots, 32 native six-command candidates, frozen native Mulligan controller and both visual models/scores/choices. Resume the same N32 controller to first success or step 400.
- **16 paired continuation streams, 100–115, per distinct executable candidate:** 65,536 scientific continuations before bit-identical command deduplication. Preserve candidate multiplicity for uniform expected utility.
- Select a proposal using futures 100–107, test it on 108–115, reverse the halves, then average within source. Earlier original slot breaks exact ties.
- **Primary:** opposite-half outcome selector minus native min-Q32 source-average terminal success. Secondary: both frozen visual selectors, all-32 uniform expected, fixed-random and first proposal; optimistic same-bank hindsight, action-effect distributions, concordance/ties and split-half repeatability.
- Bootstrap **128 sources**, not 2,048 independent futures: 10,000 draws, seed 2026112201; retain the 5 percentage-point practical reference. Early successes stay in the allocated denominator with zero benefit.
- No training, calibration, new variants, model selection, outcome-based stopping or cohort changes. The later fresh confirmation proposed previously is not authorized by this job.

The outcome-assisted selector uses privileged simulator labels and is not a deployable method or a true oracle. Its failure to improve would not prove zero headroom: noisy labels can also prevent repeatable selection. Foresight is an independent reconstruction and FIERCE-inspired is an adaptation; unequal training/input histories remain limitations.

## Execution and storage

One H200, **18 CPUs, 64 GiB, 16 hours total**, including setup, engineering and audit. Earlier full-bank measurements average 5.17 seconds per 16-future candidate group, suggesting roughly six hours of collection and **7–10 hours after allocation** overall; this is provisional and excludes queue time. The allocated node must pass an actual conservative full-cohort throughput gate before collection. It includes all 32 candidates on all 128 states, full reverse-order banks on 67000 and 67064, a 15% runtime margin, 30-minute audit reserve and five-minute stop reserve. A failed gate stops and preserves outputs; it cannot silently shrink the cohort or extend the allocation.

The pre-submission project quota has approximately **57 GiB and 12,230 inodes free**. No cleanup is required. Use project storage, preserving the nearly full home quota. Dependencies and public caches live in this job's temporary directory; only that directory is removed when the job exits. Initial output gate: 8 GiB/6,000 files plus 2 GiB/2,000 files of reserve; check reserves during collection. No unrelated jobs or artifacts are changed.

All 70 simulator asset files are byte-pinned. Saved MuJoCo XML embeds the previous job's temporary installation path. A new isolated adapter rewrites **file-path attributes only for fingerprint comparison**, and requires the resulting complete XML SHA256 to equal the original snapshot hash exactly. It changes no simulator XML, dynamics, snapshot bytes, controller, action or RNG. The original failed local restore attempt is preserved. The successful retry records exact native parity and repeated execution on excluded source 66990 (through step 72; zero action/Q/replay discrepancy). CUDA full-horizon parity remains an on-node requirement.

Sixteen simulator lanes use fixed inference batches of four old futures and twelve new futures, retaining the prior four-future CUDA batch shape. This may cost more than the earlier single 16-lane inference batch; the 7–10-hour estimate includes a provisional overhead allowance. Full-horizon throughput on the allocated node decides feasibility.

The 16-lane CUDA engineering must exactly reproduce common fields of prior four-lane continuations before scientific collection. Every selected scientific overlap is checked again: **2,288 prior futures**, including causal inputs, executed actions, rewards, success, steps and integration-state hashes. Re-execute all 16 streams, preserving old and new records separately; never pool duplicate executions. Full integration vectors are retained on engineering and both order-check sources; all other sources retain per-step state hashes and complete causal input/action/outcome traces in compact per-candidate files. Original full-vector parent records remain intact.

## Verification and completion

The workflow freezes an input manifest before new outcomes and preserves original pre-action choice locks. It archives fixed DML and upstream source, model/bundle identities, package versions, Slurm/GPU/quota receipts and all logs. It independently audits all allocated IDs, complete 32-by-16 banks, deduplication, recorded commands, source/model/input hashes, exact overlaps/replays/order checks, native NumPy critic predictions, frozen choices, paired intervals, rescues and lost successes. The generalized primary statistic is also checked against the earlier independent full-bank auditor. Do not weaken a failed assertion.

After node completion, download into a new ignored local run directory, preserving and dereferencing any symlinks. Re-run `scripts/audit_visual_fullbank.py` locally with `--run`, `--parent`, `--bundle`, and a new `--report` directory using the pinned reference environment, `PYTHONPATH=src:scripts`, and one BLAS/OpenMP thread. Compare node and local results exactly. Only then publish numerical findings in this report and append interpretation to `RESEARCH_PROGRESS.md`.

## Repository record

The codebase already has local Git history on `codex/mechanism-pilot` and the private ICE bare remote `ice-login:/storage/ice1/9/8/yluo432/dml.git`. At initial submission no GitHub repository existed. Subsequently, at the user's explicit request, private [yluo5820/DML](https://github.com/yluo5820/DML) was created as `origin`, with the current research branch as default and the ICE remote retained. Large scientific data remain outside Git under ignored `runs/`; compact reports, manifests and reproducible code are committed.
