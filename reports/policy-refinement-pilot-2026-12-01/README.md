# Policy-centered refinement: implementation and controller gate

**Latest verified update — December 6, 20:26 Eastern:** all **8 development and 32 fresh states** finished. GPU job7595720 stopped at20:09:48 during its final independent head audit. All2,180files (2.86GB) are downloaded with matching SHA256 and fractional timestamps. The CUDA fused transformer uses tanh GELU while the independent reference assumed erf; correcting only that reference passes all41,184 saved visual logits at the original tolerance. Frozen models, choices, outcomes and criteria remain unchanged. CPU-only audit job7601711 is submitted with the original full pinned environment (the first CPU attempt lacked robosuite for snapshot deserialization) to rerun every full verification check; scientific results are not yet certified. [Diagnosis and preservation](terminal-audit-diagnosis-20261206.json) · [current continuation](continuation.json). Earlier updates below are historical.

Updated from the latest verified check, December 6, 2026, 17:01 Eastern. **The launcher-budget repair is tested and ICE job 7595720 was still PENDING at that check.** It had no reserved start time. The previous job7590794 started on anL40S at11:50:21 and failed two seconds later, before setup or science: Slurm reported EndTime one second beyond StartTime+TimeLimit, which the old exact-duration guard incorrectly rejected.

The launcher now validates the requested TimeLimit against the original remaining budget and uses the earliest declared, reported or original-budget end, retaining the120-second shutdown reserve. It does not accept an oversized request. All46 relevant tests pass, including12 real-launcher regression tests; replaying the failed receipt under the actual ICE bootstrap Python passes, while an oversized request still fails. Scientific/runtime/model files are unchanged from the already validated platform repair. All failed artifacts are preserved.

This retry uses revision `8d005843db0925ff54c25e8fca4550c6b1a4a5bb`, a new bundle/output directory, the same12CPUs/64GiB/broadGPU request, and **7h38m** after counting1,262seconds from prior attempts. Remote hashes and the3,574-file quota probe pass. No development or fresh scientific source has run.

Latest same-resource **test-only** A/B/A comparison at 17:01 Eastern: both `coc-gpu,ice-gpu` projected **December 7 at 18:28:37**; `ice-gpu` only projected **December 10 at 05:35:38**; repeating both reproduced the earlier estimate. Keep both partitions. The original jobs were ice-only; `coc-gpu` was added on December 5 to improve placement. The 56-GPU cap belongs specifically to the `coc-gpu` partition QoS, so a displayed quota reason does not explain all alternatives. These are forecasts, not reservations; the actual start remains unknown. Results require several hours after allocation and all unchanged gates/audits. **The December 7 whole-project deadline is at risk.** See the [partition comparison](ice-partition-review-20261206.json).

[Budget repair](budget-repair-20261206.json) · [New launch](retry-launch-budget-20261206.json) · [Latest recorded status](ice-partition-review-20261206.json) · [Current continuation](continuation.json).

## Earlier platform repair and launch (07:57 Eastern)

**Historical access check (December 6, 14:19 Eastern): shared ICE connection was unavailable. Access was subsequently restored; the failed attempt and current retry are documented above. The earlier pending state and scheduler forecast below remain historical observations.** See [access receipt](access-20261206T191915Z.json).

Updated December 6, 2026, 07:58 Eastern. **The platform-identity repair is verified locally and ICE job 7590794 is submitted, currently PENDING for Priority.** It uses immutable code `db992ad6ba55be41f6e4769d485340aad223159d` and a new output directory. No scientific outcomes have been collected.

Both excluded sources 66990–66991 passed fresh-prefix construction of all 18 candidates, independent construction/three-head scoring audits, exact native four-/eight-future parity, and selected full-horizon forward/reverse replay: 72 forward executions plus 72 exact replays. The repair retains original model XML/assets and Mac receipts, then requires exact live static metadata equality with the independently audited same-platform screen. No numerical tolerance, physics criterion, model, cohort or endpoint changed. Full all-candidate CUDA engineering and the entire-cohort runtime/storage gate still run on the allocated node.

The new request keeps 12 CPUs and 64 GiB RAM, broadens compatible GPU eligibility to H100/H200/A100-80GB/A100-40GB/L40S/A40, and uses the remaining **7h39m** of the original eight-hour total budget. Prior CUDA accounting and measured local inference memory support the broader hardware; runtime eligibility remains gated. Bundle SHA256 and a 3,574-file storage probe passed, leaving about 15.64 GiB and 10,074 inodes. DML is the only live user job, Nice 0.

The latest **test-only** scheduler forecast is **December 6 at 15:28 Eastern**. The actual job has no start reservation. If that forecast holds, results are a conditional evening target; the allocation cutoff would be 23:07, not a promise of verified completion. Local full-cohort execution is not a timely fallback: measured full-horizon projection is about 22.15 hours before the conservative margin.

[Repair verification](platform-repair-20261206.json) · [Launch receipt](retry-launch-20261206.json) · [Actual job status](status-7590794-20261206-submitted.json) · [Current continuation](continuation.json).

## Previous attempt: December 6, 07:20 Eastern

Updated December6,2026,07:20 Eastern. **Job7568426 failed during engineering at03:21:43 after starting at03:11 on an H100. No DML job is currently running or queued.** The repaired engineering archive passed the full independent controller audit:32/32 nonzero motions passed. The subsequent live workflow stopped at `Known static workspace differs from frozen receipt`, before any candidate construction or scientific outcomes. There are still0/8development and0/32fresh results.

All63 run/submission/Slurm files (46,814,860bytes) are downloaded and SHA256-verified under `runs/policy-refinement-2026-12-05-failed-7568426/`. Comparisons between frozen and passed Linux-screen receipts show71 workspace numeric differences (maximum2.20e-15) and380 passive-metadata differences (maximum1.40e-14), with identical structures. These are portability evidence, not a completed diagnosis of the failed live metadata, which was not archived before raising. No check was relaxed and no retry submitted. The two attempts consumed1260seconds of the original28800-second budget, leaving7h39m. **Previous results ETAs are withdrawn.** See [failure diagnosis](terminal-diagnosis-20261206.json), [file inventory](failed-7568426-file-inventory.json), and [continuation](continuation.json). Earlier sections retain prior observations and attempts.

## What was implemented

The learned policy remains the released Square-Narrow/Panda N32 controller. Its selected six-command chunk at step 60 is the anchor. Each command lasts 0.05 s; only translation changes during the 0.3 s intervention. Rotation/gripper command bytes, timing, original controller, and later N32 continuation are preserved.

- **Endpoint shift:** smoothly move the short motion's endpoint.
- **Path bend:** move the middle of the short motion and return to the original planned endpoint.

Both use base-frame ±x/±y probes at 2.5 mm and 5 mm RMS displacement: eight nonzero candidates each. The logical bank contains 18 slots: exact original, zero-edit replan, eight endpoint shifts, eight bends. Zero-edit GT replanning was exactly nominal in these engineering cases; it remains a separately recorded logical control. No slots or sources were removed to pass a check.

GTDynamics revision `6e8347469d7619c963e9c6adfa597bd3c29f2482` and GTSAM revision `43ed4c07232375d5ac8ac9399e7f0f6cc09df453` are built in an isolated ignored directory. The backend uses unmodified GTDynamics revolute-joint kinematics and joint-limit factors with project-specific tracking, proximity and smoothing factors in GTSAM. It does not claim contact, collision or dynamic feasibility. Geometry comes from the actual pinned MuJoCo Panda, not a different URDF or browser demo.

The planner sees current robot joints, static robot geometry and the nominal commands. Its initial reference cumulatively applies the native position/rotation deltas as an explicit quasistatic approximation; it does not read the actual future nominal rollout. Seven joint-configuration knots are optimized, with the measured start fixed. Nominal reconstruction is retained separately from the subsequent neutral and nonzero refinements. No detector score, continuation success or future image is used in motion construction.

Common objective: position sigma 1 mm, orientation sigma 0.02 rad, joint-reference sigma 0.2 rad, second-difference-of-deviation sigma 0.05 rad, joint-limit penalty sigma 0.0001 rad; LM 80-iteration cap and 1e-9 stopping tolerances. These settings were fixed before the engineering bank was solved. Planned and actual motion are audited separately: the Cartesian OSC controller need not realize the optimizer's joint trajectory.

## Verification results

All simulator checks use only the two previously excluded engineering states 66990–66991, restored at step 60. No development/fresh scientific state or terminal-success estimate was collected. All forward and reversed executions are retained.

| Check | Result |
|---|---|
| Template, exact-command, analytic-response and statistics tests | 26 tests plus 19 subtests pass |
| GTDynamics FK against independent model-tree calculation | 70 configurations pass; maximum matrix discrepancy 1.85e-14 |
| Analytic tracking Jacobian versus finite differences |Maximum discrepancy 3.58e-10 |
| GTDynamics neutral + 16 nonzero refinements on each engineering state | All 34 solves converge within 3 iterations; maximum target-position residual 19.8 µm; no joint-limit violation |
| Original command bytes, protected channels, replay and reversed order |Pass on both states |
| Initial residual-difference bridge | 0/32 nonzero proposals pass physical tracking |
| Analytic controller-response inverse, direct templates | 20/32 nonzero proposals pass; all 16 on 66990, 4/16 on 66991 |
| Same response inverse, actual GTDynamics refinements | 20/32 nonzero proposals pass; same failing conditions on 66991 |

The first bridge simply differences successive desired offsets and divides by the native 0.05 m/unit scale. It achieved only 8–19% projection gain onto the requested motion. A separately recorded repair analytically inverts the critically damped response implied by the existing controller's kp 150, damping ratio 1 and 20 Hz period. It does not fit a gain to the observed tracks or change the controller. This repair works on the first state but remains inadequate on the second.

For example, on 66991 the 5 mm RMS +x endpoint refinement requests about 7.41 mm final displacement but achieves about 3.01 mm total displacement. The5mm-RMS +x bend should rejoin the nominal endpoint but retains about 5.00 mm displacement after six commands. Both signs, axes and radii are included in the recorded failure rates. The state dependence could involve contact, coupling, actuator limits or model approximation; these tests do not isolate the cause.

The gate was fixed before measurements: ≤50% relative RMS tracking error plus 0.1 mm numerical allowance, projection gain 0.5–1.5, bounded off-profile error, endpoint accuracy, and bend terminal residual ≤ 25% of requested peak plus 0.1 mm. Orientation change ≤ 0.01 rad, joint limits, no command clipping, exact original replay and exact reversed-order execution are also required. **All nonzero proposals on both engineering states must pass. The thresholds were not weakened.**

Attempt 01 stopped when serializing a NumPy boolean after the first source had been recorded. Its outputs/log remain untouched. Attempt 02 fixes only serialization. Later attempts strengthen receipts, archive the source/config, enforce byte comparisons and prohibit execution of rejected commands. The original screen's commands were all in bounds, and independent byte checks confirm its replay/order results.

## Why the earlier conversions blocked submission

A planned bend that does not return cannot cleanly test “change the path while keeping the endpoint.” Running detector comparisons now would confound motion construction with the research hypothesis. GTDynamics numerical convergence alone is insufficient. No full-horizon throughput claim is made from the short engineering runs.

ICE access and an initial storage check passed. Project quota had approximately 17.49 GiB free but only 4,393 inodes; future staging should use archives and job-owned temporary builds. No old research artifacts were deleted and no unrelated job was changed. The user's VLM priority preference remains intact. There is **no Slurm submission or results ETA** for this pilot.

The next engineering decision is how to obtain a sufficiently state-dependent controller-response model while keeping the command chunk fixed before scoring. A model-based inverse that accounts for current motion/contact is a possible direction, but must declare its available inputs and validate on excluded states. Simply amplifying offsets, relaxing the return criterion, dropping the difficult state, or switching controllers would not validate the present protocol. This report stops before those changes.

## Scientific pilot retained for after the gate

The authorized proposed scope remains eight development states × 18 slots × four futures, followed by 32 disjoint fresh states × 18 slots × eight futures. Cohort IDs and a complete runtime/storage allocation are not frozen or submitted because engineering failed. No task result has been used for selection. The primary comparison remains frozen Foresight-reconstruction choice minus uniform expected choice over the same 18 logical slots, with nominal, native min-Q, FIERCE-inspired, per-family, opposite-half and optimistic-hindsight diagnostics. Eight futures remain nested within each source. The statistics helper checks estimates, not scientific provenance or controller fidelity.

## Records

- Full ignored engineering records: `runs/policy-refinement-2026-12-01-engineering/` (direct-screen-01/02, response-screen-01, gtdynamics-screen-01, dependency sources/build receipts).
- Independent verification: [initial bridge](direct-screen-02-independent.json), [response inverse](response-screen-01-independent.json), [GTDynamics execution](gtdynamics-screen-01-independent.json).
- Backend checks: [verification](backend-verification-reproducible.json), [build identities](backend-build-receipt.json).
- [Controller tracking illustration](controller-tracking.png), [continuation record](continuation.json).
- [Original scientific design and literature](../contribution-decision-2026-11-01/MECHANISM_PLAN.md#concrete-small-pilot-proposal--december-1-2026).


## Reproducing the local checks

Use the pinned simulator Python at `runs/mulligan-reference-2026-11-01/source/.venv/bin/python`, with `PYTHONPATH=src:scripts`, `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1`. This is Python 3.12 / NumPy 2.2.6. A separate Python 3.10 / NumPy 1.26.4 audit attempt produced approximately 1e-16 geometry rounding differences, which changed exact request hashes; the discrepancy was investigated and retained, and all 36 solver request hashes reproduce exactly in the original environment. Hash checks were not relaxed.

- Software checks: `-m pytest -q tests/test_policy_refinement.py tests/test_policy_refinement_audit.py`.
- Backend: build with `bash scripts/build_refinement_backend.sh`; then run `scripts/check_gtdynamics_refinement.py --geometry-receipt runs/policy-refinement-2026-12-01-engineering/panda-model.json --cached-screen runs/policy-refinement-2026-12-01-engineering/direct-screen-02 --cached-sources 66990 66991 --output <new-receipt.json>`. This uses cached initial joints and commands, not future outcomes.
- Physical screen: `scripts/check_policy_refinement_controller.py --config configs/policy_refinement_engineering_gtdynamics_2026-12-01.json --output <new-empty-directory>`. A failed physical screen returns exit 2 and preserves its records. Existing attempts must not be overwritten.

- Independent archived-record audit: `scripts/audit_policy_refinement_engineering.py --run <completed-screen-directory> --report <new-receipt.json>`. It verifies raw records and causal identities; an internally consistent failed screen remains failed.

## Authorized controller repair and scheduling priority

The user authorized a controller-conversion repair with the experiment and validation thresholds unchanged. A separately identified causal response model includes the current robot positions/velocities, the frozen controller and robot dynamics, and known static table geometry. The table receipt is identical for both excluded states. It excludes nut/object state, measured contact points/forces, actual future nominal trajectories, images, detector scores and task outcomes. The source, model XML, inputs and numerical-inverse trace are retained before execution. The prior bridges and all failed outputs remain intact.

Diagnosis reproduces six archived chunks exactly. Commands and actuator torques are not clipped. Source66991 develops finger/table contact during command3 (about108–114ms), when its tracking begins to diverge; source66990 has no robot/environment contact. This motivates the explicit static-scene model but does not prove that a particular motion is feasible.

The first dynamics model passes current-state mass/Jacobian/bias/tool-kinematics parity within3.56e-15 and deterministic prediction checks. A longer nominal-trajectory comparison exposed remaining discrepancies (up to0.467mm position and0.0276rad orientation on66990), so instantaneous parity is insufficient. One preserved position-only inverse on66991 satisfies the original positional tolerances in its own prediction, but predicts0.0232rad orientation change, exceeding the unchanged0.01rad criterion. Its additional10µm numerical construction target is an engineering diagnostic, not an original physical-validation threshold. No scientific feasibility claim follows; the model discrepancy is being investigated before physical validation.

The latest **DML-first** instruction supersedes the earlier VLM priority preference. Other pending VLM jobs7369710 and7369711 now have Nice 10000, while a future DML pilot will use normal Nice 0. No job was cancelled, held, interrupted or assigned different resources/dependencies. This preference does not guarantee a start time. See the [priority receipt](dml-priority-20261201.json). No pilot has yet been submitted.

## Repaired conversion: independently verified

The missing native passive term was air-fluid drag: density1.2, viscosity2e-5 and zero wind. Importing the simulator’s existing static constants—not fitting forces or gains—restores prediction of all36 previously recorded engineering paths to within3e-10m position and1.1e-7rad orientation. Measured forces are used only in a separate verification receipt.

The final conversion solves a mechanical feasibility problem in the18 translation-command values. Its target remains the same GTDynamics offset profile. It constrains the native command range and predicted orientation/joint motion, retaining the original rotation/gripper bytes. A fixed10% internal reserve protects the orientation and joint-tolerance boundaries against float32/model roundoff; actual acceptance still uses the original thresholds. Deterministic SLSQP stops at the first major iterate whose emitted float32 commands pass all original predicted motion checks and internal constraints. It does not claim objective convergence or global optimality. Its fixed ceiling is80 iterations,4,800 model predictions and120seconds per proposal; the revised call ceiling accounts for central-difference derivatives. Zero offsets retain the exact original commands.

All motion construction and forward/reverse reconstruction occur before any actual candidate execution. Prediction models compile in isolated processes because MuJoCo’s XML serialization retains process-global compiler state. The first integrated attempt caught that interference at the strict model-identity check before any new physical motion; it remains preserved. No identity check was relaxed.

The subsequent complete run, `constrained-screen-02`, passes **32/32 nonzero motions plus all four controls**. Both nominal replay and candidate reversed-order execution are exact, as is independently reconstructed command order. Maximum observed orientation change is0.0089088rad; joint-limit violation is zero. The original100µm position allowance remains part of the tracking rule; some small bends have relative RMS error above50% but still within that unchanged combined bound. The independent audit verifies all allocated slots, source/current-state and input hashes, static table/fluid identities, GT requests/FK, emitted/protected commands, pre-action locks and raw trajectories. [Independent audit](constrained-screen-02-independent.json).

The initial constrained diagnostic helper had a JSON serialization error after saving commands; its partial source/commands and subsequent labelled model-only diagnostic remain preserved. The next bounded attempt hit its2,400-call cap; central derivatives could not cover the declared80 iterations within that cap. Both failures precede the final declared first-feasible algorithm and are retained, including an [independent failed-attempt audit](constrained-model-slot7-02-independent.json). No task success, detector score, source filtering or displacement retuning informed the repair.

The controller gate is now cleared. The next step is a frozen40-state scientific configuration, compact storage staging, and an ICE allocation with full native CUDA/replay checks plus a measured whole-cohort runtime and quota gate before scientific collection. The8 development states and32 fresh states remain separate; development does not automatically change any settings or add a constant selector.

## Frozen scientific and execution package

The repaired conversion is now independently verified in [`constrained-screen-02-final-audit.json`](constrained-screen-02-final-audit.json). The second audit retains the original strict local-binary identity mode; the added cluster mode verifies the different Linux binary against the same pinned dependency sources and independent forward kinematics. It does not equate binary hashes across platforms or relax motion thresholds.

The executable protocol is [`policy_refinement_pilot_2026-12-01.json`](../../configs/policy_refinement_pilot_2026-12-01.json). Engineering IDs **66990–66991** are excluded. Development IDs **69000–69007** receive futures **100–103**; fresh IDs **69100–69131** receive futures **100–107**. The models, two motion families, radii, controller, decision time and horizon are frozen. Development completion locks artifact identities; it does not tune a setting or select an additional constant baseline. The primary comparison is frozen Foresight-reconstruction selection minus uniform expected success over all 18 logical slots. The fresh sampling unit is 32 source states, with eight nested futures each. Source bootstrap uses 10,000 draws and seed 2026120101.

Every source retains raw nominal, neutral replan, eight endpoint shifts and eight path bends. Exact duplicate command chunks share execution but retain logical multiplicity. A scientific construction rejection falls back to the exact nominal chunk with its rejection reason and slot retained, as declared in the original proposal. Engineering permits no such fallback. Early successes remain in utility denominators and have no conditional intervention metrics. Nominal, native-Q, FIERCE-inspired, per-family, opposite-half and same-bank hindsight controls remain explicit. Privileged selectors use outcome information; they are diagnostics, not deployable methods or a true oracle.

The submitted allocation is **one H200, 32 CPUs, 64 GiB, eight hours total**, including setup and engineering, with no automatic retry. DML uses normal Nice 0; the user's other pending VLM jobs have Nice 10000, as requested. This preference does not guarantee a scheduler start time. Persistent storage uses compact source/input archives and packed trace records. The verified existing frozen model bundle is reused; environments, builds and public checkpoints reside in this job's temporary node storage. No previous artifacts are deleted. The last project-quota check found **17.48 GiB and 4,353 inodes free**. Measured output must fit a 12 GiB/4,000-inode budget and retain 1 GiB/512-inode reserves. Global filesystem free space is not substituted for user quota.

After allocation, the job repeats the exact saved-state controller check and independent audit with the Linux build. Separate excluded native-CUDA prefixes verify four- and eight-lane continuation parity and full-horizon exact replay/order. A first full continuation projects the entire remaining cohort with a 1.5 safety factor and a 30-minute verification reserve; a second gate uses all engineering timing samples before any scientific collection. If the fixed cohort cannot fit, collection stops and records the measured blocker. No source reduction, numerical relaxation or new allocation is automatic.

Completion requires all eight development and all 32 fresh IDs, complete eligible banks, immutable choices before outcomes, model/source/asset identities, independent NumPy heads, exact recorded continuation commands and replay, and independently recomputed paired summaries. A passed collection alone is not a completed experiment. The node audit must pass, followed by a local audit of downloaded records. Current package preparation has collected **zero scientific sources**.


## Submitted on ICE

**Job 7464652** was submitted on December 1,2026 at **14:55:38 Eastern**, from fixed revision `ca380e274347a0f0aa0bc71561e05d40b1642d1f`. Canonical protocol SHA256 is `a10167192dc8e5ea9065f9cefc4efa01c461a2e53113a089d31b5021b3ace2cf`; submission manifest SHA256 is `71fb4c052df3529d84e886fb1a3e86c994084527d61b9f005be7cbca56e5a7fc`. All nine uploaded bundle files were independently checked on ICE before submission. The compact upload is 139,292,328 bytes; 17.35 GiB and 4,288 inodes remained before creating the submission receipts.

Slurm accepted one H200, 32 CPUs, 64 GiB and 08:00:00 total, with Nice 0 and no automatic retry. Its recorded priority 583333 exceeds both pending VLM jobs’ 573337 / 573333 after their authorized Nice 10000 adjustment. No job was cancelled and no dependency or resource setting on those jobs changed. Queue priority does not guarantee a start; no actual start estimate was available at submission. Plan several hours after allocation, with the measured node gate refining the estimate and enforcing the eight-hour total limit.

The source archive is inside `/storage/ice1/9/8/yluo432/dml-inputs/policy-refinement-2026-12-01`; the job extracts it only into its own temporary directory. Results will persist at `/storage/ice1/9/8/yluo432/dml-runs/policy-refinement-2026-12-01`. Slurm logs are in the adjacent `policy-refinement-2026-12-01-slurm` directory. The fixed code and model identities will not follow later documentation commits.

Records: [submission](submission.json), [launch](launch.json), [package verification](submission-package-verification.json), [software checks](software-verification.json), [continuation](continuation.json). No scientific outcome is claimed at submission.


## Authorized resource amendment and actual start — December 4, 2026

The user authorized testing a 12–16 CPU request and compatible GPU alternatives, then adjusting/requeuing without changing the experiment, with this experiment first among their projects. The request was amended **in place**: job 7464652 now requests **12 CPUs, one H100/H200/A100-80GB GPU, 64 GiB, and the original eight-hour total limit**. Slurm confirmed the original submit/eligible/accrual timestamps, normal Nice 0, account/QoS, paths, no-requeue setting and submitted batch-script SHA256 are unchanged. The script's historical `#SBATCH` lines remain in the archived submission; the amended Slurm job record governs the allocation. No scientific code, model, cohort, motion, objective or acceptance threshold changed.

Twelve CPUs retain the frozen concurrency: four construction workers, four/eight simulator lanes, eight build workers in a separate phase, and single-threaded BLAS/OpenMP/PyTorch. The relevant workflow, scoring, audit and process-isolation regressions passed **35 tests plus three subtests**. The archived runtime uses PyTorch 2.11.0+cu128 and generic deterministic CUDA operations. H100, H200 and A100-80GB were admitted as compatible allocation candidates; this static review does not replace hardware-specific numerical/replay and measured runtime gates. Scheduler-only 12/16-CPU probes created no allocations. They forecast December 8 for a newly submitted job, supporting retention of the existing job's age rather than cancellation and resubmission.

The storage check found only 2,767 free inodes. Lossless packing of the DML bare repository preserved all 2,185 unique Git objects, every reference and passing `git fsck`, while recovering space from redundant loose objects. A real write test still hit a per-metadata-target quota at 2,170 files despite 4,455 free inodes in the aggregate. Normal `uv cache prune`, with locking and without `--ci` or `--force`, then removed 5,244 unused package-cache files (reported 130.4 MiB) from `hw4-uv-cache`. No installed environment, checkpoint or research output was removed. Aggregate headroom rose to 10,503 inodes. A repeated **3,574-file write test passed**, and every temporary probe/tool file was removed. Original failed preflight receipts are retained. The unchanged measured node quota gate will still run before science.

**Actual start: December 4 at 23:07:29 Eastern**, on H200 node `atl1-1-03-018-2-0`, about eleven seconds after the amendment. At 23:08, setup was building GTDynamics, with 0/8 development and 0/32 fresh source completions. Only this job was in the user's live queue, so no additional priority changes to other jobs were necessary. This preference does not override other users' scheduling classes.

Allow several hours after allocation if the engineering gates pass. The **December 5 07:07:29 Eastern cutoff is the allocation limit, not a promised results time**. A defensible completion estimate awaits measured engineering throughput. The hourly monitor retains its existing identity and schedule and should read the amended resource record. [Resource and storage verification](resource-amendment-20261204.json); [actual-start status](status-20261205T040807Z-resource-amendment.json); full ignored diagnostics: `runs/refinement-resource-review-20261204/`.


## Terminal engineering-audit failure — December 4, 2026

Slurm accounting records `FAILED`, exit `1:0`, from 23:07:29 to 23:17:46 Eastern on one H200, 12 CPUs and 64 GiB. Setup, source/model staging, the Linux backend build and its FK check completed. The controller screen then reported all 32 nonzero refinements passing with unchanged physical criteria; its verification record also reports exact nominal replay and reversed-order execution. These are producer reports, not a substitute for the independent audit.

The independent controller audit stopped at `verify_backend_build`, reading `node-controller-gate/source/main.cpp`. The engineering source archive omits both `main.cpp` and the subsequently required `CMakeLists.txt`. Both files are present in the full submitted DML source archive, with hashes matching the platform build receipt and original planner lock. Thus the observed exception is an incomplete evidence-package failure. The independent controller audit, full-horizon CUDA/replay gates, full-cohort runtime projection and all scientific collection remain incomplete or unstarted. No scientific result or detector-utility conclusion follows.

All **49 preserved files (31,499,955 bytes)** were downloaded into `runs/policy-refinement-2026-12-01-failed-7464652-20261205T044638Z/` and checked against an independently read remote SHA256 inventory. This includes source/input/runtime archives, the controller-screen archive, build receipts, logs, terminal statuses and Slurm logs. Remote outputs remain intact. No code repair, weakened audit, additional allocation or requeue occurred under the monitor.

The next implementation step is to repair evidence archiving and exercise the platform-specific independent audit on the preserved node artifacts before any new submission. Later audit checks may still uncover additional issues; passing the screen does not establish full independent validity. The original allocation consumed 617 seconds; any subsequent authorized attempt must account for that use. The existing hourly monitor was deleted because job7464652 is terminal. [Diagnosis](terminal-diagnosis-20261204.json); [terminal receipt](status-20261205T044638Z-terminal.json).


## December5 repair validation

The missing C++ evidence archive is fixed and pre-action hashes include both files. Both engineering archive paths now use PAX to retain fractional timestamps. A new excluded-state screen passed32/32 motions; full independent verification passed before and after archive/extraction. **46 software tests and six subtests pass.** The original failed run and all diagnostic failures remain preserved. Exact Linux request hashes require the matching Linux numerical stack; a read-only Linux reconstruction matched the original request exactly. No criterion was weakened. See [repair receipt](archive-repair-20261205.json).

A new attempt is being prepared with12CPUs, one compatible GPU,64GiB and7h49m maximum, explicitly deducting617seconds from the original eight-hour total budget. Scientific protocol, models and source IDs remain unchanged. The existing failed launch receipt remains immutable.


## Latest ETA and priority check — December 5, 11:46 Eastern

Job **7568426** is still queued, with no actual start estimate or output. A same-request test-only probe forecasts **December 8 around 18:00 Eastern**. Treat late December 8 to early December 9 as a rough results planning window only if allocation and all validation gates succeed; there is no measured full-cohort completion estimate yet. The conditional 7h49m cutoff would be December 9 at01:46:35. Nice0 was reasserted; this is the user's only queued job, with no other user jobs to deprioritize. [Latest receipt](status-20261205T164604Z-eta-priority.json).


## Deadline execution review — December5

The user clarified that **the entire project is due December7**, so this round must finish well beforehand. Early December6 is the working target. Read-only account/partition checks identified an unused authorized route: `coc-gpu` accepts the account’s existing `coc-ice` QoS and has partition tier10 versus `ice-gpu` tier2. The existing pending job7568426 now requests both partitions, with the same12CPUs,64GiB, compatible H100/H200/A100-80GB GPUs,7h49m, source, model bundle and output location. No additional allocation or scientific run was launched. Batch-script SHA256 remains unchanged.

Seven test-only probes compare placement options. The same12CPU/GPU request changes from a December8 forecast on `ice-gpu` alone to **December6 00:36:38 Eastern** with `coc-gpu` included. Reducing to8CPUs does not improve that same-GPU forecast. Allowing smaller-memory A100/L40S/A40 GPUs brings the probe forward by about an hour, but shortening that broader8CPU request from7h49m to4h or2h produces no additional improvement. These are hypothetical new-job forecasts, not reservations. We therefore retain the existing validated resource request and full budget instead of adding shard/resume engineering or an unmeasured short limit. If the midnight forecast holds, its allocation cutoff is08:25:38; results could be available December6 morning if all checks pass. Full-cohort throughput is still unmeasured.

The partition amendment succeeded and retained jobID, submission time, eligible time, resources and script. Its verification deliberately flagged that **Slurm reset age accrual** from06:44:16 to11:56:26 and dropped the three-point age contribution. The initial assertion and raw receipt are preserved; this is not a scientific audit failure. The higher partition tier is the intended scheduling improvement. DML is the only live queued user job and remains Nice0; no other job was modified.

Local fallback was assessed without collecting scientific data: the Mac has14CPU cores,24GiB unified memory, working Metal acceleration and the frozen encoder checkpoint. Earlier native-policy Metal engineering rollouts took150–188seconds per candidate with16futures. Those measurements do not establish the runtime of this new8-future/visual workflow, so a full local run is not currently promised as faster. The current controller screen has already passed locally; any local fallback must additionally pass its own full replay/scoring/runtime checks. The full40-source cohort, development-before-fresh lock, all slots/futures, original compute allowance and independent audits remain required. [Execution review and raw probe/amendment evidence](deadline-execution-review-20261205.json).


## Live check — December5,23:22 Eastern

Job7568426 remains **PENDING for Priority**. The actual job now has a tentative **December6 05:00 Eastern** start on an H100 node, with a conditional12:49 allocation cutoff. This is later than the previous00:36 hypothetical-job probe and remains subject to scheduler changes. No output directory, Slurm logs or source completions exist:0/8development and0/32fresh. It is the only live user job and retains Nice0 and both partitions. No resources, code, protocol or other jobs were changed. [Status receipt](status-20261206T042219Z-manual.json).


## Second attempt: controller audit passed, live workspace identity failed — December6

Slurm confirms job7568426 ran on H100 nodeatl1-1-03-013-13-0 from03:11:00 to03:21:43Eastern,643seconds,exit1:0. The job used ice-gpu from its two eligible partitions. The earlier missing-C++/PAX repair worked: node controller screen and independent audit both passed all32 nonzero motions. The workflow prepared its locked inputs and began excluded source66990, but failed its exact static-workspace hash check before construction, scoring or candidate continuation. No full-horizon CUDA/runtime gate or scientific collection completed.

The independent controller-screen receipts contain tiny float discrepancies against the Mac-frozen workspace and passive receipts, with no structural differences. This identifies a concrete portability issue worth reproducing; the failing live metadata itself was not persisted before the exception, so it does not yet prove that numerical roundoff explains every live discrepancy. A correct repair must retain original geometry/source identities, raw receipts and exact recorded actions/replay, and pass the full engineering workflow before another submission. No code or scientific criteria were modified in this status check. All output and Slurm files are preserved locally and remotely, and the local copies match remote hashes. [Diagnosis](terminal-diagnosis-20261206.json).
