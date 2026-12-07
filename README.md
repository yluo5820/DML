# DML: failure prediction and action selection

**Current research direction:** learned policies, structured action refinement, and failure-related evaluation. Start with the [research plan](RESEARCH_PLAN.md) for the chosen direction, evidence, verified refinement pilot and future alternatives; see the [progress log](RESEARCH_PROGRESS.md) for the chronological record. The sections below retain the original development-pilot setup and early experiments.

**Final presentation:** [12-minute outline and selected figures](reports/final-presentation-2026-12-07/README.md), including the latest teammate H3 replication, claim boundaries and backup answers.

**Fresh64 refinement comparison verified (December7):** the relative-improvement selector achieves84.57% versus85.74% nominal, with no established gain over nominal or the matched absolute head. The independently verified candidate-size replication also finds no learned-selector benefit from expanding6→18slots. [Results](reports/relative-refinement-2026-12-06/RESULTS.md) · [Candidate-size replication](reports/candidate-set-size-fresh64-2026-12-07/RESULTS.md).

**Merged teammate experiments:** [timing, H2 data allocation, and H3 motion-family transfer](reports/teammate-results-integration-2026-12-07/README.md) are now integrated into the agenda, with their findings and verification limits.

**Fresh H3 replication:** On 128 Can episodes, the object-centered selector's
advantage declined by 8.20 percentage points on held-out bends compared with
seen lateral pulses. See the [replication protocol and results](reports/h3-held-out-bend-replication-2026-12-07/README.md).

**H2 teammate handoff:** [download, verification and training instructions](reports/h2-handoff-2026-12-06/README.md) cover the existing natural rollouts, raw candidate branches and frozen checkpoints. The large dataset is a collaborator-accessible release attachment; it is not downloaded by `git clone`.

This repository implements the **development pilot** for the proposal. The first
milestone is a trustworthy path from a frozen robot policy to restored states,
executed alternatives, and measured outcomes. It includes a frozen Diffusion
Policy adapter, raw-score verification, and a reproducible training/calibration
workflow for existing failure detectors. The small local comparison is preliminary;
it does not yet establish the three research hypotheses.

Development happens locally. Commit tested changes here, then check out the same
commit on ICE when cluster experiments become useful. Do not develop directly in
the cluster checkout or mix results from different revisions.

**First local pilot completed, October 16, 2026:** 50 Can states, 200 branches,
22 source episodes; all nominal replay checks passed exactly. All four candidates
had the same outcome at every state, which motivated the chunk-policy follow-up.
See [the measured pilot report](reports/pilot-2026-10-16/README.md).

**Diffusion follow-up:** the official Can transformer checkpoint now executes
eight-step absolute-pose chunks locally. See the
[diffusion pilot and baseline verification report](reports/diffusion-pilot-2026-10-16/README.md)
for the measured result and remaining experimental limitations.

**Harder Can follow-up:** a frozen grip-friction stress condition now supports
six-action banks, success-only RND/logpZO training, and separate calibration and
held-out episodes. The 32 held-out episodes yield 192 branches, 28 mixed banks,
and nine states with a successful alternative to a failed nominal action.
See the [trained-baseline comparison](reports/can-friction-baselines-2026-10-16/README.md)
and its versioned protocol, uncertainty estimates and recovery examples.

## Architecture

```mermaid
flowchart LR
  P[Frozen policy and simulator] --> S[Post-query source snapshot]
  S --> C[Fixed bank of pending action alternatives]
  C --> B[Restore and execute each alternative]
  B --> F[Same continuation policy and deadline]
  F --> V[Replay and candidate-order checks]
  V --> D[Episode shards and collection ledger]
  D --> M[Selection metrics and pilot gates]
```

| Component | Responsibility |
| --- | --- |
| `robomimic_backend.py` | Can physics, checkpoint inference, observation/action conventions, full restoration |
| `diffusion_backend.py` | Frozen Can Diffusion Policy, two-frame history, absolute pose conversion, eight-step candidates |
| `baseline_scores.py` | Expected diffusion loss and temporal MMD signals; no alarm calibration |
| `engine.py` | Fixed candidate banks, uninterrupted nominal reference, branching, persistence and provenance |
| `metrics.py` | State-weighted utility, informative-pair accuracy and episode-clustered uncertainty |
| `fixture_backend.py` | Deterministic software tests; never robot evidence |
| `configs/` | Versioned pilot settings |
| `scripts/train_can_baselines.py` | Released RND/logpZO networks with explicit low-dimensional adaptations and episode-disjoint validation |
| `scripts/evaluate_can_baselines.py` | Fixed-prefix failure monitoring, successful-episode calibration and same-state action selection |
| `cluster/` | Future ICE setup and execution from a committed checkout |

The backend boundary is intentionally small: reset, propose, step, snapshot,
restore, state vector, and provenance. Optional candidate-bank and source-context
hooks preserve policy-specific action semantics and complete prediction tensors.

## First robot setting

The first adapter uses the official **Can PH BC-RNN checkpoint**, with a Panda
robot, low-dimensional observations, 7D relative OSC_POSE actions, 20 Hz control,
and a 400-step episode deadline. BC-RNN proposes one action per observation.
Therefore the pilot intervenes for **one step**, then returns to the same frozen
policy. It never constructs a supposed pending chunk from actions that depend on
future observations.

The four candidates are nominal, opposite x translations of the same configured
magnitude, and a gripper-command sign reversal. Translation magnitude is in
normalized controller input units, **not centimeters**. Distances are measured
after clipping. These are controlled perturbations; they are not labeled as
policy-sampled alternatives. Longer chunks and policy samples are subsequent
experiments once this pipeline passes its checks.

Source snapshots occur after the nominal policy query and before its execution.
They preserve physics integration inputs, controller/gripper state, observations,
the recurrent policy state, and random-number generators. Each branch receives
the same remaining deadline and continuation randomness. Every accepted state
must reproduce an uninterrupted nominal continuation, not just a reset-to-reset
comparison. The first configured states also repeat all candidates in reverse
order.

## Run the software checks

The core package requires only Python 3.10+ and NumPy. From the repository root:

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
python -m dml_pilot collect --config configs/fixture_smoke.json --output runs/fixture-smoke
python -m dml_pilot collect --config configs/fixture_smoke.json --output runs/fixture-smoke --resume
```

Fixture results are explicitly tagged `software_fixture_only`. They validate
software behavior and cannot establish anything about manipulation performance.

## Run the robot pilot

Use a separate Python 3.10 or 3.11 environment. The exact local dependency setup
and measured results are recorded under `reports/`; `requirements/robot.txt`
contains the robot stack pins. Do not change the simulator version and append
results to an existing run.

```bash
bash scripts/setup_local.sh /absolute/path/to/python3.11
source .venv/bin/activate
```

Pass an existing Python 3.10 or 3.11 interpreter; the setup does not install a
system Python or change another project's environment. On the current Mac, the
validated project interpreter is `.venv/bin/python`.

The official checkpoint is downloaded into the ignored `artifacts/checkpoints/`
directory. Its source and checksum are recorded in `configs/checkpoint.json`.
Weights and generated trajectories are deliberately excluded from Git.

```bash
OMP_NUM_THREADS=1 python -m dml_pilot collect --config configs/can_smoke.json --output runs/can-smoke
OMP_NUM_THREADS=1 python -m dml_pilot collect --config configs/can_pilot.json --output runs/can-pilot
python -m dml_pilot analyze --output runs/can-pilot
```

The pilot requests 50 states and four candidates per state. It samples fixed
decision times from natural source episodes, preserves episode identifiers, and
retains every complete candidate bank including all-success and all-failure
banks. Episodes that finish early do not fabricate later states. The independent
episode count is reported separately from the state count.

## Artifacts and interpretation

Each run records:

- `manifest.json`: configuration, source fingerprint, checkpoint hash, versions,
  action semantics and hardware provenance.
- `episodes/`: committed episode shards with source observations, snapshots,
  candidate actions, branch trajectories, outcomes, replay checks and natural
  rollout data.
- `summary.json`: success of nominal/random/hindsight-best selection, simple
  score controls, informative-state fraction and measured collection costs.

Snapshots are Python pickle files for trusted local use. Do not load snapshots
from an untrusted source. Deployment predictors must use saved pre-action
observations and candidate actions; privileged simulator snapshots are for
execution and validation only.

Resume requires an identical code/configuration/checkpoint/environment
fingerprint. Completed episode shards are reused; unfinished episodes are
replayed. Natural rollout transitions, branch transitions and validation overhead
are counted separately. Collection rejects broken restoration instead of
labeling it as task failure.

The initial scores are a constant and negative action distance. They are
diagnostic controls, not trained detectors. A complete pilot should establish
replay integrity and expose whether this candidate distribution contains useful
outcome variation. It does not establish AUROC/utility mismatch. Pilot sources
remain development data and must not become the final research test set.

## Run Diffusion Policy locally

After the local robot environment above is installed, add the pinned inference
and verification dependencies and download the public assets:

```bash
.venv/bin/python -m pip install -r requirements/baselines.txt
.venv/bin/python scripts/fetch_diffusion_assets.py --baselines
.venv/bin/python -m unittest discover -s tests -v
OMP_NUM_THREADS=1 .venv/bin/python -m dml_pilot collect --config configs/can_diffusion_smoke.json --output runs/can-diffusion-smoke
OMP_NUM_THREADS=1 .venv/bin/python -m dml_pilot collect --config configs/can_diffusion_pilot.json --output runs/can-diffusion-pilot
OMP_NUM_THREADS=1 .venv/bin/python scripts/collect_diffusion_natural.py --episodes 100 --seed 1000
```

Existing output directories require `--resume` with an identical fingerprint, or
a fresh output path. Asset checksums and source revisions are recorded in
`configs/diffusion_assets.json`; the large files remain under ignored `artifacts/`.
The dataset downloader fetches only the Can member of the official archive.

This checkpoint uses a **10-slot prediction with an 8-step execution slice
`[1:9]`**, and 100 DDPM denoising steps. Inputs are the two most recent control-step
observations. The policy predicts absolute xyz, 6D rotation and gripper values;
the adapter converts rotations to axis-angle and sets `control_delta=false`.
It preserves the checkpoint's observation and action normalizers and EMA weights.
It does not clip absolute poses to the old BC-RNN delta-input range.
This adapter currently accepts CPU execution only. CUDA validation and updating
the older cluster launch scripts for this policy remain a later handoff step.

The four candidates are nominal, an independent policy sample, a positive 3 cm
x translation, and a gripper sign flip. Controlled changes apply to the executed
eight steps only; the two unexecuted slots remain fixed. Candidate sampling leaves
the continuation RNG unchanged. Distances use the checkpoint-normalized 10D
representation and cannot be compared numerically with the BC-RNN distance score.

In addition to branch outcomes, diffusion episodes save `proposals.npz` with
every natural proposal's step, observation history and complete prediction. These
allow monitoring checks without recollecting simulator rollouts.
The separate natural cohort uses seeds 1000–1099 and saves its data under
`runs/can-diffusion-natural`; it is development data and is disjoint from the
branch pilot's source seeds.

```bash
OMP_NUM_THREADS=1 .venv/bin/python scripts/validate_diffusion_backend.py
OMP_NUM_THREADS=1 .venv/bin/python scripts/verify_baselines.py
OMP_NUM_THREADS=1 .venv/bin/python scripts/verify_fail_detect.py
OMP_NUM_THREADS=1 .venv/bin/python scripts/score_diffusion_pilot.py
```

The scripts default to `runs/can-diffusion-pilot`; baseline verification and scoring
also accept `--run`. Raw-score checks compare with pinned, inspected upstream
functions on identical inputs. FAIL-Detect checks run the released networks with
explicit low-dimensional feature adaptations and only two optimization steps.
Those checks **do not produce trained detectors or reproduce published accuracy**.
Baseline score caches live separately from the original collection artifacts.

## Next research stages

The [baseline verification and experiment plan](reports/baseline-experiment-plan.md)
starts with released methods before designing a new detector:

1. Expand the preliminary comparison with separate detector-selection validation
   data and a larger, untouched test cohort. Keep the current held-out results
   out of subsequent tuning.
2. Repeat candidate continuations to distinguish robust action advantages from
   single realized outcomes; add an explicitly supervised outcome predictor.
3. Test collection-budget allocation and held-out candidate families, then
   broaden beyond one policy, task and friction shift.

The literature synthesis is in `output/pdf/robot_failure_literature_review.pdf`,
with metadata and citations in `literature/`. The original `paper/` directory is
an existing independent Git repository and is excluded from this implementation
repository; the proposal has not been moved or rewritten.

## First cluster experiment

The [first ICE experiment](reports/first-cluster-experiment-2026-10-19.md) is
complete: H200 training job **6390332** completed all six fits in **01:06:29**
(1.1081 GPU-hours), with CUDA correctness and exact-resume checks passed.
CPU comparison job **6390541** completed all calibration, validation and test
rollouts but reached its time limit during final scoring. CPU continuation
**6411190** completed in **00:22:11**, using zero GPUs and the saved data and
frozen selections. Both validation selection rules chose diffusion loss. On 128
test episodes it achieved **57.8%** success versus **53.9%** for the original
action; the paired gain's 95% interval spans −3.9 to +11.7 percentage points.
The larger study did not reproduce the pilot's seed-averaged ranking reversal.
All 768 test branches and exact replay checks passed; 39 local tests pass.
Code is synced through a private ICE Git remote into separate fixed checkouts.
See [submission receipts and validation](reports/ice-first-experiment-2026-10-19/README.md)
and [connection instructions](cluster/README.md).

The [October 28 exploratory supervision pilot](reports/branch-supervision-pilot-2026-10-28/README.md)
compares 48 outcome labels allocated across 48 independent situations or 16
three-action branches, using the same small network. It found no clear paired-data
benefit. Restricting the existing comparison to unmodified policy samples also
showed diffusion-loss selection at 57.8%, versus 58.3% expected from uniform
random choice. These analyses reuse previously inspected test episodes and
require fresh-data confirmation; they used no additional GPU allocation.

The [October 28 constructive critic experiment](reports/constructive-critic-2026-10-28/RESULTS.md)
completed all 128 fresh test episodes: the gated critic and nominal policy both
succeeded in 79, with eight rescues offset by eight lost successes. The
[October 29 diagnosis](reports/constructive-critic-diagnosis-2026-10-29/README.md)
finds perfect training action ranking but near-chance test ranking, documents
development learning curves, and proposes repeated-continuation checks followed
by a larger study tied to the original evaluation hypotheses.
