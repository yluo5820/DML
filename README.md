# DML: failure prediction and action selection

This repository implements the **development pilot** for the proposal. The first
milestone is a trustworthy path from a frozen robot policy to restored states,
executed alternatives, and measured outcomes. It does not yet train failure
detectors or test the three research hypotheses.

Development happens locally. Commit tested changes here, then check out the same
commit on ICE when cluster experiments become useful. Do not develop directly in
the cluster checkout or mix results from different revisions.

**First local pilot completed, October 16, 2026:** 50 Can states, 200 branches,
22 source episodes; all nominal replay checks passed exactly. All four candidates
had the same outcome at every state, so this one-step candidate rule needs
revision before detector training. See [the measured pilot report](reports/pilot-2026-10-16/README.md).

## Architecture

```mermaid
flowchart LR
  P[Frozen policy and simulator] --> S[Post-query source snapshot]
  S --> C[Four pending action alternatives]
  C --> B[Restore and execute each alternative]
  B --> F[Same continuation policy and deadline]
  F --> V[Replay and candidate-order checks]
  V --> D[Episode shards and collection ledger]
  D --> M[Selection metrics and pilot gates]
```

| Component | Responsibility |
| --- | --- |
| `robomimic_backend.py` | Can physics, checkpoint inference, observation/action conventions, full restoration |
| `engine.py` | Fixed candidate banks, uninterrupted nominal reference, branching, persistence and provenance |
| `metrics.py` | State-weighted utility, informative-pair accuracy and episode-clustered uncertainty |
| `fixture_backend.py` | Deterministic software tests; never robot evidence |
| `configs/` | Versioned pilot settings |
| `cluster/` | Future ICE setup and execution from a committed checkout |

The backend boundary is intentionally small: reset, propose, step, snapshot,
restore, state vector, and provenance. A later Diffusion Policy adapter can use a
native multi-step proposal without changing the data and evaluation layers.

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

## Next research stages

1. Validate restoration, outcomes and throughput on Can; revise candidate design
   if almost every bank has the same outcome.
2. Freeze a source-disjoint collection protocol and add compact action-conditioned
   scorers. Compare natural-rollout validation, branch marginal discrimination,
   within-state ranking and selected-action utility.
3. Study collection-budget allocation and held-out candidate families only after
   the primary evaluation works.

The literature synthesis is in `output/pdf/robot_failure_literature_review.pdf`,
with metadata and citations in `literature/`. The original `paper/` directory is
an existing independent Git repository and is excluded from this implementation
repository; the proposal has not been moved or rewritten.

## Cluster handoff later

See [the ICE handoff instructions](cluster/README.md). The inherited profile is
account `coc`, partition `ice-gpu`, QoS `coc-ice`, one H200, two CPUs and 16 GiB.
These are prepared settings, not a running allocation. Small BC-RNN collection
can run locally on CPU. No cluster job is needed to develop this repository.
