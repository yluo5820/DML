# ICE pilot setup

## Resource preference clarified October 28, 2026

Prioritize finishing the complete experiment, including training, fresh evaluation and reporting, by the user's deadline. The user explicitly permits substantially larger CPU allocations when they reduce elapsed time; 16 CPU cores is not a user-imposed ceiling. Probe larger allocations and choose enough independent workers to use them. Do not reserve extra cores that a launcher cannot use. Keep GPU requests within the stated maximum of 16 GPU-hours per job and the experiment's authorized budget.

For the constructive critic run, job 6662350 already had 16 active CPU workers. Live scheduler checks showed no explicit CPU ceiling in the queried association/QoS fields, but that does not guarantee immediate capacity. A 64-core, 128 GiB, two-hour single-node scheduling probe estimated October 29 at 17:24 Eastern, later than the delivery deadline. A 96-task distributed probe timed out and did not establish availability. The running launcher has 16 local collection shards per phase; distributed capacity requires a launcher designed for multiple nodes. Preserve the healthy current run rather than interrupting it for a later-starting allocation.

The eight-hour limit on job 6662350 is a maximum, not a predicted runtime. Training, validation selection, fresh-test collection and all current baseline comparisons belong to that same automated job. See the [current protocol and launch record](../reports/constructive-critic-2026-10-28/README.md) and [baseline/paper mapping](../reports/constructive-critic-2026-10-28/baseline-sources.md).

Develop and validate the pipeline locally first. On October 19, 2026, DML's shared SSH connection and live ICE inspection succeeded. The private Git remote and a fixed compute checkout are in place; H200 training job 6390332 has been submitted with a four-hour limit.

## Current experiment and connection

The [first cluster experiment plan](../reports/first-cluster-experiment-2026-10-19.md) specifies longer RND/logpZO training on one H200, CPU simulation, and fresh calibration, detector-selection and final-test episodes. Its CUDA/resume port and evaluation workflow are implemented, with actual GPU validation gated inside the queued job. The older bootstrap and pilot instructions below describe the original **BC-RNN smoke setup**.

Authenticate from your own terminal, entering passwords and Duo responses there:

```bash
bash /Users/yluo/Downloads/Projects/DML/cluster/connect.sh
```

The helper uses the existing `ice-login` SSH alias and an ignored, owner-only `.local/ice.sock` control socket. It keeps an idle authenticated connection for up to one hour. Repeat the command after it expires. Agent tools may need sandbox approval to access the socket; an inaccessible socket does not necessarily mean authentication failed.

From the DML checkout, `bash cluster/ssh.sh hostname` reuses that connection, and `bash cluster/inspect.sh` saves read-only discovery under `.local/`. The inspection confirmed the account/QoS, H200 availability, CPU partition, Python 3.11.7 and a writable project parent. It did not validate an installed DML environment or execute a compute job.

## Detector training allocation (October 19)

`train_baselines.sbatch` is the current four-hour, one-H200 training launcher.
It requires `DML_REVISION` to match a clean checkout. It installs a temporary
CUDA environment on the allocated node, verifies the input bundle, runs tests
and simulator replay checks, then checks real-network CPU/CUDA loss, score and
gradient agreement and exact same-device resume. A measured runtime gate must
leave 20% headroom before training six fits to 10,000 updates.

Results default to `~/dml-runs/can-training-2026-10-19` because the shared ICE
storage quota was nearly full. The job requires at least 12 GiB of home quota
headroom before setup. Models remain FP32, with TF32 disabled. The job does not
change the simulator's CPU execution requirement.

Every fit saves complete optimizer/RNG state at 250-update intervals, at budget
boundaries, and when a termination signal or deadline is received. Completed
fits keep the best validation checkpoint at 600, 3,000 and 10,000 updates, then
replace their no-longer-needed optimizer state with a checked completion
receipt. `--resume` requires identical source, inputs, runtime and schedule;
one process holds the output-directory lock. No automatic resubmission is
performed. A separate allocation would need to stay within the user's agreed
GPU budget, even when resuming an incomplete fit.

Use `sbatch --export=ALL,DML_REVISION=COMMIT cluster/train_baselines.sbatch` from
the fixed remote checkout after synchronizing code and the hash-verified input
bundle. Do not update that checkout while a job is queued or running. This job
is the training phase. `compare_baselines.sbatch` runs fresh CPU collection and
detector-selection evaluation with an `afterok` dependency on training. Use a
separate fixed checkout for that job, four CPU cores, and a six-hour cap. It
collects final-test episodes only after saving `selection.json`; completed
scores and choices cannot be silently replaced on resume. If the training
dependency fails, the dependent job is cancelled without requesting a GPU.

## Legacy BC-RNN smoke setup

The scheduler settings come from the existing VLM project's verified ICE profile: account `coc`, partition `ice-gpu`, QoS `coc-ice`, one H200, two CPU cores, 16 GiB, and 20 minutes. Both batch files contain these settings. `ice_profile.json` records their provenance and the proposed DML paths; it is documentation rather than a launcher configuration. If resources change, update both batch headers and the profile.

The low-dimensional pilot initially runs on CPU. The GPU request reuses a known working allocation profile; it does not imply that the pilot needs an H200. Choose a CPU partition later only after checking the account's available CPU partitions. The 20-minute profile is a smoke-run limit, not a claim that the full pilot finishes within it.

## 1. Synchronize a committed revision when moving to ICE

When ready for cluster work, commit and push the tested DML revision to its Git remote. Reconnect using the existing `ice-login` SSH alias and the school's usual authentication. This setup neither changes the SSH configuration nor uses the VLM project's environment, cache, or checkout.

On ICE, clone the DML repository into the proposed directory. Replace `YOUR_DML_REPOSITORY_URL` with the actual configured remote URL; no URL has been assumed here.

```bash
git clone YOUR_DML_REPOSITORY_URL /storage/ice1/9/8/yluo432/dml-pilot
cd /storage/ice1/9/8/yluo432/dml-pilot
git rev-parse HEAD
```

For later updates, push the new local commit, then run `git pull --ff-only` in the remote checkout and record `git rev-parse HEAD`. Update source only between jobs, so a running experiment sees a stable revision. Checkpoints, environments, and run outputs belong outside Git tracking.

The bootstrap job downloads the official 8 MB Can BC-RNN checkpoint and verifies its SHA256. It does not upload local checkpoints. Its expected checksum is `7a0c9b63d38bc5f792dbd3f26f56a04147d11d65e4d9c468c30261f7d79f5e81`.

## 2. Bootstrap inside an allocation

On ICE, select an available Python **3.11 or 3.10** interpreter. The bootstrap searches `python3.11` and `python3.10` on PATH. If a module or another interpreter location is required, load the available module before submitting, or set `DML_PYTHON` to its absolute interpreter path. No particular module name has been verified for DML, so the scripts do not guess one. Python 3.12 is not accepted by this bootstrap.

```bash
cd /storage/ice1/9/8/yluo432/dml-pilot
mkdir -p runs/slurm
sbatch cluster/bootstrap.sbatch
```

Do not run the batch file directly on a login node. Its guard requires an allocated GPU compute node. The script creates `.venv-robot` inside DML, installs PyTorch 2.5.1 and torchvision 0.20.1, then `requirements/robot.txt` and the editable DML package. It pins CMake below version 4 because the legacy `egl-probe` dependency does not build with the newer CMake defaults.

The default PyTorch wheels are CPU-only. If later measurements justify GPU inference, submit bootstrap with `DML_TORCH_FLAVOR=cu124` exported, then verify the receipt reports CUDA availability. The pilot's device choice must also be configured accordingly. Changing the wheel flavor is an environment change, so retain the new bootstrap receipt.

Success requires a completed bootstrap job with exit code zero. Inspect `runs/slurm/bootstrap-JOBID.out`, `.err`, `.json`, and `.freeze.txt`. The JSON receipt verifies dependency imports and the checkpoint checksum; it does not claim successful policy rollouts.

## 3. Run and resume collection

After bootstrap succeeds:

```bash
sbatch cluster/pilot.sbatch
```

The job runs:

```bash
python -m dml_pilot collect --config configs/can_pilot.json --output runs/can-pilot --resume
```

To choose another configuration and output directory, pass both paths after the batch filename. Use a different output directory for a changed experiment configuration. To continue an interrupted run, submit the same configuration and output path again after the previous job has stopped. Do not run two writers against the same output directory.

```bash
squeue -u yluo432
sacct -j JOBID --format=JobID,State,ExitCode,Elapsed,MaxRSS
```

`JOBID` is the numeric ID returned by `sbatch`. The job requests a termination signal one minute before its wall-time limit; completed records remain available to the collector's resume mechanism. An incomplete current record may need to be recomputed.

## 4. Retrieve results

From the local DML checkout:

```bash
mkdir -p runs/ice
rsync -av ice-login:/storage/ice1/9/8/yluo432/dml-pilot/runs/ ./runs/ice/
```

Keep the Slurm logs and bootstrap receipt with the pilot results. Remote execution remains unvalidated until these steps complete successfully on ICE.
