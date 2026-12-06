# Square-Narrow intervention timing

Does the same policy offer more recoverable action choices at step 36 than at
step 60? Both are six-command boundaries. The comparison changes the decision
time while keeping the episode deadline at step 400. It therefore measures the
effect of choosing earlier, including any extra time available for recovery.

## Frozen design

- The released Square-Narrow Mulligan actor and min-Q critic propose 32 chunks at
  each decision. Execute the native N32 choice and 15 other slots sampled
  without looking at outcomes. Identical commands share simulation, but their
  logical slots remain in the uniform baseline.
- Use the same 24 fresh reset seeds at both times, two separate excluded
  engineering seeds, six commands per replacement, and the same frozen N32
  continuation. Eight future streams per candidate share policy noise by
  absolute chunk index across the two conditions. Episodes completed before a
  decision remain in that condition with success one and improvement zero.
- The main contrast is the improvement over native selection at step 36 minus
  the improvement over native selection at step 60. The simulator-informed
  selector chooses with four futures and is evaluated on the other four, then
  swaps halves. Resample whole episode seeds for the paired interval. Report
  native and uniform success alongside the simulator-informed result. This
  comparison uses the released critic; it does not test the visual scorers.
- The maximum scientific workload is 24 × 2 × 16 × 8 = 6,144 continuations.
  Save the pre-action choice lock, commands, per-future terminal outcomes and
  traces. Publish the paired summary only after all 24 source pairs pass the
  trace and choice-lock checks.

## PACE ICE launch

The optional `--replication` runner mode freezes a separate cohort of 48
fresh episode seeds, 70400–70447. Candidate counts, policies, future counts,
intervention times, estimand, and replay criteria stay fixed. The job saves up
to 12,288 candidate continuations. Report its paired result separately from
the initial 24-episode finding.

The `--extension` mode freezes 56 additional fresh episode seeds, 70448–70503,
with the same protocol and up to 14,336 candidate continuations. The total is
128 independent episode seeds across the initial, replication, and extension
cohorts. Keep each cohort's result and report any pooled estimate separately.
The 56-episode allocation was fixed before reading the 48-episode result.

Keep the checkout or this extracted archive in personal scratch. Use a
separate writable results parent in personal scratch with room for at least
1 GiB after checking `pace-quota`. The batch job creates a new run directory
using the Slurm job ID. It installs the pinned upstream dependencies and
downloads hash-verified public checkpoints on the compute node.

From an authenticated ICE shell, inspect your allocation before selecting a
GPU partition, account, and QoS.

```bash
pace-quota
sacctmgr -nP show assoc user="$USER" format=Account,Partition,QOS
sinfo -o '%P %a %l %G'
```

Run the following from the extracted archive or timing branch root, after
setting `ice_account`, `ice_partition`, `ice_qos`, and `ice_gpu` from the
verified association and available GPU types. The older experiment used one
H200. Set the GPU argument to the cluster's GRES string, for example
`gpu:h200:1` where available. A 90-minute smoke job leaves time for a cold
environment installation. Pass the same wall time in minutes to the launcher
and to Slurm. Use `DML_BASE_PYTHON` with a suitable interpreter if the node has
neither `uv` nor a usable `python3 -m pip`.

```bash
results="$HOME/scratch/dml-timing-results"
sbatch --parsable --account="$ice_account" --partition="$ice_partition" \
  --qos="$ice_qos" --gres="$ice_gpu" --time=90 \
  cluster/intervention_timing.sbatch engineering "$results" 90
```

Check the job using `squeue -j JOB_ID`, then `sacct -j JOB_ID`. The engineering
run records replay parity, timing and predicted full-cohort storage in
`timing-engineering-JOB_ID/engineering.json`. Only after that pass, submit
`science` with an allocation long enough for cold setup and the recorded
conservative runtime. Use the same exact source package and GPU type. The
scientific job repeats the gate before starting and saves the final comparison
in `timing-science-JOB_ID/results.json`.
