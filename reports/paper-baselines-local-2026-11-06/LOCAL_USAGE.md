# Local commands and artifact boundaries

Run from `/Users/yluo/Downloads/Projects/DML`. The native reference environment is `runs/mulligan-reference-2026-11-01/source/.venv`; its released source/model setup and completed local replay receipts are preserved in the Mulligan report. The visual dependency layer is separate: `runs/paper-baselines-2026-11-06/python-extra` contains timm 1.0.22. The full backbone and pinned V-JEPA source are under `runs/paper-baselines-2026-11-03/`.

For local commands set:

```sh
export PYTHONPATH=runs/paper-baselines-2026-11-06/python-extra:src:scripts
export PYTORCH_ENABLE_MPS_FALLBACK=0
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=4
export VECLIB_MAXIMUM_THREADS=4
```

Use the pinned reference `.venv/bin/python` for actual MPS/simulator work. `.venv/bin/python` at the project root also runs the CPU component tests. macOS graphics/MPS must be available to the process. A restricted-process report that MPS is absent is not a hardware capability measurement. No silent device fallback is allowed.

## Tests

```sh
PYTHONPATH=src:scripts .venv/bin/python -m unittest discover -s tests -p 'test_paper_baseline_components.py' -v
PYTHONPATH=src:scripts .venv/bin/python -m unittest discover -s tests -p 'test_visual*.py' -v
```

## Data

The fixed scientific collector was launched from an isolated archive of revision `675ccfc46e26a9de94e789a8a3525393bcb8f06f`. Do not edit that archive or restart over its output. The exact launch receipt is `runs/paper-baselines-2026-11-06/data-launch.json`; the output is `runs/paper-baselines-2026-11-06/data`.

For a newly authorized clean run (not an instruction to collect additional trials):

```sh
runs/mulligan-reference-2026-11-01/source/.venv/bin/python scripts/collect_visual_local.py \
  --config configs/visual_baselines_local_2026-11-06.json \
  --inputs runs/mulligan-pilot-2026-11-01-inputs \
  --output <new-output-directory> --device mps
```

`--engineering` uses only excluded sources 61990–61991 and adds full exact image/progress/physics replay with and without instrumentation. Scientific test collection stops at the pre-action snapshot.

## Fitting and blind locking

```sh
runs/mulligan-reference-2026-11-01/source/.venv/bin/python scripts/fit_visual_local.py \
  --config configs/visual_baselines_local_2026-11-06.json \
  --data runs/paper-baselines-2026-11-06/data \
  --output <new-fit-directory> \
  --source runs/paper-baselines-2026-11-03/sources/vjepa2 \
  --checkpoint runs/paper-baselines-2026-11-03/weights/vjepa2-ac-vitg.pt \
  --device mps --stage all
```

Stages are `encode`, `predictor`, `features`, `heads`, `calibrate`, `lock`; `all` runs them in that order. Each stage creates a new directory and refuses to overwrite an existing attempt. A later stage can reuse successfully verified earlier stages in the same fit directory. A partially failed stage needs an explicit preserved-attempt repair, not automatic restart or epoch/cohort shrinkage. Predictor recovery state is periodically saved, but automatic mid-stage resumption is deliberately not implemented yet.

`predictor/predictor.pt` is the fixed final-epoch model. `heads/*-complete.json` identifies validation-selected readouts. Calibration keeps its raw scores and honest insufficiency statuses. `choices/manifest.json` is required before any test execution; it covers every allocated test source, input/model hashes, raw scores and exact canonical reversed-order scoring checks. A completed fit/lock stage is **not** a completed scientific diagnostic.

## Trained-predictor gate

After features/heads/calibration/locking, before any test execution:

```sh
runs/mulligan-reference-2026-11-01/source/.venv/bin/python scripts/check_visual_predictions.py \
  --config configs/visual_baselines_local_2026-11-06.json \
  --data runs/paper-baselines-2026-11-06/data --fit <verified-fit-directory> \
  --source runs/paper-baselines-2026-11-03/sources/vjepa2 --device mps
```

This independently replays all 32 candidate feature sequences in reverse order on the two predeclared test sources and checks temporal causality with the fitted weights. The execution command requires its passing receipt.

## Paired execution

```sh
runs/mulligan-reference-2026-11-01/source/.venv/bin/python scripts/execute_visual_local.py \
  --config configs/visual_baselines_local_2026-11-06.json \
  --data runs/paper-baselines-2026-11-06/data --fit <verified-fit-directory> \
  --inputs runs/mulligan-pilot-2026-11-01-inputs \
  --output <new-outcome-directory> --device mps
```

This checks **all** locks first, then executes only their selected union and preserves full traces. Early successes remain in all arm denominators. Order checks use predeclared sources. `collected_audit_pending` is not final completion. Independent audit/report delivery remains required.

Long stages use `scripts/local_job_supervisor.py` with the predeclared per-stage time bounds and idle-sleep prevention. Scientific running code is archived before launch; development continues only in the working checkout. No extra cluster allocation is needed.

## Independent audit

```sh
PYTHONPATH=src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  runs/mulligan-reference-2026-11-01/source/.venv/bin/python scripts/audit_visual_local.py \
  --config configs/visual_baselines_local_2026-11-06.json \
  --data runs/paper-baselines-2026-11-06/data --fit <verified-fit-directory> \
  --outcomes <collected-outcome-directory> --report <new-audit-report-directory>
```

The independent NumPy readout uses float64 equations with declared atol 5e-5/rtol 2e-5 against canonical float32 inference. These are prediction-reconstruction tolerances; exact choice-from-stored-score, command, integration, replay and order checks remain exact. Near-tied choices are disclosed rather than silently replaced by the float64 selector. This audit implementation must itself pass on the completed real artifacts before results are promoted to the final report.

## Original Foresight band: separate real-input verification

The fixed diagnostic and the paper-equation calibration are explicitly distinct. After readout fitting, the following bounded CPU check uses only the existing calibration split and twenty causal past prediction queries; it does not change models, action rankings or the diagnostic protocol. It verifies the native mean/quantile/threshold calculation and inclusive first-crossing alarm on real features.

```sh
PYTHONPATH=src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  runs/mulligan-reference-2026-11-01/source/.venv/bin/python scripts/check_foresight_native_calibration.py \
  --config configs/visual_baselines_local_2026-11-06.json \
  --data runs/paper-baselines-2026-11-06/data --fit <verified-fit-directory> \
  --output <new-native-calibration-check-directory>
```

This receipt is required before claiming local completion of the Foresight calibration implementation. It is software verification, not an additional held-out method result or a coverage demonstration.

For the active November 6 run, execute this check from the isolated `native-calibration-source-4ab1ffb` snapshot and place that snapshot’s `src` and `scripts` directories in `PYTHONPATH`. [The source receipt](native-calibration-source.json) records its archive and entrypoint hashes. This snapshot is separate from the healthy fitting and continuation processes.
