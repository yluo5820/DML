# Visual baseline reconstruction

The user's latest November 3 decision is to proceed with **Foresight as an independent visual reimplementation with documented assumptions**, and **FIERCE as an explicitly paper-inspired custom adaptation**. Mulligan/HiL-IDQL remains the released reference implementation. Validate native results where feasible and distinguish later component transfer from full-system reproduction. The previous state-based prototypes remain separate experiments.

**Current status: visual implementation and engineering validation in progress; three-way scientific comparison is not ready.** The new code includes strict loading of the pinned visual encoder, the full-size action predictor and teacher-forced/autoregressive training objective, audited image/command alignment, and separate observed-progress and predicted-risk heads for the FIERCE-inspired adaptation. Seven new interface/gradient checks and the previous fourteen component tests pass. Local RGB and physics replay checks passed exactly on both fixed engineering sources. GPU engineering job **6790987** is queued on one H200 with a two-hour total limit; no scheduler start estimate is available. See [local verification](local-rgb-audit.json) and [launch receipt](launch.json). See [the complete assumptions and departures](RECONSTRUCTION_ASSUMPTIONS.md) and `reconstruction-status.json` for execution state.

| Reference | Existing evidence / work completed | Next faithful validation | Current dependency |
|---|---|---|---|
| Mulligan / HiL-IDQL | Released source/checkpoints; public-record recount; native inference, critic and simulator checks; completed proposal-bank diagnostic | Optional re-execution of a released checkpoint on its complete locked evaluation grid | Native evidence already usable; a full grid run needs a bounded allocation |
| Foresight | Backbone source pinned; stated causal head and band equations implemented; causality/gradient checks passed | Independent visual monitoring replication with declared assumptions; original-artifact comparison if available | Implement temporal/action interface and collect aligned RGB; author details helpful, not required to start |
| FIERCE-inspired adaptation | Release checked; equations tested; our progress/risk architecture implemented | Validate our visual evaluator's monitoring and action-conditioned behavior; full published-system claims excluded | Shared V-JEPA backbone chosen explicitly; scientific progress supervision and training protocol remain to be frozen |

These stages answer different questions. Equation tests establish software behavior. Recounting released records establishes numerical consistency. Fresh native execution checks behavior. Reproducing a trained result additionally requires matched data, training and evaluation. None alone verifies every level.

## What was implemented

- `src/dml_pilot/paper_baselines/foresight.py`: the stated visual-latent causal Transformer and calibration-band algebra. Its input is **1408-dimensional visual predicted latents**, not robot-state vectors. Activation and quantile conventions are explicit arguments because their exact choices are not specified. It also contains an isolated candidate-branch scoring utility, labeled as our later decision-use adaptation; it has not been experimentally evaluated.
- `src/dml_pilot/paper_baselines/fierce.py`: episode-normalized terminal-failure loss, same-source pair ranking loss, masked stop-gradient latent loss, and the stated policy-learning reward equation. These are separate from our newly declared architecture in `fierce_adaptation.py`. Callers must establish command, continuation-policy and outcome validity before enabling a loss.
- `visual_world_model.py` and `visual_data.py`: pinned full visual encoder/predictor integration, loss computation, and explicit causal frame/command contracts. `fierce_adaptation.py` implements the explicitly custom progress/risk heads and progress/preference losses. `scripts/preflight_visual_baselines.py` exercises real RGB collection/replay and full-size GPU training steps; this is engineering, not a fitted scientific baseline.
- Fourteen tests check future-token invariance and zero future gradients, prefix/padding behavior, independent candidate histories, outcome masking, risk direction, target detachment, per-episode normalization, variable-duration discounting and terminal potential handling. Passing them is **not** a paper-performance claim.

Run the component checks from the DML root:

```bash
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  .venv/bin/python -m unittest discover -s tests -p test_paper_baseline_components.py -v
```

See [component verification](component-verification.json) and [reconstruction specifications](paper-specifications.json).

## Faithfulness and unresolved details

**Foresight.** The paper specifies a frozen V-JEPA 2-AC visual encoder, a separately trained predictor, and a causal failure detector. Its main LIBERO table uses **π₀-FAST**, not OpenVLA. Original rollouts/fold identities and the fine-tuned policy enable recovery of the exact original experiment; independently collected rollouts and fixed new splits can support a legitimate replication with that difference stated. Recollecting OpenVLA data would target a different policy setting. The text mentions early-detection weighting without its formula; frame/chunk alignment, treatment of predictor state tokens, scale estimation and variable-length calibration require explicit reconstruction choices. These affect fidelity more than simply matching layer sizes, but do not require stopping all implementation. [Paper, §§4,7–9,11](https://arxiv.org/html/2606.23085v1), [project/code status](https://haoranzhangumich.github.io/Forsight_web/).

The pinned upstream V-JEPA predictor consumes state tokens as well as actions, whereas the paper describes an image/action interface. Its training encodes duplicated individual frames; this cannot be assumed to equal an unspecified eight-frame video encoding. The current upstream hub file also points its default weight loader at a localhost testing URL. We preserved the source and will use an explicit verified checkpoint path rather than that automatic loader. [V-JEPA source](https://github.com/facebookresearch/vjepa2).

**FIERCE.** The full system uses visual/language progress and action-conditioned failure feedback to train a specialist policy; the evaluator is removed at deployment. Ranking candidates with its risk head would be our component-transfer study. The paper identifies Cosmos 3 Edge and a general-to-task training sequence, but does not provide enough architecture, data-restoration, loss-weight, optimization or calibration configuration to uniquely reconstruct its trained evaluator. The linked repository currently contains only a preparation README, despite the paper's release statement. [Paper, §§III–IV](https://arxiv.org/html/2609.18651v1), [official repository](https://github.com/ar-mine/FIERCE).

Cosmos 3 Edge itself is public; availability of that foundation model does not supply the missing FIERCE-specific evaluator. [NVIDIA model documentation](https://docs.nvidia.com/cosmos/latest/cosmos3/model_matrix.html).

**Mulligan.** The existing implementation uses the released native actor and minimum of two Q heads. Public-record verification passed 4,109 checks, and an independent recount passed. The subsequent fresh pilot passed native CUDA parity, exact replay/order and independent critic prediction checks. This is substantial reference validation, but not a recreation of its human collection campaign or all training seeds. [Public-record verification](../reference-mechanism-check-2026-11-01/mulligan-official-verification.json), [independent recount](../reference-mechanism-check-2026-11-01/mulligan-independent-verification.json), [fresh native pilot](../mulligan-pilot-2026-11-01/INTERPRETATION.md), [released reproduction instructions](https://github.com/ankile/mulligan/blob/main/docs/reproduce.md).

## Execution order

1. **Resolve interfaces and pin artifacts.** Proceed with the documented Foresight choices and user-authorized FIERCE-inspired adaptation. The [artifact requests](ARTIFACT_REQUESTS.md) remain useful for improving fidelity, not prerequisites to this work. Preserve source/model/data identities. Reconstruction choices cannot be tuned on final results.
2. **Validate native behavior.** For Foresight, a LIBERO paper comparison requires the correct policy/data; report a new task separately. For our FIERCE-inspired evaluator, validate discrimination and candidate sensitivity before considering policy learning. Mulligan's released-record and native-runtime checks already provide a reference; optional full-grid re-execution should be reported by checkpoint/training seed rather than as the full paper.
3. **Measure cost on engineering inputs.** Check RGB acquisition, causal window construction, action normalization, encoder/predictor numerical behavior, gradient flow, memory, throughput and storage. Use a single GPU initially; remain within the existing maximum of 16 GPU-hours per job. Do not infer end-to-end runtime from isolated head tests or shrink a scientific cohort after seeing outcomes.
4. **Freeze a common decision diagnostic.** Use the slide's rollout → decision → continuation structure with a shared task, frozen policy, candidate bank, executable commands, stopping time and remaining horizon. Only then compare extracted evaluator signals. Original native-system validation and this adaptation remain separate reports.

The common task is deliberately not yet locked. The released Mulligan Square-Narrow critic cannot be loaded into Panda Can as if state and action meanings were interchangeable. Prefer preserving a released native policy where possible; train/adapt the visual evaluators on separately collected, aligned RGB data. Our existing Can archives inspected here contain state/action arrays, not the image histories required by the visual methods.

All new training/selection/calibration sources must be disjoint from final test sources. Previously inspected Can cohorts and Mulligan banks are not fresh tests for model development. A common diagnostic keeps nominal and uniform controls, all allocated sources including early successes, selection receipts before outcomes, paired continuations, rescues/losses, source-level uncertainty and runtime cost. Do not compare across-task success percentages as a baseline ranking, interpret Q as failure probability, or present a component adaptation as a full published pipeline.

## Resources and preserved artifacts

The reconnected cluster session works. The read-only check found about **1.61 GiB home quota** and **3.55 GiB project quota** available; filesystem-wide free space is not personal quota. Approximately 150 GiB is free locally. These cluster reserves do not support persistent foundation-model caches plus training outputs. New work will need node-temporary model/environment caches and verified transfer of checkpoints/results into dedicated local storage, with output and quota gates. No old artifacts or unrelated jobs were changed. See [resource check](resource-check.json).

Source archives under ignored `runs/paper-baselines-2026-11-03/` retain exact upstream trees, including case-colliding V-JEPA 2.1 files that macOS cannot represent simultaneously. Relevant 2-AC files are individually hashed. FIERCE's only advertised branch is `main`, with no tags at this check. [Source receipts](source-receipts.json).

The first GPU engineering allocation is bounded at two hours including setup, with no scientific training cohort. Its measured memory, throughput and output sizes will inform the scientific run budget. Author access is not a prerequisite to this work. Queue time is separate; no scientific completion estimate is claimed before the engineering gate.
