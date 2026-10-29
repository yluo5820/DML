# Presentation experiment: natural failure detection

**Complete:** all 256 fresh test seeds 24000–24255. 256 are eligible at the primary 2 s milestone.

**Primary comparison:** predictive GRU minus matched temporal GRU AUROC = +0.56 percentage points (paired 95% interval [-1.45, +2.46]). The paired interval includes zero; this run does not establish an improvement from predictive supervision.

This is a detector evaluation on natural rollouts of the same frozen Diffusion Policy. It does not demonstrate better action selection or higher task success.

## Complete cohorts

| Split | Episodes | Successes | Failures | Seeds |
|---|---:|---:|---:|---|
| train | 1024 | 591 | 433 | 20000–21023 |
| selection | 128 | 70 | 58 | 22000–22127 |
| calibration | 128 | 70 | 58 | 23000–23127 |
| test | 256 | 159 | 97 | 24000–24255 |

## Primary results at 2 seconds

| Method | AUROC (95% interval) | Failure AP | Observed false alarms | Failure recall |
|---|---|---:|---:|---:|
| Diffusion loss | 0.520 [0.446, 0.595] | 0.423 | 16/159 (10.1%) | 12/97 (12.4%) |
| RND | 0.500 [0.427, 0.574] | 0.407 | 10/159 (6.3%) | 11/97 (11.3%) |
| logpZO | 0.521 [0.448, 0.594] | 0.388 | 15/159 (9.4%) | 7/97 (7.2%) |
| Current state MLP | 0.624 [0.551, 0.698] | 0.579 | 19/159 (11.9%) | 33/97 (34.0%) |
| State + action MLP | 0.617 [0.542, 0.690] | 0.549 | 18/159 (11.3%) | 30/97 (30.9%) |
| Temporal GRU | 0.632 [0.562, 0.705] | 0.563 | 20/159 (12.6%) | 35/97 (36.1%) |
| Predictive GRU | 0.638 [0.567, 0.712] | 0.578 | 19/159 (11.9%) | 37/97 (38.1%) |

Thresholds target 10% false alarms using a separate calibration cohort, individually at each milestone. This is not a guarantee on the chance of any alarm over a full episode.

## Later milestones and exclusions

| Time | Eligible / all test episodes | Early successes excluded | Predictive − temporal AUROC (95% paired interval), pp |
|---|---:|---:|---|
| 2 s | 256/256 | 0 | +0.56 [-1.45, +2.46] |
| 4 s | 256/256 | 0 | -0.90 [-1.86, -0.05] |
| 6 s | 112/256 | 144 | -0.21 [-0.97, +0.29] |

Every excluded episode was collected completely and had already succeeded. Exact excluded seeds are in `results.json`; these are not missing data.

## What is being compared

- **State MLP:** current two-frame state history and time. **Action MLP:** adds the pending eight-action chunk.
- **Temporal GRU:** causal state/action history. **Predictive GRU:** the same network, initialization seeds, data, optimizer, and selection rule, with an extra future-state prediction objective. Only predicted future features are available at inference.
- The four supervised methods use 1,024 labeled episodes at reduced grip friction, 128 separate selection episodes, and the same three-seed mean-logit ensemble. Selection minimizes validation BCE; no test outcomes select checkpoints.
- **Diffusion loss:** a Diff-DAgger scoring-component adaptation with 100 denoising draws, without detector fitting.
- **RND and logpZO:** released FAIL-Detect networks with the existing local b8 weights: 600-update budget, 59 successful nominal-friction training rollouts, 20 successful selection episodes, three training seeds. These are success-only novelty controls with different data and supervision, not matched-data competitors.
- Foresight motivates predictive supervision; FIERCE motivates how evaluation can guide later policy improvement. Neither is reproduced here. No Sentinel/STAC method is included in this seven-method comparison.

## Interpretation and evidence

The matched GRU comparison isolates the added predictive training objective. Differences from the novelty methods also reflect data size, training condition, and access to failure labels. AUROC is discrimination, not probability calibration or causal action utility. Confidence intervals measure test-episode sampling uncertainty conditional on the fixed trained ensembles.

Audit passed: 3149 frozen input/output references, 233 archived source files, exact seed inclusion and labels, and independently recomputed rank-based AUROCs and paired bootstrap intervals at all three milestones.

The earlier Can branching images are outcome-selected illustrations from an existing pilot. They explain the intervention framework but do not add a new performance result.

See [reading guide](README.md) for paper links and adaptation limits, [comparison figure](detector-comparison.png), and `verification.json` for the audit receipt.

## Evaluation recovery

The initial scorer stopped because PyTorch rejected a NumPy integer as a random seed. Evaluation resumed using a separately saved copy with only a Python integer conversion; the seed value and generated noise were checked unchanged on a calibration example. All original source, models, data, and failure logs were preserved. No models were retrained or reselected. The audit verifies both source hashes, the exact one-line difference, and the recovery receipts.
