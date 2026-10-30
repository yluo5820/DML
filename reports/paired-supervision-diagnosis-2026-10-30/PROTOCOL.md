# Existing-data action-effect diagnosis

Authorized by the user's October 30 request to resume the mechanism study after the presentation pause. This diagnostic precedes any new rollout collection or model-training experiment.

Question: why did adding measured action-difference supervision barely change training fit or selected actions?

Inputs are fixed: all 128 training sources 28000–28127 and all 32 selection sources 28200–28231 from paired-supervision-2026-10-29; the original F and selected N/B/P checkpoints for all three members. No test source, test prediction or test outcome is loaded by this analysis. Earlier published test findings motivate this exploratory diagnosis but remain unchanged.

Checks, specified before running:

1. Validate complete source inclusion, read-input/model hashes, branch outcome correspondence and the original objective numerically.
2. Compare empirical action-effect magnitude, a zero-effect baseline, repeated-future measurement variance and four-versus-four target agreement. Repeated futures remain nested in source states. Noise estimates are descriptive and are not irreducible prediction-error bounds.
3. Measure each member's and the full ensemble's action-effect spread, error and choices on train/selection. Keep every member; do not select members from these findings.
4. At each frozen parent and selected B/P model, measure BCE and difference-loss gradients separately on the full training set and on the eight original first-epoch minibatches. Record gradient norms, their ratio and alignment. Check a difference-gradient coordinate by central finite differences. A raw gradient ratio alone does not quantify Adam update contributions.
5. Inspect saved training curves at epoch zero, selected epoch and last epoch. No fitting, checkpoint change, lambda sweep or representation modification in this round.

Resource plan: one local CPU thread for a small array/gradient audit, at most ten minutes. No GPU or simulator required. Cluster access is checked for subsequent training/collection. All original outputs are read-only; new diagnostics have a separate directory.

Decision rule: use these measurements to specify a matched representation/optimization pilot, or repair an evidenced implementation discrepancy first. No automatic increase in data, no CEM launch against an unvalidated score, no significance-driven extension. Any later modified model must be evaluated on new held-out states under its own frozen protocol.

Numerical-check implementation note: the initial central-difference check at step 1e-4 disagreed with backprop for parent member 33. Before interpreting gradients, the checker now records a fixed convergence grid 1e-4 through 1e-8 in float64 and requires agreement at both smallest steps under the same relative/absolute tolerances. The initial failure log is retained. This changes a diagnostic numerical check, not any model, data, objective or source allocation.
