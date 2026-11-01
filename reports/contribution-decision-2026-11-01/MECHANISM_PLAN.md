# Comparative mechanism study: next research cycle

November 1, 2026. Planning document following the user's clarification. No new training, simulator collection, or cluster job was launched while preparing it.

## Purpose and division of effort

The main contribution target is a comparative understanding of **when failure-related scores support useful interventions, and why approaches differ**. Benchmark observations establish what needs explaining. Competing mechanisms, their distinct predictions, and discriminating evidence organize the investigation. Architecture ablations and previously untested combinations are possible tools, not the project objective.

Retain our existing custom geometry-aware score as a **secondary method and inspectable research instrument**. Preserve its selected checkpoints, paired-supervision history, and Grid-5/Uniform-37/CEM-37 results. It can illustrate or test a mechanism and can supply a constructive example if justified. Neither its improvement nor its superiority over published approaches is a condition for completing the study. Do not start a separate hyperparameter campaign for it by default.

The immediate scope is one reference-method verification and one focused mechanism cycle. Broader claims require later replication. The earlier six-cell supervision/conditioning proposal is available if a mechanism calls for it; it is not the automatic next run.

## 1. What the evidence currently allows

The verified Can pipeline provides restored robot/policy states, controlled executable corrections, fixed continuation, repeated paired futures, and source-level uncertainty. The strongest local contrast is the fresh object-centered versus absolute result, +5.76 percentage points [1.27, 10.25]. That contrast is conditional on the shared paired objective and selected models. It does not identify the learning mechanism.

Earlier paired-loss training produced identical choices to ordinary branch-outcome BCE on 64 fresh sources. The natural predictive-versus-temporal detector difference was unresolved. The continuous pilot established useful corrections relative to nominal, but not an adaptive-search advantage. These findings motivate investigation; they do not establish a universal detector-ranking reversal, search-induced harm, or a general paired-loss failure.

The five-action/eight-future banks contain coarse empirical response information. The 1,001-point continuous sweep contains only learned scores; actual continuations exist for the distinct selected actions. Do not treat it as a measured success landscape. Existing test cohorts have been inspected and may inform exploratory diagnostics, but may not become new model-selection sets or a fresh confirmation.

Sources: [contribution assessment](CONTRIBUTION.md), [label/coverage diagnosis](../label-coverage-2026-10-31/RESULTS.md), [fresh geometry results](../geometry-fresh-2026-11-01/RESULTS.md), [continuous pilot](../continuous-geometry-2026-11-01/INTERPRETATION.md).

## 2. Reference methods and fidelity

Start with a small roster chosen for distinct roles and feasible verification. Inclusion is not a promise to reproduce every complete system.

| Reference | Role | Readiness and next check |
|---|---|---|
| FAIL-Detect RND/logpZO and Diff-DAgger loss component | Existing novelty/uncertainty anchors | Our adaptations already run. Record input changes, training-data differences, calibration, and intended decision use. They are not calibrated action-value estimates by default. |
| Mulligan / HiL-IDQL | First candidate for a released action-value reference | Its repository documents learners, simulation recipes, model/data releases and verification levels. Check a pinned artifact's availability and reproduce a supported numerical or execution check before treating it as a verified baseline. |
| Foresight | Predictive-latent failure-monitor reference | The project page currently marks code TBD. Its full method is not our small predictive GRU. Keep it in the scientific comparison; a reimplementation would need its own feasibility and fidelity decision. |
| FIERCE | Paired ranking and evaluator-guided learning reference | The linked repository was checked this session and still has a preparation README. A loss adaptation or paper-based reconstruction must be labeled explicitly. |
| AD-WM | Action-discrimination and planning-error reference | The paper's linked site was inaccessible through the web tool in this check; code readiness remains unresolved, not proven absent. Its planning-facing diagnostics are prior work to build on. |
| Our geometry-aware score | Secondary custom comparison | Use the preserved model first. Do not give it additional tuning or privileged inference inputs unavailable to the comparison it is meant to support. |

Primary sources: [FAIL-Detect code](https://github.com/CXU-TRI/FAIL-Detect), [Diff-DAgger code](https://github.com/sean1295/DiffDAgger), [Mulligan release](https://github.com/ankile/mulligan), [Foresight project](https://haoranzhangumich.github.io/Forsight_web/), [FIERCE repository](https://github.com/ar-mine/FIERCE), [AD-WM paper](https://arxiv.org/html/2609.30264v2).

For the first reference check, prefer Mulligan's native simulation setting and released configuration. Its documentation distinguishes rebuilding archived results, recomputing records, re-evaluating checkpoints, and running a new campaign. These are different verification levels. Rebuilding a table is not an independent execution reproduction; reproducing a published evaluation is not a fresh generalization result. Human intervention data need not be recollected to inspect released learners. See the [reproduction guide](https://github.com/ankile/mulligan/blob/main/docs/reproduce.md).

Keep native reference evaluation separate from our Can diagnosis. Do not compare absolute success rates across different tasks or force a released policy's chunk length, action convention, return target, or training regime into our interface without an explicit adaptation. Before common comparisons, document observation availability, action units/controller, horizon/discount, timing, continuation policy, and calibration. A state-only alarm can be evaluated with a specified recovery response; inability to rank actions is not a defect in its intended alarm function.

## 3. Mechanism cards

These are proposed explanations and tests. They need not be mutually exclusive. A diagnostic association alone is insufficient causal evidence.

### M1 — state difficulty versus identifiable action effects

**Question.** When a method predicts failures accurately, what part of that signal concerns the consequences of choosing a different action?

**Competing explanations.** The method mainly detects difficult states; it carries useful action information but the natural metric obscures it; the intervention moves outside its training support; or the branch labels are too noisy for a clear comparison.

**Distinct predictions.** A difficulty-dominated score can separate source states while ordering within-source alternatives poorly. An action-sensitive score should predict signed differences within matched states where effects are repeatable. A support explanation predicts deterioration in prespecified low-support regions, rather than a uniform lack of sensitivity. A measurement-noise explanation predicts stronger agreement when evaluation futures are independently increased.

**Existing-data evidence.** Examine score variation and effect errors between and within sources; compare nominal-relative differences, tie-aware concordance, margins, and split-half repeatability. Use paired outcomes rather than treating repeated futures as independent states. Keep all prescribed actions and all sources in aggregate estimates. Source centering is a diagnostic and leaves within-source ranking unchanged. Do not infer poor support from a single Euclidean-distance threshold; the existing coverage diagnosis did not establish that explanation.

**Discriminating next test, if needed.** Freeze a correction range and observable support definition on development data, then measure predicted and actual action responses on new sources. More futures should answer a particular uncertainty question, not be the default collection change. A score-only query is not a causal effect measurement.

**What would weaken the explanation.** Reliable within-state ordering despite strong state-level variation would reject the simple claim that the model only recognizes difficult states. Failures concentrated beyond supported corrections would require a narrower explanation than a universal inability to use actions.

### M2 — where score errors occur relative to search

**Question.** Does a method's error matter most near the actions its decision rule selects, and how does that change as search expands?

**Competing explanations.** Little additional useful correction exists in the allowed family; the score misorders useful corrections; search fails to maximize the score; or more score optimization increasingly selects optimistic errors. Existing intervals do not yet establish the last explanation.

**Distinct predictions.** Optimizer failure leaves a substantial gap to a better score solution. A headroom limit produces little independently measured gain even for a simulator-assisted selector within the same family. Score failure allows measured improvements that the learned preference misses. Error exploitation predicts increasing selected-action optimism under stronger search, possibly despite modest global prediction error.

**Existing-data evidence.** Compare frozen query traces, score maxima/gaps, changed executable choices, and measured outcomes of those choices. Retain the equal-query nonadaptive control. Distinguish noisy same-bank hindsight from cross-future simulator diagnostics. A privileged simulator selector has more information than the score; its gain is not automatically an achievable learner target. The existing dense score sweep can assess optimization of the score, not physical headroom.

**Discriminating next test, if needed.** A bounded fresh response-curve study over prespecified amplitudes and search budgets, with paired future streams and separate futures for any outcome-selected diagnostic. Lock ordinary learned choices before seeing outcomes. Select sources by a fixed seed allocation, not because earlier examples show a dramatic curve. Report uncertainty near ties and include losses.

**What would weaken the explanation.** If the score is already almost maximized and selected-action error does not grow, the evidence does not support a claim that insufficient optimization or search exploitation explains the result. An inconclusive curve can also reflect inadequate measurement precision.

The general need for planning-facing diagnostics is already explicit in [AD-WM](https://arxiv.org/html/2609.30264v2). Any new contribution must be the explanation and boundary conditions established by our comparative evidence, not inventing the idea that prediction error and planning utility can differ.

### M3 — why the geometric parameterization changes learning

**Question.** What accounts for the observed coordinate-representation advantage?

**Competing explanations.** Numerical conditioning and gradient allocation; parameterization-dependent implicit regularization/generalization; or instability across initialization and checkpoint selection. In the matched geometry experiment, added input information and increased parameter count are not explanations: the transform is invertible and capacity was matched.

**Distinct predictions.** A learning-dynamics explanation should connect the divergence of function-equivalent initial models to changes in fitting action-dependent signal. A generic conditioning explanation predicts that an independently specified conditioning treatment can reproduce much of the benefit. A broader geometric generalization explanation must predict behavior on new geometric regimes beyond this treatment; it cannot be inferred from one positive test.

**Existing-data evidence.** Align saved checkpoints by update and compare action-effect errors and choices. Where artifacts permit, inspect gradients with respect to the same executable correction parameter in physical units, not incomparable encoded coordinates. Check gradients numerically. Assess member variation and the selected versus common-final-update comparisons; retain unsuccessful members and checkpoints in diagnostics. Gradient correlations alone do not prove the mechanism.

**Discriminating next test, if needed.** Specify a function-matched conditioning or optimization intervention whose predicted effect differs between explanations. Use the previous supervision-by-conditioning factorial only if it addresses those predictions; do not run it merely to populate six cells. Specify any whitening regularization and selection rule before outcomes.

**What would weaken the explanation.** If ordinary conditioning accounts for the effect, drop a geometry-specific claim. If the improvement disappears under training-set replication, report that dependence. An invertible object-centered transform does not itself establish physical equivariance or supply new observations.

## 4. Execution sequence and decision gates

| Stage | Deliverable | Gate to the next stage |
|---|---|---|
| A. Reference and evidence audit | Pinned implementation/artifact inventory; exact native versus adapted semantics; one small reference verification specification; inventory of reusable data | At least one feasible published action-value reference; any missing data/access/runtime requirements made explicit |
| B. Existing-data diagnostic notebook/report | One evidence card per mechanism with predictions, observations, uncertainty, and what remains unidentified; no new model tuning | Identify one consequential unresolved contrast with a test that can distinguish explanations |
| C. Small discriminating pilot | Frozen protocol for the selected test, then a bounded cluster run after execution authorization | Verified full cohort and an interpretable outcome, including negative or inconclusive findings |
| D. Prospective validation | Test the chosen explanation's prediction on fresh sources and a prespecified changed condition | Correctly predicted behavior within declared limits; otherwise revise or reject the explanation |

Stages A and B can proceed independently once execution is requested. Prioritize the reference audit so the project does not become another sequence of improvements to our custom score. M1/M2 are the comparative core; M3 is a particularly useful existing custom-model case. Promote M3 into the main conclusion only if it helps explain reference-method behavior or yields a replicated, scoped finding.

The first prospective contrast must be set before new outcomes. Use prior inspected cohorts for exploration only. Do not freeze a new primary result retrospectively from the mechanism that happened to look most favorable. Record every attempted diagnostic and distinguish a revised explanation from a successful prospective prediction.

## 5. Resources and scope

- Use local CPU for document/receipt inspection and small existing-data calculations. No simulator migration is needed for this phase.
- Prioritize ICE for substantial reference inference/training and fresh simulation. A first GPU job should use one H200 with a short, measured budget rather than immediately requesting the full 16-hour allowance. Freeze the actual job scope after an engineering-throughput check and storage inventory.
- For a CPU-only Can continuation study, the existing 32-core workflow is the starting resource template. Reference evaluation may instead need a GPU plus CPU simulator workers; measure which part limits throughput before allocating more cores.
- Mulligan's [compute guide](https://github.com/ankile/mulligan/blob/main/docs/compute.md) reports roughly 0.5–1.9 GPU-hours for an individual released critic-head training recipe, depending on task/hardware. These are author measurements, not an ICE runtime promise. Start with released checkpoints; do not reproduce the entire training campaign or full evaluation grids by default.
- The shared cluster connection is currently expired and remote Git sync is pending. Planning and local diagnostics do not require it. Before cluster execution, reuse the normal `cluster/connect.sh` workflow; credentials remain in the user's terminal.

No new deadline is assumed. Scope the first cycle to a reference check plus one discriminating pilot; broaden only after its result resolves or sharply defines an uncertainty. Limited time should reduce the number of questions, not silently shrink an allocated evaluation cohort.

## 6. Role of our custom method and final deliverables

Keep the custom score, all earlier negative results, and the successful geometry/nominal comparisons intact. Evaluate the preserved method under the same relevant protocol as other eligible methods. Its small size makes it useful for controlled probes, but findings on it alone must be labeled accordingly. A modification suggested by the mechanism can appear as an optional constructive demonstration, with separate development and fresh evaluation. The project's success must not depend on that modification winning.

The intended research outputs are:

1. A small trustworthy comparison with explicit implementation fidelity, information access, data and inference cost.
2. A mechanism report that distinguishes observations from explanations and validates at least one meaningful prediction—or documents why the proposed explanation failed.
3. A secondary custom-method result showing how the explanation applies to our prototype, if informative.

A comparative result, a mechanism claim, and a new-method claim are separate levels of evidence. This cycle commits to investigating the first two and preserves the third as optional.
