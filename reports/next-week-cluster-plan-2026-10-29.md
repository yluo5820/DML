# Earlier DML cluster scaling draft

Status: historical discussion draft from October 29, 2026, superseded by the mechanism-study direction in [RESEARCH_PROGRESS.md](../RESEARCH_PROGRESS.md). No new experiment has been submitted from this draft. Its earlier seven-day schedule and allocations are retained for reference only.

**Latest direction:** the user has removed the urgency to demonstrate gains and requested a gradual mechanism study with small pilots and a multi-round review. See the living [research progress record](../RESEARCH_PROGRESS.md). The calendar and large allocations retained below are historical planning options, not an active schedule or launch instruction.

**Design revision following the user's intervention-mechanism critique:** the fixed mixed candidate banks and their production allocations below are retained as the earlier discussion draft, not the current launch specification. Increasing their diversity would not answer the user's objection. First establish one explicit action-chunk optimization mechanism and test whether the score remains useful under that optimization. The proposed revision below must be converted into a locked protocol, with a fresh resource estimate, before any large run. No new jobs have been launched.

## Revised priority: define the intervention mechanism before scaling

The existing banks are useful diagnostic probes, but a menu of policy samples, translations and rotations does not by itself specify a coherent deployment algorithm. Stochastic search is nevertheless a legitimate algorithm when it has an explicit objective, feasible set, proposal/update rule and computation budget. The problem is not randomness alone.

Use a frozen base policy as a black-box source of a nominal chunk and subsequent continuation. Define the target as Q(h,A) = probability of terminal success when executing chunk A at history h and then resuming that policy, within the fixed episode horizon. This is an action value for a specified continuation, not an arbitrary anomaly score. Its interface makes no assumption about how the policy was trained and does not require a stochastic policy or its likelihood. Empirical generalization across different policies still requires evaluation.

The proposed first mechanism is constrained action-chunk optimization initialized at the nominal chunk. Keep that chunk as an available incumbent. Define valid actuator bounds, valid rotation coordinates and a development-fixed neighborhood of smooth chunk changes. Use an iCEM-style temporally correlated search distribution and iterative elite updates under a fixed query budget. All proposals then come from one specified search procedure, rather than a collection of unrelated action families. A lower-dimensional temporal basis is an optional, explicit search-space restriction; it cannot be presented as covering all useful corrections.

This choice has a limited theoretical motivation. With the true fixed-continuation Q and the nominal action available, choosing a higher-Q chunk improves that conditional success probability. With a learned Q, the conclusion needs additional assumptions. If its absolute error is at most epsilon throughout the searched set, the true gain for a selected action is at least its predicted gain minus 2 epsilon. We do not currently have that uniform error bound. Natural-rollout AUROC, differentiability, an ensemble and a small geometric neighborhood do not establish it. Repeated interventions also change the continuation policy, so the one-intervention argument cannot simply be reused for them.

### Focused mechanism study, then a conditional supervision study

1. **Validate search separately from the learned score.** On new development states, run the defined constrained optimizer using expensive simulator continuation estimates as its evaluator. Assess its chosen chunk using separate future randomness. Record the entire rollout cost. This is a privileged diagnostic, not a deployable method or an exact oracle. A full-state simulator can also exploit information missing from the detector's observations; repeats do not remove that information difference. Failure to improve only limits this search space, solver and budget, not every possible intervention.
2. **Test the same optimizer with frozen learned scores.** Compare nominal execution, nonadaptive random search from the same initial proposal family and iterative search, matching model-query budgets. Keep constraints and initialization fixed. Examine predicted and independently measured gains as the search budget grows. Improving the score while worsening execution would reveal score exploitation; successful search would establish useful local action sensitivity. Policy resampling remains a clearly labeled reference, not the assumed source of all alternatives.
3. **Scale supervision only after identifying the relevant failure.** Compare natural-only supervision with outcome labels from the specified search region and from optimizer-generated proposals. Keep final evaluation states separate and freeze each collection/scoring iteration before evaluation. Preserve matched label and simulator-cost accounting, same-state pairing controls, early stopping and fixed model-selection rules from the earlier draft. Decide the primary supervision contrast and allocation before fresh test collection; do not automatically carry over the old four-candidate quantities.

This organizes the research question as: which failure estimators remain useful when an action chunk is actively optimized, and what supervision makes that use reliable? Critic-guided optimization itself is established prior work, not a novelty claim. The existing fixed-bank result remains a pilot; it does not settle this stronger question. Square replication is conditional on completing a coherent Can mechanism study.

### Literature anchors for the revision

| Work | Relevant mechanism and boundary |
|---|---|
| [iCEM, Pinneri et al.](https://proceedings.mlr.press/v155/pinneri21a.html) | Temporally structured sampling and memory for action-sequence optimization. Supports an explicit chunk-search algorithm; does not guarantee our learned score is accurate. |
| [CEM plus gradient optimization, Bharadhwaj et al.](https://proceedings.mlr.press/v120/bharadhwaj20a.html) | Studies sampling, gradients and their combination in trajectory optimization. A useful optimizer comparison after the objective and feasible set are fixed. |
| [BCQ, Fujimoto et al.](https://proceedings.mlr.press/v97/fujimoto19a.html) | Motivates controlling value errors on unsupported actions. Its offline-RL setting differs from supervised terminal-risk fitting; it is a relevant failure-mode analogy, not a guarantee for our method. |
| [Guided Action Flow, October 2026 revision](https://arxiv.org/html/2607.02092v4) | Learns an IQL action critic and uses its gradients inside a frozen flow policy's sampler. Directly relevant intervention prior; requires sampler access and differs from our fixed-continuation outcome predictor. A diffusion implementation would be an adaptation, not an exact reproduction. |
| [Residual Policy Learning, Silver et al.](https://arxiv.org/abs/1812.06298) | Learns corrections around existing controllers through RL. An alternative route that need not assume a differentiable or stochastic base policy, but adds residual-policy training. |
| [FIERCE](https://arxiv.org/html/2609.18651v1) | Uses progress/failure feedback with terminal rewards for policy refinement. It does not establish that directly maximizing an arbitrary failure detector over alternate chunks is valid. |

The revised study remains a proposal for discussion. Cluster resources remain the preferred execution route. The CPU/GPU and calendar estimates below apply to the earlier fixed-bank plan and must be replaced after measuring the iterative-search workload.

## Earlier fixed-bank draft retained for reference

The earlier draft prioritized one substantial Can study, then a smaller Square replication if its engineering checks pass. Its scientific target was whether intervention supervision improves action decisions, and whether ordinary failure metrics identify the models that make those decisions well. Its data-accounting and statistical controls remain useful, but its candidate-bank specification is superseded by the design revision above.

## Evidence motivating the plan

The latest complete action study used 256 states and three candidates. Predictive GRU selection achieved 161 successes versus 146 nominal, a +5.86 percentage-point difference (paired 95% interval +0.39 to +11.33), with 32 rescues and 17 lost successes. Temporal GRU achieved 160 successes. Neither the natural prediction comparison nor the action comparison establishes an advantage from auxiliary future prediction. The result is exploratory and specific to Can with reduced grip friction.

The earlier paired critic memorized its 256 training states and did not improve fresh-test success. Its final-update selection rule and single realized continuation per action leave both overfitting and outcome noise unresolved. The current result supports studying action utility, but does not establish a general disagreement between detector rankings. In particular, state-only/logpZO ties cannot carry the main argument about action-conditioned detectors.

Sources: [natural detector results](presentation-detector-2026-10-29/RESULTS.md), [fresh action results](presentation-action-utility-2026-10-29/RESULTS.md), [critic diagnosis](constructive-critic-diagnosis-2026-10-29/README.md), and the [original proposal](../paper/Proposal%20Template/project_proposal_final.tex).

## Readiness stage on the cluster

Before the large allocations, validate the new collector and measure throughput on a small compute allocation. Use 64 new development episodes, four fixed candidates and eight independent continuation seeds per state. This is approximately 2,048 branch continuations, not 2,048 independent source states. Keep the two-second decision as the anchor; any later decision-time probe is development-only and is fixed before final collection.

Restore the identical physical/controller state and causal policy history. Keep the candidate chunks fixed. Within each repetition, use common future policy randomness across candidates; across repetitions, use independent future randomness. Changing continuation randomness must not regenerate the candidates or corrupt the physical snapshot. Verify identical-action replay separately within the same runtime. Do not expect bitwise equality across Mac and Linux.

Measure how much candidate rankings change across repetitions, whether gains survive unseen continuation draws, and whether action banks contain meaningful choice. Eight repetitions are a reliability screen, not precise per-state estimates of true success probability. Choose any candidate magnitudes or source-time changes on development data, with at most one documented protocol revision before scaling. A weak signal should lead to reporting limited headroom or revising the development setup, not repeated test-set searching.

Readiness decision rule: replay failures block scaling. For signal screening, choose candidates using four continuation draws and evaluate their advantage over nominal on the other four, with a source-episode bootstrap. A positive lower bound of a 90% development interval supports proceeding with the proposed single-outcome training allocation. If inconclusive, collect one predeclared extension to 16 repetitions on these same 64 development states and repeat the split-half diagnostic. If still inconclusive, revisit the training allocation/candidate design and record a revised plan before large collection; do not treat the screen as proof that no action advantage exists. This is a development decision rule, not a final significance test or a guarantee of learnability from pre-action observations.

Also check worker memory, local disk use, data persistence, interruption/resume, host identities and source hashes. This stage determines the final resource request and locks the production protocol.

## Experiment 1 — Controlled Can evaluation and supervision study

### Proposed data allocation

| Cohort | Independent source episodes | Use |
|---|---:|---|
| Shared natural training | 4,096 | Pretrain all supervised predictors |
| Natural selection | 512 | Early stopping and natural-metric model selection |
| Natural calibration | 512 | Alarm calibration; no fitting |
| Natural final test | 1,024 | AUROC, AUPRC and calibration |
| Independent intervention training | 4,096 × one chosen candidate | 4,096 labels exposed to the learner |
| Paired intervention training | 1,024 × four candidates | 4,096 labels exposed to the learner |
| Intervention selection | 512 × four candidates | Shared stopping, decision selection and gate calibration |
| Intervention final test | 2,048 | Common states for all fixed models and candidate-bank comparisons |
| Repeated-continuation test subset | 128 of the 2,048 | Eight continuations per fixed candidate; subset sampled in advance |
| Native-condition anchor | 256 additional episodes | Report behavior outside the severe friction shift, including any ceiling effect |

Every row has disjoint source episodes except the explicitly nested repetition subset. All states and continuation repeats from an episode stay together. Existing test cohorts remain historical results; do not silently combine them with the new final cohort. Allocate and register fresh seed ranges before launch.

The main condition initially retains the established 0.07 friction multiplier and step-40 decision for comparability. The 256-episode native-condition anchor measures ordinary policy success and detector behavior only; it has no candidate branches and cannot establish selection gains in the unmodified environment. Keep the action-improvement claim explicitly restricted to the shifted condition. One source decision per final-test episode avoids pseudo-replication. Later phases can be explanatory development analyses.

### A constructive comparison that isolates supervision

Use the same temporal GRU architecture, common natural-data normalization, optimizer rules, three training initializations, and shared validation rule. Start augmented models from the corresponding natural-pretrained weights. Compare:

| Arm | Additional supervision | What it tests |
|---|---|---|
| N | None; natural outcome prediction | Current useful baseline |
| I | One candidate outcome at each of 4,096 independent states; BCE | More independent intervention experience |
| P | Four candidate outcomes at each of 1,024 states; BCE | Grouped same-state data with the same number of exposed labels |
| P + ranking | Exactly P's data; BCE plus within-state ranking | Additional value of the ranking objective |

The main supervision contrast is **P versus I**, using the same BCE objective. P + ranking versus P is a separate loss comparison. This avoids attributing a loss change to the data collection strategy. Fix the natural/intervention mixture, fitting budget and early-stopping rule on development data. Use regularization and early stopping; do not repeat the old fixed-final-update recipe. Retain concordant/all-failure states in the BCE component instead of training only on interesting outcomes.

Use nested, seed-ordered training budgets of 256, 1,024 and 4,096 intervention labels. For I the number of independent states equals the label budget; for P it is one quarter. Report learning curves against both exposed labels and measured simulator transitions. Include a 1,024-state/one-label subset of I as a secondary source-count control if the fitting budget permits.

**Equal exposed labels are not equal collection cost.** Reaching more states costs simulation, and the present collector records nominal reference/natural outcomes in addition to intervention labels. Record every executed transition, every observed outcome, and which labels each learner is allowed to use. Extra reference outcomes must be consistently masked from fitting or explicitly included in that arm's budget. Produce a separate compute-budget comparison using predeclared seed-ordered training prefixes under shared transition caps, selected before final-test evaluation. Do not claim that all three budgets—labels, states and compute—are simultaneously matched.

### A direct test of the proposal's model-selection question

Predeclare six comparable-data, action-conditioned natural-trained variants: action MLP, temporal GRU and predictive GRU, each at two modest widths. Use the same natural episodes and three training seeds; treat a fixed three-seed ensemble as one candidate model, not three independent models in a correlation calculation.

Select one variant by natural-validation AUROC and another by separate intervention-validation selection success, with fixed tie-breaking. Freeze both selections before the final test. Compare their selected-action success on the same 2,048 test episodes. Report ranking agreement and selection regret descriptively alongside this direct comparison. If both rules choose the same model or their utility is indistinguishable, H1 is not supported in this setting.

State-only and action-distance scores remain diagnostic controls, outside the action-conditioned selection panel. More learned action utility does not by itself prove an evaluation gap. Conversely, a null H1 result does not make a controlled H2 supervision comparison invalid; interpret the two questions separately.

### Candidate diversity and held-out action family

Proposed seen bank: four candidates consisting of nominal, a policy sample and two bounded translation alternatives. Balance axes, signs and fixed magnitudes across source states. In I, select the one exposed candidate by a predeclared balanced slot assignment, so its marginal action/time distribution matches P rather than accidentally giving one arm easier actions.

Proposed unseen bank: nominal, the same policy sample, and two bounded orientation alternatives. Rotation is withheld from detector fitting, normalization and model-selection outcomes. Validate its action conversion for engineering correctness, then lock magnitudes before test data. The seen and unseen banks each have four choices and share two candidates: six unique candidate continuations per test state. This keeps candidate count constant while testing an unseen action-change family.

Report normalized action distance, clipping/no-ops, bank diversity, mixed-outcome frequency and available improvements over nominal. Include distance-only selection and analyses within overlapping distance ranges. Do not explain success by perturbation size alone or select the test cohort based on which candidates won. If engineering requires another held-out family, name and freeze it before collection rather than choosing the best-performing family afterward.

### Baselines and statistical endpoints

Keep nominal, uniform-random selection, diffusion-loss scoring, RND, logpZO, state-only, action MLP and the matched temporal/predictive models. Retrain the novelty baselines on successes from the same new training source distribution, using proper selection and sufficient fitting. Their success-only supervision remains different and must be stated. Preserve the old 59-trajectory weights only as a historical small-data comparison. Document released-code components and adaptations; do not call these full FIERCE/Foresight reproductions.

Add a state-risk-gated random replacement control. This tests the usefulness of an alarm followed by an alternative-generation rule, rather than declaring state-only failure detection useless because it ties candidate scores.

Use ungated selection as the primary decision endpoint. Report gated variants secondarily, including the existing failure-alarm gate and one development-calibrated decision gate at a fixed intervention budget. Compare changes, rescues and lost successes at comparable intervention rates. All gate choices precede final evaluation.

Prespecify two main Can comparisons: P versus I at the final 4,096-intervention-label budget, and intervention-validation-selected versus AUROC-selected natural model. Both use fixed three-seed ensembles, step 40, the seen four-candidate bank, ungated choice, and the same 2,048 fresh test episodes. Report ordinary paired 95% intervals for context and Bonferroni-adjusted 97.5% intervals for each of these two primary claims (nominal 95% family coverage). Other model/family/gating comparisons are secondary. Bootstrap by source episode; repeated outcomes are nested, not independent observations. Report each training seed as well as the fixed ensemble, and identify episode intervals as conditional on trained models.

At the latest observed selected-versus-nominal discordance, an ordinary 95% paired interval has an approximate half-width of 2.7 points at 1,024 states and 1.9 points at 2,048. This is a planning estimate, not a power guarantee for P versus I, whose discordance and effect are unknown. Do not promise resolution of sub-two-point effects.

On the prespecified 128-state subset, evaluate fixed model choices over all eight continuations. Also select a candidate using four continuation draws and evaluate that empirical choice on the other four. This exposes optimistic realized-hindsight selection. Report the in-sample hindsight maximum explicitly as a realized-outcome reference, not an attainable true-Q oracle.

## Experiment 2 — Square replication with the recipe fixed

Use Square/NutAssembly with Panda as the second task. This changes the manipulation problem while keeping robot differences out of the immediate comparison. The checkpoint and metadata are downloaded, but the current adapter is explicitly Can-specific: checkpoint/dimension checks, object contact handling and snapshot provenance must be generalized and validated. Downloaded assets do not establish a working task.

Run a development-only competence and replay check first. Report native task success and any documented shift used to obtain measurable failures. A ceiling result is legitimate; avoid weakening the policy until a preferred outcome appears. If Square is unreliable by Day 3, defer it and finish the strong Can study, rather than presenting a weak second-task result.

Conditional target: 2,048 natural training episodes; 2,048 additional intervention labels per arm (2,048 independent states × one versus 512 paired states × four); 256 natural selection, 256 natural calibration, 256 intervention selection, 512 natural test and 1,024 intervention test episodes. Use the same four supervision arms, three training seeds, matched bank sizes and a smaller prespecified repeated-continuation subset of 64 test states.

Transfer the architecture, loss, stopping and evaluation rules chosen during Can development; fit task-specific model parameters/normalization on Square's own training data. Call this **replication across tasks**, not zero-shot transfer from Can. Within-task held-out-family evaluation tests the proposal's H3 more directly. A new robot or RL policy is a later scope extension if the two-task evidence justifies it; neither is necessary to make this week's comparison credible.

## Cluster execution and budget

Prioritize ICE CPU job arrays. Start with 32 active single-thread rollout workers, aim for 64, and consider 96 only if current quota and scheduling make it advantageous. For example, eight array jobs with eight workers each provide 64 workers without requiring one 64-core node. Keep each state's candidates, continuation repeats and replay checks on the same worker. Randomize cohort assignments across shards and record host/runtime so training versus test is not confounded with machine type.

Request one H200 in separate bounded training/scoring jobs where validated GPU batching helps. A provisional allocation is 4–8 GPU-hours per experiment, split into 2–4-hour jobs as appropriate, each comfortably below the user's 16-GPU-hour per-job cap. The small GRU fits may remain faster on CPU; the GPU is mainly for larger baseline fits or expensive batched scoring. The current simulator/policy adapter is CPU-only, so a GPU alone does not accelerate collection. Validate score/selection parity before changing inference devices.

Measured local evidence: the latest 256-state collection used 16,148 summed worker-seconds for 267,857 logged transitions, about 4.49 worker-hours and 0.0603 seconds per transition. These are local measurements, not ICE benchmarks. Using this rate and conservative full-horizon counts, provision roughly **250–450 CPU-hours for the main Can study** and **120–250 CPU-hours for Square**, including checks/repeats and contingency. At 64 active workers this corresponds to roughly 4–7 and 2–4 hours of idealized parallel compute, respectively; dependencies, queueing, environment setup and scoring add elapsed time. Plan 1–2 calendar days for each major study, rather than promise a queue start.

Use immutable Git revisions, allocation-local temporary environments, resumable episode shards, separate training/evaluation jobs and verified output manifests. The array launcher, repeated-continuation API, exposed-label manifests, task adapter and common baseline-scoring device support still need implementation. Validated CPU collection and scoring must be sufficient to finish the main Can study: GPU acceleration and the Square adapter are optional dependencies. Implement and validate core replay/data accounting first; use the existing CPU scoring path if GPU parity work slips. A scalar worker-count change in the old single-node launcher is insufficient.

Recheck storage before launch. The latest 256-state data occupies about 65 MiB, but more branches/repeats, model caches and retained diagnostics expand this. Measure output bytes in the readiness run, reserve headroom for both studies, and preserve all existing data. Previous main storage was nearly full and home quota was limited. Use the previously approved temporary-environment plus persistent-home layout only if current quota supports it; otherwise resolve a project/scratch destination before collection. Do not use ephemeral node storage as the only copy of completed results.

Live connection check on October 29: `.local/ice.sock` is absent. Current queue/quota availability is therefore unverified. Reconnect before cluster setup with `bash /Users/yluo/Downloads/Projects/DML/cluster/connect.sh`. No credentials belong in the repository or chat.

## Week schedule and decision points

| Day | Work and deliverable |
|---|---|
| 1 | Cluster quota/throughput checks; repeated-continuation API and array launcher; 64-state reliability screen; Square readiness; freeze data/split/action protocols |
| 2–3 | Main Can development data; fair baseline fits; natural model panel; supervision learning curves; freeze model/gate choices |
| 3–4 | Collect/evaluate untouched Can test and held-out-family/repeat subsets; independently audit all results; start Square only if ready |
| 4–5 | Square fitting and final evaluation with the locked recipe; repair engineering failures from preserved shards |
| 6 | Cross-task analysis, uncertainty, supervision cost curves and actual simulation figures; stop optional scope growth |
| 7 | Update the talk/report and reproduce the key tables from frozen raw results |

Minimum substantial outcome: the complete, audited Can study with fairer baselines, a direct model-selection comparison, controlled supervision arms and repeated-continuation evidence. Preferred outcome: the same conclusions tested on Square. Negative or inconclusive results remain reportable; no additional rounds are launched solely to obtain significance.
