### 1. Research Status Summary

The objective is gradual understanding of when failure information supports useful intervention, followed by small pilots. Immediate improvement, significance and publication readiness are not requirements.

**Completed evidence:** the natural-prediction study did not establish an auxiliary-future-prediction advantage over the matched temporal GRU: two-second AUROC difference +0.56 percentage points, paired 95% interval [−1.45, +2.46]. The exploratory Can pilot used reduced friction, one intervention at step 40, three policy-generated candidates and fixed continuation. Across 256 fresh states, predictive-GRU selection achieved 62.89% success versus 57.03% nominal, with 32 rescues and 17 lost successes. Its +0.39-point advantage over temporal-GRU selection was unresolved. These findings concern that candidate setting and fixed trained ensembles. One realized continuation per candidate does not estimate its success probability; hindsight-best outcomes are not true-value oracles. See the [canonical evidence brief](/Users/yluo/Downloads/Projects/DML/reports/mechanism-study-2026-10-29/00-brief.md).

**Unimplemented work:** independent continuation repetitions, the correction adapter and generic optimizer are not established capabilities. This review supplies decisions and provisional specifications, not new empirical validation.

### 2. Multi-Expert Discussion Settings

The workshop used a neutral secretary brief, then two genuine sequential rounds: narrative → method → evidence → Chair, followed by this separate synthesis. The maximum was five rounds. Scrutiny focused on reasoning, evidence and feasibility; the research-lead Chair converged on decisions without demanding positive results. Round 1 requested sharper execution and algorithm contracts. [Round 2](/Users/yluo/Downloads/Projects/DML/reports/mechanism-study-2026-10-29/08-r2-chair.md) returned `EARLY_STOP: yes`. Polished specialist outputs preserve the discussion and qualifications.

### 3. Expert Consensus

Failure recognition, alternative-action comparison, action discovery and intervention choice require distinct evidence. A useful alarm need not rank actions. Base-policy training provenance is not an assumption of the intervention problem.

Adopt one restricted continuous correction family, an optional geometric diagnostic slice and a minimal comparison of nominal execution, nonadaptive sampling and bounded CEM. CEM is an instrument, not novelty. Neither simulator-discovered improvement nor a significance threshold gates progression. Nominal retention provides a fallback, not a safety guarantee. One changed chunk followed by a frozen policy does not establish repeated-intervention policy improvement.

### 4. Key Disagreements and Uncertainty

The main disagreements resolved through qualifications. Five prescribed geometric points are coherent as a diagnostic slice when their axis and bounds have an outcome-independent justification; they are not the intervention algorithm. Repeatedly changing them to obtain gains would undermine that justification.

A predicted/observed mismatch alone does not establish adaptive exploitation: evaluation noise, unavailable state information and ordinary score error remain explanations. The matched nonadaptive comparison can motivate an adaptation-specific hypothesis, without settling it on this small cohort.

Open implementation questions include controller units, frames, limits, clipping, scored/executed consistency, policy-memory cadence, cache handling and future-stream coupling. The verified 127-feature input establishes dimensions, not adapter validity. Actual displacement limits must follow code/controller preflight; none is justified here.

### 5. Chair's Final Judgment

Stop general conceptual debate now. The question and bounded path are sufficiently clear; further progress requires a preflight record and eventually observations. Reopen only an assumption contradicted by those findings.

Approve the research direction and provisional protocol, without treating either as a frozen launch specification. Correct execution is necessary for interpretation; positive headroom is not. Preserve harms, equality and uncertainty. Defer new supervision campaigns, larger collections, extra tasks and scaling until a specific unresolved question warrants them. The earlier paired-critic failure constrains that implementation and regime, not intervention supervision generally.

### 6. Strengthened Research Idea

Ask: **When does a frozen failure-related score support a useful bounded action change under a specified continuation contract?** Separate available local effects, search behavior and score usefulness.

Let x contain restored physical, controller and policy state; h contains only score-visible history. Define q(x,A) as terminal-success probability after chunk A and fixed continuation π under specified future randomness and deadline. Define Q(h,A) by averaging q over hidden states compatible with h under a declared source distribution. Repeated branches from one x estimate q, not Q.

The existing terminal predictor can be tested as a ranking score without asserting causal probability calibration. Useful ranking need not imply calibrated probabilities. If an approximate value has uniform absolute error at most ε throughout the searched region, true gain is at least predicted gain minus 2ε. This is sufficient, not necessary, for useful selection; no such bound is established. Natural AUROC, differentiability, agreement and proximity do not supply it.

### 7. Method Upgrade Plan

Adopt [Round 2 method defaults](/Users/yluo/Downloads/Projects/DML/reports/mechanism-study-2026-10-29/06-r2-method.md), with the [evidence correction](/Users/yluo/Downloads/Projects/DML/reports/mechanism-study-2026-10-29/07-r2-evidence.md) and Chair qualifications below. All remain provisional.

**Execution:** at a chunk boundary, ingest the observation once, generate nominal A₀ once and fork from the resulting common state/memory. Execute eight commands, subject to common early termination, with the original deadline and at least eight steps initially remaining. Ingest actual observations—and executed actions if required—once at the backend-supported cadence. Discard remaining cached commands and continue from actual history. Verify this schedule and nominal equivalence against the recorded source trajectory before freezing it.

**Action map:** use z∈[−1,1]³ and pⱼ(z)=pⱼ⁰+sin²(πj/9)Dz, j=1,…,8. D contains physical displacement limits determined by preflight. Keep nominal rotations and gripper. The slice uses z=αeₖ, α∈{−1,−½,0,½,1}, with k justified before outcomes. These are absolute commands, not BC-RNN delta actions. The admissible set must include A₀. A proposed bound rejecting nominal is a contract problem to resolve, not grounds to silently drop source states. Reject nonfinite commands and prescribed workspace/command-change violations; do not silently clip.

**Score interface:** preserve the frozen coordinate order, 6D rotation encoding and normalization. Update the scored 8×10 policy slice consistently with execution; retain the two 23D observations, normalized time and past causal inputs for recurrent models. Freeze score direction and deterministic evaluation. A history-only score cannot distinguish these alternatives. Incompatible checkpoints require an explicit interface resolution, not invented training.

**Search:** allocate 16 slots per method: nominal plus 15 proposals. Nonadaptive sampling uses N(0,0.5²I) restricted to admissibility. CEM starts identically with three batches of five; share its first proposal stream with nonadaptive sampling. Update after batches one and two using the distinct batch inputs plus cached incumbent. Two elite units determine weighted mean and diagonal variance; boundary ties share fractional weight. Blend old/elite parameters with weight 0.5, clamp coordinate standard deviations to [0.1,1], and record the weighted-variance convention. Skip updates for all-tied scores or fewer than two distinct inputs.

Cap rejection attempts at 100 per slot, then use cached nominal. Cache exact duplicate model inputs, consume their slots without replenishment, and deduplicate elites. Charge nominal to each allocation even when shared. Retain the nominal-initialized incumbent, replace only on strict score improvement, and resolve other ties by earliest proposal. Nonfinite scores stop the comparison as an interface failure.

### 8. Experiment and Evidence-Chain Plan

Exact replay restores recorded RNG states. Independent repetitions restore the same nonrandom snapshot with separately seeded future policy/environment streams, distinct from optimizer randomness. Pair candidates within repetitions only through verified coupling; matching seed labels alone is insufficient. Discovery and reevaluation streams remain separate. Verify stochastic sources directly: equal observed outcomes do not establish determinism. Do not inject noise merely to create repetitions.

| Proposed phase | Question and allocation | Maximum runs |
|---|---|---:|
| Pilot 0 | Two development snapshots; nominal replay twice each, plus two assigned future streams per snapshot. Check source-trajectory equivalence and stream handling. | 8 |
| Optional Pilot 1 | Four snapshots from distinct development episodes; five slice points × eight discovery streams = 160. Freeze nominal-first discovery choices; reevaluate choice and nominal on eight fresh streams = 64. | 224 |
| Pilot 2 | Eight new development snapshots; freeze nonadaptive/CEM choices, then evaluate nominal and distinct choices on eight paired streams unavailable to search. Allocate 256 total score slots. | 192 |

These are provisional maxima after appropriate deduplication: **424 runs if all phases run**, not 424 unique source episodes, power calculations or automatic allocations. Identical executable branches share outcomes within an evaluation stream; stochastic discovery outcomes never become independent reevaluation. Verified deterministic execution reduces Pilots 1 and 2 to at most 20 and 24 distinct branches.

Record slots, fresh calls, cache hits, invalid draws, exhausted slots, executions, simulated steps and elapsed time separately. Equal slot ceilings need not yield equal fresh scores. Report outcome matrices, ties, paired differences, rescues, harms and score changes. Score differences need not equal success-rate differences. Eight snapshots and eight repetitions cannot reliably resolve small population gains; preserve untouched episodes and streams for later evaluation.

### 9. Paper Narrative and Contribution Rewrite

Proposed framing: “We study when failure-related scores support bounded action changes under fixed continuation. Controlled pilots separate execution validity, conditional action effects and score behavior under search.”

The potential contribution is evidence about the relationship between prediction metrics, optimization behavior and intervention supervision. Existing critic-guided optimization and CEM are background mechanisms; implementing them supplies no novelty claim. H1 need not reveal disagreement, H2 need not favor pairing, and H3 transfer remains later work. Maintain a claim ledger separating completed candidate-selection evidence, review decisions, provisional settings and unimplemented work. A publication narrative should follow the evidence rather than determine which outcomes count as progress.

### 10. Risks, Boundary Conditions, and Alternative Routes

Restricted positions may miss rotation or grasp-timing effects; sparse terminal outcomes may conceal trajectory changes. Small geometric distance does not establish training support. Hidden-state variation, fixed deadlines, frequent rejected proposals and one proposal seed per snapshot limit attribution and generalization.

Execution discrepancies justify repair. Unresolved stochastic comparisons justify considering one documented measurement or specification change, not automatic expansion. Deterministic equality describes tested chunks/snapshots; stochastic ties may reflect insufficient resolution. Local harms remain findings. Interpretable effects permit score comparison without positive gains. Successful selection supports only this contract; CEM-specific mismatch motivates targeted diagnosis. Later alternatives include justified coordinate changes, additional measurements or intervention supervision with explicit resource accounting. None starts automatically, and dense diagnostics do not replace terminal success without redefining the objective.

### 11. Next-Step Execution Checklist

1. Produce the preflight record: controller semantics, nominal admissibility, correction/score consistency, memory/cache cadence, termination and randomness contract.
2. Resolve unsupported choices, including physical limits and weighted variance; version the complete protocol before outcome inspection.
3. Record development episode selection, optional-probe rationale, budgets, interpretation rules and untouched evaluation reserves.
4. Review correctness before authorizing interpretation; after any pilot, record evidence, uncertainty and one bounded next decision. Launch no extra experiments automatically.

The immediate practical task is the code/controller preflight and written contract. This synthesis launches no experiments.
