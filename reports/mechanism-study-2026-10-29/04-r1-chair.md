### Chair Summary Round 1

#### Consensus

The study should test when failure-related scores support a bounded action change followed by a fixed continuation. Alarm quality, action comparison, search, and intervention utility require separate evidence. The existing three-candidate result remains exploratory evidence in its own setting.

Adopt the distinction between full-snapshot value q(x,A) and history-conditioned value Q(h,A). Repetitions from one restored snapshot estimate the former; they do not average over hidden states compatible with the score’s history. Exact replay and independent future-stream evaluation are different protocols. Neither independence nor meaningful stochasticity has yet been verified.

#### Remaining Disagreements / Uncertainty

The geometric probe does not contradict rejecting ad hoc candidate menus, provided it is explicitly a diagnostic slice of a specified action map. Five points chosen by fixed geometry can test execution and local sensitivity. They cannot become the final intervention algorithm by relabeling selection as optimization, and their axis, envelope, and bounds need a controller-based justification before outcomes are inspected.

The proposed four snapshots and 224 continuations are not exclusively engineering work: they may reveal conditional action effects, ties, or discovery-selection bias at those snapshots. Their primary role is development and mechanism diagnosis. They cannot establish population headroom, its absence, or a generally useful optimizer. The count is a provisional resource ceiling, not a power calculation; deterministic continuations would make duplicate runs uninformative.

The minimum optimizer comparison remains underspecified. Naming CEM/iCEM and assigning 16 queries does not define initialization, updates, admissibility, ties, or the final intervention rule.

#### Highest-Priority Directions

First, settle the execution contract: eight commands, fixed deadline, termination, actual-observation updates to policy memory, cached-action handling, score-visible information, and randomness streams. Nominal and changed chunks must follow the same contract. Correctness is a prerequisite for interpreting outcomes; positive improvement is not.

Second, retain the bounded geometric probe as an optional diagnostic, with fresh reevaluation of discovery-selected actions. Record effects and uncertainty without treating its maximum as an oracle. A null or tied result should trigger one justified measurement or specification decision, not an open-ended search for favorable settings.

Third, define a minimum learned-score comparison: nominal execution, one nonadaptive batch, and iterative search over the same constrained correction space, using the same frozen score and query budget. A bounded CEM implementation is sufficient initially; iCEM features are optional. Specify the initial distribution, iteration allocation, elite/update rule, minimum spread, tie behavior, and nominal-retention rule before execution. Report selection harms and predicted versus realized gains. Nominal retention does not certify safety. Simulator-guided improvement is not an entry requirement. Defer supervision comparisons, extra tasks, and large collections.

#### Next-Round Focus

1. What exact execution and randomness contract makes changing A the interpretable treatment, including the deterministic-system case?
2. What single action-map specification justifies the diagnostic slice and minimum optimizer comparison, and what complete search/update/selection rules should be frozen?
3. What outcomes from the small pilots distinguish execution failure, unresolved measurement, local action effects, and score exploitation, and what bounded next decision follows each without requiring positive headroom?

#### Early-Stop Recommendation

Continue to Round 2. The conceptual boundary is clearer, but the executable specification and outcome-to-decision rules still require resolution.

EARLY_STOP: no

