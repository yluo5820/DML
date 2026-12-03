### Experimental Design and Evidence-Chain Expert Round 2

#### Key Judgments

The method defines a minimal comparison: nominal execution, one nonadaptive batch, and bounded CEM using one frozen intervention score. Adopt it provisionally. The geometric probe remains optional; simulator-discovered improvement is unnecessary. Progress means resolving execution, measurement, or score validity, without a performance or significance gate.

#### Main Problems / Opportunities

**Budget equality needs precise language.** Allocate 16 score slots per method per snapshot: one nominal plus 15 proposal slots. Charge nominal once to each method even when its computation is shared. Share the first batch’s proposal stream. Invalid proposals receive no score; allow at most 100 attempts per slot, then fill it with cached nominal. Exact duplicate model inputs use cached scores and consume their allocated slot; do not replenish them. Deduplicate the CEM elite pool so repeated fallbacks cannot acquire extra elite weight. Freeze deterministic scoring; otherwise caching needs a different contract.

Thus these are equal allocation ceilings, potentially unequal numbers of fresh scores. Log slots, unique calls, cache hits, invalid draws, exhausted slots, simulator executions, simulated steps and elapsed time separately. Frequent rejection or duplication identifies a proposal/admissibility problem and weakens an interpretation specifically about adaptation.

**Mismatch is not proof of exploitation.** Higher selected scores with lower observed success can reflect evaluation noise, hidden information, ordinary score error or adaptation. Compare CEM against its matched nonadaptive counterpart, inspecting predicted score changes, paired outcome differences and harms. Scores are not established probabilities: their numerical gains need not equal success-rate gains. Even a larger CEM mismatch on this tiny cohort only motivates an adaptation-specific hypothesis. A single proposal seed per snapshot also leaves optimizer variability unresolved.

#### Agreements or Disagreements

I support the Chair’s correctness prerequisite and the narrative reviewer’s qualified interpretation of deterministic equality. I revise my Round 1 “224/192 continuations” into maximum counts after deduplication. I also expand the replay ceiling explicitly to account for stream checks. The verified 127-feature interface reduces dimensional uncertainty; it does not validate the new correction adapter, causal-history handling or continuation semantics.

#### Concrete Recommendations

**Pilot 0 — execution contract, at most eight runs.** Select two development snapshots without branch outcomes. Replay nominal twice each: four runs, checked against the recorded source trajectory as well as each other. Allow two additional independently assigned future streams per snapshot: four more runs. Verify stream assignment and coupling directly; equal outcomes alone cannot establish determinism. Repair any contract discrepancy before interpreting interventions.

**Pilot 1 — optional geometric diagnostic, at most 224 runs.** Use four snapshots from distinct development episodes, five prescribed corrections including nominal, and eight paired discovery streams: at most 160 runs. Freeze each discovery-selected choice using nominal-first ties, then evaluate it and nominal on eight fresh streams: at most 64 runs. If selection equals nominal, execute that branch once per fresh stream and reuse its result for both labels. Never reuse stochastic discovery outcomes as independent reevaluation. Under a verified deterministic contract, evaluate each distinct branch once, at most 20 runs; repeated reevaluation adds no information.

**Pilot 2 — the single minimal comparison, at most 192 runs.** On eight new development snapshots, run the two searches, freeze their choices, then evaluate nominal and distinct choices on eight paired streams unavailable to search. This permits 256 allocated score slots; shared inputs reduce actual calls. Reuse outcomes whenever methods choose the same executable branch. Deterministic execution needs at most 24 runs. Eight repetitions estimate snapshot-specific values; eight snapshots cannot establish population effects or reliably distinguish small gains.

All allocations and search defaults are provisional ceilings. Before freezing, inspect controller bounds, clipping, adapter consistency, memory/cache cadence and randomness. Execution failure implies repair; unresolved stochastic comparisons permit one justified measurement change; deterministic equality or local harms are retained findings; interpretable effects permit the score comparison. A CEM-specific mismatch motivates targeted diagnosis, while either method’s success supports only this contract. Neither outcome starts a supervision campaign automatically.
