### Experimental Design and Evidence-Chain Expert Round 1

#### Key Judgments

The immediate evidence gap is whether the execution contract produces interpretable action comparisons. A small pilot can resolve replay correctness, outcome variability, or score exploitation without demonstrating improvement. Budgets below are proposed starting allocations for diagnosis, not power calculations or performance gates.

#### Main Problems / Opportunities

1. **Sparse success labels limit what search can learn.** Eight continuations yield estimates spaced by 0.125; all-success or all-failure candidates can dominate a small probe. Report candidate tie frequency, within-snapshot outcome differences, and continuation variability. Break selection ties by retaining nominal when tied, otherwise using a fixed order. For iterative terminal-outcome search, specify elite tie handling and avoid collapsing the search distribution on arbitrary ties. Dense trajectory measurements may explain unchanged outcomes but cannot substitute for terminal success without redefining the question.

2. **Selection exploits randomness as well as learned-score error.** Reusing a finite continuation set throughout search defines an empirical objective that an optimizer can overfit. Independently reevaluate the selected chunk and nominal with fresh continuation streams; discovery maxima are not oracle values. Even successful reevaluation remains conditional on the tested snapshots and action space. More repetitions improve estimation at those snapshots; they do not create more independent episodes.

3. **The information boundary changes the interpretation.** I support the method reviewer's distinction between q(x,A) and Q(h,A). Pairing alternatives at the same full snapshot removes between-state differences from that local comparison, but repeated continuations do not average over hidden states compatible with h. Apparent score errors may include unavailable controller or policy information. Record which relevant state is hidden; diagnosing its contribution later requires variation across snapshots or an explicitly privileged predictor, rather than simply adding repeats.

#### Agreements or Disagreements

I agree with the narrative reviewer's capability ladder and claim ledger, and with the method reviewer's geometric probe before terminal-outcome optimization. I endorse its 224-continuation example as a bounded development pilot, with one qualification: four snapshots cannot establish population headroom or its absence. I also agree that simulator improvement must not become a mandatory gate. The next stage should depend on what became measurable, including interpretable negative results.

#### Concrete Recommendations

**Pilot 0 — Is execution comparable?** Use two development snapshots and replay nominal twice from each: four executions. Verify identical commands, continuation-memory handling, termination and outcomes under exact replay. Test independent-stream assignment separately at the implementation boundary. If the intended system is deterministic, do not manufacture randomness; subsequent duplicate executions add no probability information. Repair contract failures before interpreting action effects.

**Pilot 1 — Does this restricted intervention produce observable effects?** Adopt the method reviewer's four snapshots, selected without branch outcomes, five fixed corrections including nominal, and eight paired independent continuation streams: 160 executions. Freeze each snapshot's discovery-selected action, then evaluate it and nominal with eight fresh streams: 64 more. Preserve the full outcome matrix. If effects remain unresolved, choose one justified change—measurement budget, coordinates, or intervention timing—and label it development. If all results tie, report insufficient resolution or inconsequential probes; do not infer no feasible improvement.

**Pilot 2 — Does adaptation exploit a frozen learned score?** On eight new development snapshots, compare nominal, nonadaptive sampling, and iterative search with a provisional equal budget of 16 learned-score queries, including nominal, for each search method. Freeze choices before eight paired evaluation streams: at most 192 executions. Examine predicted versus realized gains and harmful selections. This diagnoses the tested search behavior; it cannot establish generalization or isolate all causes of failure.

Keep a separate cost ledger: score calls, simulator executions, simulated steps, and elapsed time. Matched learned-score queries do not make simulator-assisted search equally costly; defer paired-supervision comparisons until their resource question is explicit. All three pilots permit adaptive development. After choices stabilize, reserve untouched source episodes and continuation streams for evaluation, size that study around remaining uncertainty, and keep its outcomes out of further tuning. No significance threshold determines progression.
