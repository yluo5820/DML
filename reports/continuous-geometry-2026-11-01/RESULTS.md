# Continuous geometry-score pilot

All 64 sources included; 64 eligible; 0 early successes.

| Method | Success | Difference vs nominal | Paired 95% interval | Rescues / losses |
|---|---:|---:|---|---:|
| nominal | 56.05% | +0.00 pp | [+0.00, +0.00] | 0 / 0 |
| grid5 | 67.97% | +11.91 pp | [+3.32, +20.70] | 116 / 55 |
| uniform37 | 70.12% | +14.06 pp | [+6.84, +21.88] | 121 / 49 |
| cem37 | 70.31% | +14.26 pp | [+6.64, +22.27] | 123 / 50 |

Primary and secondary comparisons:
- cem37_minus_grid5: +2.34 pp [-1.17, +6.64]; rescues/losses 32/20.
- cem37_minus_uniform37: +0.20 pp [-1.95, +2.15]; rescues/losses 15/14.
- cem37_minus_nominal: +14.26 pp [+6.64, +22.27]; rescues/losses 123/50.

64 source-cluster units with eight nested futures; fixed models and one prespecified optimizer RNG per source. Secondary intervals unadjusted.

Exploratory one-task, one-policy, one-dimensional correction study.
More optimized score is not evidence of better execution; no simulator feedback entered search.
Dense score sweep is approximate and not a privileged action-value oracle.
No per-member or intermediate-round execution claims: only final method choices were simulated.
A 64-source pilot may not resolve small gains; absence of a clear difference is not equivalence.

Full amplitude, score-gap, disagreement and effect-error diagnostics are in results.json; all source predictions and outcomes are retained.
