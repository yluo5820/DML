# Existing-data diagnostics and reference check

Prepared November 1, 2026, before calculating the new diagnostic results. All analyses are exploratory. No models will be trained, reselected, or altered; no new simulator outcomes will be generated in this phase.

## Reference check

Mulligan source is pinned to `bc42da1fe42274e41b59e6d5c84d4fceb7ad5ef8` in the ignored local run folder. Run its unmodified public-record verifier with pinned anonymous downloads, full per-state simulation recounting, an isolated cache, and a 1,200-second limit. Preserve errors as well as successful outputs. Independently recompute a simulation result and interval from downloaded per-state records when available. This verifies released records, not a newly executed policy or a complete reproduction of the collection campaign.

## Diagnostic cohorts

- Geometry fresh evaluation: all 128 sources 29000–29127 and all five-by-eight outcome banks, with frozen absolute/update250 and object-centered/update100 ensemble predictions.
- Continuous evaluation: all 64 sources 30000–30063, frozen selected actions, query traces, and their eight paired continuations. The 1,001-point sweep is score-only; unexecuted queries have no outcome labels.
- Geometry training trajectories: all nine saved updates for all three members of both representations, 128 training and 32 development sources. These development data have already been used for checkpoint selection; the trajectory analysis is descriptive, not new selection evidence.

Existing audited hashes and source inclusion must pass before calculations. Record every additional input hash and the diagnostic-script identity. Historical primary results remain unchanged; inspected test cohorts do not become fresh confirmation or training data.

## Calculations

1. **State versus action information:** pooled branch-outcome AUROC (distinct from natural-rollout AUROC), source-average score/outcome association, within-state tie-aware pair concordance, nominal-relative effect MSE and its paired finite-future noise estimate. Decompose score variation into source, action-main-effect, and source-by-action terms. Report the association after removing both main effects; this is a diagnostic, not a fitted deployment predictor.
2. **Repeatable effects and available improvement:** all 70 directed four/four future partitions, source-level averages of outcome-selected performance on the opposite half, and a same-bank hindsight diagnostic. Do not count partitions or futures as independent sources. Outcome selectors have privileged access and are not learned-method baselines.
3. **Search:** independently reconstruct the four-arm selection outcomes, matched rescues/losses, score gain, gaps to the dense score sweep, and changed/boundary/interior choices. Compare continuous choices with Grid-5 and with each other. Do not infer performance at unexecuted intermediate search budgets.
4. **Learning trajectories:** recompute every saved checkpoint's training/development effect MSE, choice utility, and concordance from archived predictions. Check initial prediction equality and the already frozen selection rule. No new preferred checkpoint or member will be selected.

Use 10,000 paired source-bootstrap draws with fixed diagnostic seed 2026110109 for new mean-difference intervals. All such intervals are descriptive and unadjusted across diagnostics, conditional on frozen models and observed training data. Preserve action/future ties and all-source denominators. Undefined correlations are reported as such. Counts, primary endpoint means, original-choice results, and core statistical identities receive independent or synthetic checks.

## Decision to follow

Use the findings to propose one new experiment that distinguishes mechanisms, with a fresh cohort and separately fixed endpoint. A useful finding may rule out a simple explanation without identifying a unique cause. Do not launch that proposed experiment in this phase.
