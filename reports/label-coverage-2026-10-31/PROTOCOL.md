# Existing-data label reliability and state coverage

Authorized October 31, 2026, after the fixed-budget study exposed a training–development gap. Freeze this diagnostic before computing its results. Use all 128 training and 32 reused development sources from the paired-supervision pack, five prescribed world-x corrections, and eight continuation streams 100–107. No old test outcomes, retraining, new rollouts, checkpoint selection, feature selection or additional candidate mechanism. Report both cohorts separately and all feature views.

## Label reliability

For each source, keep the shared continuation-stream pairing across all five actions. Enumerate all 35 unordered partitions into two groups of four, then evaluate both directions. Select the action with largest empirical success in one half (nominal-first exact ties), and measure its success minus nominal on the other half. Average the 70 directed results within each source before any cohort summary or bootstrap. The opposite-half selector is a privileged diagnostic that uses simulator outcomes at that source, not a deployable policy or a true optimum. Compare with same-half apparent gain to expose selection optimism. Source-bootstrap the mean opposite-half gain (10,000 draws; fixed seed), retaining each source's complete dependent partition bank. These are exploratory intervals on existing development material.

Report exact selected-action agreement and opposite-half pair-ranking concordance, with action pairs tied in the evaluation half excluded and prediction ties counted as one half. Average informative pairs within a source/direction, then informative partitions within a source, then sources; expose excluded counts and repeated pair counts. The 35 overlapping partitions are not independent experiments. Report strict sign agreement where both half estimates are nonzero, and the tie fraction.

For correction a and future f define D[a,f]=Y[a,f]−Y[nominal,f]. The estimated Monte Carlo variance of its eight-future mean is sample_var(D,ddof=1)/8; this respects common randomness across actions. Summarize its standard errors and the mean variance contribution relative to observed squared action effects. The estimated signal second moment is mean(observed effect squared) minus estimated variance, reported without clipping; it is not a population variance or a guarantee about any single label. Assuming independent future streams, this removes the average finite-future variance in expectation. With eight draws, zero estimated variance does not establish zero uncertainty. Independently verify the variance formula using mean squared balanced-half effect disagreement divided by four.

Also report half-effect Pearson correlations across source/action entries, before and after removing each action's across-source half-specific mean. The latter reduces correlation due solely to a common correction bias. Report all-partition mean/range as sensitivity, not a confidence interval. These diagnostics distinguish observable noisy labels from reliable state-specific action information; they cannot identify true action probabilities exactly.

## Coverage and local action-effect consistency

Use nine fixed source-level views, without outcome-dependent choices:

1. The current two observation frames (46 coordinates) plus nominal xyz chunk (24).
2. Six-query observation history (6×46 coordinates) plus nominal xyz (24).
3. Nominal xyz alone (24).
4. Each parent's frozen normalized context (64), seeds 11/22/33.
5. Each parent's common head input: context plus nominal xyz (88), seeds 11/22/33.

For the three raw views, center and standardize using training means/std only; omit coordinates with training std below 1e-6 and separately report development drift in omitted coordinates. Frozen-feature views retain their actual prior model scales, with no renormalization. Distances are RMS Euclidean. They are coordinate-dependent diagnostics, not physical-state equivalence, calibrated OOD tests, or proof of sufficient observability.

Compare development-to-training nearest-neighbor and mean-five-neighbor distances with leave-one-out training reference distances. Report medians, training 95th percentiles, counts above those cutoffs, exact duplicates and per-source neighbors. Development uses 128 references versus 127 for training leave-one-out; this small asymmetry favors development proximity and is disclosed. Report coordinate-range violations descriptively; in high dimension, some violations are expected even without distribution shift.

To assess whether proximity carries action-effect information, compute fixed 1- and 5-neighbor mean-effect transfer errors, for both training leave-one-out and development, using only training labels for neighbor predictions. Compare with zero effects and the training action-wise mean (leave-one-out for training queries). This is a descriptive smoothness probe, not a tuned new method; no view/k is selected for deployment. Also report neighbor error minus estimated target and neighbor-mean Monte Carlo variance, without clipping, under independent streams across sources. Nearby feature states may still differ in hidden state or intervention geometry; poor transfer does not uniquely prove insufficient data or missing features.

Relate per-source development errors of both frozen update-2000 ensembles to nearest-training distances via Spearman correlation, reporting all nine views without hypothesis tests or selecting favorable associations. Fixed prediction arrays and weights are verified; no model is changed. Reused development data and only 32 sources limit the conclusions.

## Verification, resources and decision

Verify complete IDs, candidate/future ordering and raw outcomes against the 160 original collection receipts, immutable compact data/features/model predictions and parent/input hashes. Check the analysis on synthetic stable labels, common-randomness cancellation, tie-only banks, and leave-one-out neighbors. Independently recompute the primary split-half source gains, bootstrap intervals, variance identities, all distance matrices and neighbor-transfer errors. Keep failed logs and do not weaken verification to obtain a result.

Run locally on one CPU thread under a ten-minute cap. Preserve previous results and update RESEARCH_PROGRESS.md. Use the findings to propose a next controlled data/feature study; this diagnostic itself authorizes no further simulation or training. If labels show useful repeatable effects but feature neighbors do not share them, consider more distinct sources or better accessible state representations; if finite-future variance dominates, consider additional futures. Neither conclusion should follow from a single threshold or one chosen view.
