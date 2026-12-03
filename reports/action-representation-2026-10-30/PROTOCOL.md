# Matched action-representation study

Authorized October 30, 2026. Question: does explicitly representing a correction relative to the nominal chunk improve action-effect fitting and development-set ranking, compared with an information-equivalent absolute-coordinate representation?

## Data and intervention

Use the existing compact, hash-verified paired-supervision development pack: 128 training states 28000–28127 and 32 selection states 28200–28231, five smooth world-x corrections and eight futures per correction. No test dataset, new rollouts, policy changes, corrected labels, outcome-based source filtering or extra candidate mechanism. The original tests remain historical results. This study is exploratory and cannot establish a fresh-test gain.

## Capacity and information controls

For each original parent seed (11,22,33), freeze its nominal-history GRU. Its final 64-dimensional hidden state, computed only from the nominal six-step input prefix, is common context for every candidate. Standardize this context using training features only, with scale floor 0.01. Provide both heads with the nominal chunk's 24 xyz coordinates and 24 candidate-coordinate features. Rotations/gripper are unchanged by this intervention and remain available through the common nominal-history context.

Let mu be the training mean of nominal xyz at each of the eight command positions, and s = 0.01 m in both representations. Common nominal input n=(A0−mu)/s. The absolute candidate block is a=(A−mu)/s. The relative block is r=(A−A0)/s. Both receive [context,n,candidate block]. Because a=n+r, the representations contain the same information, have the same dimensionality and use the same physical scale. This does not isolate centering from coordinate-conditioned optimization; it is the intended representation comparison.

Both trainable heads are MLP(112,64,64,1) with ReLU, predicting success logits, with identical parameter counts. They have a common random initialization per seed, followed by a deterministic first-layer change of basis for the relative head: Wn_relative = Wn_absolute + Wa_absolute, Wr_relative = Wa_absolute. This preserves initial predictions and the represented function class. Identical numeric weights after changing coordinates would not preserve the initial function. The coordinate change still changes optimizer trajectories; it is not claimed to improve expressivity. Compare initial predictions on all train/selection inputs before fitting.

This common-context/head design is a new architecture relative to the previous end-to-end GRU. Only the absolute-versus-relative contrast within this study isolates representation. Any historical change could also reflect the new architecture, frozen context, scale, or fresh head training.

## Two fixed phases

1. **Training-only fitting check:** the first 16 training seeds (28000–28015), selected by ID before outcomes. Each representation and each of the three parent seeds receives 2,000 full-batch updates, AdamW lr=1e-3, weight_decay=0, clip norm=5, BCE plus difference MSE at weight 1. Record fixed checkpoints at updates 0,1,10,50,100,250,500,1000,2000. No selection-set access or early stopping within these fits. Report final fits, including failures to fit. This tests fitting noisy empirical targets, not learning true action values.
2. **Full development comparison:** reset both heads to their original matched initialization. Use all 128 training states, AdamW lr=1e-4, weight_decay=1e-3, 16 sources per batch, clip norm=5, maximum 50 epochs, patience 8. Objective is the same unit-weight BCE plus nominal-relative probability-difference MSE. Select each checkpoint by minimum difference-MSE on the common 32 selection states, including epoch zero. Batch-order prefixes are identical across representations. Run this phase regardless of the fitting-check outcome; neither results nor checkpoints from phase 1 affect it.

Primary development contrast: relative minus absolute ensemble selection-set difference-MSE, lower better. Report all three members and their paired differences, train fit, response magnitude, choices, concordance with ties/denominators, and descriptive selection utility. Average member success logits for ensemble decisions, retaining nominal-first exact ties. Report the zero-effect comparator. No new loss coefficient, head size, feature set, source subset, restart or stopping rule will be added after inspecting results. Do not report checkpoint-selection data as an independent test or attach a confirmatory interval to it.

## Verification and resources

Before fitting: assert complete allocations and hashes; causal candidate-independent context; correct xyz extraction and residual zero for nominal; a=n+r; exact parameter counts; function-equivalent initialization; objective/gradient equivalence to the original paired objective; no test fields. Verify initial backward gradients transform by the chain rule under the first-layer basis change. Use synthetic checks for the transformation independently of empirical outcomes.

After fitting: verify all 12 planned fits, immutable inputs/config/code, selected-checkpoint minima, matching batch orders, reset between phases and unchanged frozen parent hashes. Independently reconstruct features and metrics from the original arrays and saved weights. Preserve raw predictions and histories for all fits. Do not select individual members after seeing results.

The preceding 12-fit check took 5.46 seconds locally and the recent cluster probe forecast a roughly twelve-hour wait. This array-only study uses one local CPU thread with a ten-minute hard cap, without a simulator or GPU. Prefer ICE for later substantial training/collection. Preserve completed fits on timeout; never silently shrink the allocation. Record actual runtime and source revision.

## Decision

If both representations fit the small training subset but fail on selection, focus on generalization/coverage rather than claiming an implementation or universal capacity failure. If fitting remains weak, inspect that limitation before new simulation. If relative inputs improve development metrics, preserve the finding as exploratory and freeze a new held-out evaluation before any performance claim. If they do not improve, record that result without extending the variant list. Continuous action search and generalization remain later, separate studies.
