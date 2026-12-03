# Fixed-budget full-training action-effect study

Authorized October 31, 2026. This is a bounded existing-data diagnostic: can the same action heads fit all 128 training banks when they receive the fitting recipe that worked on 16 states, without early stopping? It follows the action-representation study and is exploratory.

## Unchanged inputs and capacity

Use only the existing paired-supervision development pack: training sources 28000–28127 and selection sources 28200–28231. Each source has five structured world-x corrections and eight continuation outcomes per correction. No new simulation, outcome-based source filtering or old test access. Reuse and verify the exact cached features and initial heads from `action-representation-2026-10-30`, including the three frozen nominal-history parents. Parents, normalizers and all read files are identified by SHA256 before training.

Both representations have 11,457 trainable parameters. The absolute head receives nominal context, normalized nominal xyz chunk n and absolute candidate a; the relative head receives the same context, n and r=a−n. Both use the same 1 cm physical scale and information. A fixed first-layer change of basis yields the same initial function. They have identical function classes; their coordinate-dependent optimizer trajectories can differ. Frozen context is not retrained. Initial weights are the original untrained heads, never a selected or 16-state-fitted checkpoint.

## Exactly six fixed fits

Two representations × three seeds (11,22,33), all retained. Each gets exactly 2,000 full-batch updates on all 128 sources, AdamW lr 1e-3, weight decay zero, clip norm 5, BCE plus unit-weight nominal-relative probability-difference MSE. This is the previous 16-state fitting recipe applied to the larger training allocation. The two representations use identical settings and update counts. It differs from the prior early-stopped main recipe in multiple training settings, so historical gains cannot be attributed to early-stopping removal alone.

Save weights and training diagnostics at updates 0,1,10,50,100,250,500,1000,2000. Compute development results from these saved weights only after all six fits finish. Training receives no development outcomes and uses no early stopping or model selection. The report endpoint is always update 2000, even if an earlier checkpoint looks better. Do not expand the update count, change learning rate, add seeds or variants, or select individual members after seeing results. Reuse only complete fits with matching input/code/config identity and verified checkpoint hashes. Preserve partial outputs on timeout.

## Outcomes and interpretation

Primary fitting contrast: final relative-minus-absolute ensemble training action-difference MSE, accompanied by each arm's absolute MSE, zero-effect baseline and every member. Ensemble averages all three success logits. Report the fixed checkpoint curves for both training and the 32 development states, action-effect RMS, within-state concordance with tie rules and denominators, choice frequencies, descriptive selected success and nominal success. Exact score ties select nominal first. No model is selected by development success or by these curves.

These 32 states have already been used for development. Any apparent generalization or utility gain here is exploratory, with no confirmatory interval. Eight nested futures per action estimate noisy action success means; fitting them is not recovering the true action values. Preserve sources as the statistical unit. Repeated models are not independent datasets.

If full training still fits poorly, retain the limitation and examine the objective/feature geometry rather than infer a unique cause. If training fits well but development rankings do not, investigate coverage, accessible state information and label uncertainty; do not automatically diagnose one of these as the cause. If development rankings improve too, a separately frozen fresh evaluation is the next gate. Do not launch that evaluation or continuous search under this protocol.

## Verification and resources

Freeze protocol, config, code and input identities before the run. Verify that the trainer reproduces the former full-batch fitting implementation on a short engineering case, uses the fixed final iterate, and preserves initial weights. Independently reconstruct cached features from the raw development arrays and frozen parents, verify the basis transformation and initial predictions, then recompute all saved-checkpoint and ensemble metrics with a separate NumPy forward pass. Verify all six fits, 2,000 updates each, complete allocations, all 54 planned snapshots, unchanged source/input hashes and final prediction arrays.

One local CPU thread, ten-minute hard supervisor cap, no GPU or simulator. This fitting-only job is small; substantial future collection remains cluster-first. Record runtime, failures and result-based decisions in RESEARCH_PROGRESS.md. No background monitor is needed if it completes within this turn.
