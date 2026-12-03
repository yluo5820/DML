# Resumed mechanism study: existing-data diagnosis

Research resumed at the user's request on October 30. The next question is why paired supervision barely changed action-effect fit. This audit uses all 128 prior training states and 32 selection states, with no test-data loader, model fitting, new simulation, member removal or checkpoint reselection.

## Findings

1. **Predicted effects are strongly compressed even on the training set.** The P ensemble's RMS predicted success difference from nominal is 0.00618 (0.62 percentage points), while its empirical eight-future target RMS is 0.32235 (32.24 points). Selection values are 0.00462 and 0.34481. These empirical targets are noisy, so this is not a direct estimate of bias against exact Q.
2. **The model is close to a zero-effect predictor.** Training difference-MSE is 0.10313 for P, compared with 0.10391 for predicting zero for every correction. On selection it is 0.11883 versus 0.11890. Fitting overall success/failure has not translated into fitting these action differences.
3. **The added gradient is small but connected and numerically correct.** At the three parents, full-training difference-loss gradient norms are 2.76%, 1.30% and 1.26% of BCE gradient norms. First-epoch minibatch median ratios are 3.75%, 2.74% and 1.81%. Raw norm ratios do not measure actual Adam parameter-update contributions and do not prove that a larger loss coefficient will work.
4. **Cancellation is not a complete explanation.** P member training effect RMS values are 0.50, 1.18 and 0.31 percentage points. All remain small. The P ensemble retains about 90.5% of the average member logit-effect norm on training and 86.1% on selection, although member choices disagree on 42/128 and 12/32 sources. No member is selected or discarded.
5. **Repeated targets contain both noise and agreement.** An empirical estimate of target-mean measurement variance is 0.02558 on training, versus a zero-effect MSE of 0.10391. The first-four versus second-four effect correlation is 0.671 on training and 0.705 on selection. These are descriptive repeated-measurement diagnostics, not an irreducible-error bound or proof that the available history identifies the effects.

## Numerical audit

All 160 source IDs were included. The audit verified hashes for the input banks, 6,400 branch-outcome JSON files, and all 12 parent/selected models, and matched branch outcomes against completion receipts. It reproduces the original BCE and difference objective numerically. A finite-difference check at perturbation 1e-4 initially disagreed with backprop for parent 33. Fixed smaller steps converge: all nine checked parent/B/P models agree at both 1e-7 and 1e-8 within the original tolerance. The coarse-step disagreement is consistent with crossing activation boundaries; it is not evidence of a backpropagation bug. The initial failure log is retained.

The successful numerical audit took about two seconds on one local CPU thread. There was no reason to schedule this small check on a compute node. The shared ICE connection is available for the next training run; aggregate filesystem free space is not treated as personal quota headroom.

## Decision

Check optimization strength first while holding representation, initialization and data constant. A bounded development-only comparison will retain BCE-only and the original unit-weight loss as controls, add one weight-32 condition, and include difference-only training as a fitting diagnostic. Weight 32 is motivated by training-gradient scale, not a test outcome or a claim of optimal weighting. All variants and members must be reported. If target fit remains poor, explicit relative-action inputs become a separate next factor. Better training fit alone will not establish better decisions: any changed method subsequently needs a frozen fresh evaluation.

The fixed continuation policy, smooth correction map, and separation between failure prediction and intervention utility remain the research framework. No CEM run, enlarged rollout bank, or generalization claim follows automatically from this audit.

- [Pre-analysis protocol](PROTOCOL.md)
- [Complete numerical diagnostics and input hashes](diagnostics.json)
- [Execution log](execution.log), [initial numerical-check failure](execution-attempt-001.log)
