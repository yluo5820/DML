# Teammate experiments and the research agenda

Reviewed December 7, 2026. Primary evidence: HuangDerek's merged [PR #2](https://github.com/yluo5820/DML/pull/2), [PR #3](https://github.com/yluo5820/DML/pull/3) and [PR #4](https://github.com/yluo5820/DML/pull/4), their protocols, committed per-episode results and training records. Background: the [current research plan](../../RESEARCH_PLAN.md), original mechanism program and completed structured-refinement pilot. These PRs were already present in local main; fetching confirmed there was no newer missing merge. Their identities are saved in [merged PR receipts](merged-pr-receipts.json).

## 1. What was done, intuitively

The project asks when a learned evaluator can help improve a learned policy by choosing or searching among alternative motions. These three experiments examine distinct possible limitations: we might act at the wrong time, spend supervision on the wrong allocation of states and actions, or use a scorer on motion shapes outside the family where it worked. All three are completed mechanism tests, not additional entries in a common baseline leaderboard. Their findings are bounded and mostly inconclusive; none establishes a new deployable advantage.

| Study | Controlled question | Independent evaluation units | Main observation | Agenda role |
|---|---|---|---|---|
| PR #2: timing | Does moving the decision from step 60 to 36 create more gain over the native choice? | 128 new Square-Narrow episodes, paired across times; staged 24+48+56 cohorts | Privileged gain is +0.39 pp at 36 and +0.78 pp at 60; earlier-minus-later is −0.39 pp | Tests one concrete version of the “too late” explanation |
| PR #3: H2 | Under a common transition cap, should training cover more states or more actions per state? | 64 fresh Can episodes | One-action training 56.25%; three-action training 53.125%; three-minus-one−3.125 pp | Tests acquisition breadth versus branch depth |
| PR #4: H3 | Does the original representation advantage survive a different motion profile? | 64 fresh Can episodes, paired across profiles | Centered-minus-absolute+6.25 pp on familiar pulses, −1.56 pp on held-out S-bends | Tests evaluator transfer across candidate families |

Repeated futures, candidate slots, fitted ensemble members and multiple timing/profile conditions are not additional independent test episodes. The timing 128 is a new cohort, separate from the earlier full-bank 128; the H2 and H3 cohorts are also distinct. Different tasks, policies and banks prevent pooling their success rates into one estimate.

### PR #2: does an earlier intervention help?

At each of two times, the released Square-Narrow actor generates 32 six-command proposals. The evaluated bank contains the native min-Q winner and 15 outcome-blind sampled alternatives. A privileged selector chooses using four futures and evaluates on the other four, then reverses the halves. The outcome is its gain over native at each time; the primary compares those gains. This tests available opportunity with a finite-label selector, rather than Foresight/FIERCE performance or a deployable new policy.

The episodes use the same frozen N32 continuation and deadline 400. Earlier timing includes a different task phase and extra recovery time. Early successes stay in the denominator with zero improvement. The logical workload is at most 128×2×16×8=32,768 continuations, before duplicate/early-success savings.

| Cohort | Episode seeds | Earlier-minus-later gain, pp | 95% paired interval |
|---|---|---:|---|
| Initial 24 | 70200–70223 | 0.00 | [−4.69,+4.17] |
| Replication 48 | 70400–70447 | 0.00 | [−2.08,+2.08] |
| Extension 56 | 70448–70503 | −0.89 | [−2.46,+0.45] |
| Follow-up 104 | Replication+extension | −0.48 | [−1.80,+0.72] |
| All 128 | All three cohorts | −0.39 | [−1.76,+0.88] |

Across all 128, native success is 80.18% at 36 and 82.42% at 60; the privileged selector reaches 80.57% and 83.20%. Eleven episode pairs favor each time and 106 tie on the gain difference. Moving from 60 to 36 did not produce a clear gain under this actor-proposal design. This weakens that specific timing-only explanation, while leaving other times, commitment durations, policies and structured motion banks unresolved.

This is a staged study, not a single 128-episode allocation frozen initially. The protocol states that the 56 extension was fixed before reading the 48 result; the final reporting commit alone does not independently timestamp that decision. Preserve the separate cohorts alongside the pooled estimates.

[Timing report](../intervention-timing-2026-12-06/README.md) · [Protocol](../intervention-timing-2026-12-06/PROTOCOL.md) · [Combined records](../intervention-timing-2026-12-06/combined-summary.json)

### PR #3: does more branching supervision justify its cost?

Both arms train the same three-member 126→32→32→1 ReLU MLP ensemble for 300 BCE updates/member, with matched initialization seeds and optimizer settings. The input is two pre-action observations plus the proposed eight-command action encoding. Both predict absolute terminal success.

The one-action arm observes one balanced randomly assigned candidate per state; the three-action arm observes nominal and two policy samples at each admitted state. Each fit has a 24,000-transition cap, charging the 40-step prefix once and the chosen continuations. Allocations reserve a worst-case whole group before admitting it. Actual spending can differ because the final group must fit.

| Allocation | States per fit | Labels per fit | Charged transitions per fit |
|---|---:|---:|---:|
| One action/state | 106–111 | 106–111 | 23,618–23,637 |
| Three actions/state | 37–41 | 111–123 | 22,933–23,612 |

Training reuses 160 archived development states, while evaluation uses 64 fresh Can episodes 70600–70663 with three candidate actions and one future each. Native succeeds 38/64 (59.375%); the one-action ensemble 36/64 (56.25%); the three-action ensemble 34/64 (53.125%). The primary difference is−3.125 pp [−9.375,+3.125]. Three episodes favor one-action training, one favors three-action training, and 60 tie, even though choices differ on 26 episodes.

**“Paired” in this experiment means multiple action labels at the same state. Both arms use ordinary absolute-success BCE.** It is not a pairwise-ranking-loss or improvement-relative-to-nominal comparison. The measured tradeoff is broader state coverage versus more alternatives per state under a common cap. No clear branching benefit was established at this budget; the result does not show that within-state supervision is universally ineffective.

This directly complements the current relative-improvement study. H2 changes where labels are collected. The queued study holds its development bank fixed and changes the fitted prediction objective, comparing a relative-improvement head to a matched absolute-success head.

[H2 report](../h2-matched-budget-2026-12-06/README.md) · [Episode results](../h2-matched-budget-2026-12-06/results.json) · [Training allocations](../h2-matched-budget-2026-12-06/model-freeze.json)

### PR #4: does the scorer transfer to a new motion shape?

The original frozen object-centered and absolute-coordinate Can ensembles choose from two matched-RMS translation families: the familiar world-x pulses and a held-out S-shaped profile that first moves one way and then the other. Both use the same 64 fresh Can episodes 70800–70863 and two paired futures. Each family has nominal plus four alternatives; sharing nominal yields nine unique commands per episode and 1,152 main continuations.

These S-bends are command-space Can perturbations. They are not the Square-Narrow GTDynamics bend family. Zero residual in the final command does not imply zero physical endpoint deviation; engineering measured 0.4–1.5 mm residual offsets. The original development-selected models remain frozen (absolute update 250, centered update 100), so this remains a comparison of selected representation pipelines.

| Bank | Nominal | Absolute | Object-centered | Centered−absolute, pp |
|---|---:|---:|---:|---|
| Familiar pulses | 60.16% | 53.13% | 59.38% | +6.25 [0.00,+13.28] |
| Held-out S-bends | 60.16% | 52.34% | 50.78% | −1.56 [−7.03,+3.13] |

The paired change in advantage is−7.81 pp [−17.19,+0.78]. Transfer of the original advantage was not demonstrated, but the interaction itself is uncertain. The held-out bank also has fewer sources with an empirically better-than-nominal candidate:14 versus 21, using only two futures per action. Changed opportunity and noisy labels remain competing explanations alongside scorer support. Both held-out learned selectors are descriptively below nominal.

This makes candidate-family transfer a concrete evaluation requirement for our search agenda. Success on one motion family cannot justify assuming reliability on broader or more aggressively optimized motions. It does not establish a universal geometry failure or explain the Square-Narrow results causally.

[H3 report](../h3-held-out-bend-2026-12-06/README.md) · [Episode results](../h3-held-out-bend-2026-12-06/results.json) · [Existing verification receipt](../h3-held-out-bend-2026-12-06/verification.json)

## 2. What the evidence supports, and what remains uncertain

The studies strengthen our mechanism-oriented agenda without establishing one common cause. They test different tasks and operators; they are not cells in one controlled factorial experiment. A defensible statement is: **the tested earlier timing, additional branches under a common cap, and transfer of a previously useful representation each failed to establish the intended benefit in their respective settings.** This supports examining the compatibility of the candidate bank, supervision and evaluator, while leaving the mechanism unresolved.

Three limits matter for the final narrative:

1. **Opportunity and selection remain separate.** Timing uses privileged finite-label selection. H2/H3 test deployable frozen models but do not show a policy improvement. The structured Square-Narrow pilot finds a privileged 79% reference versus 69% nominal, not a 79% learned policy.
2. **The sampling units stay modest.** H2 and H3 each use 64 test episodes; intervals condition on the frozen ensembles. Ensemble members do not replicate an entire training-and-evaluation campaign. H3 has two futures/action and H2 only one. The timing study has 128 episodes but is staged, with many zero paired differences.
3. **Current verification has a specific scope.** This review independently recomputed the committed statistics and checked software/acquisition accounting; it did not repeat the teammate's full simulation or raw-trace audits. Raw fresh-run directories and checkpoint files were not available in the reviewed local artifacts. Archive those outputs, locks and original receipts for full reproducibility. This is a packaging/verification limitation, not evidence that the reported runs failed.

Eight timing/H2 focused tests passed locally. The review reproduced timing cohort/pooled arithmetic, H2 selected outcomes and its primary interval, and H3 outcomes, contrasts, uniform controls, opportunity counts and paired interaction. H2's 444 training-ledger groups also matched the hash-authenticated archived costs and seeded allocations. H3's pure candidate-construction check reproduced matched RMS and the expected S-shaped command profile. Natural AUROC and pair-ranking metrics in H2 were not independently recomputed because raw test scores were absent. See [review verification scope](review-verification.json).

## 3. How this changes the agenda

| Axis | Completed evidence | What remains useful |
|---|---|---|
| Timing / intervention leverage | New 128-episode timing study; prior actor-proposal banks | Other times/durations only if a specific mechanism motivates them; avoid treating step 36 as an untested immediate fix |
| Training-data allocation | H2 common-cap acquisition comparison | Broader versus deeper data remains a design tradeoff; a different loss is a separate question |
| Evaluator information and target | Natural prediction versus action utility; geometry studies; relative-head training completed | Finish the frozen fresh 64 relative-versus-nominal and matched-absolute comparisons |
| Candidate construction and search | Structured endpoint/bend pilot and old 32-state candidate-size curve | Apply the already-fixed size analysis to the complete verified fresh 64 cohort; adaptive search still needs its own equal-budget test |
| Transfer across candidate families | H3 familiar-pulse/held-out-S-bend test | Require fresh motion-family checks before claiming general usefulness under optimization |

The immediate execution priority stays the authorized fresh 64 relative-improvement comparison and its prespecified candidate-size secondary analysis. H2 does not make that experiment redundant because its training target was unchanged. H3 adds a reason to evaluate a scorer on the actual motion family searched. The timing result makes another simple 36-versus 60 rerun a lower priority than interpreting the current structured-bank experiment.

For the project story, organize evidence as: **failure prediction alone does not specify useful action comparisons; interventions must offer opportunity, training must resolve the relevant alternatives, and the evaluator must remain useful on the motions supplied by search.** Our experiments test these requirements and expose limits. They do not yet establish a general adaptive-search advantage or one proven explanation for all null findings. The next result can refine this story whether positive, negative or inconclusive.

No new experiment, model, queued-job change or message to collaborators was made during this integration. Historical reports, original primaries and all attempted work remain preserved.


## Later H3 replication reviewed — December7

After the original three-PR review, main also gained a separate128-episode Can H3 replication. We ran its committed `verify_results.py` against committed configuration and outcomes at commit `e6ca07d`, using the pinned local Python and one BLAS/OpenMP thread. It passed, reproducing128source IDs and4,608 outcomes. The object-centered advantage over absolute is+6.4453pp[2.5391,10.7422] on familiar pulses and−1.7578pp[−6.0547,2.3438] on held-out bends; the primary paired change is−8.2031pp[−14.2578,−2.3438]. Centered selection exceeds nominal by9.1797pp[3.125,15.2344] on familiar motions. These are separate fresh data; the old64cohort is not pooled.

Privileged opposite-half improvement over nominal is8.3333pp on familiar motions and3.5156pp on bends, a paired change−4.8177pp[−8.9193,−1.2370]. Thus both the relative learned advantage and measured candidate opportunity change. The experiment establishes a motion-family interaction for these frozen pipelines, not that representation alone caused the transfer loss. It retains the original different selected training updates. Independent review verifies arithmetic and published-record consistency; raw trajectories, model execution and order replays were not available for independent recertification.

[Replication protocol and findings](../h3-held-out-bend-replication-2026-12-07/README.md) · [Committed outcomes](../h3-held-out-bend-replication-2026-12-07/results.json) · [Teammate verification receipt](../h3-held-out-bend-replication-2026-12-07/verification.json). The current agenda now incorporates this additional evidence alongside the completed fresh64 Square-Narrow experiment.
