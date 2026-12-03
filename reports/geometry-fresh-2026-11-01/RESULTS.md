# Fresh geometry evaluation — verified results

**The object-centered model improves fresh-test action selection over the matched absolute-coordinate model.** The pre-specified primary gain is **+5.76 percentage points**, with a paired 95% source-bootstrap interval **[+1.27, +10.25]**. This supports the selected geometry pipeline within this correction family; it does not yet establish continuous optimization or task transfer.

## What was tested

A fixed Panda Can diffusion policy reaches step 40. A learned score chooses one of five amplitudes of the same bounded world-x correction rule (0, −1 cm, −0.5 cm, +0.5 cm, +1 cm), applied with a fixed temporal envelope. Only one eight-command chunk changes; the same policy continues afterward. Each candidate receives eight paired future streams. All 128 fresh source IDs 29000–29127 were included; none finished before the intervention. The two engineering preflight sources are excluded.

The representations contain the same physical information and use the same 11,841-parameter head capacity, original 2,000-update fitting budget, training data/loss, matched initial functions, and three retained members. One development-only rule selects the minimum ensemble action-effect MSE across the same nine checkpoints: absolute update 250; object-centered update 100. This compares selected pipelines under a common rule, not equal selected training iterations. No retraining or test-based selection occurred.

Collection ran on ICE job 6756021 for 1 hour 22 minutes on 32 CPUs, with no GPU: 5,120 main continuations plus 18 preflight/order checks.

## Primary comparison and intervention benefit

| Method | Success (95% source interval) | Difference vs nominal (paired 95% interval) | Rescued / lost futures vs nominal |
|---|---:|---:|---:|
| Nominal policy | 58.59% [52.05, 64.94] | +0.00 pp [+0.00, +0.00] | 0.00 / 0.00 |
| Absolute coordinates | 61.43% [54.98, 67.77] | +2.83 pp [-3.22, +9.08] | 162.00 / 133.00 |
| Object-centered coordinates | 67.19% [61.13, 72.95] | +8.59 pp [+2.73, +14.36] | 189.00 / 101.00 |
| Uniform selection (expected) | 55.78% [50.60, 60.72] | -2.81 pp [-5.53, -0.02] | 96.40 / 125.20 |
| Always full negative-x | 59.57% [53.32, 65.82] | +0.98 pp [-5.67, +7.71] | 182.00 / 172.00 |
| Development-selected constant (nominal) | 58.59% [52.05, 64.94] | +0.00 pp [+0.00, +0.00] | 0.00 / 0.00 |
| Split-half simulator (privileged) | 70.00% [64.41, 75.36] | +11.40 pp [+6.87, +16.21] | 153.97 / 37.20 |
| Same-bank hindsight (optimistic) | 78.61% [73.34, 83.69] | +20.02 pp [+15.62, +24.61] | 217.00 / 12.00 |
| Per-future hindsight (optimistic) | 83.50% [78.32, 88.28] | +24.90 pp [+20.31, +29.59] | 255.00 / 0.00 |

**Object-centered versus absolute:** 113 rescued futures and 54 lost successes, a net 59/1,024 nested futures. At the source level, 32 improved, 12 worsened, and 84 tied.

The sampling unit is **128 sources**, not 1,024 independent episodes. Each success estimate averages eight futures within each source. Intervals use 10,000 paired source-bootstrap draws and condition on these fitted models; they do not include retraining variability. Rescue/loss counts compare matched source–future outcomes. For uniform and split-half controls, fractional counts are expectations.

Split-half simulation chooses using four futures and evaluates on the other four, averaging all 35 balanced partitions in both directions. It uses outcomes unavailable to the learned scorer. Same-bank hindsight selects one action using the same eight futures being scored; per-future hindsight can switch after each future outcome. These two hindsight controls are optimistic, and neither is a deployed method.

## Does the improvement also appear in action ranking?

| Model | Nominal-relative action-effect MSE ↓ | Pair concordance ↑ | Choice counts: nominal / −full / −half / +half / +full |
|---|---:|---:|---|
| Absolute coordinates | 0.10092552 | 60.01% | 13 / 65 / 16 / 14 / 20 |
| Object-centered coordinates | 0.08592199 | 71.96% | 12 / 67 / 8 / 12 / 29 |

Geometry-minus-absolute effect-MSE difference: **-0.01500353**, paired source interval [-0.02395655, -0.00612280]. Predicting zero action effect gives MSE **0.10076904**; geometry is descriptively 14.73% below it.

Concordance averages within sources first, over 119 informative sources and 878 action pairs with unequal eight-future empirical means. The 9 all-action-tie sources remain in success and MSE summaries. Both ensembles have zero score ties among these informative pairs; score ties would receive half credit. Empirical action values remain noisy estimates based on eight futures.

## Every retained member

These six rows are descriptive; no member was selected after testing. Member intervals use the same paired source resamples.

| Representation / member | Success (95% source interval) | Difference vs nominal (paired 95% interval) | Rescued / lost futures | Effect MSE | Concordance |
|---|---:|---:|---:|---:|---:|
| Absolute coordinates / 11 | 62.79% [56.74, 68.85] | +4.20 pp [-1.37, +10.06] | 166 / 123 | 0.10485651 | 59.11% |
| Absolute coordinates / 22 | 62.21% [55.86, 68.55] | +3.61 pp [-1.76, +9.08] | 144 / 107 | 0.10574366 | 60.04% |
| Absolute coordinates / 33 | 59.47% [52.83, 66.11] | +0.88 pp [-4.30, +6.35] | 133 / 124 | 0.11178545 | 56.99% |
| Object-centered coordinates / 11 | 67.68% [61.82, 73.24] | +9.08 pp [+3.32, +14.94] | 193 / 100 | 0.08750061 | 70.06% |
| Object-centered coordinates / 22 | 68.07% [62.01, 73.73] | +9.47 pp [+3.91, +15.04] | 191 / 94 | 0.08549769 | 72.51% |
| Object-centered coordinates / 33 | 65.92% [59.96, 71.58] | +7.32 pp [+1.66, +13.09] | 180 / 105 | 0.08731960 | 70.68% |

All three geometry members have lower effect error, higher concordance, and higher selected success than their corresponding absolute-coordinate members on this cohort. The fixed ensemble remains the primary comparison.

## Interpretation within the mechanism program

The development signal survives new sources: expressing gripper and planned positions relative to the object can make the same information more useful to the trained score under this fitting/selection recipe. Both ranking and realized intervention outcomes improve. Geometry still chooses full negative-x often (67/128 sources), but it does not collapse to that constant: the always-negative control reaches only 59.57%, while the state-dependent geometry ensemble reaches 67.19%. The constant selected on development was nominal.

This is evidence about **action-conditioned intervention utility**, distinct from predicting whether an unmodified rollout will fail. It makes no assumption that imitation learning alone explains headroom: the policy is held fixed, and alternatives come from one specified correction map. It does not isolate the paired loss against another loss, add new information, establish an optimal policy, or validate arbitrary action chunks.

Remaining limits: one task, one policy, one intervention time, one x-axis correction family, one adaptation dataset, and noisy eight-future labels. The common checkpoint rule was formulated after inspecting reused development curves, before this fresh test. Different selected update counts limit an equal-iterate causal interpretation. Secondary intervals are descriptive and unadjusted for multiple comparisons.

The next scientific question is whether this useful local score remains reliable when an algorithm chooses corrections adaptively between the five tested values. A bounded search study should fix the objective, correction map, search budget, and fresh evaluation before execution, and measure exploitation of score error as well as gains. This is a proposed next step only; no follow-up was launched.

## Verification and evidence

The independent audit passed for all 128 IDs, complete five-by-eight banks, pre-action locks, source/input/model hashes, the archived fixed revision, all frozen checkpoint selections, and replay/order checks. Predictions were reconstructed with the original history encoder and an independent NumPy head. Primary and secondary source-bootstrap estimates, rescue/loss counts, and every member’s error/concordance were recomputed from raw values.

Maximum independent model-logit discrepancy: 1.17e-05. The cluster used shared-asset symlinks, so the downloaded auditor needed explicit path aliases; all original file hashes are still enforced. One source (29001) had cross-platform rotation reconstruction differences of at most 4.44e-16 radians, with identical translation and gripper values. The portable audit independently checks that reconstruction within 1e-14 radians, then checks every recorded branch command and same-platform replay/order comparison exactly. It also verifies that all candidates retain the nominal rotation and gripper commands. This changes neither collected data nor scientific selection. Failed audit attempts and the repair are retained.

- [Comparison figure](evaluation/comparison.png)
- [Original cluster-generated report](evaluation/RESULTS.md)
- [All reported numerical results](evaluation/results.json)
- [Raw predictions and outcomes](evaluation/raw_predictions.json)
- [Independent verification](independent-verification.json)
- [Member and source-summary verification](supplementary-verification.json)
- [Frozen protocol and launch](README.md)
- [Audit portability record](AUDIT_REPAIR.md)

The complete downloaded run, source archive, trajectories and Slurm receipts are retained under `runs/geometry-fresh-2026-11-01-cluster/`; original cluster outputs are unchanged.
