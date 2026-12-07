# Policy-centered refinement pilot — verified results

Completed and independently verified December 6, 2026. All 8 development and 32 fresh states are retained; the cohorts are reported separately. The GPU collection ended at 20:09 Eastern. A documented audit-only numerical-reference repair passed the full Linux audit at 20:40, followed by local hash and statistical cross-checks.

## Main finding

The structured candidate bank contains useful alternatives, but this pilot does not establish a reliable benefit from the learned visual selectors. Foresight reaches **70.70%** terminal success versus **69.14%** nominal and **68.58%** uniform expected. Its preregistered advantage over uniform is **+2.13 percentage points**, with a 95% source-bootstrap interval **[−1.82, +6.73]**. The interval includes no improvement.

An outcome selector that chooses on one half of the paired futures and evaluates on the other reaches **78.91%**, versus 69.14% nominal: **+9.77 pp [0.78, 20.31]**. This is a privileged, finite-label diagnostic, not a deployable method or a true oracle. It provides evidence of exploitable differences within these candidates and this intervention point. It does not identify why the learned scores fail to capture them consistently.

## What was tested

The frozen native Square-Narrow/Panda N32 policy runs to step 60. We retain its chosen six-command chunk (0.3 seconds) and construct small translation refinements around it. **Endpoint shifts** move the end of the short motion; **path bends** move its middle and return toward the original endpoint. Each family uses ±x/±y at 2.5 mm and 5 mm RMS. GTDynamics/GTSAM kinematic optimization replans the local motion, and the verified controller conversion maps it back to the original executable action interface. Rotation/gripper command bytes and timing stay fixed. Native full-environment simulation evaluates the commands, including task contacts.

The union bank has 18 logical slots: nominal, zero-edit replan, eight endpoint shifts and eight bends. The native critic maximizes minimum Q; Foresight and FIERCE-inspired heads minimize their frozen predicted risk. The same original N32 controller resumes after the intervention until first success or step 400. These are frozen paper reconstructions/adaptations, not full end-to-end reproductions of the papers' collection/training pipelines.

Fresh IDs 69100–69131 use eight paired future streams 100–107 per distinct executable chunk. The sampling unit is **32 states**, with eight futures nested within each state; each deployed selector has 256 source/future positions. Development IDs 69000–69007 use four futures and were not pooled or used to retune anything. Engineering IDs 66990–66991 are excluded. No source succeeded before intervention in this run; the protocol would retain such successes in utility.

## Fresh cohort: all selectors on the union bank

| Selector | Successes / 256 | Success | Difference from nominal, pp (95% interval) | Rescues / lost successes |
|---|---:|---:|---:|---:|
| Nominal policy chunk | 177 | 69.14% | +0.00 [+0.00, +0.00] | 0 / 0 |
| Zero-edit replan | 177 | 69.14% | +0.00 [+0.00, +0.00] | 0 / 0 |
| Uniform expected | Expected value | 68.58% | -0.56 [-3.52, +2.50] | — |
| Native DIVL critic | 175 | 68.36% | -0.78 [-7.42, +4.69] | 10 / 12 |
| Foresight reconstruction | 181 | 70.70% | +1.56 [-3.52, +7.81] | 14 / 10 |
| FIERCE-inspired adaptation | 174 | 67.97% | -1.17 [-8.20, +4.30] | 10 / 13 |
| Opposite-half outcome selector (privileged) | 202 | 78.91% | +9.77 [+0.78, +20.31] | 27 / 2 |
| Same-bank hindsight (optimistic) | 212 | 82.81% | +13.67 [+4.30, +25.00] | 36 / 1 |

Uniform is the expected success of uniform sampling over the 18 logical slots, not an independently sampled arm. Rejected constructions retain their declared nominal fallback and remain in that distribution. Neutral replanning is byte-identical to nominal in all 32 fresh states.

For the primary Foresight-versus-uniform comparison, 8 sources improve, 5 worsen and 19 tie. Against nominal, Foresight has 3 improved, 3 worsened and 26 tied sources; its 14 rescues are partly offset by 10 lost successes. Secondary Foresight comparisons are +2.34 pp [−3.12, +9.38] versus the native critic and +2.73 pp [−3.91, +10.94] versus FIERCE-inspired. These secondary comparisons are not adjusted for multiplicity.

## What the bank and scores reveal

Candidate success counts differ on **13/32** fresh sources. All candidates succeed on all eight futures in 14 sources, and all fail in five. Thus the intervention is consequential in a subset; neither universal action equivalence nor universal lateness explains the whole result. The opposite-half selector rescues 27 nominal failures and loses two nominal successes, with four improved sources, none worsened and 28 tied. Same-bank hindsight reaches 82.81%, but uses the same outcomes for selection and evaluation and is explicitly optimistic.

Conditional concordance measures whether a higher-ranked candidate has a higher observed success count within a source. It excludes equal-outcome pairs and gives exact score ties half credit. Only 13 sources are informative for the union-bank learned-score metric: 1,101 unequal-outcome pairs and 3,795 tied pairs, nested within those sources.

| Ranking signal | Conditional concordance | 95% interval across informative sources |
|---|---:|---:|
| Native DIVL critic | 58.49% | [47.71, 68.88]% |
| Foresight reconstruction | 52.72% | [41.54, 64.30]% |
| FIERCE-inspired adaptation | 40.50% | [29.55, 50.12]% |

One future half orders the other at 76.11% and 79.52% concordance (13 and 12 informative sources, respectively). This contrasts with the weaker learned rankings, while still relying on noisy privileged outcomes. Concordance and selected-action success are different summaries; neither is a calibrated failure probability.

## Refinement-family interaction: secondary diagnostics

Both restricted banks contain nominal, zero-edit replan and their eight refinements. These were specified controls, but family comparisons remain secondary and multiplicity is not adjusted.

| Bank | Uniform expected | Native critic | Foresight | FIERCE-inspired | Opposite-half labels | Same-bank hindsight |
|---|---:|---:|---:|---:|---:|---:|
| Both families | 68.58% | 68.36% | 70.70% | 67.97% | 78.91% | 82.81% |
| Endpoint only | 68.87% | 65.23% | 66.41% | 67.19% | 78.52% | 82.03% |
| Path bend only | 68.40% | 73.83% | 70.70% | 67.97% | 71.88% | 75.39% |

The native critic on path bends reaches **73.83%**, a secondary +4.69 pp [0.39, 11.33] versus nominal, with 15 rescues and three losses. Its union-bank result is 68.36%, and its endpoint-only result is 65.23%. This is a useful family/selector interaction to investigate, not a justification for selecting a post-hoc winner or changing the original primary claim.

There are nine rejected nonzero constructions across four fresh sources, all retained as nominal fallbacks. The 32 banks contain 535 distinct source/chunk pairs (28 sources have 17 unique chunks, two have 16, one has 15 and one has 12). Foresight and FIERCE select a physically nonnominal chunk in all 32 sources; the native critic does so in 30. The results therefore do not arise simply because every selector chose nominal. Model-based construction checks passed or caused the fixed fallback; recorded actual motion in the task environment is descriptive and was not used to remove candidates.

## Development cohort and interpretation

All 8 development sources yield 100% success for nominal and the three union-bank learned selectors; uniform expected is 95.49%. Two sources have unequal candidate success counts. This small development cohort is near ceiling and does not establish general effectiveness. Its records remain separate from the fresh cohort, and no settings were changed after observing it.

For the ML-plus-optimization agenda, the constructive component has now produced executable local alternatives with measurable outcome differences. The next bottleneck is how information from a detector or critic should guide selection across those alternatives. This pilot does not separate imagined-future error, an unsuitable scoring target, poor within-family ranking, or scores that are difficult to compare across families. A focused next analysis can use these frozen banks to distinguish within-family errors from across-family selection errors, before changing the scorer or expanding search. No follow-up experiment was launched.

The claims remain conditional on one task, frozen models, step-60 intervention, these small refinement families, and only 32 fresh source states. No task-transfer, full action-space optimization, global optimality, or calibrated-risk claim follows.

## Verification and preserved artifacts

- All original IDs, source/model/archive hashes, causal locks, exact executable commands, reconstruction, replay/order checks, continuation traces and original physical criteria passed the full independent audit.
- The original GPU job failed because the NumPy reference assumed erf GELU for the CUDA fused Transformer FFN. The correction models its actual tanh GELU; the standalone FIERCE adapter remains erf. No producer source, model, recorded score/choice/outcome or tolerance changed. Head tolerances remain atol 5e-5 / rtol 2e-5. The original failure is preserved.
- CPU audit 7601711 completed successfully in 532 seconds; the earlier CPU attempt's missing snapshot dependency is also preserved. No new simulation or extra GPU experiment was run. Cumulative GPU allocation is 10,671 seconds of the original 28,800-second budget.
- All 2,180 downloaded run/Slurm files matched remote hashes; fractional timestamps were preserved. All 2,174 raw-run files additionally match the passed audit inventory. A separate local recomputation passed 198 statistical checks across both cohorts and all three banks, including exact choices, bootstrap intervals, denominators, rescues/losses and source change counts.

[Results JSON](results.json) · [Per-source scores, choices and outcomes](raw_predictions.json) · [Verification receipt](verification.json) · [Comparison figure](comparison.png) · [Audit repair diagnosis](terminal-audit-diagnosis-20261206.json) · [Current continuation](continuation.json).

Full raw data: `runs/policy-refinement-2026-12-06-download-7595720/run`. Full audit: `runs/policy-refinement-2026-12-06-verified-audit-7601711/independent-audit.json`. These large records remain outside Git; their hashes and remote locations are in the verification receipt.
