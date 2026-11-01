# Continuous correction with the frozen geometry score

Status: **completed and independently verified.** ICE job 6760425 ran **16:28:09–16:50:23 Eastern, November 1**, finishing in **22 minutes 14 seconds**, within the two-hour limit. All 64 sources were included. The primary CEM-minus-Grid-5 gain was **+2.34 pp [95% interval −1.17, +6.64]**; CEM minus equal-budget uniform coverage was **+0.20 pp [−1.95, +2.15]**. Neither establishes an adaptive-search advantage. Fixed revision: `9213c36b745b1ff516897526803fa6ec40a7774e`.

Read the [verified interpretation and complete diagnostic tables](INTERPRETATION.md), [original results](RESULTS.md), [comparison figure](comparison.png), and [independent audit receipt](independent-verification.json). Launch history and completion status are preserved in `launch.json` and `continuation.json`. No follow-up experiment was launched.

The previous fresh geometry evaluation established a useful five-point selector in this particular Can setting. This exploratory pilot asks whether the **same score** can guide optimization between those points. It separately measures improvement in the score and improvement in actual robot execution. No model is trained or selected here.

## Fixed experiment

Panda Can, grip-friction scale 0.07, the same diffusion-policy checkpoint, decision at step 40, and terminal deadline 400. Change one eight-command chunk, then continue the same policy. The only free variable is a scalar z in [-1,1], producing a world-x correction of `0.01*z*sin(pi*j/9)^2` meters for commands j=1,…,8. All other command components remain unchanged. The original nominal history remains fixed during score queries.

Use all three frozen object-centered update-100 members. Their original bundle manifest is `2bda16343348deca3e5be3b156541ef73a49f410231a2a8653062a3316151049`. Maximize mean success logit; add no gate, penalty, supervision, checkpoint selection or member selection.

| Arm | Choice rule | Score slots per eligible source |
|---|---|---:|
| Nominal | Original policy chunk | 1 |
| Grid-5 | Highest score among 0, −1, −0.5, +0.5, +1 | 5 |
| Uniform-37 | Highest score on an evenly spaced 37-point grid | 37 |
| CEM-37 | Original five anchors plus four adaptive rounds of eight proposals | 37 |

CEM starts with a truncated normal on [-1,1], mean 0 and standard deviation 0.5. Rank each population together with the saved incumbent; retain the top two distinct encoded actions. Move mean and standard deviation halfway toward their empirical values, with a minimum standard deviation of 0.05. Inverse-CDF sampling has a fixed source-specific seed. Exact score ties retain earlier slots. Keep the best incumbent across rounds. Duplicate proposals count against the slot budget. Uniform-37 evaluates the original anchors first, then its remaining 32 points, preserving the same tie order.

This is a bounded scalar CEM variant, not a reproduction of the full [iCEM planner](https://arxiv.org/abs/2008.06389). Both search arms use only learned scores; simulator feedback never enters their optimization.

## Allocation and endpoints

- **64 fresh sources:** 30000–30063. All are retained in the allocated denominator.
- **Eight paired futures:** streams 100–107 for each distinct final selected executable chunk. Bit-identical commands share outcomes across methods; every method/source record remains present.
- Engineering preflight: 29990–29991, excluded from estimates. Reversed-order checks: 30000 and 30032.
- At most 2,048 main continuations, plus preflight and order checks. The hard attempt ceiling is 2,312, including limited repair attempts. Never silently shrink the cohort.
- Freeze all four choices and search traces before any branch outcomes. A subsequent 1,001-point sweep is a score-only diagnostic and never changes a choice.
- **Primary:** CEM-37 minus Grid-5 source-average terminal success. Paired 95% source-cluster percentile interval, 10,000 draws, seed 2026110102.
- Secondary: CEM-37 minus Uniform-37 and nominal; all four success rates, rescues/lost successes, improved/worsened/tied sources, changed actions, boundary choices, member disagreement, predicted versus measured gains, score-query costs, and approximate dense-sweep gaps.

The statistical unit is 64 sources, with eight nested futures—not 512 independent trials. Secondary intervals are unadjusted. Only final chosen actions are simulated; intermediate optimization rounds do not establish a success-versus-search-budget curve.

## Existing-input inspection

All 32 existing development inputs (28200–28231) were inspected without loading continuation outcomes. The continuous scorer preserves every old-five choice; maximum old-five logit discrepancy is 1.43e-6. Correction bounds, exact zero identity, unchanged command components and query-order consistency passed.

| Diagnostic over 32 development sources | Uniform-37 | CEM-37 |
|---|---:|---:|
| Changed encoded action versus Grid-5 | 13 | 14 |
| Mean predicted logit gain | 0.00415 | 0.00390 |
| Mean approximate dense-sweep gap | 0.000138 | 0.000385 |
| Boundary choices | 18 | 18 |

Grid-5 chose a boundary on 22/32 sources. Uniform coverage is slightly stronger in this score-only check. These small predicted gains do **not** establish improved execution or an adaptive-search advantage. The pre-agreed zero-change stopping condition was not triggered, and no search parameters were changed.

Independent reconstruction verified all **34,592** development search/sweep queries, their correction hashes, geometry encoding and NumPy head predictions. Maximum independent logit error was 2.34e-6. All CEM random draws, updates, tie rules and budgets were also checked. Receipts: `stage-a.json`, `independent-stage-a.json`.

The local simulator preflight used four engineering continuations on 29990: exact replay passed with zero maximum error; identical policy RNG seeds reproduce draws, distinct seeds change draws. This is excluded from the scientific cohort. ICE repeats both preflight sources with the final fixed source revision. Seven focused tests plus 47 existing collector/action/statistics regression tests passed. See logs and `local-engineering.json` for exact receipts.

## Resources, integrity and interpretation

ICE priority: 32 CPUs, 64 GiB, no GPU, two-hour wall limit. Provisional duration is 45–90 minutes after allocation, plus queue time. A prespecified first-source benchmark must conservatively fit all remaining sources plus a 30-minute reserve; otherwise preserve outputs and report the resource issue. Use a temporary compute-node environment and persistent home output with at least 1 GiB initial headroom. Do not delete previous runs.

Run code and models are frozen before collection. Preserve source snapshots, every observation/action sequence, all outcomes, pre-action locks, optimizer queries and random draws. Full simulator-state traces are retained on preflight/order-check sources, with state-trace digests elsewhere. The post-download auditor checks all IDs, artifacts, exact replay/order checks, frozen identities, every independent score reconstruction and source-cluster interval. Small cross-platform numerical tolerances concern independent reconstruction only; recorded commands and replay traces remain exact.

An advantage over Grid-5 shows utility of this search extension in this restricted family. An advantage over Uniform-37 is additionally needed to attribute benefit to adaptive search rather than finer coverage. Higher scores with worse execution suggest score misranking under optimization. Wide intervals remain inconclusive. This pilot does not establish task transfer, full action-chunk optimization, or a global optimum.
