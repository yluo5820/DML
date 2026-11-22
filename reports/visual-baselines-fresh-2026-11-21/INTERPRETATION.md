# Fresh frozen-model comparison: verified findings

The three implementations now run through a common candidate-selection test. On this fresh cohort, neither visual selector demonstrates a terminal-success advantage over native Mulligan. They frequently choose different actions, but most paired outcomes remain unchanged. This is evidence about the current frozen models and our one-decision ranking interface; it does not establish that the published methods are equivalent or that useful alternatives are absent.

## What was held fixed

All **128 fresh starting sources (67000–67127)** were evaluated on native Square-Narrow. At step 60, the frozen actor supplied 32 candidate prefixes, each six executable robot commands. Each selector committed to one candidate before continuation outcomes existed. After that prefix, the same native N32 controller resumed until first success or step 400. Each selected candidate was evaluated on four paired continuation streams. Identical selected commands were executed once and shared between the relevant arms.

Native Mulligan/DIVL min-Q is also the nominal controller. Foresight is our independently implemented visual reconstruction; FIERCE is an explicitly **FIERCE-inspired progress/risk adaptation**. Both visual models use our full-prefix minimum-risk ranking adapter, not a claimed reproduction of each paper's complete action-selection pipeline. The two controls select the first proposal or one fixed uniform-random proposal per source. The random control is not an expectation over all 32 candidates.

Every model and calibration artifact was frozen before this evaluation. No retraining, calibration changes, source filtering, replacement, extra trials or test tuning occurred. All 128 sources were eligible at the decision point; engineering sources 66990–66991 and the earlier 16-source local diagnostic remain separate.

## Results

Counts below are nested continuation outcomes: **four futures per source, 512 per arm**. The independent sampling unit is the **128 starting sources**.

| Selector | Successes | Success rate | Change vs native | Rescues / losses vs native |
|---|---:|---:|---:|---:|
| Native Mulligan / nominal | 416 / 512 | 81.25% | — | — |
| Foresight reconstruction | 409 / 512 | 79.88% | −1.37 pp | 5 / 12 |
| FIERCE-inspired adaptation | 412 / 512 | 80.47% | −0.78 pp | 8 / 12 |
| Fixed uniform-random proposal | 416 / 512 | 81.25% | 0.00 pp | 11 / 11 |
| First proposal | 411 / 512 | 80.27% | −0.98 pp | 7 / 12 |

The preregistered paired source-bootstrap intervals (10,000 draws) are **[−3.52, +0.59] pp** for Foresight minus native and **[−2.73, +1.17] pp** for FIERCE-inspired minus native. Random minus native is [−1.37, +1.37] pp, and first proposal minus native is [−3.32, +1.17] pp. These intervals quantify source-sampling uncertainty conditional on these frozen models; they do not include variation from retraining. We neither claim superiority nor establish equivalence.

| Selector vs native | Sources with different executable choice | Improved / worsened / tied source means |
|---|---:|---:|
| Foresight reconstruction | 106 / 128 | 3 / 6 / 119 |
| FIERCE-inspired adaptation | 117 / 128 | 4 / 5 / 119 |
| Fixed uniform-random proposal | 123 / 128 | 4 / 5 / 119 |
| First proposal | 126 / 128 | 4 / 6 / 118 |

All five selectors have identical four-future outcome vectors on **112/128 sources**. Across the other 16 sources, 36 nested futures differ for at least one selected arm. This shows where the tested choices affect outcomes, but only the selected candidates were executed: **we cannot estimate full-bank hindsight, full-bank uniform expectation or unobserved candidate headroom** from this run.

## What this says about the mechanism question

The common interface is now implemented and independently tested for the native critic and two visual constructions. The substantive finding is that providing candidate-dependent visual predictions and ranking their risk does not, by itself, yield a demonstrated execution benefit here. Different action choices are not sufficient evidence of useful action discrimination.

Two explanations remain compatible with these results: the learned visual scores may not distinguish consequential action differences reliably, and this particular intervention point/candidate set followed by the same strong continuation controller may offer little observable leverage for many sources. The selected-only evaluation cannot separate these explanations. The earlier full-bank Mulligan diagnostic probes recoverable headroom on a separate cohort; it should not be pooled with this comparison or treated as the missing full-bank outcomes for these 128 states.

Score resolution is a concrete concern. The median gap between the best two failure logits is **1.43e−5** for Foresight and **2.64e−6** for FIERCE-inspired. Under the predeclared numerical reproduction tolerance, 114/128 and 126/128 sources respectively have close choices. Independent float64 reconstruction changes the minimum's identity on **0** Foresight sources and **8** FIERCE-inspired sources. One adaptation source has an exact tie in the canonical float32 scores. We retained the frozen canonical float32 choices and earlier-slot tie rule; no outcomes were used to resolve these differences. These are sensitivity diagnostics, not additional evaluated selectors.

The visual models were fitted with 32 training sources, eight validation sources and 16 calibration sources (one calibration failure). Native Mulligan uses different information and a different training history. Accordingly, this comparison cannot isolate a causal advantage of one detection paradigm, assess probability calibration reliably, or substitute for full paper-scale reproduction. It also does not test repeated intervention, full policy improvement or task transfer.

For the mechanism program, the useful next question is to distinguish **insufficient candidate-outcome separation** from **insufficient decision leverage** before treating a new representation or ranking rule as an improvement. This report identifies that unresolved distinction; it launches no follow-up experiment.

## Verification and preservation

ICE job **7235351** completed November 22, 2026, **08:34:14–10:09:26 Eastern**, in 1h 35m 12s with exit 0. The frozen checkout was unchanged. The full logical output (10.80 GB) was downloaded with symlinks dereferenced; a checksum comparison against ICE found no missing or changed files.

Both node audits and independent local audits passed. Local checks cover all 128 IDs, pre-action locks, exact selected-command deduplication, all **2,288 selected continuations / 370,243 integration states**, exact recorded order/replay checks, source/model identities, causal input alignment, all visual predictions, both released critic members, and source-bootstrap results. All **5,888** native candidates across 56 preserved development and 128 fresh sources passed independent normalization/NumPy checks. All 489 input bundle file hashes and all three source archives match their frozen identities. The local result and per-source prediction records agree exactly with the node records.

The Mac NumPy audit emitted floating-point warnings from its BLAS matrix multiplication despite finite, tolerance-passing reconstructed outputs. A separate diagnostic used explicit float64 contractions on the two fixed order-check sources and every source with a float64 choice disagreement: **640 candidate/method scores** passed, maximum BLAS-versus-explicit difference **1.67e−15**, with identical independent minima. The original execution choices and numerical acceptance tolerances were unchanged.

- [All arm statistics and intervals](results.json)
- [Per-source choices, scores and outcomes](raw_predictions.json)
- [Independent local verification](verification.json), [exact execution contracts](execution-contract.json), [native candidate verification](native-bank-verification.json)
- [Frozen data/code provenance](provenance-verification.json), [numerical-warning investigation](numpy-warning-check.json), [secondary descriptive diagnostics](secondary-diagnostics.json)
- [Completion receipt](completion.json), [final scheduler record](submission-receipts/sacct-final.txt)

Full downloaded data: `runs/visual-baselines-fresh-2026-11-21-cluster/`. Separate local audit artifacts: `runs/visual-baselines-fresh-2026-11-21-local-audit/`. Original cluster outputs, submission receipts, earlier attempts and earlier findings remain preserved.
