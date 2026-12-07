# Final presentation plan

The [slide-by-slide outline](OUTLINE.md) targets **11 minutes 45 seconds**, with a ten-minute cut and optional material for fifteen minutes. It includes suggested slide text, speaking cues, the claim supported by each result, limitations, source links and backup answers.

The story is: **learned evaluation can help within a restricted motion family, but useful action refinement depends on both the available alternatives and reliable comparisons among them.** The final fresh relative-scoring experiment did not establish an improvement; it stays in the main talk.

Three simplified figures are ready to insert in slides:

| Figure | Main use | Export |
|---|---|---|
| Can motion-family transfer | Positive case and replicated transfer limit | [PNG](figures/h3-motion-transfer.png) · [SVG](figures/h3-motion-transfer.svg) |
| Square-Narrow actor bank | Separate observed opportunity from selector performance | [PNG](figures/actor-bank-diagnostic.png) · [SVG](figures/actor-bank-diagnostic.svg) |
| Fresh relative scorer | Independent test of the proposed remedy | [PNG](figures/fresh64-relative-comparison.png) · [SVG](figures/fresh64-relative-comparison.svg) |

Use the existing [fresh64 candidate-size curve](../candidate-set-size-fresh64-2026-12-07/candidate-size-curve.png) as a secondary result on the same cohort. Visible figures show point estimates and sample counts without confidence intervals. The [figure notes](figures/speaker-notes.md), [exact chart data](figures/chart-data.json) and underlying reports retain uncertainty. Different tasks and cohorts are never pooled.

Your teammate's latest 128-episode H3 replication is included. The [update check](teammate-update-check.json) records the remote revisions and matching scientific records on the older unmerged branches. The main evidence snapshot is `fbfa1d60f33f60fc74cd366d70365b5919ea9622`.

The figure builder passed 187 source/arithmetic checks. All copied artifact hashes and source hashes were checked, and all three PNGs were visually inspected. This is a presentation preparation check, not a new execution audit. Original study verification scopes and failures remain preserved in their source reports. No simulation, fitting or new uncertainty estimation was performed. These are an outline and reusable figures, not a newly authored slide deck.

To regenerate the figures, copy `figures/build_figures.py` to a new output directory and run it with Python 3.12, NumPy 2.2.6 and Matplotlib 3.10.9, passing `--source-root /path/to/DML`. It writes beside itself, forces one BLAS/OpenMP thread, and verifies its source files against the recorded commit. The [generation receipt](figures/verification.json) describes the original ignored-directory build; the update check records publication of those bytes into this report.
