# Final presentation

[Download the final PowerPoint](output/DML-final-presentation-2026-12-07.pptx). The deck has **11 core slides timed for 11:45 and 7 backup slides**. Each slide includes speaker notes with speaking cues, uncertainty, qualifications and source links. A [readable notes copy](SPEAKER_NOTES.md) is also available.

The four prepared figures are embedded in the file; headings, explanations, diagrams and tables are editable. Visible figures use point estimates and counts without confidence intervals, as requested. Backups cover the old pilot, baseline definitions, timing/data controls, adaptive search, complete fresh64 results, audit scope and future directions. Stop after slide 11 for the core talk.

All 18 slides were re-imported from the final PPTX, rendered and visually reviewed. Package, geometry, font and notes checks passed; all four embedded images match the prepared source PNG bytes. The [delivery receipt](delivery-verification.json) records the file hash and scope. This is not a test in the native Microsoft PowerPoint application.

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

The figure builder passed 187 source/arithmetic checks. All copied artifact hashes and source hashes were checked, and all three PNGs were visually inspected. This is a presentation preparation check, not a new execution audit. Original study verification scopes and failures remain preserved in their source reports. No simulation, fitting or new uncertainty estimation was performed. The PowerPoint below uses these prepared figures and retains the original claim boundaries.

To regenerate the figures, copy `figures/build_figures.py` to a new output directory and run it with Python 3.12, NumPy 2.2.6 and Matplotlib 3.10.9, passing `--source-root /path/to/DML`. It writes beside itself, forces one BLAS/OpenMP thread, and verifies its source files against the recorded commit. The [generation receipt](figures/verification.json) describes the original ignored-directory build; the update check records publication of those bytes into this report.

## Authoring source

The [builder](source/build.mjs) uses `@oai/artifact-tool` with the Codex presentation skill helpers; [content.json](source/content.json) holds notes, timings and sources. Machine-specific paths were replaced with environment variables for publication. With that Node package available to the script, set `PRESENTATION_SKILL_ROOT` to the installed presentation skill directory and run `node source/build.mjs`. Optional `DML_SOURCE_ROOT` and `DML_BUILD_DIR` override the repo and ignored output paths. The default build directory is `runs/final-presentation-rebuild`; a rebuild produces a candidate and slide previews there. The delivered file additionally passed the skill's package/layout/import finalization and a visual review of the final imported bytes.
