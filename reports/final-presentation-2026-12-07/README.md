# Final presentation

[Download the current PowerPoint](output/DML-final-presentation-v3-2026-12-07.pptx) · [Speaker notes](SPEAKER_NOTES-v3.md)

**From failure prediction to action selection** is a 12-minute talk with 10 main slides and two optional slides for questions. The opening uses the 1,024-episode state-only detector to explain how predicting failure across episodes differs from ranking action chunks within a single state. The talk then compares scorer performance across lateral pulses and held-out bends, measures the opportunity available in policy proposals, and tests a scorer trained to predict improvement over the original policy.

The four result figures identify the actions, coordinate representations and training targets used in the experiments. The six-of-eight rollout example on slide 7 illustrates the two training labels. Presenter notes give the estimates and uncertainty for the actual experiments. All 12 slides were re-imported, rendered and reviewed. [Authoring source](source-v3/build.mjs) · [Plotted data](figures-v3/chart-data.json) · [Verification](delivery-verification-v3.json)

## Previous version

[Download the revised PowerPoint](output/DML-final-presentation-v2-2026-12-07.pptx). This version contains **10 main slides timed for 12 minutes, followed by 2 optional discussion slides**. Stop after slide 10 for the main talk. The optional slides contain the complete 64-state method comparison and the equal-budget adaptive-search result.

The deck asks whether failure prediction can help refine a learned policy. It keeps four pieces of evidence: the teammate’s positive result on familiar motions and its transfer limit, the proposal-bank diagnosis, the fresh relative-improvement test, and the candidate-size analysis on that same fresh cohort. The final test did not establish an improvement, and that result remains in the main talk.

The revised wording is written for speaking. Experimental details, source links, uncertainty and questions are in the native speaker notes and the [readable notes copy](SPEAKER_NOTES-v2.md). Counts and point estimates remain visible; confidence intervals stay in the notes. The [slide plan](SLIDE_PLAN-v2.md) records the final selection and pacing. No scientific values or statistical estimates changed.

The presentation uses a plain white background, simple diagrams and shorter chart labels. Sources no longer repeat in footers. Necessary labels such as “Foresight reconstruction,” “FIERCE-inspired” and the outcome-informed diagnostic qualification remain visible. The four prepared result plots are embedded; slide text, diagrams and both optional tables are editable.

All 12 slides were re-imported from the delivered PPTX, rendered and visually reviewed. Package and layout checks pass with no findings or warnings. All native notes match the authored content, all four embedded plot images match their source files, and displayed table values were checked. The figures passed 101 source/arithmetic checks. The [delivery receipt](delivery-verification-v2.json) records the file hash and verification scope. Native Microsoft PowerPoint rendering was not tested.

## Sources and authoring

The [revised figures](figures-v2/chart-data.json) use the existing committed evidence. Their [builder](figures-v2/build_figures.py) and [value checks](figures-v2/value-check.json) preserve the data provenance. To regenerate, copy the builder into a new output directory and run it with Python, NumPy and Matplotlib, setting `DML_SOURCE_ROOT` to the repository root. The figure builder writes beside itself.

The PowerPoint [builder](source-v2/build.mjs) uses `@oai/artifact-tool` and the installed Codex presentation helpers; [content.json](source-v2/content.json) holds the notes, timings and sources. Set `PRESENTATION_SKILL_ROOT` to the installed presentation skill directory and make the Node package available before running the builder. Optional `DML_SOURCE_ROOT`, `DML_BUILD_DIR` and `DML_FIGURE_DIR` override the repository, ignored output and figure paths. The default build directory is `runs/final-presentation-v2-rebuild`; a rebuild creates a candidate and previews there. Delivery additionally requires package/layout/import checks and review of the final imported slides.

Design guidance was reviewed from [Anthropic’s PowerPoint skill](https://github.com/anthropics/skills/blob/main/skills/pptx/SKILL.md) and [Harvard Catalyst’s scientific-slide guidance](https://catalyst.harvard.edu/writing-communication-center/visualize-science/slides/). No external code or plugin was installed. The local PowerPoint workflow was retained.

The teammate’s latest 128-episode H3 replication is included. The [teammate update check](teammate-update-check.json) records the remote revisions and matching scientific records. The evidence snapshot is `fbfa1d60f33f60fc74cd366d70365b5919ea9622`; this revision makes no new claims of independent certification of external raw execution.

## Original draft

The [first PowerPoint](output/DML-final-presentation-2026-12-07.pptx) remains available unchanged as the original draft, with 11 main slides and 7 backups. Its [notes](SPEAKER_NOTES.md), [outline](OUTLINE.md), [original figure pack](figures/chart-data.json) and [delivery receipt](delivery-verification.json) are preserved for reference. Use version 3 linked at the top for the presentation.
