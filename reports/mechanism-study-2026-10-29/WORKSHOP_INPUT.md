# Mechanism-study workshop input

## Authoritative user direction

The user approves beginning with a mechanism study and small pilots. The immediate request is to record the clarified perspective and undertake multiple rounds of dialogue to sharpen a gradual, consistent plan. There is no urgency to demonstrate a strong gain or publishable result from the first experiment. Do not launch experiments in this review. Do not optimize the plan for a positive finding.

The candidate objection concerns the absence of a coherent algorithm, not just diversity. Policy training provenance should not be assumed; separate failure prediction from intervention and actual policy improvement. Theory and literature should identify assumptions and avoid unguided trial-and-error. The existing proposal remains background; latest user clarifications take priority.

## Primary artifact

Read /Users/yluo/Downloads/Projects/DML/RESEARCH_PROGRESS.md. This is a draft living research record reflecting the latest user direction. Proposed choices are provisional.

## Background evidence

- Original proposal: /Users/yluo/Downloads/Projects/DML/paper/Proposal Template/project_proposal_final.tex
- Previous proposed plan: /Users/yluo/Downloads/Projects/DML/reports/next-week-cluster-plan-2026-10-29.md
- Completed natural experiment: /Users/yluo/Downloads/Projects/DML/reports/presentation-detector-2026-10-29/RESULTS.md
- Completed exploratory branching experiment: /Users/yluo/Downloads/Projects/DML/reports/presentation-action-utility-2026-10-29/RESULTS.md

The completed action experiment was Can with reduced friction, one intervention at step 40, three policy-generated candidates, and a fixed continuation policy. It has one realized continuation per candidate, not true action success probabilities. It does not validate continuous search. The current workflow supports replay but repeated independent continuations and a generic optimizer still require implementation. Treat a code-level fact as unverified unless the sources establish it; no code exploration is needed for this conceptual review.

Coordinator implementation check through CodeGraph this turn: DiffusionBackend declares an eight-step executable horizon. Its action conversion takes a finite 10-dimensional absolute policy representation (position, 6D rotation, gripper), converts rotation through a matrix, and returns position/axis-angle/gripper commands. Do not confuse it with the separate BC-RNN backend's delta-action interface. Snapshots include physical integration state, controller state, observations, policy state, episode time and Python/NumPy/Torch random states. Restoring RNG states verbatim is appropriate for exact replay; independent continuation repetitions will require an explicit tested randomness contract. No existing generic optimizer or independent-repeat implementation was verified by this check.

Additional coordinator check during Round 2: scripts/presentation_action_utility.py assembles model inputs from two 23-dimensional observations, the 8-by-10 executable policy slice, and normalized time, totaling 127 features; scripts/presentation_detector.py confirms this input dimension and frozen normalization. Recurrent models use the causal sequence of these features. A new position correction must modify the corresponding scored policy slice consistently with executed commands while retaining past causal inputs. This confirms the encoding dimensions, not an implemented or validated correction adapter.

## Literature anchors already checked in this conversation

- iCEM: https://proceedings.mlr.press/v155/pinneri21a.html — temporally structured sampling and memory for trajectory optimization.
- CEM plus gradients: https://proceedings.mlr.press/v120/bharadhwaj20a.html — compares/composes sampling and gradients in sequence optimization.
- BCQ: https://proceedings.mlr.press/v97/fujimoto19a.html — unsupported-action extrapolation in offline RL; related failure mode, not a guarantee for supervised terminal-risk estimation.
- Guided Action Flow v4: https://arxiv.org/html/2607.02092v4 — IQL action critic guiding a frozen flow sampler; not the same target/interface as a fixed-continuation success predictor.
- Residual Policy Learning: https://arxiv.org/abs/1812.06298 — learned corrections around existing controllers.
- FIERCE: https://arxiv.org/html/2609.18651v1 — progress/failure feedback for RL refinement; not proof of arbitrary alternative-action score validity.

Do not invent citations or claim an exhaustive literature review. New source-specific claims require reading the primary source. No fresh web search is required for reasoned critique of the provided formulation.

## Workshop settings

Apply research-progress-analyzer deep-polish workflow. Maximum five rounds; stop only on an affirmative Chair recommendation after round two or later. Sequential roles each round: motivation/narrative, mechanism/method, evidence/experiments, then Chair. Use isolated specialist turns. User direction overrides any default pressure to build a top-conference narrative: be strict about reasoning, evidence and feasibility, not about obtaining large performance gains. Chair style: research_lead. Preserve polished expert outputs, decisions and dissent; do not expose private reasoning traces. Do not spawn further agents.

A secretary first writes the canonical factual brief. Every subsequent role reads that brief, this input, and all previous numbered role outputs. Limit specialist outputs to roughly 400–650 words and Chairs to roughly 400–600 words; be concrete and avoid duplicating the whole plan. The final synthesis may be longer.

## Initial Chair focus

1. What precise causal target and action/continuation contract would make the mechanism scientifically interpretable?
2. What is the smallest meaningful pilot sequence, with decisions based on resolving uncertainties rather than winning a significance test?
3. Which assumptions or choices remain open, and how can the plan avoid turning iCEM, simulator search or paired supervision into an untested new dogma?
