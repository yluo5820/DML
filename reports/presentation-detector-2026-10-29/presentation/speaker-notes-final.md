## 1. Failure prediction for robot decisions

Suggested opening: We study whether a failure detector that predicts ordinary rollout outcomes can also choose a better action. The policy and task are fixed in this initial study. The contribution is evaluation and supervision, not training another large robot policy. These are initial results on one simulated task. Sources: project_proposal_final.tex; reports/presentation-detector-2026-10-29/RESULTS.md and verification.json.

## 2. The proposal: detection and action utility

The primary hypothesis concerns detector rankings across observational and interventional evaluation. H2 tests paired branch supervision only after establishing the evaluation gap. H3 tests transfer to an intervention family absent from training. The natural cohort measures observational performance; the separate fresh branching cohort now measures action utility. These initial results do not establish a general detector rank reversal. Sources: project_proposal_final.tex; reports/presentation-detector-2026-10-29/RESULTS.md and verification.json.

## 3. A working same-state intervention demo

These are actual MuJoCo renders from an earlier Can pilot, seed 4004. We restore the same simulator/controller/policy snapshot at step 40, execute one alternative eight-step chunk, and then resume the same frozen policy. Here nominal fails at the 400-step deadline while policy_sample_2 succeeds at step 122. The earlier diffusion-loss score selected that alternative. This example was deliberately chosen after seeing its outcome. It demonstrates the protocol and is not a new success-rate estimate. Rendering replays the original recorded actions and preserves terminal outcomes. Source: demo/receipt.json and runs/can-friction-test/episodes/episode-04004/episode.json.

## 4. Seven detector comparisons

Four supervised models share 1,024 hard-condition episodes and three training seeds. State MLP uses two recent observations and time. Action MLP adds the eight proposed actions. Temporal GRU uses causal histories. Predictive GRU has the exact matched GRU architecture, initialization and selection rule, plus a 0.1-weight next-state SmoothL1 objective. The GRUs both receive predicted future features; only auxiliary supervision differs. Future observations are never inference inputs. RND and logpZO use released FAIL-Detect networks with the existing 600-update local weights, trained on 59 successful nominal-friction rollouts and selected on 20 successes. Diffusion loss averages 100 denoising draws. These are component adaptations, not full reproductions of FAIL-Detect’s monitoring system, Diff-DAgger’s interactive loop, Foresight or FIERCE. Sources: README.md reading guide; https://arxiv.org/abs/2503.08558; https://arxiv.org/abs/2410.14868; https://arxiv.org/abs/2606.23085.

## 5. Data splits and model selection

All planned episodes completed. We use Can/PickPlace with Panda in MuJoCo/robosuite, an official low-dimensional Diffusion Policy transformer, 8 executed actions per chunk at 20 Hz and a 400-step horizon. The grip-friction multiplier is 0.07. The four supervised methods share the same train/selection/calibration cohorts. Each method averages logits from training seeds 11, 22 and 33. Early stopping selects minimum selection-set milestone BCE, never test outcomes. All checkpoints were frozen before test collection. Primary evaluation is at step 40. Calibration thresholds separately target 10% false alarms at each milestone, not anytime monitoring. Sources: project_proposal_final.tex; reports/presentation-detector-2026-10-29/RESULTS.md and verification.json.

## 6. Early prediction: modest supervised signal

At 2 seconds all 256 test episodes are eligible: 97 eventual failures and 159 successes. Positive label means eventual failure, and higher scores mean more risk. AUROC 0.5 is chance ranking. Intervals use 2,000 paired episode bootstrap draws and condition on these fixed trained ensembles. Supervised point estimates are around 0.62–0.64, while these particular novelty-score adaptations are near 0.50–0.52. Their training datasets, conditions and access to failure labels differ, so this is not an architecture-only comparison or a general claim against the source papers. Do not rank tiny differences among supervised models as established benefits. Sources: project_proposal_final.tex; reports/presentation-detector-2026-10-29/RESULTS.md and verification.json.

## 7. Predictive supervision: no established gain

This is the predeclared primary comparison. Predictive GRU AUROC is 0.6378137 and temporal GRU is 0.6322376, a difference of 0.005576, or +0.56 AUROC percentage points. The paired 95% episode-bootstrap interval spans −1.45 to +2.46 points. Therefore this experiment does not establish an improvement, and also does not prove equivalence. Both models have the same architecture, training data, initializations, optimizer and selection rule. The predictive head learns observation change after eight actions. Larger predictive machinery or another supervision target remains a hypothesis, not a result. Sources: project_proposal_final.tex; reports/presentation-detector-2026-10-29/RESULTS.md and verification.json.

## 8. Later failure detection is much easier

These are secondary analyses at predeclared times, not a replacement primary endpoint. At 4 seconds all 256 episodes remain eligible, and the state-only MLP already reaches AUROC 0.9569. At 6 seconds, 144 episodes have already succeeded, leaving 112 active episodes: later metrics condition on this subset and must not be read as full-cohort estimates. The pattern is consistent with detecting stalled progress or failed grasps as the rollout develops, but we have not yet measured which physical mechanism explains the scores. High late AUROC does not show that a score can select a better action. All seven numerical series are available in results.json. Sources: project_proposal_final.tex; reports/presentation-detector-2026-10-29/RESULTS.md and verification.json.

## 9. Frozen scores can support useful action choices

Exploratory follow-up, frozen before collecting seeds 25000–25255. All 256 source states and 768 candidate outcomes completed. The predictive GRU selected 161 successes versus 146 nominal: +5.86 percentage points, paired 95% interval +0.39 to +11.33. It rescued 32 failures and lost 17 nominal successes. Temporal GRU selected 160 successes; predictive-minus-temporal is +0.39 points, interval −1.56 to +2.34, so auxiliary prediction still has no established benefit. Uniform random expected success is 55.99%, realized hindsight 78.13%. There are 116 mixed-outcome banks. One continuation per candidate is a realized outcome, not true success probability. All seven ungated/gated methods and independent audit are in reports/presentation-action-utility-2026-10-29/RESULTS.md.

## 10. References and scope

Diffusion Policy: https://arxiv.org/abs/2303.04137. Diff-DAgger: https://arxiv.org/abs/2410.14868 and https://github.com/sean1295/DiffDAgger. FAIL-Detect: https://arxiv.org/abs/2503.08558 and https://github.com/CXU-TRI/FAIL-Detect. Foresight: https://arxiv.org/abs/2606.23085. FIERCE: https://arxiv.org/html/2609.18651v1 and https://github.com/ar-mine/FIERCE. The last repository contained only a placeholder README when checked for this project. Our predictive GRU is a small low-dimensional auxiliary-supervision prototype, not a Foresight or FIERCE reproduction. FIERCE uses an evaluator to improve policy training; our experiments evaluate failure prediction and frozen-score action selection. Original proposal: Beyond Rollout Failure Detection: Interventional Evaluation of Action Sensitivity in Robot Manipulation.
