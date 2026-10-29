# Why the constructive critic did not improve — investigation, 29 October 2026

The clearest measured problem is poor generalization, not insufficient optimization. The learned ensembles perfectly order informative pairs in their training set but do not carry that ability to the fresh test set. This does **not** establish that action-conditioned critics cannot help. It establishes that the present small-data, single-outcome, fixed-final-checkpoint recipe did not help.

The next experiment should first establish that candidate advantages are reproducible across future policy randomness, then learn those advantages with more independent states and development-selected stopping. The project should remain centered on the proposal's evaluation question; a new critic is a secondary experiment.

This is a post-hoc diagnosis of an already reported test. Fifteen small new fits used development data only. Their checkpoints were not evaluated on the old test, and no original checkpoint, gate, dataset, or result was changed. The next experiment below is a recommendation, not an executed run.

## What the evidence says

The completed run used 256 training source states × three candidates = 768 outcome labels. Only 121 training states had differing outcomes among candidates, supplying 242 discordant unordered pairs but just 121 independent state contexts. Each ensemble member had 12,353 trainable parameters. Two thousand updates with 16 source states per batch correspond to about 125 passes over the source-state count, not to inadequate training.

The original frozen checkpoints give:

| Objective | Training pair accuracy | Validation pair accuracy | Fresh-test pair accuracy | Test natural-failure AUROC |
|---|---:|---:|---:|---:|
| BCE only | 100.0% | 67.7% | 46.2% | 0.655 |
| BCE + pairwise | 100.0% | 54.8% | 49.0% | 0.637 |

Pair accuracy uses only states with both successful and failed candidates: 121 training, 31 validation, and 52 test states. The two discordant pairs within a three-candidate mixed state are dependent; they are not two independent experiments.

The gated pairwise critic succeeded on 79/128 test episodes, exactly the nominal policy's 79/128. It replaced the nominal action in 57 episodes, rescuing eight failures and losing eight nominal successes. Its paired success difference was 0.0 percentage points, with a 95% episode-bootstrap interval of −6.25 to +6.25 points. The gate was active; excessive abstention alone cannot explain the null result. The ungated pairwise critic also failed to improve, at 78/128.

The diffusion-loss comparator reached 86/128, but its +5.47-point difference from nominal also had an interval spanning zero, [−2.34, +13.28]. We should not describe either a reliable learned-critic benefit or an established diffusion-loss benefit from this cohort.

See the [original verified results](../constructive-critic-2026-10-28/RESULTS.md) for every comparison and interval.

## Development learning curves: memorization is visible

I repeated the original training recipe on the Mac, with the same training/validation arrays, normalization rule, seeds, state minibatch schedule, optimizer, and objectives. These are recipe replications, not claims of numerically identical Linux/macOS optimization trajectories. The curves below average three individual model initializations; the table above describes the original frozen ensembles.

| Update | Pairwise training pair accuracy | Pairwise validation pair accuracy |
|---|---:|---:|
| 25 | 68.9% | 64.0% |
| 100 | 75.5% | 57.5% |
| 400 | 96.7% | 53.2% |
| 2,000 | 100.0% | 53.8% |

The original protocol deliberately used the final update rather than choosing a checkpoint from validation. This avoided selecting a model on the test set, but it was not a good small-data training recipe: continued fitting drove training separation upward while validation ranking deteriorated. Validation contains only 31 informative source states, so the early 64% is a development observation, not a demonstrated improvement or a newly selected deployable model.

![Learning curves and frozen-model generalization](learning-and-generalization.png)

Additional development checks:

- A smaller 16/16 model with tenfold weight decay still reached about 99.4% training pair accuracy and 55.4% validation pair accuracy at the final update. This combined capacity/regularization probe did not clearly solve generalization; it does not isolate which change matters.
- An action-only model also overfit. Removing state inputs is not a demonstrated repair.
- A state-only model attained approximately 0.65 validation failure AUROC at 100 updates but necessarily tied all actions within a state. This illustrates the distinction between recognizing risky situations and choosing among actions; it is not a confirmatory test of the proposal's H1.
- Confidence was poor. The original pairwise ensemble's training BCE was 0.045, versus 5.462 on validation and 1.957 on test. Its test Brier score was 0.347, worse than the 0.25 produced by a constant probability of one half. Raw logit differences plus ensemble disagreement should not be interpreted as calibrated improvement probabilities.

Three extreme validation states contributed heavily to validation BCE. Excluding them descriptively reduced BCE from 5.462 to 1.906, but validation pair accuracy remained only 56.7%. On test, only one state had any input coordinate beyond five training standard deviations; excluding it left pair accuracy at 48.0%. A few unusual inputs therefore do not explain away the generalization failure.

## What remains unresolved

### Are the labels reliable measurements of action quality?

Each candidate currently has **one realized continuation outcome**. We restore the simulator and the random-number state, execute the candidate chunk, and resume the stochastic diffusion policy. This is reproducible and gives a well-defined paired intervention under that random seed. It does not measure how the candidate ranks across other future random draws.

The intervention starts at control step 40, executes eight steps (0.4 seconds), and can be followed by another 17.6 seconds of policy execution. Terminal success can depend on much later policy samples and contacts. The model sees two adjacent observations and the proposed chunk, not the future random draws or the full physical state.

Consequently, the 107/128 hindsight success figure is an oracle over **observed outcomes**, not a verified attainable success rate for a pre-action critic. For illustration, three actions with the same true 60% success probability would have 93.6% hindsight success if their realized outcomes were independent: 1 − (1 − 0.6)^3. Our common random numbers couple outcomes, so that numerical example is not an estimate for this dataset. It explains why an oracle gap alone cannot prove stable action advantages.

Repeated continuations were already called for in the proposal's experimental controls. They have not yet been run for this cohort. We cannot currently quantify the portion of the ranking failure caused by future stochasticity, missing observable information, or small true differences between otherwise reasonable policy samples.

### Is there a bookkeeping or loss-sign bug?

The existing completed-run audit verified the frozen input/model/gate chain, all 128 test episodes, source feature/label reconstruction, exact nominal replays, reversed candidate-order checks, reproduced decisions, and all reported statistics. The pairwise loss correctly penalizes a failed action outranking a successful one. This diagnosis found no identical feature vectors with conflicting outcomes within a candidate bank.

These checks make an obvious label-order, score-direction, or incomplete-cohort explanation less likely. They do not establish that the representation or supervision target is adequate, nor do they constitute proof that every implementation detail is faultless.

## What the proposal actually commits us to

The proposal's core question is: **Do detectors that rank best under natural-rollout failure metrics also make the best action-level decisions?**

1. **H1, primary:** train a small family of action-conditioned detectors on natural rollout data; compare failure metrics against action discrimination and decision utility on separate matched-state interventions. Select detectors by each validation criterion, then measure their utility difference on fresh test episodes.
2. **H2, secondary:** compare natural-only data, one intervention at many independent states, and multiple branches at fewer matched states. Hold predictor architecture and optimization fixed, and report label counts, unique states, and simulator transitions separately.
3. **H3:** test whether any improvement transfers to an intervention family absent from training.

The latest constructive experiment primarily compared BCE against BCE plus a ranking term **on the same branch dataset**. That is an objective/prototype comparison, not the proposal's matched data-regime comparison. It also did not implement H3. Earlier small comparisons did not establish a positive H2 effect, and the first baseline study selected the same detector under both validation criteria, giving zero measured detector-selection regret.

Thus we have a working, audited pipeline and an unsuccessful naive critic baseline. We do not yet have the proposal's main positive empirical result. A null result should remain in the study rather than being replaced by a model tuned on the already inspected test.

This positioning is also consistent with the related literature. FIERCE already describes repeated same-state branch estimates and action-ranking supervision, while acknowledging that its reported failure-discrimination and RL metrics do not establish alternative-action ranking. We cannot claim the basic ranking-loss idea as new. [FIERCE, Sections III-C and V](https://arxiv.org/html/2609.18651v1)

AD-WM already investigates disagreement between factual prediction quality, action ranking, and planning utility in world models. A defensible contribution here would be the **failure-detector-specific evaluation, validation-based detector-selection regret, and controlled branch-data allocation study**, with appropriate empirical breadth. Simply reporting that predictive accuracy can disagree with control utility would overlap substantially with that work. [AD-WM, Sections III-E and IV-D](https://arxiv.org/html/2609.30264v2)

## Does a stronger or RL-trained policy undermine the problem?

It undermines an overly broad motivation such as “imitation policies are suboptimal, therefore another score will improve them.” Imitation is one training choice. For example, DPPO fine-tunes diffusion policies with reinforcement learning and reports improved recovery and task performance. [DPPO](https://diffusion-ppo.github.io/)

Our target is instead Q under a specified continuation policy: the probability of success after executing a candidate chunk and then resuming that policy. The frozen continuation may have been trained by imitation, RL, or another method.

If the policy were truly optimal for the same information, task distribution, objective, horizon, and decision constraints, another selector with those same resources could not systematically improve its expected return. A hindsight oracle with access to realized future outcomes is not subject to that same information constraint and can still appear better.

No practical RL algorithm automatically guarantees that optimality, but that is not a reason to evade the stronger-policy comparison. We should test whether the metric relationship and any benefit persist for a stronger checkpoint, ideally including an RL-fine-tuned policy if feasible. If the effect appears only with a degraded imitation policy, the paper must state that narrower scope.

## Recommended next experiment

### 1. Establish the signal before scaling training

Use 32–64 new development source states, three fixed natural policy candidates, and eight continuation seeds per state. Restore the same full state for every branch; within a repetition, use common future randomness across candidates; across repetitions, use independent future randomness. Preserve the same policy and terminal deadline.

Predeclare a small comparison of the present intervention window with a contact-relevant window. Do not choose test states because an action happened to win once. Keep all source episodes grouped in one split.

Measure:

- per-action success estimates and paired advantage over nominal;
- how often a single-rollout ordering reverses on other continuation seeds;
- variation across future randomness versus differences between candidates;
- action-selection utility when candidates are chosen using one subset of continuation seeds and evaluated using a different subset, avoiding a purely in-sample hindsight maximum.

Eight repetitions are a screening budget, not a precise estimate of every state's Q value. If ordering remains too uncertain, allocate additional repeats on a predefined development subset.

If advantages are small or unstable at the present decision point, change the source window/candidate construction before collecting thousands more identical labels. If advantages are reproducible but unlearnable from the current observations, compare longer history or contact-relevant features on development data. A privileged full-state predictor can be an explicitly labeled diagnostic, not a fair deployment comparator.

### 2. Run a larger, disciplined learning experiment

Target approximately 1,024–2,048 independent training episodes, at least 256 validation episodes, and 512–1,000 entirely new test episodes, with the exact repetition allocation chosen from stage 1's noise/cost measurements. This is a proposed range, not a frozen sample size.

Use the same modest predictor and three training seeds initially. Select stopping and regularization from grouped development validation. Keep the final test completely untouched until the method is frozen. More optimization steps or a larger network are not the first remedy for the observed failure.

For **H1**, predeclare a legitimate action-conditioned detector family and compare detector selection by natural failure AUROC against selection by intervention utility. Keep state-only and distance-only controls visibly separate; do not manufacture a ranking gap by filling the selection panel with methods incapable of considering actions.

For **H2**, compare the three data regimes with the same BCE predictor and training protocol. Then separately test whether a pairwise objective helps on the same branch data. This separates the value of data allocation from the value of the loss function.

For the **constructive method**, the next candidate is a critic trained on repeated, paired estimates of **success-probability improvement over nominal**, including near-zero advantages, rather than converting one successful/failed rollout into an unquestioned preference. Use a shared action-conditioned model whose nominal-subtracted output is zero at the nominal action; choose its replacement gate using development data. Compare directly against the current BCE and pairwise recipes on identical data. This is a principled Q/advantage-estimation variant, not an algorithmic novelty claim or a guaranteed improvement.

Retain nominal, uniform random, diffusion-loss, matched BCE, ungated/gated variants, and an appropriately qualified hindsight reference. Report rescues and lost successes, not just replacement frequency. Use held-out continuation seeds for empirical-oracle selection/evaluation where possible.

### 3. Spend resources on evidence and scope

The completed application ran for approximately 53 minutes, of which fitting all six tiny critics took about 10 seconds. Most time went into rollout collection, checks, and scoring. Fast training is expected for these models; it does not mean they were insufficiently optimized.

The useful scale increase is **independent states, continuation repeats, and evaluation power**. With the observed discordance rate, increasing from 128 to 512 or 1,000 episodes would approximately reduce a paired-success interval's half-width from six points to three or two points; these are planning approximations, not promises for the next cohort.

Aim for 64–96 CPU workers, distributed across jobs/nodes when scheduling permits, rather than requiring a large single-node allocation. Keep every candidate/continuation group and its replay check on the same worker, record runtime/host provenance, and prevent split–host confounding. Recheck current scheduler limits and measure rollout throughput before fixing the full allocation. A GPU is useful if we choose policy fine-tuning or a materially larger encoder; it is unnecessary for the current small critic fits.

A short read-only scheduling probe during this investigation timed out; no new cluster experiment was submitted. The resource recommendation is therefore not a claim that those cores are available now.

After the larger Can result, add a stronger policy and then Square or a held-out action family. These scope checks matter more to a quality paper than making the same Can training loop run for eight hours.

## Reproducibility

- [Frozen diagnostic plan and input hashes](diagnostic-plan.json)
- [All diagnostic measurements and learning curves](diagnostics.json)
- [Standalone scientific figure, SVG](learning-and-generalization.svg)
- [Diagnostic script](../../scripts/diagnose_constructive_critic.py)
- [Plot script](../../scripts/plot_critic_diagnosis.py)
- [Original run verification](../constructive-critic-2026-10-28/verification.json)

The diagnostic script refuses to overwrite an output directory and verifies its recorded input hashes after fitting. The initial diagnostic output is preserved locally in the ignored runs directory; the dated report contains the final reproducible run. No new test outcomes were collected and no new scientific result is claimed from development tuning.

