# Baseline verification and the first research experiment

Updated October 16, 2026. This is the implementation plan following the local
Can pilot and the user's request to evaluate existing failure detectors first.
The initial source audit has now been followed by local execution. See the
[diffusion pilot report](diffusion-pilot-2026-10-16/README.md) for numerical checks
of diffusion loss and STAC and forward/backward checks of released RND/logpZO
networks. The [harder-Can comparison](can-friction-baselines-2026-10-16/README.md)
adds three-seed RND/logpZO fitting, successful-episode calibration and a small
frozen-protocol evaluation. **Published detector effectiveness has not been
reproduced**: low-dimensional inputs and the CPU training budget are explicit
adaptations. A larger detector-selection experiment remains future work.

## Research question

Among detectors that can score candidate actions, does choosing a detector by
natural-rollout failure detection also choose one that improves action selection?
Baseline verification comes first. Designing a new detector is optional and
should follow evidence from this comparison.

## Initial baseline set

| Score | Training/calibration needs | Natural-rollout monitoring | Candidate-action experiment |
| --- | --- | --- | --- |
| FAIL-Detect joint observation/action RND | Fit on successful data; separate successful calibration episodes | Yes | Yes: accepts observation and action sequence |
| Diff-DAgger expected diffusion loss | Frozen diffusion policy; calibration data | Yes | Yes: evaluate the same observation with each candidate sequence |
| Sentinel STAC | Samples of overlapping action chunks; successful calibration episodes | Yes | Context/control only: the native score evaluates distributions across replanning times |
| FAIL-Detect logpZO | Fit observation-density model on successful data; separate calibration | Yes | Observation-only control: identical inputs across candidates at a fixed state |

These are four scores from three published frameworks, not four independent
method families. Add a small supervised observation/action outcome predictor as
an explicitly project-defined reference. Report its access to failure labels;
do not attribute a supervision advantage to architecture. A matching
observation-only predictor tests whether any improvement comes from action
information. Nominal selection, uniform random selection, nominal-action
distance, and hindsight-best selection remain controls.

FIPER is a useful optional extension after this set works. Its combined
observation novelty and action-distribution entropy monitor is not a native
arbitrary-candidate scorer. SAFE requires a different policy feature interface
and is outside the first implementation scope.

## What the source audit establishes

- [FAIL-Detect's official repository](https://github.com/CXU-TRI/FAIL-Detect)
  provides Can configurations, score training and evaluation. Its
  [RND network](https://github.com/CXU-TRI/FAIL-Detect/blob/main/UQ_baselines/RND/net.py)
  uses conditional temporal U-Nets, and its
  [training script](https://github.com/CXU-TRI/FAIL-Detect/blob/main/UQ_baselines/RND/train.py)
  reshapes actions to length 16. A compact MLP on our 23-dimensional state and
  one-step action would be an adaptation, not this released implementation.
  The [logpZO training script](https://github.com/CXU-TRI/FAIL-Detect/blob/main/UQ_baselines/logpZO/train.py)
  fits observation data without action conditioning.
- [Diff-DAgger's official repository](https://github.com/sean1295/DiffDAgger)
  provides a ManiSkill-based implementation. The transferable component is the
  expected diffusion-loss score in
  [Equation 2 of the paper](https://arxiv.org/html/2410.14868v4).
  Porting that score to our frozen Can policy does not reproduce the full
  interactive DAgger training system or its published task results.
- [Sentinel's official repository](https://github.com/agiachris/sentinel)
  releases monitoring code, offline datasets and policy checkpoints. Its
  [STAC description](https://sites.google.com/stanford.edu/sentinel)
  requires overlapping sampled action sequences. One-step BC-RNN proposals do
  not supply this interface. A small offline reference subset is appropriate
  for an implementation check; its different tasks must not be mixed into our
  Can performance table.
- [FIPER's official repository](https://github.com/learnsyslab/fiper) provides
  a modular offline evaluation pipeline. Its
  [method description](https://tum-lsy.github.io/fiper_website/) combines
  observation-embedding RND with action-chunk entropy and temporal aggregation.

Released code is not evidence of a ready-to-use detector checkpoint for our
policy. The local fits are newly trained adaptations with pinned upstream
revisions, rather than downloaded detector checkpoints with established accuracy.

## Implementation sequence

1. **Verify the shared chunk-policy interface.** Keep the current BC-RNN adapter
   as the validated simulator reference. Add one compatible frozen Diffusion
   Policy checkpoint for Can, validating observation normalization, controller
   conventions, history, predicted horizon, executed horizon and continuation.
   Repeat nominal replay and reversed candidate-order checks. Do not assemble
   a supposed pending chunk from future closed-loop BC-RNN actions.
2. **Verify each detector implementation.** Use released code where compatible;
   otherwise label the port and compare its numerical score with upstream code
   on identical tensors and random draws. Check score direction, finite values,
   deterministic replay with saved RNG, unchanged policy state after scoring,
   and runtime. Separate a raw score implementation from its calibrated alarm
   procedure. A successful smoke test is not a performance reproduction.
3. **Run a development data pilot.** Start with 100 natural episodes and a
   separate 50-state, four-candidate bank. This is for failure prevalence,
   candidate design and runtime, not the final comparison. Keep all states,
   including banks where every candidate has the same outcome. Expand or revise
   the development setting if there are too few failures or mixed banks.
4. **Freeze the protocol, then compare detectors.** Collect episode-disjoint
   training, calibration, model-selection validation and final test sources.
   Fit detectors, freeze thresholds and configurations, score a common test
   set, and report both detection and action-selection results.

The first three steps run locally as far as practical. Cluster use follows a
measured need, with code synchronized through the repository. Cache features,
policy samples and branch outcomes to avoid paying for them for every detector.
Profile diffusion-loss Monte Carlo sample counts before choosing a budget;
record the resulting latency and score variability. No GPU-time estimate is
claimed until the actual checkpoint and scorers have been profiled.

## The paired comparison

**Monitoring experiment.** Run the frozen policy without detector interventions
so all methods see the same episodes and terminal labels. Evaluate discrimination
at common fixed observation prefixes, false alarms on successful episodes, and
failure detection by prespecified times. Report missed failures separately from
alarm timing. Maximum-over-episode AUROC can be supplementary, but is not an
early-warning metric. Thresholds use only calibration data; prefix length and
aggregation choices use only development/validation data. Report natural class
prevalence and ID/shifted results separately.

**Action experiment.** At the same saved pre-execution state, generate nominal,
an additional policy sample, and two controlled alternatives. Use one executed
chunk horizon and the same remaining episode deadline. Score candidates before
execution, restore the same state for each, execute its chunk and resume the
same frozen policy. Keep branch outcomes and privileged simulator state out of
detector inputs. Preserve a common continuation RNG across candidates; repeat
with additional seeds on a subset to assess outcome variability.

Document the relationship between the full predicted sequence scored by a
method and the shorter prefix actually executed. For controlled perturbations,
keep the unexecuted tail fixed; do not let irrelevant tail changes silently
drive the comparison. Policy-sampled full sequences are reported separately.

Compare the candidate-capable scores on selected-action success, improvement
over nominal and random selection, and pairwise ordering where outcomes differ.
Report the mixed-bank fraction and hindsight headroom over all sampled states.
State-only and distribution-only monitors are diagnostic controls, not defeated
action rankers when their native inputs necessarily tie. Compute uncertainty
by source episode; candidate branches are not independent examples.

**Model-selection test.** On validation data, choose a detector configuration
by natural-rollout discrimination and, separately, by action-selection utility.
Evaluate both choices on untouched test episodes. Count the extra branch-label
budget used by the second selector. Compare a modest set of configurations
within the candidate-capable methods as well as between methods; three or four
method points alone are weak evidence for a general rank-correlation claim.
Train small learned references with multiple seeds. Fit normalization only on
training data and keep each episode and all its descendants within one split.

## Development gates and interpretation

The existing [Can pilot](pilot-2026-10-16/README.md) passed replay validation but
had **zero mixed-outcome banks among 50 states**, with only one failed natural
episode among 22. It cannot distinguish detector effectiveness.

For the next development pilot, aim for at least 10 mixed banks among 50 states,
including at least five where nominal fails and an alternative succeeds. These
are practical debugging gates, not power calculations. If natural failures are
rare, expand the pilot or choose a predefined harder setting on development
data. Freeze that choice before final testing and preserve natural prevalence;
do not select test failures or test states to manufacture an effect.

Final sample sizes follow observed prevalence, episode-level uncertainty and
runtime. A provisional 200 test states with four candidates is a starting
budget, not a promise of adequate statistical power. The first deliverables are
a detector verification table, a detection/latency table, an action-selection
table, and a few paired qualitative examples. A mismatch between detection and
selection is a hypothesis; agreement or weak evidence are valid outcomes.
