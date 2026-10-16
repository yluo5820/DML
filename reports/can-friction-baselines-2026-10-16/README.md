# Harder Can: trained baselines and a held-out comparison

October 16, 2026. A preliminary local experiment with one frozen Diffusion Policy checkpoint. This is an explicit low-dimensional adaptation of released methods, not a reproduction of their published performance.

**Outcome:** 32 independent held-out episodes produced 192 candidate rollouts, 28 mixed-outcome banks, and 9 cases where nominal failed but an alternative succeeded. The unchanged policy succeeded in 19/32 natural episodes.

**First comparison:** the original action succeeds in 19/32 episodes, versus 18/32 for diffusion-loss selection and 14/32, 14/32, 15/32 for the three RND fits. Diffusion loss rescues 3 nominal failures but loses 4 nominal successes. RND rescues 2–4 failures but loses 7–9 successes. Every paired 95% interval for improvement over nominal includes zero.

RND has higher early failure-AUROC point estimates (0.636–0.717) than diffusion loss (0.518), while diffusion loss has higher action-selection success than every RND fit. This descriptive ranking reversal is an early signal for the proposed research question. It needs independent detector-selection validation, larger test cohorts and stronger training-budget checks before supporting a general conclusion.

![Baseline comparison](baseline_comparison.png)

## What changed

Can and gripper contact surfaces use **0.07× their original sliding friction**. The finger-pad coefficient changes from 2.0 to 0.14; the Can coefficient changes from 0.95 to 0.0665. Other friction components, masses, controller settings, observations, policy weights and the 400-step deadline stay fixed. This is a synthetic grip-friction stress condition; it is not calibrated to a particular physical material.

The six candidates are the nominal eight-step chunk, two independent policy samples, positive and negative 3 cm x translations, and a gripper-command sign flip. Controlled edits change only the executed slots; full policy samples can also change the two unexecuted slots. All branches resume the same frozen policy with the same remaining horizon and continuation randomness.

## Development selection and frozen splits

Each friction level used the same twelve development seeds (2000–2011). These data selected the setting and never entered the held-out comparison.

| Sliding-friction multiplier | Successes | Failures |
| --- | ---: | ---: |
| 0.15 | 12/12 | 0/12 |
| 0.08 | 10/12 | 2/12 |
| 0.07 | 9/12 | 3/12 |
| 0.05 | 2/12 | 10/12 |

The 0.08 condition additionally yielded one recoverable nominal-failure state in a 12-state, six-episode branching pilot. At 0.07, a diagnostic probe of known failed development seed 2002 confirmed that a fresh policy sample rescued the nominal failure at step 40. That targeted probe establishes existence, not recovery frequency. The protocol was committed as `05f4c1d` before the held-out results arrived; see [the frozen protocol](frozen_protocol.json).

| Role | Episode seeds | Use |
| --- | --- | --- |
| Training | 1000–1059 | 59 successful original-friction rollouts; failed seed 1003 excluded after splitting |
| Model selection | 1060–1079 | 20 successful original-friction rollouts; validation loss only |
| Calibration | 3000–3029 | Successful hard-condition episodes only for alarm thresholds |
| Held-out evaluation | 4000–4031 | All 32 episodes; one source each at step 40 |

RND and logpZO each use the released FAIL-Detect U-Net architecture, 600 Adam updates at learning rate 0.0001, batches of eight and three initialization seeds (11, 22, 33). Sampling first chooses a successful training episode uniformly, and then one of its query windows. Each fit sees 4,800 windows with replacement from 800 stored windows. Checkpoint selection uses the lowest successful-episode validation objective among the prespecified checkpoints. The 46D observation history and eight executed 10D action slots use the frozen policy normalizers. No failure or branch labels train these detectors.

Sources are pinned: [FAIL-Detect](https://github.com/CXU-TRI/FAIL-Detect/tree/b758e55f7c0c988188f2e4876ffc03ae8a3c30ed), [Diff-DAgger](https://github.com/sean1295/DiffDAgger/tree/c66bc66acc1067988cdde9c9e945a1393116468e), [Sentinel](https://github.com/agiachris/sentinel/tree/6dc89ca4cb30f75ce834811c2d1b31f7ffadf7b5), and [Diffusion Policy](https://github.com/real-stanford/diffusion_policy/tree/5ba07ac6661db573af695b419a7947ecb704690f). The preceding [interface-verification report](../diffusion-pilot-2026-10-16/README.md) records the numerical checks against upstream code.

![Validation curves](training_curves.png)

## Early failure monitoring

All scores use the same pre-action query at step 40 (2.0 seconds), predicting the eventual natural-rollout failure. The held-out cohort contains 13 failures and 19 successes; failure prevalence is 40.6%. The calibration cohort contains 19 successes and 11 failures. Alarm thresholds use only successful calibration scores, a conservative upper order statistic at target false-alarm rate 10%, and strict greater-than comparison. Intervals resample whole episodes. There is no duration-dependent maximum, sequential alarm or detection-latency claim.

| Score | Failure AUROC [95% interval] | Failure AP | False alarms / successful episodes | Detected / failed episodes |
| --- | ---: | ---: | ---: | ---: |
| RND_11 | 0.717 [0.522, 0.878] | 0.653 | 2/19 | 3/13 |
| RND_22 | 0.636 [0.427, 0.827] | 0.553 | 3/19 | 2/13 |
| RND_33 | 0.680 [0.476, 0.867] | 0.588 | 2/19 | 3/13 |
| logpZO_11 | 0.534 [0.309, 0.749] | 0.564 | 3/19 | 3/13 |
| logpZO_22 | 0.437 [0.208, 0.675] | 0.505 | 1/19 | 3/13 |
| logpZO_33 | 0.713 [0.521, 0.882] | 0.597 | 1/19 | 1/13 |
| diffusion_loss | 0.518 [0.278, 0.749] | 0.579 | 0/19 | 3/13 |
| STAC_MMD | 0.680 [0.468, 0.870] | 0.528 | 3/19 | 2/13 |

STAC draws eight full predictions at each of steps 32 and 40 and applies the verified temporal MMD score to their single overlapping future xyz slot. logpZO uses observations only, with the released padding rule mapping 46 scalars to an 8×10 tensor; its released score is the squared norm of a one-step flow transformation, not an exact log density. Both are monitoring controls and cannot natively rank arbitrary alternatives at the same state.

## Same-state action selection

All states remain in the utility calculation, including all-success and all-failure banks. Higher reported success means the score selected a candidate whose realized continuation succeeded. The net change from nominal is decomposed into rescued failures and lost successes.

| Selector | Success | Change vs nominal [95% interval], percentage points | Rescued failures | Lost successes | Mixed-state pair accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| RND_11 | 43.8% | -15.6 [-37.500, 6.250] | 4 | 9 | 56.6% |
| RND_22 | 43.8% | -15.6 [-34.375, 3.125] | 2 | 7 | 47.1% |
| RND_33 | 46.9% | -12.5 [-34.375, 9.375] | 4 | 8 | 56.2% |
| diffusion_loss | 56.2% | -3.1 [-18.750, 12.500] | 3 | 4 | 56.8% |
| nominal | 59.4% | — | — | — | — |
| random | 39.6% | — | — | — | — |
| hindsight_best | 87.5% | — | — | — | — |

Supplementary descriptive check: success when always taking each fixed candidate ID. These rates expose differences in candidate quality; choosing the best fixed rule from this table would itself use test labels.

| Fixed candidate | Successes |
| --- | ---: |
| nominal | 19/32 (59.4%) |
| policy_sample | 19/32 (59.4%) |
| translation_x_positive | 4/32 (12.5%) |
| gripper_flip | 13/32 (40.6%) |
| policy_sample_2 | 17/32 (53.1%) |
| translation_x_negative | 4/32 (12.5%) |

Hindsight best uses observed branch labels and is an upper reference for this candidate bank, not a deployable oracle. Each candidate has one realized continuation. These are local intervention outcomes, not probabilities of success or repeated closed-loop selection results.

### Verified recovery examples

| State | Successful alternatives |
| --- | --- |
| episode-04002-step-0040 | policy_sample, policy_sample_2 |
| episode-04004-step-0040 | policy_sample, policy_sample_2 |
| episode-04008-step-0040 | policy_sample, gripper_flip |
| episode-04009-step-0040 | translation_x_negative |
| episode-04013-step-0040 | gripper_flip |
| episode-04019-step-0040 | gripper_flip |
| episode-04025-step-0040 | translation_x_positive, policy_sample_2 |
| episode-04027-step-0040 | gripper_flip, policy_sample_2 |
| episode-04031-step-0040 | policy_sample, gripper_flip, policy_sample_2 |

![Illustrative recovery from saved observations](recovery_example.png)


## Validation, runtime and limits

All accepted states must reproduce an uninterrupted nominal continuation. The first state of each test shard also repeats all six candidates in reverse order. Physics validation additionally confirms identical replay after a fresh reset, non-accumulating friction scaling, rejection of snapshots from a different friction setting, and equality of the branched and uninterrupted factual rollout. The software suite has 31 passing tests, including split-safe shard composition and calibration edge cases.

Test collection used 7,210 natural, 47,064 candidate and 11,051 validation transitions. The four collection shards ran concurrently; summed episode elapsed durations are neither end-to-end wall time nor measured CPU time. All work used local CPU; H200 use was zero.

An initial batch-16 training attempt was stopped after a CPU benchmark exposed a sharp runtime penalty. The retained batch-8 runs doubled the update count to preserve the planned 4,800 training-example presentations. The interrupted weights were excluded from every comparison. Model hashes, selected update counts and measured scoring times are in [comparison.json](comparison.json).

This experiment establishes a working, nontrivial comparison. It cannot establish a general detector-ranking mismatch: it has one task, one frozen policy, one synthetic shift, a small number of episodes, a modest training budget, and only one continuation per candidate. The next research stage needs separate detector-selection validation data, larger independent test cohorts, continuation repeats, and additional candidate families/tasks. The current test cohort must not be used to tune those choices.

## Reproduce

Run from the repository root after the existing robot and baseline dependencies and public assets are installed. Use fresh output paths, or resume an individual collector with its unchanged configuration. The combined cohort is an analysis view, not a resumable collector.

```bash
OMP_NUM_THREADS=1 .venv/bin/python scripts/collect_diffusion_natural.py --config configs/can_diffusion_pilot.json --episodes 100 --seed 1000 --output runs/can-diffusion-natural
OMP_NUM_THREADS=1 .venv/bin/python scripts/train_can_baselines.py
OMP_NUM_THREADS=1 .venv/bin/python scripts/collect_diffusion_natural.py --config configs/can_friction_calibration.json --episodes 30 --seed 3000 --output runs/can-friction-calibration
for shard in 0 1 2 3; do
  OMP_NUM_THREADS=1 .venv/bin/python -m dml_pilot collect --config configs/can_friction_test_${shard}.json --output runs/can-friction-test-${shard} &
done
wait
.venv/bin/python scripts/combine_can_shards.py --shards runs/can-friction-test-0 runs/can-friction-test-1 runs/can-friction-test-2 runs/can-friction-test-3 --output runs/can-friction-test
OMP_NUM_THREADS=1 .venv/bin/python scripts/evaluate_can_baselines.py
.venv/bin/python scripts/plot_can_comparison.py
.venv/bin/python scripts/write_can_report.py
```

Full model weights and trajectories remain under ignored `runs/`; compact results, the frozen protocol, audit records and plots are versioned. The source checkout remains CPU-validated. CUDA support and a cluster run are separate future work.
