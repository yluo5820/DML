# Local Diffusion Policy pilot and baseline verification

October 16, 2026. Development evidence only; no held-out research claim.

The frozen Can Diffusion Policy and eight-step branching pipeline work locally.
The completed pilot contains **50 states, 200 branch outcomes, and 24
source episodes**. **24/50 states have mixed outcomes**,
compared with zero in the earlier BC-RNN pilot. That earlier pilot also used a
different policy and action representation, so this is not an isolated causal
comparison of chunk length.

## Measured outcomes

| Candidate | Successful branches |
| --- | --- |
| gripper flip | 31/50 |
| nominal | 50/50 |
| policy sample | 50/50 |
| translation x positive | 44/50 |

These are success counts over saved states with one shared continuation seed
per state, not estimated success probabilities for individual actions. The
source episodes succeeded 24/24 times.
The independent natural cohort (seeds 1000–1099)
completed **99/100 successes and 1/100 failures**.
Its sources are disjoint from the branch bank; both cohorts remain development
material and must not become final test data.

The verified diffusion-loss score selects a successful candidate on
**100.0%** of states; nominal selection achieves
**100.0%**, uniform random selection **87.5%**,
and hindsight best **100.0%**. Its informative-pair
accuracy is **88.9%**. Episode-clustered intervals
and control scores are in [the score summary](diffusion_loss_pilot.json).
These are exploratory comparisons, with no tuned thresholds and no
natural-rollout detector AUROC study yet.

There are **0 states where nominal fails and another candidate succeeds**.
This bank establishes action-dependent outcomes and can test avoiding harmful
alternatives. It does not establish an improvement over the nominal policy.
The next data-design step is to obtain more natural failure sources and verify
useful recovery alternatives on development data before freezing a research test.

## Policy and intervention contract

- Official Can PH low-dimensional transformer checkpoint, EMA weights, 100 DDPM
  denoising steps, unchanged checkpoint normalizers. Source and asset checksums
  are in [the asset manifest](../../configs/diffusion_assets.json).
- Two most recent control-step observations (23 dimensions each). A ten-slot
  absolute-pose prediction executes slots `[1:9]`: eight steps, or 0.4 seconds at
  20 Hz. The remaining episode deadline is always 400 steps minus source time.
- Native MuJoCo 2.3.7 / robosuite 1.4.1. Dataset environment metadata is preserved
  with the official runner's `control_delta=false` override. Six-dimensional
  rotations convert to axis-angle; absolute poses are not clipped as delta inputs.
- Candidates: nominal, an independent policy sample, positive 3 cm x translation,
  and gripper sign reversal. Controlled changes affect only the executed slots;
  their unexecuted prefix/tail stay fixed. Policy samples can also differ there.
  Distances use the checkpoint-normalized ten-dimensional representation.
- Snapshots include integration/controller state, observations and their history,
  the pending full prediction, and RNG state. Candidate sampling leaves factual
  and continuation randomness unchanged.

## Verification

All **50 nominal replay checks passed with maximum error 0.0**.
The first **3 states** also passed all four alternatives in reversed order.
There were 0 rejected states. An independent uninterrupted
rollout exactly matched the branched collector's factual trajectory. Serialized
snapshot restoration after a fresh reset also matched exactly; two-frame history
and execution-slice alignment passed. See [backend checks](backend_validation.json).
The old BC-RNN path still matches all 13 original smoke trajectory files exactly:
[regression evidence](bcrnn_regression.json). All **26 unit tests** passed.
Completed-run resume preserved all 398 branch-collection files and all 202
natural-cohort files byte for byte: [branch resume](resume_validation.json) and
[natural resume](natural_resume_validation.json).

| Baseline | Verification completed | Still needed |
| --- | --- | --- |
| Diff-DAgger diffusion loss | Actual Can inputs; numerical agreement with released loss, maximum error 7.5e-09; candidate-order invariance and unchanged RNG/weights | Calibration and natural-rollout evaluation; full DAgger is outside scope |
| Sentinel STAC / MMD | Actual sampled Can predictions; overlap and kernel match released functions within 3.2e-14 | Cumulative alarms and calibration; this checkpoint leaves only one overlapping future slot |
| FAIL-Detect RND | Released network and score wrapper; finite forward/backward steps, frozen target unchanged, exact wrapper match | Full fitting/calibration; 46D low-dimensional features and eight executed steps are adaptations |
| FAIL-Detect logpZO | Released network, training loss and score wrapper execute; exact wrapper match | Full fitting/calibration on low-dimensional features |

The RND temporal U-Net accepts eight- and sixteen-step inputs but rejects this
checkpoint's full ten-step prediction. No padding-based reproduction is claimed.
The logpZO implementation returns a squared transformed-observation norm, a
novelty proxy rather than an exact log density. RND/logpZO checks used two
optimization steps on two demonstration windows; **they are not trained detectors**.
Full details: [numerical score checks](baseline_verification.json) and
[FAIL-Detect interface checks](fail_detect_interface_verification.json).

## Cost and reproducibility

The branch run used 2,574 natural, 16,190
branch, and 3,291 validation transitions, taking
957.9 seconds of recorded episode time. The separate natural
cohort used 10,793 transitions and 554.2 seconds.
Both ran locally on CPU with one Torch thread per process; **zero H200 hours**.
Episode times exclude startup and overlap in wall-clock time because the two
collectors ran concurrently. No interrupted collection attempts were accepted.

Diffusion-loss scoring uses 100 Gaussian draws, one at each training timestep,
shared across candidates. The complete bank took 12.52 seconds
to score (cached per state). STAC's numerical MMD itself is cheap, but sampling
its action distributions costs time; the verification report records both.

Use the commands in [the repository README](../../README.md#run-diffusion-policy-locally).
Raw snapshots, predictions and traces remain under ignored `runs/`; public
weights and datasets remain under ignored `artifacts/`. Versioned reports retain
summaries, provenance, checksums and verification results. The original proposal
and its separate Git repository are unchanged.
