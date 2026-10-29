# Training/data diagnosis from existing artifacts

No model was fitted, selected or changed; no simulation was run. Existing test scores are retrospective diagnostics, not a new held-out result.

## Training receipts

| Initialization | Selected / stopped epoch | Selected train / selection BCE | Last train / selection BCE |
|---|---|---|---|
| 11 | 22 / 34 | 0.2744 / 0.2987 | 0.2368 / 0.3357 |
| 22 | 23 / 35 | 0.2753 / 0.3099 | 0.2040 / 0.3662 |
| 33 | 20 / 32 | 0.3005 / 0.3082 | 0.2626 / 0.3254 |

All stopped after 12 stale selection epochs, before the 100-epoch limit. All three improved training loss further after the selected checkpoint while selection loss worsened. This supports late overfitting, with early stopping mitigating it; it does not support simply extending training. The selected train/selection gaps are much smaller than the final gaps.

## Natural failure prediction at step 40

| Cohort | Failures / total | Seed11 AUROC / BCE | Seed22 AUROC / BCE | Seed33 AUROC / BCE | Ensemble AUROC / BCE |
|---|---|---|---|---|---|
| train | 433 / 1024 | 0.7816 / 0.5600 | 0.7839 / 0.5859 | 0.7418 / 0.6352 | 0.7892 / 0.5822 |
| selection | 58 / 128 | 0.7276 / 0.6234 | 0.6916 / 0.6550 | 0.6966 / 0.6604 | 0.7227 / 0.6352 |
| test | 97 / 256 | 0.6246 / 0.6576 | 0.6341 / 0.6479 | 0.6098 / 0.6710 | 0.6322 / 0.6487 |

Checkpoint selection averages BCE across steps 40, 80 and 120; it does not minimize step-40 BCE alone. On the already-used test cohort, ensemble AUROC is 0.6322 at step 40, 0.9363 at step 80, 0.9876 at step 120. Overall receipt BCE therefore should not be read as early-decision performance. No intermediate checkpoints were retained to test whether another stopping point would improve action ranking.

Within-episode averaging gives each eligible episode total weight one, distributed across its available checkpoints. In training, 532 episodes have two checkpoints and 492 have three. At step 40 the effective failure fraction after that weighting is 0.3357 versus an unweighted fraction of 0.4229. This is the declared objective, not a discovered normalization bug, and does not by itself explain the action-gradient sign.

## Same-time observational associations in training

| Step | Mean action-x / failure correlation | Action-x / current eef-x correlation | Median action-slot-x correlation |
|---|---:|---:|---:|
| 40 | 0.0313 | 0.9953 | 0.9980 |
| 80 | -0.5031 | 0.9009 | 0.9799 |
| 120 | -0.2870 | 0.9816 | 0.9781 |

At step 40, successful episodes have mean action-x 0.10011m and failures 0.10456m. The median absolute action-x difference between ten nearest observation neighbors is 0.02421m, versus 0.07151m across arbitrary episode pairs. The chosen full correction shifts the chunk's mean x by −0.005625m.

These associations are observational and potentially confounded by object position, robot position and progress. Correlated action channels and action/observation coupling mean different learned feature decompositions can fit natural outcomes without agreeing on a fixed-history action derivative. These diagnostics do not identify that as the unique cause, establish conditional support, or estimate effects of a modified action.

## Relative-command support diagnostic

The training standard deviation of mean commanded x minus current end-effector x at step 40 is 0.007044m. Its 5th/50th/95th percentiles are -0.014265, -0.004560, 0.006673m. This removes the dominant global-position variation, but still does not condition on full history or object geometry.

| Pilot source | Nominal relative command (m) / training percentile | Selected relative command (m) / training percentile |
|---|---|---|
| 27110 | -0.000833 / 74.6% | -0.006458 / 36.5% |
| 27111 | -0.000951 / 73.7% | -0.006576 / 35.6% |
| 27112 | -0.003352 / 58.8% | -0.008977 / 21.9% |
| 27113 | -0.000657 / 75.2% | -0.006282 / 37.9% |
| 27114 | -0.004376 / 52.1% | -0.010001 / 17.0% |
| 27115 | -0.008269 / 26.1% | -0.013894 / 5.5% |
| 27116 | -0.007817 / 27.8% | -0.013442 / 6.9% |
| 27117 | -0.006760 / 35.0% | -0.012385 / 10.1% |

These percentiles describe relative-command marginals only; being within their range does not establish conditional support, and a low percentile is not a failure prediction.

## Objective mismatch and limitations

- The actual label is terminal failure on a natural rollout. Only one proposed chunk is observed at each realized history; there is no paired alternative-action training target.
- The classification objective weights each eligible episode equally, averaging its available milestone losses. Later completed successes no longer appear at later decision checkpoints; their exclusions are part of the protocol.
- For action_gru the auxiliary prediction weight is zero. Its future-named head still receives classification gradients through the recurrent input, so it is a latent feature path rather than a validated future-observation predictor.
- Natural prediction generalization and intervention ranking are different measurements. Similar natural prediction scores across initializations do not constrain their off-policy directional derivatives.
- The receipts reveal late overfitting, but do not prove that undertraining, model capacity, optimizer failure, or sample count explains the intervention issue. No saved intermediate weight states were available for intervention-derivative comparisons over epochs.
- No member, threshold, normalization variant or training change was chosen from this diagnostic. All raw hashes and numerical details are in training.json.
