# Details needed for faithful reconstruction

Prepared November 3, 2026. These are concrete requests for the authors or a future release; **no message or issue has been sent**.

This is a verification wish list, not a list of prerequisites to any execution. Foresight can be independently implemented and trained with declared assumptions and newly collected data. Its author artifacts mainly disambiguate temporal/training conventions and enable closer numerical comparison. FIERCE's missing evaluator architecture and restored-data recipe are more substantial; obtaining its trained evaluator plus configuration and preprocessing would avoid reconstructing an unverified general-pretraining pipeline.

## Foresight

1. The 500 π₀-FAST LIBERO rollout IDs/data, exact fine-tuned policy revision, three fold assignments and per-fold train/validation/calibration partitions used for Table 2. OpenVLA results would be a different target.
2. The RGB sampling timestamps, camera choice, initial-window padding, meaning of eight “non-overlapping” context frames, and whether individual frames are duplicated into tubelets as in upstream V-JEPA 2-AC.
3. The interface mapping a policy's proposed chunk into V-JEPA predictor action/state tokens, including action normalization, planned versus executed prefixes, predictor rollout indexing and which predicted latent becomes each detector query. How are state tokens handled in the stated image/action interface?
4. The early-detection loss weights mentioned in §4.3, reduction over variable-length episodes, detector activation/initialization, validation checkpoint rule and training seeds.
5. Functional-band time alignment, scale estimator and zero-scale rule, quantile convention/finite-sample treatment, and the data used to choose alpha. Please distinguish alpha selection from final test reporting.
6. An example input with encoded/predicted latents, detector outputs and calibration thresholds, ideally with a released trained checkpoint, for independent numerical verification.

## FIERCE

1. The exact Cosmos 3 Edge revision and feature interface: layer/pooling, RGB/history sampling, text prompt/token handling, proprioception and remaining-time encoding.
2. Action encoder, external predictor, progress head and causal risk-head architectures, causal masks, latent dimensions and prediction-history construction; LoRA target modules/rank and all optimization settings.
3. The restored RBM/source-episode manifest, timestamp/command alignment and validity masks; general training, target adaptation, calibration and VLABench held-out task split IDs. Branch-policy identities and the criterion for “clearly ordered” paired outcomes are needed too.
4. All loss coefficients and reward coefficients, training/refresh schedules, checkpoint selection and calibration parameters, plus the distinction between terminal failure and censored/intervened episodes.
5. A trained evaluator and archived inputs/outputs for the reported VLABench discrimination result. This is a smaller first validation target than retraining the entire system.
6. For a later simulation reproduction: exact LIBERO task mapping, 50 demonstration IDs, actor/critic/SAC/RLPD settings, evaluator versions used per update, final evaluation starts and seed 7 artifacts.

## Mulligan

Released code/data already support a public-record recount and native execution, both completed locally. If a new grid evaluation is scheduled, pin the recipe/stage/seed, released checkpoint and locked grid hash, retain all grid points, and use the same-device seeded execution protocol. The published default is unseeded, so exact equality of newly sampled policy outcomes is not expected. A one-checkpoint execution is not a five-training-seed reproduction.
