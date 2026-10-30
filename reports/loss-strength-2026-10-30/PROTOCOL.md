# Matched loss-strength development pilot

Question: does increasing the action-difference objective improve target fit with the current representation? This follows the training-only gradient diagnosis on October 30. It is exploratory development, not a new held-out success-rate experiment.

Frozen factors: existing 128 training and 32 selection sources; same five corrections and eight futures; all three original temporal parents (11,22,33); original architecture and buffers; AdamW learning rate 1e-4, weight decay 1e-3, 16 source states per batch, norm clipping at 5, maximum 50 epochs, patience 8, minimum selection action-difference MSE including epoch zero. Every arm shares identical minibatch-order prefixes. Parent inference is checked against local reference logits before fitting.

Four prespecified arms: BCE only; BCE + difference MSE with weight 1; BCE + difference MSE with weight 32; difference MSE only as a target-fitting diagnostic. The single new joint-loss weight 32 is motivated by training-gradient scale, not by test outcomes. No coefficient sweep, alternate restart or undisclosed variant is allowed. Pure difference training is not expected to preserve absolute risk calibration and is not a deployable recommendation.

Primary development contrast: weight32 minus weight1 in ensemble selection action-difference MSE, lower better. Also report training fit, all individual members, selected epochs, response magnitude, choice distribution and descriptive selection utility. These selection outcomes are development evidence, not a final performance claim. Do not load the earlier test data. No new simulator collection, CEM, gates, feature change or member selection.

Use an isolated cluster run with one CPU, 8 GiB, no GPU and a 45-minute limit. A disposable compute-node environment avoids persistent storage pressure. Inputs include only compact train/selection arrays and the three parent checkpoints, with hashes. Estimated fitting time is under ten minutes after setup; allow up to thirty minutes for setup. Queue delay is separate and unknown. Preserve completed fits under their exact input/script identity. If cluster setup or queue prevents this small check from progressing, a local run uses the identical frozen inputs and code and is reported as a resource fallback.

Any positive development finding must be followed by a separately frozen protocol with fresh held-out states. A null result motivates inspecting representation or optimization further, not adding more variants to this round.
