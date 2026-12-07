# Can H3 transfer to a held-out translation profile

See the separate [128-episode replication](../h3-held-out-bend-replication-2026-12-07/README.md)
for the primary held-out versus seen contrast on the larger fresh cohort.

Compare the frozen absolute-coordinate and object-centered selectors from
the November 1 Can study at step 40. The seen bank contains the original
world-x pulses. The held-out bank uses an S-shaped world-x command that first
moves one way, then the other, with zero change at the first and last executed
commands. Both banks contain nominal and four signed perturbations at matched
command RMS. Rotation, gripper, policy, friction and deadline are held fixed.
The simulated gripper need not return exactly to the nominal trajectory.
This tests transfer across translation profiles on Can.

The excluded engineering episodes are 70790–70791. The scientific cohort is
70800–70863. Each decision site has nine unique candidates and two paired
continuation streams, with the nominal continuations shared between banks.
Each run resumes the same frozen Diffusion Policy after eight commands.
Early task successes contribute equal success to every selector. Both
ensembles score and choose each bank before terminal rollouts are collected.

The primary estimate is held-out object-centered minus absolute terminal
success, with a 95% paired bootstrap interval that resamples episode seeds.
Average the two futures within a source. Use the same bootstrap draws for
the seen-bank estimate and the difference in advantage across profiles.
Report native and uniform results and the number of sources with an
empirically better candidate. These estimates condition on the frozen fits
and candidate banks.

The two engineering episodes reproduced candidate-order-independent command
execution and showed excursions in both directions. The measured residual
end-effector offset at the final command ranged from 0.4 to 1.5 mm.
Scientific runs audit two reversed-order candidate continuations on the
first eligible source in every shard and verify saved trajectory hashes.

## Verified results

All 64 fresh seeds were eligible. The local CPU run completed all 1,152
main continuations and passed eight reversed-order checks across four
shards. A separate calculation reproduced the selector choices, success
rates and paired intervals from saved scores and terminal outcomes.

| Action bank | Native | Uniform expected | Absolute | Object centered | Centered − absolute (95% paired interval) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seen lateral pulses | 60.2% | 55.5% | 53.1% | 59.4% | +6.25 pp [0.00, +13.28] |
| Held-out S-bends | 60.2% | 56.6% | 52.3% | 50.8% | −1.56 pp [−7.03, +3.13] |

The primary held-out result showed no clear object-centered advantage.
The estimated change in that advantage from seen to held-out was −7.81 pp
[−17.19, +0.78], which also includes zero. The held-out bank had 14
sources with a candidate that exceeded nominal on the two sampled
continuations, compared with 21 for the seen bank. These are descriptive
counts on finite samples of future outcomes. They suggest less observed
opportunity in the held-out bank and leave the cause of the smaller
selection gain unresolved.

The run used the original geometry backend configuration after a startup
failure. A separate timestamp-audit fix then reused the already-completed
and hash-verified trajectories under the same scientific protocol.

[Episode-level results](results.json) include the selector choices and
paired outcomes. [Independent verification](verification.json) records
the audit and the paired source counts.

## Reproduction

Run `scripts/run_h3_held_out_bend.py` with `--output`, `--geometry-bundle`,
`--assets`, and `--policy-source`. Use the
[original frozen geometry bundle](../geometry-fresh-2026-11-01/INPUTS_HANDOFF.txt)
and the verified Can policy checkpoint with its pinned upstream checkout.
Per-shard progress is saved as `shard-*/progress.json`. A successful run writes
`results.json`. The [independent verifier](verify_results.py) takes the
completed run directory as its only argument. Keep raw trajectories and
model weights outside Git.
