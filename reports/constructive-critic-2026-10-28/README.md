# Constructive action-critic experiment

**Completed:** see the [verified final results](RESULTS.md). The primary method matched nominal success at 79/128; improvement was not demonstrated. The original plan and launch record follow.

This study asks whether a score trained on alternative actions from the same situation can make useful, selective corrections to a frozen diffusion policy. It is the first larger constructive prototype following the exploratory branch-supervision pilot, not a claim of a new search algorithm or an established data-efficiency result.

## Method

At step 40 of a Can attempt, retain the policy's nominal eight-action chunk and draw two other chunks from that same policy. A small critic receives two pre-action observations and the executed part of a candidate chunk. It learns both binary eventual success and the relative ordering of successful versus failed candidates from the same saved situation. A three-model ensemble scores the candidates. A replacement is allowed only when its average advantage over nominal, minus an ensemble-disagreement penalty, exceeds a threshold selected on validation data.

The diffusion policy remains frozen. Each attempt permits one chunk replacement, followed by the original policy. Ensemble disagreement is a heuristic; it is not calibrated confidence. Pairwise ranking and conservative reranking are established ideas, so this experiment tests a useful application and learning signal rather than claiming algorithmic priority.

## Frozen allocation

| Role | Situations | Existing development data | New collection |
|---|---:|---|---|
| Training | 256 | 7000–7031, 8000–8127 | 10000–10095 |
| Validation | 64 | 7032–7063 | 11000–11031 |
| Fresh test | 128 | None | 9000–9127 |

Every situation has exactly three policy-generated candidates. Previously inspected cohorts are explicitly development data for this new study. They retain their original roles in the earlier study; its reported results do not change. Hand-edited intervention families are deferred.

The machine-readable [protocol](../../configs/constructive_critic_2026-10-28.json) fixes architecture, training updates, model seeds, gate candidates, simulation settings and reporting. Both the pairwise critic and a matched binary-only critic use identical input data, initializations and minibatch sequences. Training uses no fresh test inputs or labels. Checkpoint and gate hashes are saved before fresh test collection begins.

## Evaluation

The primary comparison is gated pairwise-critic success versus the unchanged nominal action. Secondary comparisons include uniform random selection within the same bank, diffusion-loss ranking, the matched binary-only critic, and the ungated critics. Hindsight selection is an opportunity bound. Reports include replacement frequency, rescues, lost successes, within-situation ranking accuracy, natural failure AUROC, and paired episode-bootstrap intervals.

All allocated fresh episodes must finish and pass audit. Exact nominal replay is checked at every new source; the three-candidate bank is also replayed in reverse order at the first source of each of 16 shards per cohort. Interrupted cohorts remain engineering progress and are not silently reduced to a favorable completed subset.

A useful result would show that the learned score improves fresh success, with an advantage beyond merely drawing additional policy actions. Wide intervals or a validation gate that selects no replacements are valid inconclusive or negative outcomes. This study does not isolate equal-cost branch-label efficiency (H2), establish the full natural-versus-intervention ranking claim (H1), or test unseen intervention families (H3).

## Execution

The cluster request is 16 CPU cores, 32 GiB memory, no GPU, and a maximum of eight hours including environment setup. The disposable environment lives on node-local temporary storage; checkpoints, complete episodes and reports persist under the user's home directory. Collection has a separate cutoff reserving time for scoring. A supervisor terminates the whole process group at the remaining allocation deadline. Source, protocol and input hashes prevent an accidental resume with changed inputs.

If the submitted job stays queued for more than 15 minutes, cancel that job before falling back to four local workers under the same protocol and an eight-hour supervisor. Do not run both copies concurrently or alter other queued jobs.

The execution receipt records the submitted revision, job ID and actual start/deadline. Final outputs are `evaluation/result.json`, `evaluation/README.md`, saved predictions, the fitted models and their provenance receipts.

## Launch record

Job **6662350** started on ICE at **22:31:18 Eastern on October 28**, after 29 seconds in the queue. Its Slurm limit ends at **06:31:18 Eastern on October 29**; the inner supervisor stops earlier. The running checkout is fixed at `890478af3dd6a47a8941694a366aba112329e9a3`.

All 69 tests passed locally and on the cluster. The simulator preflight passed exact replay, reverse-order and reset/restore checks. The [initial health receipt](launch-health.json) records the first completed training episodes and workflow state; it is a launch snapshot, not a final result. The [execution receipt](execution.json) contains the cluster output location and resource allocation.
