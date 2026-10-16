"""Render a factual Markdown report from completed, frozen-protocol evidence."""
import json
from pathlib import Path
import shutil

root=Path('reports/can-friction-baselines-2026-10-16')
r=json.loads((root/'comparison.json').read_text())
sweep=json.loads((root/'difficulty_sweep.json').read_text())
d=r['decisions']; n=d['n_states']
summary=json.loads(Path('runs/can-friction-test/summary.json').read_text())
cal=json.loads(Path('runs/can-friction-calibration/summary.json').read_text())
first=next(iter(r['monitoring'].values()))
def pct(x):return '—' if x is None else f'{100*x:.1f}%'
def ci(x,scale=1):return '—' if x is None else f'[{scale*x[0]:.3f}, {scale*x[1]:.3f}]'
rnd=[(name,row) for name,row in d['scorers'].items() if name.startswith('RND_')]
loss=d['scorers']['diffusion_loss']
rnd_counts=', '.join(f'{round(row["selection_success"]*n)}/{n}' for _,row in rnd)
rnd_auc=[r['monitoring'][name]['failure_AUROC'] for name,_ in rnd]
interval_note=('Every paired 95% interval for improvement over nominal includes zero.'
               if all(v['difference_vs_nominal_ci95'][0]<=0<=v['difference_vs_nominal_ci95'][1] for v in d['scorers'].values())
               else 'See the paired 95% intervals in the action-selection table.')
ranking_note=(f'RND has higher early failure-AUROC point estimates ({min(rnd_auc):.3f}–{max(rnd_auc):.3f}) '
              f'than diffusion loss ({r["monitoring"]["diffusion_loss"]["failure_AUROC"]:.3f}), '
              'while diffusion loss has higher action-selection success than every RND fit. This descriptive ranking reversal '
              'is an early signal for the proposed research question.'
              if min(rnd_auc)>r['monitoring']['diffusion_loss']['failure_AUROC'] and loss['selection_success']>max(v['selection_success'] for _,v in rnd)
              else 'The monitoring and action-selection tables report the two distinct evaluation objectives.')
lines=[
'# Harder Can: trained baselines and a held-out comparison',
'',
'October 16, 2026. A preliminary local experiment with one frozen Diffusion Policy checkpoint. '
'This is an explicit low-dimensional adaptation of released methods, not a reproduction of their published performance.',
'',
f'**Outcome:** {n} independent held-out episodes produced {d["n_branch_outcomes"]} candidate rollouts, '
 f'{d["n_informative_states"]} mixed-outcome banks, and {r["recoverable_nominal_failure_states"]} cases where nominal failed but an alternative succeeded. '
 f'The unchanged policy succeeded in {n-first["failures"]}/{n} natural episodes.',
'',
f'**First comparison:** the original action succeeds in {round(d["baselines"]["nominal"]*n)}/{n} episodes, '
f'versus {round(loss["selection_success"]*n)}/{n} for diffusion-loss selection and {rnd_counts} for the three RND fits. '
f'Diffusion loss rescues {loss["rescued_nominal_failures"]} nominal failures but loses {loss["lost_nominal_successes"]} nominal successes. '
f'RND rescues {min(v["rescued_nominal_failures"] for _,v in rnd)}–{max(v["rescued_nominal_failures"] for _,v in rnd)} failures '
f'but loses {min(v["lost_nominal_successes"] for _,v in rnd)}–{max(v["lost_nominal_successes"] for _,v in rnd)} successes. '+interval_note,
'',
ranking_note+' It needs independent detector-selection validation, '
'larger test cohorts and stronger training-budget checks before supporting a general conclusion.',
'',
'![Baseline comparison](baseline_comparison.png)',
'',
'## What changed',
'',
'Can and gripper contact surfaces use **0.07× their original sliding friction**. '
'The finger-pad coefficient changes from 2.0 to 0.14; the Can coefficient changes from 0.95 to 0.0665. '
'Other friction components, masses, controller settings, observations, policy weights and the 400-step deadline stay fixed. '
'This is a synthetic grip-friction stress condition; it is not calibrated to a particular physical material.',
'',
'The six candidates are the nominal eight-step chunk, two independent policy samples, positive and negative 3 cm x translations, '
'and a gripper-command sign flip. Controlled edits change only the executed slots; full policy samples can also change the two unexecuted slots. '
'All branches resume the same frozen policy with the same remaining horizon and continuation randomness.',
'',
'## Development selection and frozen splits',
'',
'Each friction level used the same twelve development seeds (2000–2011). These data selected the setting and never entered the held-out comparison.',
'',
'| Sliding-friction multiplier | Successes | Failures |',
'| --- | ---: | ---: |']
for scale in ['0.15','0.08','0.07','0.05']:
 s=sweep[scale];lines.append(f'| {scale} | {s["successes"]}/12 | {s["failures"]}/12 |')
lines += ['',
'The 0.08 condition additionally yielded one recoverable nominal-failure state in a 12-state, six-episode branching pilot. '
'At 0.07, a diagnostic probe of known failed development seed 2002 confirmed that a fresh policy sample rescued the nominal failure at step 40. '
'That targeted probe establishes existence, not recovery frequency. The protocol was committed as `05f4c1d` before the held-out results arrived; '
'see [the frozen protocol](frozen_protocol.json).',
'',
'| Role | Episode seeds | Use |',
'| --- | --- | --- |',
'| Training | 1000–1059 | 59 successful original-friction rollouts; failed seed 1003 excluded after splitting |',
'| Model selection | 1060–1079 | 20 successful original-friction rollouts; validation loss only |',
'| Calibration | 3000–3029 | Successful hard-condition episodes only for alarm thresholds |',
'| Held-out evaluation | 4000–4031 | All 32 episodes; one source each at step 40 |',
'',
'RND and logpZO each use the released FAIL-Detect U-Net architecture, 600 Adam updates at learning rate 0.0001, '
'batches of eight and three initialization seeds (11, 22, 33). Sampling first chooses a successful training episode uniformly, '
'and then one of its query windows. Each fit sees 4,800 windows with replacement from 800 stored windows. '
'Checkpoint selection uses the lowest successful-episode validation objective among the prespecified checkpoints. '
'The 46D observation history and eight executed 10D action slots use the frozen policy normalizers. No failure or branch labels train these detectors.',
'',
'Sources are pinned: [FAIL-Detect](https://github.com/CXU-TRI/FAIL-Detect/tree/b758e55f7c0c988188f2e4876ffc03ae8a3c30ed), '
'[Diff-DAgger](https://github.com/sean1295/DiffDAgger/tree/c66bc66acc1067988cdde9c9e945a1393116468e), '
'[Sentinel](https://github.com/agiachris/sentinel/tree/6dc89ca4cb30f75ce834811c2d1b31f7ffadf7b5), and '
'[Diffusion Policy](https://github.com/real-stanford/diffusion_policy/tree/5ba07ac6661db573af695b419a7947ecb704690f). '
'The preceding [interface-verification report](../diffusion-pilot-2026-10-16/README.md) records the numerical checks against upstream code.',
'',
'![Validation curves](training_curves.png)',
'',
'## Early failure monitoring',
'',
f'All scores use the same pre-action query at step {r["query_step"]} (2.0 seconds), predicting the eventual natural-rollout failure. '
 f'The held-out cohort contains {first["failures"]} failures and {first["successes"]} successes; failure prevalence is {pct(first["failures"]/n)}. '
 f'The calibration cohort contains {cal["successes"]} successes and {cal["failures"]} failures. '
'Alarm thresholds use only successful calibration scores, a conservative upper order statistic at target false-alarm rate 10%, and strict greater-than comparison. '
'Intervals resample whole episodes. There is no duration-dependent maximum, sequential alarm or detection-latency claim.',
'',
'| Score | Failure AUROC [95% interval] | Failure AP | False alarms / successful episodes | Detected / failed episodes |',
'| --- | ---: | ---: | ---: | ---: |']
for name,m in r['monitoring'].items():
 lines.append(f'| {name} | {m["failure_AUROC"]:.3f} {ci(m["failure_AUROC_episode_bootstrap_95pct"])} | {m["failure_average_precision"]:.3f} | {m["false_alarms"]}/{m["successes"]} | {m["detected_failures"]}/{m["failures"]} |')
lines += ['',
'STAC draws eight full predictions at each of steps 32 and 40 and applies the verified temporal MMD score to their single overlapping future xyz slot. '
'logpZO uses observations only, with the released padding rule mapping 46 scalars to an 8×10 tensor; '
'its released score is the squared norm of a one-step flow transformation, not an exact log density. '
'Both are monitoring controls and cannot natively rank arbitrary alternatives at the same state.',
'',
'## Same-state action selection',
'',
'All states remain in the utility calculation, including all-success and all-failure banks. '
'Higher reported success means the score selected a candidate whose realized continuation succeeded. '
'The net change from nominal is decomposed into rescued failures and lost successes.',
'',
'| Selector | Success | Change vs nominal [95% interval], percentage points | Rescued failures | Lost successes | Mixed-state pair accuracy |',
'| --- | ---: | ---: | ---: | ---: | ---: |']
for name,v in d['scorers'].items():
 lines.append(f'| {name} | {pct(v["selection_success"])} | {100*v["difference_vs_nominal"]:+.1f} {ci(v["difference_vs_nominal_ci95"],100)} | {v["rescued_nominal_failures"]} | {v["lost_nominal_successes"]} | {pct(v["informative_pair_accuracy"])} |')
for name,value in d['baselines'].items():lines.append(f'| {name} | {pct(value)} | — | — | — | — |')
raw=json.loads((root/'raw_scores.json').read_text())
candidate_counts={}
for row in raw['branch_records']:
 candidate_counts.setdefault(row['candidate_id'],[0,0])
 candidate_counts[row['candidate_id']][0]+=int(row['success'])
 candidate_counts[row['candidate_id']][1]+=1
lines += ['', 'Supplementary descriptive check: success when always taking each fixed candidate ID. '
          'These rates expose differences in candidate quality; choosing the best fixed rule from this table would itself use test labels.',
          '', '| Fixed candidate | Successes |', '| --- | ---: |']
for name,(success,total) in candidate_counts.items():lines.append(f'| {name} | {success}/{total} ({pct(success/total)}) |')
lines += ['',
'Hindsight best uses observed branch labels and is an upper reference for this candidate bank, not a deployable oracle. '
'Each candidate has one realized continuation. These are local intervention outcomes, not probabilities of success or repeated closed-loop selection results.',
'',
'### Verified recovery examples','',
'| State | Successful alternatives |','| --- | --- |']
for case in r['recovery_cases']:
 lines.append(f'| {case["state_id"]} | {", ".join(case["successful_alternatives"])} |')
if r['recovery_cases']:
 lines += ['', '![Illustrative recovery from saved observations](recovery_example.png)', '']
lines += ['',
'## Validation, runtime and limits',
'',
'All accepted states must reproduce an uninterrupted nominal continuation. The first state of each test shard also repeats all six candidates in reverse order. '
'Physics validation additionally confirms identical replay after a fresh reset, non-accumulating friction scaling, rejection of snapshots from a different friction setting, '
'and equality of the branched and uninterrupted factual rollout. The software suite has 31 passing tests, including split-safe shard composition and calibration edge cases.',
'',
f'Test collection used {summary["collection_ledger"]["natural_transitions"]:,} natural, '
 f'{summary["collection_ledger"]["branch_transitions"]:,} candidate and {summary["collection_ledger"]["validation_transitions"]:,} validation transitions. '
'The four collection shards ran concurrently; summed episode elapsed durations are neither end-to-end wall time nor measured CPU time. All work used local CPU; H200 use was zero.',
'',
'An initial batch-16 training attempt was stopped after a CPU benchmark exposed a sharp runtime penalty. '
'The retained batch-8 runs doubled the update count to preserve the planned 4,800 training-example presentations. '
'The interrupted weights were excluded from every comparison. Model hashes, selected update counts and measured scoring times are in [comparison.json](comparison.json).',
'',
'This experiment establishes a working, nontrivial comparison. It cannot establish a general detector-ranking mismatch: '
'it has one task, one frozen policy, one synthetic shift, a small number of episodes, a modest training budget, and only one continuation per candidate. '
'The next research stage needs separate detector-selection validation data, larger independent test cohorts, continuation repeats, '
'and additional candidate families/tasks. The current test cohort must not be used to tune those choices.',
'',
'## Reproduce','',
'Run from the repository root after the existing robot and baseline dependencies and public assets are installed. '
'Use fresh output paths, or resume an individual collector with its unchanged configuration. The combined cohort is an analysis view, not a resumable collector.',
'',
'```bash',
'OMP_NUM_THREADS=1 .venv/bin/python scripts/collect_diffusion_natural.py --config configs/can_diffusion_pilot.json --episodes 100 --seed 1000 --output runs/can-diffusion-natural',
'OMP_NUM_THREADS=1 .venv/bin/python scripts/train_can_baselines.py',
'OMP_NUM_THREADS=1 .venv/bin/python scripts/collect_diffusion_natural.py --config configs/can_friction_calibration.json --episodes 30 --seed 3000 --output runs/can-friction-calibration',
'for shard in 0 1 2 3; do',
'  OMP_NUM_THREADS=1 .venv/bin/python -m dml_pilot collect --config configs/can_friction_test_${shard}.json --output runs/can-friction-test-${shard} &',
'done',
'wait',
'.venv/bin/python scripts/combine_can_shards.py --shards runs/can-friction-test-0 runs/can-friction-test-1 runs/can-friction-test-2 runs/can-friction-test-3 --output runs/can-friction-test',
'OMP_NUM_THREADS=1 .venv/bin/python scripts/evaluate_can_baselines.py',
'.venv/bin/python scripts/plot_can_comparison.py',
'.venv/bin/python scripts/write_can_report.py',
'```','',
'Full model weights and trajectories remain under ignored `runs/`; compact results, the frozen protocol, audit records and plots are versioned. '
'The source checkout remains CPU-validated. CUDA support and a cluster run are separate future work.', '']
(root/'README.md').write_text('\n'.join(lines))
for name in ['manifest.json','summary.json']:
 shutil.copy2(Path('runs/can-baselines-b8')/name,root/('training_'+name))
shutil.copy2('runs/can-friction-test/summary.json',root/'collection_summary.json')
shutil.copy2('runs/can-friction-test/manifest.json',root/'collection_manifest.json')
shutil.copy2('runs/can-friction-calibration/summary.json',root/'calibration_summary.json')
shutil.copy2('runs/can-friction-development/summary.json',root/'development_branch_summary.json')
for path in Path('runs/can-baselines-b8').glob('*trace.json'):shutil.copy2(path,root/path.name)
