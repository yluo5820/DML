"""Describe existing natural-rollout training evidence; no fitting or simulation."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from presentation_detector import load_model, load_split, predict


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def auc(y, scores):
    positive = np.asarray(scores)[np.asarray(y) == 1]
    negative = np.asarray(scores)[np.asarray(y) == 0]
    if not len(positive) or not len(negative):
        return None
    d = positive[:, None] - negative[None, :]
    return float(np.mean((d > 0) + .5 * (d == 0)))


def metrics(y, logits):
    y = np.asarray(y, dtype=np.float64)
    logits = np.asarray(logits, dtype=np.float64)
    return {'episodes': len(y), 'failures': int(y.sum()), 'successes': int((1-y).sum()),
            'failure_auroc': auc(y, logits),
            'bce': float(np.mean(np.logaddexp(0, logits) - y * logits)),
            'logit_mean': float(logits.mean()), 'logit_std': float(logits.std())}


def correlation(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def quantiles(values):
    return dict(zip(['min', 'p05', 'median', 'p95', 'max'],
                    np.quantile(values, [0, .05, .5, .95, 1]).tolist()))


def x_associations(data, step=40):
    q = step // 8
    keep = data['valid'][:, q]
    features = data['x'][keep, q].astype(np.float64)
    labels = data['y'][keep].astype(np.float64)
    action = features[:, 46:126].reshape(-1, 8, 10)
    action_x = action[:, :, 0]
    mean_x = action_x.mean(axis=1)
    current_obs = features[:, 23:46]
    # The flattened 23D observation has 14 object channels, eef xyz, eef quat,
    # and two gripper coordinates. Keep object channels numerically named.
    eef_x = current_obs[:, 14]
    corr = np.corrcoef(action_x.T)
    pairwise = corr[np.triu_indices(8, 1)]
    cross = [(i, correlation(mean_x, current_obs[:, i])) for i in range(23)]
    cross.sort(key=lambda p: abs(p[1]) if p[1] is not None else -1, reverse=True)
    # Purely descriptive nearest-observation neighborhoods, no learned regressor.
    scale = np.maximum(current_obs.std(axis=0), .01)
    z = (current_obs-current_obs.mean(axis=0))/scale
    distances = np.sum((z[:, None, :] - z[None, :, :]) ** 2, axis=-1)
    np.fill_diagonal(distances, np.inf)
    k = min(10, len(z)-1)
    nearest = np.argsort(distances, axis=1)[:, :k]
    local_abs_diffs = np.abs(mean_x[:, None] - mean_x[nearest])
    global_abs = np.abs(mean_x[:, None] - mean_x[None, :])
    global_abs = global_abs[~np.eye(len(mean_x), dtype=bool)]
    # Duplicate exact observation histories would expose repeat same-history
    # alternatives. Lack of duplicates is not proof of lack of nearby support.
    histories = np.ascontiguousarray(features[:, :46])
    _, counts = np.unique(histories, axis=0, return_counts=True)
    return {'step': step, 'episodes': len(labels),
            'mean_action_x_m': quantiles(mean_x),
            'success_mean_action_x_m': float(mean_x[labels == 0].mean()),
            'failure_mean_action_x_m': float(mean_x[labels == 1].mean()),
            'action_x_outcome_correlation': correlation(mean_x, labels),
            'action_x_failure_auroc': auc(labels, mean_x),
            'negative_action_x_failure_auroc': auc(labels, -mean_x),
            'action_x_eef_x_correlation': correlation(mean_x, eef_x),
            'action_minus_current_eef_x_m': quantiles(mean_x - eef_x),
            'action_minus_current_eef_x_std_m': float((mean_x-eef_x).std()),
            'action_minus_eef_x_outcome_correlation': correlation(mean_x-eef_x, labels),
            'pairwise_action_slot_x_correlation': quantiles(pairwise),
            'largest_current_observation_correlations': [{'observation_index': i, 'pearson_r': c} for i, c in cross[:6]],
            'exact_history_duplicate_groups': int((counts > 1).sum()),
            'nearest_context_diagnostic': {'context': 'current 23D observation, per-channel training std floored at .01',
                'neighbors': k, 'neighbor_euclidean_distance': quantiles(np.sqrt(np.take_along_axis(distances, nearest, axis=1))),
                'neighbor_mean_action_x_absolute_difference_m': quantiles(local_abs_diffs.ravel()),
                'all_pairs_mean_action_x_absolute_difference_m': quantiles(global_abs),
                'full_scale_correction_mean_x_shift_m': -.01*float(np.mean(np.sin(np.pi*np.arange(1,9)/9)**2)),
                'interpretation': 'Nearby observations constrain natural action x more than arbitrary observations; this is not a conditional support or causality test.'}}


def curve_summary(receipt):
    history = receipt['history']
    best = next(r for r in history if r['epoch'] == receipt['best_epoch'])
    expected = min(history, key=lambda r: r['selection_bce'])
    assert expected['epoch'] == receipt['best_epoch']
    assert receipt['completed_epoch'] - receipt['best_epoch'] == 12
    initial, last = history[0], history[-1]
    return {'seed': receipt['seed'], 'parameters': receipt['parameters'],
            'selected_epoch': receipt['best_epoch'], 'completed_epoch': receipt['completed_epoch'],
            'initial': initial, 'selected': best, 'last': last,
            'selected_selection_minus_train_bce': best['selection_bce']-best['train_bce'],
            'last_selection_minus_train_bce': last['selection_bce']-last['train_bce'],
            'selected_to_last_train_bce_change': last['train_bce']-best['train_bce'],
            'selected_to_last_selection_bce_change': last['selection_bce']-best['selection_bce'],
            'early_stopping_matches_protocol': True}


def milestone_weights(data):
    mask=data['milestone']; counts=mask.sum(axis=1)
    row_weight=1/np.maximum(counts,1)
    result={}
    for step in [40,80,120]:
        valid=mask[:,step//8]; weights=row_weight[valid]; labels=data['y'][valid]
        result[str(step)]={'eligible':int(valid.sum()),
                          'fraction_of_total_episode_normalized_loss_weight':float(weights.sum()/int((counts>0).sum())),
                          'unweighted_failure_fraction':float(labels.mean()),
                          'failure_fraction_after_within_episode_loss_weighting':float(np.sum(weights*labels)/weights.sum()),
                          'mean_weight_per_failure':float(weights[labels==1].mean()),
                          'mean_weight_per_success':float(weights[labels==0].mean())}
    return result


def pilot_relative_commands(root, training_residual, input_hashes):
    rows=[]
    for seed in range(27110,27118):
        folder=root/'runs/score-selection-pilot-2026-10-29/pilot'/f'episode-{seed}'
        choice=json.loads((folder/'choice.json').read_text())
        for name in ['source_inputs.npz','candidate_inputs.npz','choice.json']:
            input_hashes[str(folder/name)]=sha(folder/name)
        with np.load(folder/'source_inputs.npz',allow_pickle=False) as d:
            current_eef_x=float(d['x'][-1,23+14])
        with np.load(folder/'candidate_inputs.npz',allow_pickle=False) as d:
            bank=d['full'].astype(np.float64)
        selected=choice['selected_index']
        residual=bank[:,1:9,0].mean(axis=1)-current_eef_x
        row={'seed':seed,'current_eef_x_m':current_eef_x,'selected_id':choice['selected_id']}
        for name,i in [('nominal',0),('selected',selected)]:
            row[name]={'mean_command_minus_current_eef_x_m':float(residual[i]),
                       'empirical_training_percentile':float(100*np.mean(training_residual<=residual[i])),
                       'z_against_training_relative_command':float((residual[i]-training_residual.mean())/training_residual.std()),
                       'within_training_relative_command_minmax':bool(training_residual.min()<=residual[i]<=training_residual.max())}
        rows.append(row)
    return {'rows':rows,
            'reference':'Training episodes at step40; mean8commandx minus currenteefx, one scalar per episode.',
            'interpretation':'This is a relative-command marginal diagnostic, not exact conditional support given full history/object pose. Percentiles are not failure probabilities or a new selector.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path('runs/presentation-detector-2026-10-29'))
    parser.add_argument('--output', type=Path, default=Path('reports/score-diagnosis-2026-10-29'))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    run, output = args.run.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = json.loads((run/'protocol.json').read_text())
    frozen = json.loads((run/'frozen_models.json').read_text())
    input_hashes = {str(run/'protocol.json'): sha(run/'protocol.json'),
                    str(run/'frozen_models.json'): sha(run/'frozen_models.json')}
    source_path = next(Path(k) for k in frozen['files_sha256'] if k.endswith('/scripts/presentation_detector.py'))
    assert sha(source_path) == frozen['files_sha256'][str(source_path)]
    old, current = ast.parse(source_path.read_text()), ast.parse((root/'scripts/presentation_detector.py').read_text())
    relevant = ['load_split', 'normalizers', 'Detector', 'episode_mean', 'losses', 'tensors', 'predict', 'fit', 'load_model']
    def nodes(tree):
        return {n.name: ast.dump(n, include_attributes=False) for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    a, b = nodes(old), nodes(current)
    assert all(a[name] == b[name] for name in relevant)
    input_hashes[str(source_path)] = sha(source_path)
    input_hashes[str(root/'scripts/presentation_detector.py')] = sha(root/'scripts/presentation_detector.py')
    torch.set_num_threads(1)
    models, curves = [], []
    for seed in [11,22,33]:
        checkpoint, receipt_path = run/'models'/f'action_gru-{seed}.pt', run/'models'/f'action_gru-{seed}.json'
        receipt = json.loads(receipt_path.read_text())
        for path in [checkpoint, receipt_path]:
            digest = sha(path)
            assert digest == frozen['files_sha256'][str(path)]
            input_hashes[str(path)] = digest
        assert receipt['checkpoint_sha256'] == sha(checkpoint)
        assert receipt['protocol_sha256'] == sha(run/'protocol.json')
        model = load_model(checkpoint)
        assert model.method == 'action_gru'
        models.append(model)
        curves.append(curve_summary(receipt))
    cohorts, associations, predictions = {}, None, {}
    for role in ['train','selection','test']:
        print('Reading and scoring existing', role, flush=True)
        data = load_split(run,role,config)
        for path, digest in data['hashes'].items():
            input_hashes[path] = digest
            if role != 'test':
                assert frozen['development_inputs_sha256'][path] == digest
        logits = np.array([predict(model,data) for model in models])
        ensemble = logits.mean(axis=0)
        members = {}
        for i, seed in enumerate([11,22,33]):
            by_step = {}
            for step in [40,80,120]:
                q = step//8; keep = data['valid'][:,q]
                by_step[str(step)] = metrics(data['y'][keep], logits[i,keep,q])
            loss = np.logaddexp(0.,logits[i].astype(np.float64))-data['y'][:,None]*logits[i]
            mask = data['milestone']; counts=mask.sum(axis=1); eligible=counts>0
            bce = float(((loss*mask).sum(axis=1)[eligible]/counts[eligible]).mean())
            if role in {'train','selection'}:
                wanted = curves[i]['selected'][role+'_bce']
                assert abs(bce-wanted)<2e-6,(role,seed,bce,wanted)
            members[str(seed)] = {'by_step':by_step,'episode_weighted_milestone_bce':bce}
        by_step = {}
        for step in [40,80,120]:
            q=step//8;keep=data['valid'][:,q]
            by_step[str(step)]=metrics(data['y'][keep],ensemble[keep,q])
        cohorts[role]={'allocated':len(data['y']),'failures':int(data['y'].sum()),
                       'successes':int((1-data['y']).sum()),'members':members,'ensemble':by_step,
                       'milestone_counts_per_episode':{str(n):int((data['milestone'].sum(axis=1)==n).sum()) for n in range(4)},
                       'label_positive_is_failure':True,'milestone_loss_weights':milestone_weights(data)}
        keep=data['valid'][:,5]
        p=logits[:,keep,5].astype(np.float64)
        predictions[role]={'member_logit_correlations':np.corrcoef(p).tolist(),
                            'member_pairwise_mean_abs_logit_difference':[[float(np.mean(np.abs(x-y))) for y in p] for x in p]}
        if role=='train':
            associations={'by_step':{str(step):x_associations(data,step) for step in [40,80,120]}}
            keep=data['valid'][:,5]; fx=data['x'][keep,5].astype(np.float64)
            training_residual=fx[:,46:126].reshape(-1,8,10)[:,:,0].mean(axis=1)-fx[:,23+14]
    relative_commands=pilot_relative_commands(root,training_residual,input_hashes)
    result={'schema':'dml-score-training-diagnosis-v1','existing_data_only':True,
            'models_retrained':False,'new_model_selection':False,'new_rollouts':0,
            'test_data_note':'The test cohort was already used in the completed natural-detector study. These are retrospective diagnostic metrics, not new held-out evidence or a selection criterion.',
            'frozen_training_source_and_current_relevant_AST_match':True,
            'training_source_symbols_checked':relevant,'training_curves':curves,'cohorts':cohorts,
            'prediction_agreement':predictions,'training_x_associations':associations,
            'pilot_relative_commands':relative_commands,
            'training_contract':{'label':'terminal failure under nominal policy continuation',
                'classification_loss':'mean BCE at valid40/80/120 checkpoints within each episode, then equal mean over eligible episodes',
                'paired_same_history_interventions':False,'action_gru_auxiliary_weight':0,
                'future_head_note':'The head is still a learned feature path receiving BCE gradients; it is not trained or validated as an observation predictor in action_gru.',
                'supervision_gap':'There is no paired objective requiring a correct within-history ranking of alternative chunks.'},
            'input_sha256':input_hashes,'analysis_script_sha256':sha(__file__)}
    (output/'training.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    lines=['# Training/data diagnosis from existing artifacts','',
           'No model was fitted, selected or changed; no simulation was run. Existing test scores are retrospective diagnostics, not a new held-out result.','',
           '## Training receipts','',
           '| Initialization | Selected / stopped epoch | Selected train / selection BCE | Last train / selection BCE |',
           '|---|---|---|---|']
    for c in curves:
        lines.append(f"| {c['seed']} | {c['selected_epoch']} / {c['completed_epoch']} | {c['selected']['train_bce']:.4f} / {c['selected']['selection_bce']:.4f} | {c['last']['train_bce']:.4f} / {c['last']['selection_bce']:.4f} |")
    lines += ['','All stopped after 12 stale selection epochs, before the 100-epoch limit. All three improved training loss further after the selected checkpoint while selection loss worsened. This supports late overfitting, with early stopping mitigating it; it does not support simply extending training. The selected train/selection gaps are much smaller than the final gaps.','',
              '## Natural failure prediction at step 40','',
              '| Cohort | Failures / total | Seed11 AUROC / BCE | Seed22 AUROC / BCE | Seed33 AUROC / BCE | Ensemble AUROC / BCE |','|---|---|---|---|---|---|']
    for role,c in cohorts.items():
        vals=[c['members'][str(seed)]['by_step']['40'] for seed in [11,22,33]]+[c['ensemble']['40']]
        lines.append('| '+role+' | '+f"{c['failures']} / {c['allocated']}"+' | '+' | '.join(f"{v['failure_auroc']:.4f} / {v['bce']:.4f}" for v in vals)+' |')
    lines += ['','Checkpoint selection averages BCE across steps 40, 80 and 120; it does not minimize step-40 BCE alone. On the already-used test cohort, ensemble AUROC is '+', '.join(f"{cohorts['test']['ensemble'][str(s)]['failure_auroc']:.4f} at step {s}" for s in [40,80,120])+'. Overall receipt BCE therefore should not be read as early-decision performance. No intermediate checkpoints were retained to test whether another stopping point would improve action ranking.',
              '', 'Within-episode averaging gives each eligible episode total weight one, distributed across its available checkpoints. In training, 532 episodes have two checkpoints and 492 have three. At step 40 the effective failure fraction after that weighting is '+f"{cohorts['train']['milestone_loss_weights']['40']['failure_fraction_after_within_episode_loss_weighting']:.4f}"+' versus an unweighted fraction of '+f"{cohorts['train']['milestone_loss_weights']['40']['unweighted_failure_fraction']:.4f}"+'. This is the declared objective, not a discovered normalization bug, and does not by itself explain the action-gradient sign.',
              '','## Same-time observational associations in training','',
              '| Step | Mean action-x / failure correlation | Action-x / current eef-x correlation | Median action-slot-x correlation |','|---|---:|---:|---:|']
    for step,d in associations['by_step'].items():
        lines.append(f"| {step} | {d['action_x_outcome_correlation']:.4f} | {d['action_x_eef_x_correlation']:.4f} | {d['pairwise_action_slot_x_correlation']['median']:.4f} |")
    d=associations['by_step']['40'];n=d['nearest_context_diagnostic']
    lines += ['',f"At step 40, successful episodes have mean action-x {d['success_mean_action_x_m']:.5f}m and failures {d['failure_mean_action_x_m']:.5f}m. The median absolute action-x difference between ten nearest observation neighbors is {n['neighbor_mean_action_x_absolute_difference_m']['median']:.5f}m, versus {n['all_pairs_mean_action_x_absolute_difference_m']['median']:.5f}m across arbitrary episode pairs. The chosen full correction shifts the chunk's mean x by −0.005625m.",
              '', 'These associations are observational and potentially confounded by object position, robot position and progress. Correlated action channels and action/observation coupling mean different learned feature decompositions can fit natural outcomes without agreeing on a fixed-history action derivative. These diagnostics do not identify that as the unique cause, establish conditional support, or estimate effects of a modified action.',
              '', '## Relative-command support diagnostic','',
              f"The training standard deviation of mean commanded x minus current end-effector x at step 40 is {d['action_minus_current_eef_x_std_m']:.6f}m. Its 5th/50th/95th percentiles are {d['action_minus_current_eef_x_m']['p05']:.6f}, {d['action_minus_current_eef_x_m']['median']:.6f}, {d['action_minus_current_eef_x_m']['p95']:.6f}m. This removes the dominant global-position variation, but still does not condition on full history or object geometry.",
              '', '| Pilot source | Nominal relative command (m) / training percentile | Selected relative command (m) / training percentile |', '|---|---|---|']
    for row in relative_commands['rows']:
        a,b=row['nominal'],row['selected']
        lines.append(f"| {row['seed']} | {a['mean_command_minus_current_eef_x_m']:.6f} / {a['empirical_training_percentile']:.1f}% | {b['mean_command_minus_current_eef_x_m']:.6f} / {b['empirical_training_percentile']:.1f}% |")
    lines += ['', 'These percentiles describe relative-command marginals only; being within their range does not establish conditional support, and a low percentile is not a failure prediction.',
              '', '## Objective mismatch and limitations','',
              '- The actual label is terminal failure on a natural rollout. Only one proposed chunk is observed at each realized history; there is no paired alternative-action training target.',
              '- The classification objective weights each eligible episode equally, averaging its available milestone losses. Later completed successes no longer appear at later decision checkpoints; their exclusions are part of the protocol.',
              '- For action_gru the auxiliary prediction weight is zero. Its future-named head still receives classification gradients through the recurrent input, so it is a latent feature path rather than a validated future-observation predictor.',
              '- Natural prediction generalization and intervention ranking are different measurements. Similar natural prediction scores across initializations do not constrain their off-policy directional derivatives.',
              '- The receipts reveal late overfitting, but do not prove that undertraining, model capacity, optimizer failure, or sample count explains the intervention issue. No saved intermediate weight states were available for intervention-derivative comparisons over epochs.',
              '- No member, threshold, normalization variant or training change was chosen from this diagnostic. All raw hashes and numerical details are in training.json.','']
    (output/'TRAINING.md').write_text('\n'.join(lines))
    print(json.dumps({'output':str(output),'selected_epochs':[c['selected_epoch'] for c in curves],
                      'step40_ensemble':{k:v['ensemble']['40'] for k,v in cohorts.items()}}),flush=True)


if __name__=='__main__':
    main()
