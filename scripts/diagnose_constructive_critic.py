"""Post-hoc diagnostics of frozen fits and development-only learning curves.

New fitting uses development.npz only. Frozen test outputs are described, never
used to choose a checkpoint, representation, gate, or diagnostic configuration.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch

from advantage_critic import (ActionCritic, choose_actions, load_ensemble, pairwise_loss,
    pointwise_loss, predict_ensemble, validation_diagnostics)

STEPS = [0, 25, 50, 100, 200, 400, 800, 1200, 2000]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def metrics(scores, y):
    mean = scores.mean(0)
    p = torch.sigmoid(torch.from_numpy(mean)).numpy()
    diag = validation_diagnostics(scores, y)
    within = float(np.var(mean, axis=1).mean())
    between = float(np.var(mean.mean(1)))
    return {'bce': float(pointwise_loss(torch.from_numpy(mean), torch.from_numpy(y))),
            'pairwise_loss': float(pairwise_loss(torch.from_numpy(mean), torch.from_numpy(y))),
            'brier': float(np.mean((p-y)**2)),
            'failure_auc': diag['natural_failure_AUROC'],
            'pair_accuracy': diag['informative_pair_accuracy'],
            'selection_success': diag['ungated']['success_rate'],
            'nominal_success': float(y[:, 0].mean()),
            'random_expected_success': float(y.mean()),
            'hindsight_success': float(y.max(1).mean()),
            'within_state_score_variance_fraction': within/(within+between) if within+between else 0.0}


def data_summary(x, y, seeds, mean, scale):
    assert np.array_equal(x[:, :, :46], np.repeat(x[:, :1, :46], 3, axis=1))
    z = (x-mean)/scale
    mixed = y.min(1) != y.max(1)
    exact_conflicts = sum(np.array_equal(x[i, a], x[i, b]) and y[i, a] != y[i, b]
                          for i in range(len(x)) for a, b in [(0, 1), (0, 2), (1, 2)])
    worst = np.unravel_index(np.abs(z).argmax(), z.shape)
    return {'states': len(x), 'outcome_labels': int(y.size),
            'success_per_candidate': y.mean(0).tolist(), 'mixed_states': int(mixed.sum()),
            'discordant_unordered_pairs': int(sum(y[i].sum()*(3-y[i].sum()) for i in range(len(y)))),
            'identical_input_conflicting_outcomes': int(exact_conflicts),
            'absolute_z_quantiles': np.quantile(np.abs(z), [.5, .95, .99, 1]).tolist(),
            'states_with_any_abs_z_above_5': int((np.abs(z).max((1, 2)) > 5).sum()),
            'worst_z': {'seed': int(seeds[worst[0]]), 'candidate': int(worst[1]),
                        'feature': int(worst[2]), 'z': float(z[worst])},
            'mean_pair_action_distance_standardized': float(np.mean([
                np.linalg.norm(z[:, a, 46:]-z[:, b, 46:], axis=1).mean()
                for a, b in [(0, 1), (0, 2), (1, 2)]]))}


def curve(x, y, vx, vy, model_config, method, seed, representation='full', hidden=None, regularization=None):
    mean = x.mean((0, 1), dtype=np.float64).astype(np.float32)
    scale = np.maximum(x.std((0, 1), dtype=np.float64), model_config['std_floor']).astype(np.float32)
    x, vx = x.copy(), vx.copy()
    if representation == 'state_only':
        x[:, :, 46:] = mean[46:]; vx[:, :, 46:] = mean[46:]
    if representation == 'action_only':
        x[:, :, :46] = mean[:46]; vx[:, :, :46] = mean[:46]
    torch.manual_seed(seed)
    model = ActionCritic(hidden or model_config['hidden'], mean, scale)
    optimizer = torch.optim.AdamW(model.parameters(), lr=model_config['lr'],
        weight_decay=model_config['weight_decay'] if regularization is None else regularization)
    generator = torch.Generator().manual_seed(seed+10000)
    tx, ty = torch.from_numpy(x), torch.from_numpy(y)
    weight = model_config['pair_weight'] if method == 'pairwise' else 0.0
    rows = []
    for step in range(model_config['updates']+1):
        if step in STEPS:
            model.eval()
            zs = predict_ensemble([model], x)
            zv = predict_ensemble([model], vx)
            rows.append({'step': step, 'train': metrics(zs, y), 'validation': metrics(zv, vy)})
        if step == model_config['updates']:
            break
        model.train()
        ids = torch.randint(len(x), (model_config['batch_states'],), generator=generator)
        logits = model(tx[ids])
        loss = pointwise_loss(logits, ty[ids]) + weight*pairwise_loss(logits, ty[ids])
        assert torch.isfinite(loss)
        optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
    return rows


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run', default='runs/ice-constructive-critic-2026-10-28')
    p.add_argument('--protocol', default='configs/constructive_critic_2026-10-28.json')
    p.add_argument('--output', required=True)
    args=p.parse_args()
    run, output = Path(args.run), Path(args.output)
    if output.exists(): raise ValueError('Choose a new diagnostic output directory')
    output.mkdir(parents=True)
    protocol=read(args.protocol)
    plan={'scope': 'Post-hoc diagnostic; no new confirmatory results or deployment model',
          'runtime': {'python': platform.python_version(), 'platform': platform.platform(),
                      'torch': torch.__version__, 'numpy': np.__version__},
          'script_sha256': sha(__file__),
          'learning_curve_steps': STEPS, 'seeds': protocol['model']['seeds'],
          'new_fit_inputs': 'development.npz only; no test arrays supplied to any new fit',
          'diagnostic_variants': ['full_bce', 'full_pairwise', 'state_only_bce',
                                  'action_only_bce', 'smaller_regularized_pairwise'],
          'smaller_regularized_pairwise': {'hidden': [16,16], 'weight_decay': .01},
          'normalization': 'training-only; same original rule',
          'original_artifacts_are_read_only': True,
          'input_hashes': {str(path):sha(path) for path in [Path(args.protocol), run/'development.npz',
              run/'models/fit_summary.json', run/'models/selection.json', run/'evaluation/raw_predictions.npz']}}
    (output/'diagnostic-plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    started=time.perf_counter()
    with np.load(run/'development.npz',allow_pickle=False) as src:
        d={k:src[k].copy() for k in src.files}
    with np.load(run/'evaluation/raw_predictions.npz',allow_pickle=False) as src:
        test={k:src[k].copy() for k in src.files}
    x,y,vx,vy=d['train_x'],d['train_y'],d['validation_x'],d['validation_y']
    mean=x.mean((0,1),dtype=np.float64).astype(np.float32)
    scale=np.maximum(x.std((0,1),dtype=np.float64),protocol['model']['std_floor']).astype(np.float32)
    data, frozen = {}, {}
    selection=read(run/'models/selection.json')
    for split,sx,sy,seeds in [('train',x,y,d['train_seeds']),('validation',vx,vy,d['validation_seeds']),
                             ('test_descriptive_only',test['x'],test['y'],test['seeds'])]:
        data[split]=data_summary(sx,sy,seeds,mean,scale)
        frozen[split]={}
        for method in ['bce','pairwise']:
            models=load_ensemble(run/'models',method)
            scores=predict_ensemble(models,sx)
            frozen[split][method]={'ensemble':metrics(scores,sy),
                'members':[metrics(scores[i:i+1],sy) for i in range(3)],
                'gated_choices':choose_actions(scores,selection[method]['threshold'],selection[method]['penalty']).tolist()}
        # Descriptive strata only; do not choose a representation from these test results.
        for cut in [3,5,10]:
            keep=np.abs((sx-mean)/scale).max((1,2))<=cut
            if keep.sum() and (~keep).sum():
                data[split]['abs_z_'+str(cut)+'_strata']={'within':int(keep.sum()),'outside':int((~keep).sum()),
                    'pairwise_within':metrics(predict_ensemble(load_ensemble(run/'models','pairwise'),sx[keep]),sy[keep]),
                    'pairwise_outside':metrics(predict_ensemble(load_ensemble(run/'models','pairwise'),sx[~keep]),sy[~keep])}
    curves={}
    variants=[('full_bce','bce','full',None,None),('full_pairwise','pairwise','full',None,None),
              ('state_only_bce','bce','state_only',None,None),('action_only_bce','bce','action_only',None,None),
              ('smaller_regularized_pairwise','pairwise','full',[16,16],.01)]
    for name,method,representation,hidden,wd in variants:
        curves[name]={}
        for seed in protocol['model']['seeds']:
            curves[name][str(seed)]=curve(x,y,vx,vy,protocol['model'],method,seed,representation,hidden,wd)
        print('completed',name,flush=True)
    result={'scope':plan['scope'],'data':data,'frozen_diagnostics':frozen,'development_learning_curves':curves,
            'elapsed_seconds':time.perf_counter()-started,'test_used_to_select_new_models':False,
            'notes':['Learning curves are individual models; frozen diagnostics also report ensembles.',
                     'Learning curves repeat the Linux training recipe on macOS; identical floating-point optimization trajectories are not claimed.',
                     'State-only scoring ties all candidates and defaults to nominal; ranking accuracy is chance by construction.',
                     'Smaller model plus larger weight decay is a combined diagnostic, not an isolated causal comparison.',
                     'A single continuation per candidate cannot establish ranking reliability across future policy randomness.']}
    (output/'diagnostics.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    assert all(sha(path)==value for path,value in plan['input_hashes'].items())
    print(json.dumps({'status':'complete','output':str(output),'seconds':result['elapsed_seconds']}))


if __name__=='__main__': main()
