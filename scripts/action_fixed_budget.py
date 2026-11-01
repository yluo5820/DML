"""Fixed-budget fitting diagnostic, with development evaluation after all fits."""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

from action_representation_study import Head, digest_state, losses, sha, summarize, write


def fixed_fit(initial, x, y, cfg, directory):
    """No validation input or checkpoint selection; retain the fixed endpoint."""
    assert cfg['record_updates'][0] == 0 and cfg['record_updates'][-1] == cfg['updates']
    assert sorted(set(cfg['record_updates'])) == cfg['record_updates']
    assert cfg['difference_weight'] == 1 and cfg['updates'] > 0
    directory.mkdir(parents=True, exist_ok=False)
    model = copy.deepcopy(initial)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    receipt = {'updates': 0, 'initial_state_sha256': digest_state(initial.state_dict()),
               'history': [], 'snapshots': {}, 'clip_events': 0, 'maximum_gradient_norm': 0.}
    for step in range(cfg['updates'] + 1):
        if step:
            objective = losses(model(x), y)[0]
            assert torch.isfinite(objective)
            optimizer.zero_grad(set_to_none=True)
            objective.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
            norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['gradient_clip']))
            receipt['clip_events'] += int(norm > cfg['gradient_clip'])
            receipt['maximum_gradient_norm'] = max(receipt['maximum_gradient_norm'], norm)
            optimizer.step()
            receipt['updates'] = step
        if step in cfg['record_updates']:
            path = directory / f'update-{step}.pt'
            torch.save(model.state_dict(), path)
            receipt['snapshots'][str(step)] = sha(path)
            with torch.inference_mode():
                receipt['history'].append({'update': step, 'train': summarize(model(x).numpy(), y.numpy())})
            write(directory / 'progress.json', receipt)
    assert digest_state(initial.state_dict()) == receipt['initial_state_sha256']
    return model, receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    manifest = json.loads(args.manifest.read_text())
    for path, digest in manifest['files'].items():
        assert sha(path) == digest, path
    assert cfg['seeds'] == [11, 22, 33] and cfg['representations'] == ['absolute', 'relative']
    assert cfg['train_sources'] == 128 and cfg['selection_sources'] == 32
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    identity = {'config_sha256': sha(args.config), 'manifest_sha256': sha(args.manifest),
                'source_hashes': {p.name: sha(p) for p in Path(__file__).parent.glob('*.py')}}
    write(out / 'identity.json', identity)
    started = time.time()
    with np.load(manifest['data'], allow_pickle=False) as arrays:
        assert not any('test' in k for k in arrays.files)
        assert arrays['train_seeds'].tolist() == list(range(28000, 28128))
        assert arrays['selection_seeds'].tolist() == list(range(28200, 28232))
        y = torch.from_numpy(arrays['train_y'].copy()).float()
    features_dir = Path(manifest['previous_fit'])
    receipts = {}
    for seed in cfg['seeds']:
        with np.load(features_dir / f'features-{seed}.npz') as features:
            for rep in cfg['representations']:
                key = f'{rep}-{seed}'
                x = torch.from_numpy(features[f'train_{rep}'].copy())
                assert x.shape == (128, 5, 112) and y.shape == (128, 5, 8)
                initial = Head(cfg['head_width'])
                initial.load_state_dict(torch.load(features_dir / f'initial-{key}.pt', weights_only=False, map_location='cpu'))
                assert sum(p.numel() for p in initial.parameters()) == cfg['parameters']
                _, receipt = fixed_fit(initial, x, y, cfg, out / key)
                receipt.update(identity=identity, representation=rep, seed=seed)
                write(out / key / 'receipt.json', receipt)
                receipts[key] = receipt
                write(out / 'status.json', {'phase': 'fitting', 'completed_fits': len(receipts), 'last_completed': key})
                print(key, 'finished', flush=True)
    write(out / 'training_complete.json', {'completed_fits': 6, 'updates_each': cfg['updates'],
          'elapsed_seconds': time.time() - started,
          'receipt_hashes': {k: sha(out / k / 'receipt.json') for k in receipts}})
    # Development outcomes are first accessed here, after all six fits are sealed.
    with np.load(manifest['data'], allow_pickle=False) as arrays:
        outcomes = {'train': arrays['train_y'].copy(), 'selection': arrays['selection_y'].copy()}
    predictions = {rep: {role: {str(s): [] for s in cfg['record_updates']}
                        for role in outcomes} for rep in cfg['representations']}
    result = {'identity': identity, 'endpoint_update': cfg['updates'], 'members': {}, 'ensembles': {},
              'source_counts': {'train': 128, 'selection': 32}, 'test_data_loaded': False}
    for key, receipt in receipts.items():
        rep, seed = receipt['representation'], receipt['seed']
        result['members'][key] = {'history': [], 'clip_events': receipt['clip_events'],
                                  'maximum_gradient_norm': receipt['maximum_gradient_norm']}
        with np.load(features_dir / f'features-{seed}.npz') as features:
            for step in cfg['record_updates']:
                model = Head(cfg['head_width'])
                path = out / key / f'update-{step}.pt'
                assert sha(path) == receipt['snapshots'][str(step)]
                model.load_state_dict(torch.load(path, map_location='cpu', weights_only=False))
                row = {'update': step}
                for role in outcomes:
                    with torch.inference_mode():
                        logits = model(torch.from_numpy(features[f'{role}_{rep}'])).numpy()
                    row[role] = summarize(logits, outcomes[role])
                    predictions[rep][role][str(step)].append(logits)
                result['members'][key]['history'].append(row)
    for rep in predictions:
        result['ensembles'][rep] = {'history': []}
        for step in cfg['record_updates']:
            row = {'update': step}
            for role in outcomes:
                raw = np.stack(predictions[rep][role][str(step)])
                np.save(out / f'predictions-{rep}-{role}-{step}.npy', raw)
                row[role] = summarize(raw.mean(0), outcomes[role])
            result['ensembles'][rep]['history'].append(row)
    result['primary_training_difference'] = (result['ensembles']['relative']['history'][-1]['train']['difference_mse']
                                            - result['ensembles']['absolute']['history'][-1]['train']['difference_mse'])
    result['zero_effect_mse'] = {role: float(np.mean((z.mean(-1)[:, 1:] - z.mean(-1)[:, :1]) ** 2))
                                 for role, z in outcomes.items()}
    result.update(complete=True, elapsed_seconds=time.time() - started)
    for path, digest in manifest['files'].items():
        assert sha(path) == digest
    write(out / 'results.json', result)
    write(out / 'status.json', {'phase': 'complete', 'completed_fits': 6, 'elapsed_seconds': result['elapsed_seconds']})
    print(json.dumps({'complete': True, 'elapsed_seconds': result['elapsed_seconds']}), flush=True)


if __name__ == '__main__':
    main()
