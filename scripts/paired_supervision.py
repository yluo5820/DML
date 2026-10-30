"""Matched adaptation objectives and frozen selection for the paired pilot."""
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

import run_mechanism_pilot as base
from presentation_detector import load_model

ARMS = ('F', 'N', 'B', 'P')


def bank_features(features, predictions):
    assert features.shape == (6, 127) and predictions.shape == (5, 10, 10)
    x = np.repeat(features[None], 5, axis=0)
    x[:, -1, 46:126] = predictions[:, 1:9].reshape(5, 80)
    assert np.array_equal(x[:, :-1], np.repeat(features[None, :-1], 5, axis=0))
    assert np.array_equal(x[:, -1, :46], np.repeat(features[None, -1, :46], 5, axis=0))
    return x.astype(np.float32)


def objective(success_logits, outcomes, arm):
    assert arm in ('N', 'B', 'P')
    assert success_logits.ndim == 2 and outcomes.ndim == 3
    assert outcomes.shape[:2] == success_logits.shape and outcomes.shape[1] == 5
    assert torch.isfinite(outcomes).all() and ((outcomes == 0) | (outcomes == 1)).all()
    target = outcomes.mean(-1)
    # BCE with the mean target equals mean BCE across repeated binary outcomes.
    pointwise = F.binary_cross_entropy_with_logits(success_logits, target, reduction='none')
    bce = pointwise[:, 0].mean() if arm == 'N' else pointwise.mean(1).mean()
    p = success_logits.sigmoid()
    predicted = p[:, 1:] - p[:, :1]
    measured = target[:, 1:] - target[:, :1]
    delta = (predicted - measured).square().mean(1).mean()
    return bce + (delta if arm == 'P' else 0), bce, delta


def logits(model, x):
    shape = x.shape
    return -model(x.reshape(-1, shape[-2], 127))[0][:, -1].reshape(shape[0], shape[1])


def fit(parent, arm, seed, train, selection, config):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    model = load_model(parent)
    assert model.method == 'action_gru'
    buffers = {k: v.clone() for k, v in model.named_buffers()}
    settings = config['training']
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['lr'], weight_decay=settings['weight_decay'])
    generator = torch.Generator().manual_seed(seed + 10000)
    tx, ty = [torch.from_numpy(train[k]) for k in ('x', 'y')]
    vx, vy = [torch.from_numpy(selection[k]) for k in ('x', 'y')]
    best, stale, best_state, best_epoch = float('inf'), 0, None, None
    history, schedules = [], []
    for epoch in range(settings['maximum_epochs'] + 1):
        if epoch:
            model.train()
            order = torch.randperm(len(tx), generator=generator)
            schedules.append(hashlib.sha256(order.numpy().tobytes()).hexdigest())
            for ids in order.split(settings['batch_sources']):
                loss, _, _ = objective(logits(model, tx[ids]), ty[ids], arm)
                assert torch.isfinite(loss), 'Nonfinite loss'
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
                torch.nn.utils.clip_grad_norm_(model.parameters(), settings['gradient_clip'])
                optimizer.step()
        model.eval()
        with torch.inference_mode():
            _, tb, td = objective(logits(model, tx), ty, arm)
            _, vb, vd = objective(logits(model, vx), vy, 'B')
        value = float(vd)
        history.append({'epoch': epoch, 'train_bce': float(tb), 'train_delta_mse': float(td),
                        'selection_bce': float(vb), 'selection_delta_mse': value})
        assert all(np.isfinite(v) for v in history[-1].values())
        if value < best:
            best, stale, best_epoch = value, 0, epoch
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if stale >= settings['patience']:
            break
    model.load_state_dict(best_state)
    assert all(torch.equal(v, buffers[k]) for k, v in model.named_buffers()), 'Normalizer changed'
    return model, {'arm': arm, 'seed': seed, 'best_epoch': best_epoch, 'completed_epoch': epoch,
                   'best_selection_delta_mse': best, 'history': history, 'batch_order_sha256': schedules,
                   'parent_sha256': base.sha(parent), 'normalization_unchanged': True}


def dataset(run, role, config):
    assert role in ('train', 'selection', 'test')
    xs, ys, ids, excluded, hashes = [], [], [], [], {}
    for seed in config[role + '_seeds']:
        folder = run / role / f'episode-{seed}'
        complete = base.read(folder / 'complete.json')
        assert complete['seed'] == seed and complete['phase'] == role
        for name, digest in complete['files'].items():
            path = folder / name
            assert base.sha(path) == digest, f'Changed dataset input: {path}'
            hashes[str(path)] = digest
        hashes[str(folder / 'complete.json')] = base.sha(folder / 'complete.json')
        if not complete['eligible']:
            assert complete['terminal_success'] is True
            excluded.append(seed)
            continue
        with np.load(folder / 'bank_inputs.npz', allow_pickle=False) as data:
            xs.append(data['x'])
        rows = []
        for cid in config['candidate_order']:
            rows.append([float(base.read(folder / f'branch-{s}-{cid}.json')['success'])
                         for s in config['evaluation_streams']])
        assert rows == complete['outcomes']
        ys.append(rows); ids.append(seed)
    assert xs, 'No eligible sources'
    return {'x': np.asarray(xs, np.float32), 'y': np.asarray(ys, np.float32), 'seeds': np.asarray(ids, np.int64),
            'excluded': excluded, 'hashes': hashes}


def verify_frozen(run):
    receipt = base.read(run / 'frozen_models.json')
    assert receipt['test_seen'] is False
    for path, digest in receipt['files'].items():
        assert base.sha(path) == digest, f'Frozen selection changed: {path}'
    return receipt


def train_models(run, config):
    if (run / 'frozen_models.json').exists():
        return verify_frozen(run)
    assert not (run / 'test').exists(), 'Test collection must follow freezing'
    train, selection = [dataset(run, role, config) for role in ('train', 'selection')]
    assert not set(train['seeds']) & set(selection['seeds'])
    output = run / 'models'; output.mkdir(exist_ok=True)
    files, paths, fits = {}, {'F': config['score_models']}, []
    data_hash = hashlib.sha256(json.dumps({**train['hashes'], **selection['hashes']}, sort_keys=True).encode()).hexdigest()
    identity = {'protocol_sha256': base.sha(run / 'protocol.json'), 'data_sha256': data_hash,
                'trainer_sha256': base.sha(__file__)}
    for arm in ('N', 'B', 'P'):
        paths[arm] = []
        for seed, parent in zip(config['training']['seeds'], config['score_models']):
            path, receipt = output / f'{arm}-{seed}.pt', output / f'{arm}-{seed}.json'
            if receipt.exists():
                saved = base.read(receipt)
                assert saved['identity'] == identity and saved['checkpoint_sha256'] == base.sha(path)
            else:
                assert not path.exists(), 'Checkpoint without receipt; preserve for explicit recovery'
                model, saved = fit(parent, arm, seed, train, selection, config)
                payload = torch.load(parent, map_location='cpu', weights_only=False)
                payload['state'] = model.state_dict()
                payload['paired_supervision_identity'] = identity
                temporary = path.with_suffix('.pt.tmp')
                torch.save(payload, temporary); temporary.replace(path)
                saved.update(identity=identity, checkpoint_sha256=base.sha(path))
                base.atomic_json(receipt, saved)
            fits.append(saved); paths[arm].append(str(path))
            files[str(path)] = base.sha(path); files[str(receipt)] = base.sha(receipt)
            print(json.dumps({'fit': arm, 'seed': seed, 'selected_epoch': saved['best_epoch']}), flush=True)
    for member in range(3):
        rows = [fits[a * 3 + member]['batch_order_sha256'] for a in range(3)]
        common = min(map(len, rows))
        assert rows[0][:common] == rows[1][:common] == rows[2][:common]
    constant_rates = selection['y'].mean((0, 2))
    selection_path = run / 'selection.json'
    base.atomic_json(selection_path, {'identity': identity, 'paths': paths,
                                     'constant_choice': int(constant_rates.argmax()),
                                     'constant_selection_rates': constant_rates.tolist(),
                                     'selection_seeds': selection['seeds'].tolist(), 'fits': fits})
    files[str(selection_path)] = base.sha(selection_path)
    for path in config['score_models']: files[path] = base.sha(path)
    files[str(run / 'protocol.json')] = base.sha(run / 'protocol.json')
    receipt = {'test_seen': False, 'frozen_unix': time.time(), 'files': files,
               'development_hashes': {**train['hashes'], **selection['hashes']}, 'identity': identity}
    base.atomic_json(run / 'frozen_models.json', receipt)
    return receipt


def scores(paths, x):
    result = {}
    for arm, members in paths.items():
        values = []
        for path in members:
            model = load_model(path)
            with torch.inference_mode():
                values.append(logits(model, torch.from_numpy(x[None]))[0].numpy())
        array = np.asarray(values)
        assert array.shape == (3, 5) and np.isfinite(array).all()
        result[arm] = {'member_success_logits': array.tolist(), 'choice': int(array.mean(0).argmax()),
                       'member_choices': array.argmax(1).tolist()}
    return result
