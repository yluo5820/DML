#!/usr/bin/env python3
"""Matched, information-equivalent action-coordinate development comparison."""
import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from loss_strength_probe import Detector as ContextModel


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest_state(state):
    h = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        h.update(name.encode()); h.update(tensor.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def write(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


class Head(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(112, width), nn.ReLU(),
                                 nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def matched_heads(seed, width, offset):
    torch.manual_seed(seed + offset)
    absolute = Head(width)
    relative = copy.deepcopy(absolute)
    with torch.no_grad():
        relative.net[0].weight[:, 64:88] += absolute.net[0].weight[:, 88:112]
    return {'absolute': absolute, 'relative': relative}


def positions(x):
    assert x.shape[1:] == (5, 6, 127)
    # All history before the intervention and all current observations are common.
    assert np.array_equal(x[:, :, :-1], np.repeat(x[:, :1, :-1], 5, axis=1))
    assert np.array_equal(x[:, :, -1, :46], np.repeat(x[:, :1, -1, :46], 5, axis=1))
    assert np.array_equal(x[:, :, -1, -1], np.repeat(x[:, :1, -1, -1], 5, axis=1))
    return x[:, :, -1, 46:126].reshape(-1, 5, 8, 10)[..., :3].reshape(-1, 5, 24)


def action_coordinates(pos, mean, scale):
    pos = pos.astype(np.float64)
    nominal = (pos[:, 0] - mean) / scale
    absolute = (pos - mean) / scale
    relative = (pos - pos[:, :1]) / scale
    assert np.allclose(absolute, nominal[:, None] + relative, atol=1e-12, rtol=0)
    assert np.array_equal(relative[:, 0], np.zeros_like(relative[:, 0]))
    return nominal.astype(np.float32), absolute.astype(np.float32), relative.astype(np.float32)


def build_features(context, pos, norms, cfg):
    context = ((context - norms['context_mean']) / norms['context_scale']).astype(np.float32)
    nominal, absolute, relative = action_coordinates(pos, norms['nominal_mean'], cfg['physical_scale_m'])
    common = np.concatenate([context, nominal], axis=-1)
    common = np.repeat(common[:, None], 5, axis=1)
    return {r: np.concatenate([common, a], axis=-1).astype(np.float32)
            for r, a in [('absolute', absolute), ('relative', relative)]}


def losses(logits, outcomes):
    target = outcomes.mean(-1)
    p = logits.sigmoid()
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction='none').mean(1).mean()
    delta = ((p[:, 1:] - p[:, :1]) - (target[:, 1:] - target[:, :1])).square().mean(1).mean()
    return bce + delta, bce, delta


def summarize(logits, outcomes):
    p = torch.sigmoid(torch.as_tensor(logits)).numpy()
    q = outcomes.mean(-1)
    delta = p[:, 1:] - p[:, :1]
    target = q[:, 1:] - q[:, :1]
    choice = np.argmax(logits, axis=1)
    conc = []; pairs = score_ties = 0
    for qi, li in zip(q, logits):
        values = []
        for a in range(5):
            for b in range(a + 1, 5):
                if qi[a] == qi[b]:
                    continue
                pairs += 1
                score_ties += int(li[a] == li[b])
                values.append(.5 if li[a] == li[b] else float((qi[a] - qi[b]) * (li[a] - li[b]) > 0))
        if values:
            conc.append(float(np.mean(values)))
    return {'difference_mse': float(np.mean((delta - target) ** 2)),
            'effect_rms': float(np.sqrt(np.mean(delta ** 2))),
            'bce': float(np.mean(np.logaddexp(0, logits.astype(np.float64)) - q * logits)),
            'choices': np.bincount(choice, minlength=5).tolist(),
            'selected_success_descriptive': float(q[np.arange(len(q)), choice].mean()),
            'nominal_success': float(q[:, 0].mean()),
            'concordance': float(np.mean(conc)) if conc else None,
            'concordance_sources': len(conc), 'unequal_mean_pairs': pairs, 'score_ties': score_ties}


def fit(initial, x, y, cfg, phase, seed, vx=None, vy=None):
    model = copy.deepcopy(initial)
    settings = cfg[phase]
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['lr'], weight_decay=settings['weight_decay'])
    generator = torch.Generator().manual_seed(seed + 10000)
    history = []; orders = []; best = float('inf'); stale = 0; best_state = None
    updates = 0; clip_events = 0; maximum_gradient_norm = 0.0
    last = settings['updates'] if phase == 'fit16' else settings['maximum_epochs']
    for step in range(last + 1):
        if step:
            if phase == 'fit16':
                ids_list = [torch.arange(len(x))]
            else:
                order = torch.randperm(len(x), generator=generator)
                orders.append(hashlib.sha256(order.numpy().tobytes()).hexdigest())
                ids_list = order.split(settings['batch_sources'])
            for ids in ids_list:
                loss = losses(model(x[ids]), y[ids])[0]
                assert torch.isfinite(loss)
                optimizer.zero_grad(set_to_none=True); loss.backward()
                assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
                norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['gradient_clip']))
                maximum_gradient_norm = max(maximum_gradient_norm, norm)
                clip_events += int(norm > cfg['gradient_clip'])
                optimizer.step(); updates += 1
        if phase == 'fit16' and step not in settings['record_updates']:
            continue
        with torch.inference_mode():
            row = {'step': step, 'updates': updates, 'train': summarize(model(x).numpy(), y.numpy())}
            if phase == 'development':
                row['selection'] = summarize(model(vx).numpy(), vy.numpy())
        history.append(row)
        if phase == 'development':
            value = row['selection']['difference_mse']
            if value < best:
                best = value; best_step = step; stale = 0; best_state = copy.deepcopy(model.state_dict())
            else:
                stale += 1
            if stale >= settings['patience']:
                break
    if phase == 'development':
        model.load_state_dict(best_state)
    else:
        assert vx is None and vy is None and updates == settings['updates']
        best_step = last  # Fixed final training iterate, not model selection.
    return model, {'phase': phase, 'selected_step': best_step, 'last_step': step,
                   'updates': updates, 'history': history, 'batch_orders': orders,
                   'clip_events': clip_events, 'maximum_gradient_norm': maximum_gradient_norm,
                   'initial_state_sha256': digest_state(initial.state_dict())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text()); cfg_raw_sha = sha(args.config)
    assert cfg['difference_weight'] == 1.0
    assert cfg['representations'] == ['absolute', 'relative'] and cfg['seeds'] == [11, 22, 33]
    manifest = json.loads((args.inputs / 'manifest.json').read_text())
    for name, digest in manifest['files'].items():
        assert sha(args.inputs / name) == digest, name
    with np.load(args.inputs / 'development.npz', allow_pickle=False) as f:
        assert not any('test' in k for k in f.files)
        assert f['train_seeds'].tolist() == list(range(28000, 28128))
        assert f['selection_seeds'].tolist() == list(range(28200, 28232))
        data = {k: f[k].copy() for k in ['train_x', 'train_y', 'selection_x', 'selection_y']}
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    started = time.time(); out = args.output; out.mkdir(parents=True, exist_ok=True)
    identity = {'config_sha256': cfg_raw_sha, 'input_manifest_sha256': sha(args.inputs / 'manifest.json'),
                'source_sha256': sha(__file__), 'context_module_sha256': sha(Path(__file__).with_name('loss_strength_probe.py'))}
    if (out / 'identity.json').exists():
        assert json.loads((out / 'identity.json').read_text()) == identity
    else:
        write(out / 'identity.json', identity)
    report = {'identity': identity, 'source_counts': {'train': 128, 'selection': 32, 'fit16': 16},
              'members': {}, 'initialization': {}, 'ensembles': {}}
    pred = {'absolute': {'train': [], 'selection': []}, 'relative': {'train': [], 'selection': []}}
    pos = {r: positions(data[r + '_x']) for r in ['train', 'selection']}
    for seed in cfg['seeds']:
        parent_path = args.inputs / f'parent-{seed}.pt'
        before = sha(parent_path)
        parent = torch.load(parent_path, map_location='cpu', weights_only=False)
        context_model = ContextModel(parent['hidden'], parent['norm'])
        context_model.load_state_dict(parent['state']); context_model.eval()
        context = {}
        for role in ['train', 'selection']:
            # Only the nominal candidate supplies the causal common history.
            xx = torch.from_numpy(data[role + '_x'][:, 0])
            with torch.inference_mode():
                h = context_model.encoder((xx - context_model.mean) / context_model.scale)
                h, _ = context_model.recurrent(torch.cat([h, context_model.future(h)], dim=-1))
                context[role] = h[:, -1].numpy()
        norms = {'context_mean': context['train'].mean(0, dtype=np.float64),
                 'context_scale': np.maximum(context['train'].std(0, dtype=np.float64), cfg['context_scale_floor']),
                 'nominal_mean': pos['train'][:, 0].mean(0, dtype=np.float64)}
        features = {r: build_features(context[r], pos[r], norms, cfg) for r in context}
        np.savez_compressed(out / f'features-{seed}.npz', **norms,
                            **{r + '_' + rep: a for r, v in features.items() for rep, a in v.items()})
        initials = matched_heads(seed, cfg['head_width'], cfg['head_seed_offset'])
        counts = {r: sum(p.numel() for p in m.parameters()) for r, m in initials.items()}
        assert counts['absolute'] == counts['relative'] == 11457
        errors = {}
        for role in features:
            with torch.inference_mode():
                la = initials['absolute'](torch.from_numpy(features[role]['absolute']))
                lr = initials['relative'](torch.from_numpy(features[role]['relative']))
            errors[role] = float((la - lr).abs().max())
            assert torch.allclose(la, lr, atol=2e-5, rtol=2e-5)
        report['initialization'][str(seed)] = {'parameters_per_head': counts, 'prediction_max_difference': errors,
                                              'parent_sha256': before}
        for rep in cfg['representations']:
            initial = initials[rep]
            torch.save(initial.state_dict(), out / f'initial-{rep}-{seed}.pt')
            x = torch.from_numpy(features['train'][rep]); y = torch.from_numpy(data['train_y'])
            vx = torch.from_numpy(features['selection'][rep]); vy = torch.from_numpy(data['selection_y'])
            for phase in ['fit16', 'development']:
                key = f'{phase}-{rep}-{seed}'; receipt_path = out / f'{key}.json'; checkpoint = out / f'{key}.pt'
                if receipt_path.exists():
                    receipt = json.loads(receipt_path.read_text()); assert receipt['identity'] == identity
                    assert receipt['checkpoint_sha256'] == sha(checkpoint)
                    model = copy.deepcopy(initial); model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=False))
                else:
                    if phase == 'fit16':
                        model, receipt = fit(initial, x[:16], y[:16], cfg, phase, seed)
                    else:
                        model, receipt = fit(initial, x, y, cfg, phase, seed, vx, vy)
                    torch.save(model.state_dict(), checkpoint)
                    receipt.update(identity=identity, checkpoint_sha256=sha(checkpoint), representation=rep, seed=seed)
                    write(receipt_path, receipt)
                assert receipt['initial_state_sha256'] == digest_state(initial.state_dict())
                if phase == 'development':
                    with torch.inference_mode():
                        pred[rep]['train'].append(model(x).numpy()); pred[rep]['selection'].append(model(vx).numpy())
                report['members'][key] = {k: v for k, v in receipt.items() if k not in ['history', 'batch_orders']}
                report['members'][key]['selected_metrics'] = next(h for h in receipt['history'] if h['step'] == receipt['selected_step'])
                print(key, 'complete', flush=True)
                write(out / 'status.json', {'phase': 'running', 'last_completed': key, 'completed_fits': len(report['members'])})
        assert sha(parent_path) == before
        ra = json.loads((out / f'development-absolute-{seed}.json').read_text())
        rr = json.loads((out / f'development-relative-{seed}.json').read_text())
        n = min(len(ra['batch_orders']), len(rr['batch_orders']))
        assert ra['batch_orders'][:n] == rr['batch_orders'][:n]
    for rep in cfg['representations']:
        report['ensembles'][rep] = {}
        for role in ['train', 'selection']:
            arr = np.stack(pred[rep][role]); np.save(out / f'predictions-{role}-{rep}.npy', arr)
            report['ensembles'][rep][role] = summarize(arr.mean(0), data[role + '_y'])
    report['zero_effect_mse'] = {r: float(np.mean((data[r + '_y'].mean(-1)[:, 1:] - data[r + '_y'].mean(-1)[:, :1]) ** 2)) for r in ['train', 'selection']}
    report['primary_development_difference'] = report['ensembles']['relative']['selection']['difference_mse'] - report['ensembles']['absolute']['selection']['difference_mse']
    report['elapsed_seconds'] = time.time() - started; report['complete'] = True
    assert len(report['members']) == 12
    write(out / 'results.json', report); write(out / 'status.json', {'phase': 'complete', 'completed_fits': 12, 'elapsed_seconds': report['elapsed_seconds']})
    print('COMPLETE', report['elapsed_seconds'], flush=True)


if __name__ == '__main__':
    main()
