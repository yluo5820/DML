"""Deterministic single-device training with atomic, complete resume state."""
import copy
import hashlib
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from .engine import atomic_json


def configure_device(device):
    device = torch.device(device)
    if device.type not in ('cpu', 'cuda'):
        raise ValueError('Only CPU and CUDA are supported')
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; refusing CPU fallback')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return device


def cpu_tree(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_tree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(v) for v in value)
    return copy.deepcopy(value)


def atomic_torch_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    try:
        with temporary.open('wb') as f:
            torch.save(value, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def sha256_file(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def state_hash(state):
    result = hashlib.sha256()
    for key, value in sorted(state.items()):
        result.update(key.encode())
        result.update(value.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def rng_state(sampler):
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'sampler': copy.deepcopy(sampler.bit_generator.state),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None}


def restore_rng(state, sampler):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    sampler.bit_generator.state = state['sampler']
    torch.set_rng_state(state['torch'])
    if state['cuda'] is not None:
        torch.cuda.set_rng_state_all(state['cuda'])


def train_fit(factory, objective, method, seed, data, output, identity, *,
              device='cpu', steps=600, batch_size=8, budgets=None,
              validation_every=50, checkpoint_every=250, resume=False,
              should_stop=lambda: False, compact_completed=False):
    """Resume at a completed update boundary; validation uses a private RNG.

    A checkpoint owns current and best model weights, optimizer, all RNG state,
    accumulated losses and trace. Budget exports can be reconstructed from it.
    Caller owns an exclusive run-directory lock and supplies a data/code identity.
    """
    device = configure_device(device)
    budgets = sorted(set(budgets or [steps]))
    if (steps < 1 or batch_size < 1 or validation_every < 1 or checkpoint_every < 1
            or budgets[-1] != steps or budgets[0] < 1):
        raise ValueError('Invalid training schedule')
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out/'resume.pt'
    schedule = {'identity': identity, 'method': method, 'seed': seed, 'steps': steps,
                'budgets': budgets, 'batch_size': batch_size, 'device': str(device),
                'validation_every': validation_every, 'checkpoint_every': checkpoint_every}
    saved = None
    if checkpoint.exists():
        if not resume:
            raise ValueError('Existing training state requires --resume')
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        if saved.get('schema') != 1 or saved['schedule'] != schedule:
            raise ValueError('Cannot resume: code, data, runtime or training schedule changed')
        for budget, row in saved['budget_results'].items():
            if sha256_file(out/f'budget-{budget}.pt') != row['checkpoint_sha256']:
                raise ValueError('Budget checkpoint changed')
        if saved.get('completed'):
            return {'complete': True, 'step': saved['step'], 'budget_results': saved['budget_results'],
                    'seconds': saved['seconds']}
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    sampler = np.random.default_rng(seed)
    model = factory(method).to(device)
    parameters = model.predictor.parameters() if method == 'RND' else model.parameters()
    optimizer = torch.optim.Adam(parameters, lr=1e-4, foreach=False)
    train_x, train_a, groups, val_x, val_a = data
    train_x, train_a, val_x, val_a = [x.to(device) for x in (train_x, train_a, val_x, val_a)]
    state = {'schema': 1, 'schedule': schedule, 'step': 0, 'validated_step': -1,
             'best_loss': float('inf'), 'best_step': None, 'best_model': None,
             'trace': [], 'loss_sum': 0., 'loss_count': 0, 'seconds': 0.,
             'budget_results': {}, 'target_hash': state_hash(model.target.state_dict()) if method == 'RND' else None}
    if saved is not None:
        state = saved
        model.load_state_dict(state.pop('model'))
        optimizer.load_state_dict(state.pop('optimizer'))
        restore_rng(state.pop('rng'), sampler)
    elif any(out.iterdir()):
        raise ValueError('Orphan fit artifacts without resume state')
    start = time.perf_counter()
    elapsed_before = state['seconds']

    def save():
        state['seconds'] = elapsed_before + time.perf_counter()-start
        atomic_torch_save({**state, 'model': cpu_tree(model.state_dict()),
                           'optimizer': cpu_tree(optimizer.state_dict()),
                           'rng': rng_state(sampler)}, checkpoint)
        atomic_json(out/'trace.json', state['trace'])

    def export_budget():
        step = state['step']
        path = out/f'budget-{step}.pt'
        atomic_torch_save({'model': state['best_model'], 'method': method, 'seed': seed,
                           'step': state['best_step'], 'budget': step}, path)
        state['budget_results'][str(step)] = {
            'method': method, 'seed': seed, 'updates': step,
            'best_step': state['best_step'], 'validation_loss': state['best_loss'],
            'initial_validation_loss': state['trace'][0]['validation_loss'],
            'checkpoint_sha256': sha256_file(path), 'seconds': elapsed_before+time.perf_counter()-start,
            'random_target_unchanged': method == 'RND'}

    while True:
        step = state['step']
        if state['validated_step'] != step and (step % validation_every == 0 or step in budgets):
            model.eval()
            generator = torch.Generator(device=device).manual_seed(991)
            with torch.no_grad():
                losses = [float(objective(model, method, val_x[j:j+8], val_a[j:j+8], generator))
                          for j in range(0, len(val_x), 8)]
            value = float(np.average(losses, weights=[len(val_x[j:j+8]) for j in range(0, len(val_x), 8)]))
            if not np.isfinite(value):
                raise RuntimeError('Nonfinite validation objective')
            row = {'step': step, 'validation_loss': value,
                   'train_loss': state['loss_sum']/state['loss_count'] if state['loss_count'] else None}
            state['trace'].append(row)
            state['validated_step'] = step
            state['loss_sum'], state['loss_count'] = 0., 0
            if value < state['best_loss']:
                state.update(best_loss=value, best_step=step, best_model=cpu_tree(model.state_dict()))
            print({'method': method, 'seed': seed, **row}, flush=True)
        if step in budgets and str(step) not in state['budget_results']:
            if method == 'RND' and state_hash(model.target.state_dict()) != state['target_hash']:
                raise RuntimeError('Frozen RND target changed')
            export_budget()
            save()
        stop = should_stop()
        if stop or step == steps:
            save()
            if step == steps and compact_completed:
                # A completed fixed schedule needs no optimizer state. Preserve every
                # budget's exported weights and a hash-checked completion receipt.
                receipt = {k: v for k, v in state.items() if k != 'best_model'}
                atomic_torch_save({**receipt, 'completed': True}, checkpoint)
            return {'complete': step == steps, 'step': step, 'budget_results': state['budget_results'],
                    'seconds': state['seconds']}
        if step % checkpoint_every == 0:
            save()
        ids = [int(sampler.choice(groups[int(sampler.integers(len(groups)))])) for _ in range(batch_size)]
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = objective(model, method, train_x[ids], train_a[ids], None)
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite training objective')
        loss.backward()
        optimizer.step()
        state['loss_sum'] += float(loss.detach())
        state['loss_count'] += 1
        state['step'] += 1
