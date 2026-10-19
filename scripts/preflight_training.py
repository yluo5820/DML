"""Real-network CUDA parity, resume and throughput gate before research training."""
import argparse
import gc
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from train_can_baselines import prepare_data, released_modules, make_model, objective
from dml_pilot.training import (configure_device, cpu_tree, atomic_torch_save,
                                train_fit, state_hash)
from dml_pilot.engine import atomic_json


def assert_tree_equal(a, b):
    if torch.is_tensor(a):
        if not torch.equal(a, b):
            raise AssertionError('Resume changed tensor state')
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b)
    elif isinstance(a, dict):
        assert set(a) == set(b)
        for k in a:
            assert_tree_equal(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_tree_equal(x, y)
    else:
        assert a == b


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='cuda')
    p.add_argument('--profile-updates', type=int, default=100)
    p.add_argument('--deadline-unix', type=float, required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--scratch', required=True)
    args = p.parse_args()
    if args.profile_updates < 1:
        raise ValueError('Positive profiling length required')
    device = configure_device(args.device)
    config = json.loads(Path('configs/can_diffusion_pilot.json').read_text())
    data, _, details = prepare_data('runs/can-diffusion-natural', config)
    rnd, flow, score = released_modules()
    x, a = data[0][:8], data[1][:8]
    factory = lambda method: make_model(method, rnd, flow)
    loss_fn = lambda m, name, xx, aa, g: objective(m, name, xx, aa, score, g)
    report = {'status': 'running', 'device': str(device), 'data': details,
              'tolerances': {'loss_score_rtol': 1e-4, 'loss_score_atol': 1e-5,
                             'gradient_rtol': 3e-3, 'gradient_atol': 1e-5}, 'methods': {}}
    atomic_json(args.output, report)

    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

    for method in ['RND', 'logpZO']:
        torch.manual_seed(2026)
        model = factory(method)
        original = cpu_tree(model.state_dict())
        g = torch.Generator().manual_seed(123)
        noise, times = torch.randn((8,8,10), generator=g), torch.rand(8, generator=g)
        model.eval()
        cpu_loss = objective(model, method, x, a, score, noise=noise, times=times)
        cpu_loss.backward()
        gradients = {k: p.grad.clone() for k,p in model.named_parameters() if p.grad is not None}
        cpu_risk = (score.RND_UQ(model,a,x) if method == 'RND' else score.logpZO_UQ(model,x,task_name='can')).detach().cpu()
        model.zero_grad(set_to_none=True)
        model.to(device)
        xx, aa = x.to(device), a.to(device)
        loss = objective(model, method, xx, aa, score, noise=noise.to(device), times=times.to(device))
        loss.backward()
        risk = (score.RND_UQ(model,aa,xx) if method == 'RND' else score.logpZO_UQ(model,xx,task_name='can')).detach().cpu()
        torch.testing.assert_close(loss.detach().cpu(), cpu_loss.detach(), rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(risk,cpu_risk,rtol=1e-4,atol=1e-5)
        max_gradient_error = 0.
        for k, param in model.named_parameters():
            if k in gradients:
                grad = param.grad.detach().cpu()
                torch.testing.assert_close(grad,gradients[k],rtol=3e-3,atol=1e-5)
                max_gradient_error = max(max_gradient_error,float((grad-gradients[k]).abs().max()))
        del gradients, original, cpu_loss, loss
        optimizer = torch.optim.Adam(model.predictor.parameters() if method == 'RND' else model.parameters(), lr=1e-4, foreach=False)
        target_before = state_hash(model.target.state_dict()) if method == 'RND' else None
        # Warm up before measuring real updates, including synchronization overhead.
        for _ in range(5):
            model.train(); optimizer.zero_grad(set_to_none=True)
            loss_fn(model,method,xx,aa,None).backward(); optimizer.step()
        sync(); start = time.perf_counter()
        for _ in range(args.profile_updates):
            optimizer.zero_grad(set_to_none=True)
            value = loss_fn(model,method,xx,aa,None)
            if not torch.isfinite(value):
                raise RuntimeError('Nonfinite profiling loss')
            value.backward(); optimizer.step()
            float(value.detach())  # Match the real trainer's synchronized loss logging.
        sync(); step_seconds = (time.perf_counter()-start)/args.profile_updates
        model.eval(); sync(); start = time.perf_counter()
        vg = torch.Generator(device=device).manual_seed(991)
        with torch.no_grad():
            for j in range(0,len(data[3]),8):
                float(loss_fn(model,method,data[3][j:j+8].to(device),data[4][j:j+8].to(device),vg))
        sync(); validation_seconds = time.perf_counter()-start
        if method == 'RND':
            assert target_before == state_hash(model.target.state_dict())
        with tempfile.TemporaryDirectory(dir=args.scratch) as temp:
            start = time.perf_counter()
            atomic_torch_save({'model': cpu_tree(model.state_dict()), 'best_model': cpu_tree(model.state_dict()),
                               'optimizer': cpu_tree(optimizer.state_dict())}, Path(temp)/'write.pt')
            checkpoint_seconds = time.perf_counter()-start
            # Reload a trained device checkpoint on CPU and compare risk scores.
            saved = torch.load(Path(temp)/'write.pt',map_location='cpu',weights_only=False)
            with torch.no_grad():
                expected = (score.RND_UQ(model,aa,xx) if method=='RND' else score.logpZO_UQ(model,xx,task_name='can')).cpu()
            model.cpu().load_state_dict(saved['model'])
            actual = score.RND_UQ(model,a,x) if method=='RND' else score.logpZO_UQ(model,x,task_name='can')
            torch.testing.assert_close(actual,expected,rtol=1e-4,atol=1e-5)
            del saved
        del model, optimizer, value
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        # Exercise production checkpoint code on the actual released architecture.
        with tempfile.TemporaryDirectory(dir=args.scratch) as temp:
            common = dict(device=device, steps=4, budgets=[2,4], batch_size=8,
                          validation_every=2, checkpoint_every=2)
            train_fit(factory,loss_fn,method,17,data,Path(temp)/'full','preflight',**common)
            calls=[]
            train_fit(factory,loss_fn,method,17,data,Path(temp)/'resume','preflight',
                      should_stop=lambda: calls.append(1) or len(calls)==4,**common)
            train_fit(factory,loss_fn,method,17,data,Path(temp)/'resume','preflight',resume=True,**common)
            full = torch.load(Path(temp)/'full/resume.pt',map_location='cpu',weights_only=False)
            resumed = torch.load(Path(temp)/'resume/resume.pt',map_location='cpu',weights_only=False)
            for key in ['model','optimizer','best_model','rng','trace','best_step']:
                assert_tree_equal(full[key],resumed[key])
            del full,resumed
        # Includes worst-case validation and regular/budget checkpoint saves.
        estimate = 3*(10000*step_seconds + 201*validation_seconds + 50*checkpoint_seconds)
        report['methods'][method] = {'loss_and_score_parity': True, 'cpu_export_reload': True,
            'resume_exact': True, 'target_unchanged': method == 'RND',
            'max_gradient_absolute_error': max_gradient_error, 'seconds_per_update': step_seconds,
            'seconds_per_validation': validation_seconds, 'seconds_per_checkpoint': checkpoint_seconds,
            'estimated_three_fit_seconds': estimate}
        atomic_json(args.output, report)
        gc.collect()
    estimate = sum(row['estimated_three_fit_seconds'] for row in report['methods'].values())
    remaining = args.deadline_unix-time.time()
    # Node-local write speed is not persistent storage speed. The batch script
    # points scratch at the results filesystem for this gate's I/O measurements.
    report.update(estimated_training_seconds=estimate, remaining_seconds=remaining,
                  required_headroom_fraction=.2, status='passed' if estimate <= .8*remaining else 'budget_rejected')
    atomic_json(args.output, report)
    if report['status'] != 'passed':
        raise RuntimeError('Profile does not fit the remaining allocation with 20% headroom')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
