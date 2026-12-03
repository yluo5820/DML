"""Full-size visual model engineering on a local CPU or Apple GPU.

Uses only reserved, already collected engineering images. It does not fit a
scientific baseline. No automatic device fallback or smaller architecture.
"""
from __future__ import annotations
import argparse
from contextlib import nullcontext
import gc
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from dml_pilot.paper_baselines.visual_world_model import load_encoder, build_predictor, sha256
from dml_pilot.paper_baselines.foresight import CausalFailureTransformer
from dml_pilot.paper_baselines.fierce_adaptation import ProgressRiskEvaluator
from dml_pilot.paper_baselines.fierce import episode_failure_loss


def atomic(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', choices=['mps', 'cpu'], required=True)
    p.add_argument('--precision', choices=['float32', 'bfloat16'], default='float32')
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--rgb-run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    status = {'state': 'running', 'phase': 'inputs', 'engineering_only': True,
              'pid': os.getpid(), 'device': a.device, 'precision': a.precision}

    def phase(name):
        status.update(phase=name, updated_unix=time.time())
        atomic(a.output/'status.json', status)
        print(name, flush=True)

    def sync():
        if a.device == 'mps': torch.mps.synchronize()

    def clean():
        gc.collect()
        if a.device == 'mps': torch.mps.empty_cache()

    def context():
        return torch.autocast(a.device, dtype=torch.bfloat16) if a.precision == 'bfloat16' else nullcontext()

    try:
        phase('inputs')
        if a.device == 'mps' and not torch.backends.mps.is_available():
            raise RuntimeError('MPS unavailable; run with graphics/device access, do not infer CPU fallback')
        if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK', '0') != '0':
            raise RuntimeError('Disable implicit MPS CPU fallback for this measurement')
        torch.set_num_threads(4); torch.manual_seed(2026110601)
        torch.use_deterministic_algorithms(True)
        expected = '0b5e3c4bf77a473cd8c61d32fbd87b28cdbba043fb3b8267f3b8bcfb1d5b9e6b'
        assert sha256(a.checkpoint) == expected
        arrays = [np.load(a.rgb_run/f'engineering-{s}.npz') for s in (61990, 61991)]
        input_hashes = {f'engineering-{s}.npz': sha256(a.rgb_run/f'engineering-{s}.npz') for s in (61990, 61991)}
        phase('encoder_load')
        t0 = time.monotonic()
        encoder = load_encoder(a.source, a.checkpoint).to(a.device).eval()
        encoder_count = sum(x.numel() for x in encoder.parameters())
        load_seconds = time.monotonic() - t0
        phase('encoder_forward')
        images = torch.from_numpy(np.stack([x['rgb'][:9] for x in arrays])).to(a.device)
        t0 = time.monotonic()
        with context():
            encoded = encoder(images)
            repeated = encoder(images[:, :1])
        sync(); encode_seconds = time.monotonic() - t0
        torch.testing.assert_close(encoded[:, :1], repeated, atol=0, rtol=0)
        latents = encoded.detach().cpu()
        np.savez_compressed(a.output/'encoded-engineering.npz', latents=latents.numpy())
        del encoder, images, encoded, repeated; clean()
        atomic(a.output/'encoder.json', {'passed':True,'parameters':encoder_count,
            'checkpoint_sha256':expected,'load_seconds':load_seconds,
            'twenty_frames_seconds':encode_seconds,'exact_frame_locality':True})
        phase('predictor_training')
        model = build_predictor(a.source).to(a.device)
        predictor_count = sum(x.numel() for x in model.parameters())
        z = latents.to(a.device)
        commands = torch.from_numpy(np.stack([x['commands'][:8] for x in arrays])).to(a.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-5, betas=(.9,.999), weight_decay=.04)
        timings, losses = [], []
        for j in range(3):
            t0 = time.monotonic(); optimizer.zero_grad(set_to_none=True)
            with context(): loss, parts = model.teacher_and_autoregressive_loss(z, commands)
            if not torch.isfinite(loss): raise ValueError('Nonfinite local predictor loss')
            loss.backward()
            gradients = [v.grad for v in model.parameters() if v.grad is not None]
            if not gradients or not all(torch.isfinite(g).all() for g in gradients):
                raise ValueError('Nonfinite or missing local predictor gradient')
            optimizer.step(); sync()
            timings.append(time.monotonic()-t0); losses.append(float(loss.detach().cpu()))
            atomic(a.output/'training-steps.json', {'seconds':timings,'loss':losses,'engineering_only':True})
        del optimizer; clean()
        phase('predictor_causality_and_chunk_adapter')
        model.eval()
        with torch.no_grad(), context():
            original = model(z[:,:8], commands)
            changed = z[:,:8].clone(); changed[:,3:] += 10
            changed_a = commands.clone(); changed_a[:,3:] += 1
            later = model(changed, changed_a)
            torch.testing.assert_close(original[:,:3], later[:,:3], atol=0, rtol=0)
            # Real six-command prefixes from the two reserved sources. The
            # second is an engineering candidate only, not a policy-bank trial.
            candidates = torch.from_numpy(np.stack([x['commands'][8:14] for x in arrays])).to(a.device)
            branch = model.candidate_prefixes(z[0,:8], commands[0,:7], candidates)
            reverse = model.candidate_prefixes(z[0,:8], commands[0,:7], candidates.flip(0)).flip(0)
            torch.testing.assert_close(branch, reverse, atol=0, rtol=0)
            altered = candidates.clone(); altered[0,-1,0] += .05
            perturbed = model.candidate_prefixes(z[0,:8], commands[0,:7], altered)
            torch.testing.assert_close(branch[:,:-1], perturbed[:,:-1], atol=0, rtol=0)
            torch.testing.assert_close(branch[1], perturbed[1], atol=0, rtol=0)
            delta = float((branch[0,-1]-perturbed[0,-1]).abs().max().cpu())
            assert delta > 0
        predicted = original.mean(2).detach().float()
        observed = z[:,:8].mean(2).detach().float()
        del model, original, later, changed, changed_a, branch, reverse, perturbed, z; clean()
        phase('local_readouts')
        head = CausalFailureTransformer(activation='gelu').to(a.device)
        fierce = ProgressRiskEvaluator().to(a.device)
        valid = torch.ones((2,8),device=a.device,dtype=torch.bool)
        success = torch.tensor([0.,1.],device=a.device)  # synthetic gradient check only
        out = fierce(observed,predicted,torch.ones((2,8),device=a.device),valid)
        loss = episode_failure_loss(head(predicted,valid),success,valid) + episode_failure_loss(out['risk_logits'],success,valid)
        loss.backward(); sync()
        assert all(torch.isfinite(v.grad).all() for m in (head,fierce) for v in m.parameters() if v.grad is not None)
        verification = {'passed':True,'device':a.device,'precision':a.precision,
            'torch':torch.__version__,'implicit_cpu_fallback':False,'engineering_only':True,
            'scientific_model_trained':False,'input_hashes':input_hashes,
            'encoder_parameters':encoder_count,'predictor_parameters':predictor_count,
            'predictor_step_seconds':timings,'exact_predictor_causality':True,
            'exact_candidate_order_and_isolation':True,'last_command_effect_max':delta,
            'local_readout_backward_passed':True}
        atomic(a.output/'verification.json',verification)
        status.update(state='complete',passed=True);phase('complete')
    except BaseException as error:
        status.update(state='failed',error_type=type(error).__name__,error=str(error))
        atomic(a.output/'status.json',status)
        raise


if __name__ == '__main__': main()
