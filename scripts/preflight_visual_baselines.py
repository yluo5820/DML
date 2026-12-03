"""Bounded engineering only: exact RGB replay and full-size visual training step.

No fitted scientific model or performance claim is produced by this program.
The two fixed engineering sources are excluded from any later scientific split.
"""
from __future__ import annotations
import argparse
import gc
import json
from pathlib import Path
import pickle
import time

import numpy as np
import torch

from dml_pilot.paper_baselines.visual_world_model import load_encoder, build_predictor, sha256, REVISION
from dml_pilot.paper_baselines.visual_data import AlignedTrajectory
from dml_pilot.paper_baselines.foresight import CausalFailureTransformer
from dml_pilot.paper_baselines.fierce_adaptation import ProgressRiskEvaluator, masked_progress_loss
from dml_pilot.paper_baselines.fierce import episode_failure_loss
from mulligan_runtime import SquareState, ReferencePolicy, seed_for, atomic_json, flatten, digest


class VisualSquare(SquareState):
    def __init__(self):
        super().__init__()
        # Recompute camera geometry on SEPARATE data, giving rendering a
        # canonical input without forwarding the live physics state.
        self.visual_data = self.mj.MjData(self.raw.sim.model._model)
        self.renderer = self.mj.Renderer(self.raw.sim.model._model, height=256, width=256)
        self.renderer_warmed = False

    def rgb(self):
        before = self.integration().copy()
        self.mj.mj_setState(self.raw.sim.model._model, self.visual_data, before, self.spec)
        self.mj.mj_forward(self.raw.sim.model._model, self.visual_data)
        self.renderer.update_scene(self.visual_data, camera='agentview')
        if not self.renderer_warmed:
            # A macOS diagnostic isolated a first-draw graphics transient:
            # later nine identical-state renders matched exactly across restore.
            # Prime once before recording anything; do not relax pixel equality.
            self.renderer.render()
            self.renderer_warmed = True
        # mujoco.Renderer returns top-down RGB, unlike raw sim.render.
        rgb = np.ascontiguousarray(self.renderer.render())
        np.testing.assert_array_equal(before, self.integration())
        assert rgb.dtype == np.uint8 and rgb.shape == (256, 256, 3)
        return rgb


def collect_engineering(inputs, output, device):
    policy = ReferencePolicy(inputs / 'divl/seed-1', device=device)
    identity = sha256(inputs / 'divl/seed-1/policy.pt')
    env = VisualSquare()
    records, trajectories = [], []
    try:
        for source in (61990, 61991):
            start = time.monotonic()
            obs = env.reset(source)
            snapshot = env.snapshot()
            frames, commands, states, observations = [env.rgb()], [], [env.integration().copy()], [obs.copy()]
            for query in range(3):
                bank = policy.bank(np.array([obs]), [seed_for('visual-engineering-v1', source, query)], n=32)
                choice = int(bank['choices'][0])
                for action in bank['commands'][0, choice]:
                    result = env.commands(np.array([action]))
                    if not result['trace']: break
                    commands.append(result['trace'][0][1]); states.append(env.integration().copy())
                    obs = result['obs']; observations.append(obs.copy()); frames.append(env.rgb())
                    if result['success']: break
                if env.raw._check_success(): break
            if len(commands) < 8:
                raise RuntimeError(f'Engineering source {source} terminated before the eight-step check; do not replace it silently')
            target = output / f'engineering-{source}.npz'
            np.savez_compressed(target, rgb=np.array(frames), commands=np.array(commands),
                steps=np.arange(len(frames)), integration=np.array(states), policy_inputs=np.array(observations))
            with (output / f'snapshot-{source}.pkl').open('xb') as stream:
                pickle.dump(snapshot, stream)
            # Rendering cannot alter subsequent physics, controls or low-dimensional policy input.
            for render in (False, True):
                env.restore(snapshot)
                if render: np.testing.assert_array_equal(env.rgb(), frames[0])
                for j, command in enumerate(commands):
                    result = env.commands(np.array([command]))
                    np.testing.assert_array_equal(env.integration(), states[j + 1])
                    np.testing.assert_array_equal(result['obs'], observations[j + 1])
                    if render: np.testing.assert_array_equal(env.rgb(), frames[j + 1])
            trajectory = AlignedTrajectory(source, np.array(frames), np.array(commands),
                np.arange(len(frames)), bool(env.raw._check_success()),
                'native Square-Narrow OSC relative pose xyz/axis-angle + gripper, 20 Hz, simulator command units', identity).validate()
            records.append({'source': source, 'executed_steps': len(commands),
                'exact_render_no_render_replay': True, 'exact_pixel_replay': True,
                'camera_warmup_draws_before_recording': 1,
                'elapsed_seconds': time.monotonic() - start, 'file_sha256': sha256(target),
                'bytes': target.stat().st_size, 'model_xml_sha256': env.model_hash,
                'continuation_sha256': identity})
            trajectories.append(trajectory)
    finally:
        env.renderer.close()
        env.env.close()
    del policy
    gc.collect()
    if device == 'cuda': torch.cuda.empty_cache()
    atomic_json(output / 'rgb-verification.json', {'passed': True, 'engineering_only': True, 'sources': records})
    return trajectories


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--vjepa-source', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--rgb-only', action='store_true')
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    atomic_json(a.output / 'status.json', {'state': 'running', 'phase': 'rgb_replay', 'engineering_only': True})
    trajectories = collect_engineering(a.inputs, a.output, a.device)
    if a.rgb_only:
        atomic_json(a.output / 'status.json', {'state': 'rgb_passed', 'full_visual_preflight_passed': False})
        return
    if a.device != 'cuda' or a.checkpoint is None:
        raise ValueError('Full-size engineering requires allocated CUDA and the explicit public checkpoint')
    torch.manual_seed(2026110301)
    torch.cuda.reset_peak_memory_stats()
    atomic_json(a.output / 'status.json', {'state': 'running', 'phase': 'encoder_load', 'engineering_only': True})
    encoder = load_encoder(a.vjepa_source, a.checkpoint).to('cuda').eval()
    rgb = torch.from_numpy(np.stack([t.rgb[:9] for t in trajectories])).to('cuda')
    t0 = time.monotonic()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        latents = encoder(rgb)
        # Independent per-frame path must be identical, with fixed microbatch=1.
        prefix = encoder(rgb[:, :2])
    torch.testing.assert_close(prefix, latents[:, :2], atol=0, rtol=0)
    torch.cuda.synchronize()
    encode_seconds = time.monotonic() - t0
    atomic_json(a.output / 'encoder-verification.json', {
        'passed': True, 'checkpoint_sha256': sha256(a.checkpoint),
        'checkpoint_bytes': a.checkpoint.stat().st_size, 'source_revision': REVISION,
        'parameter_count': sum(x.numel() for x in encoder.parameters()),
        'strict_weight_load': True, 'exact_frame_locality': True,
        'encoded_frames_including_repeat': 22, 'seconds': encode_seconds})
    del encoder, rgb, prefix
    gc.collect(); torch.cuda.empty_cache()
    atomic_json(a.output / 'status.json', {'state': 'running', 'phase': 'predictor_training_step', 'engineering_only': True})
    model = build_predictor(a.vjepa_source).to('cuda')
    commands = torch.from_numpy(np.stack([t.commands[:8] for t in trajectories])).to('cuda')
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-5, betas=(.9, .999), weight_decay=.04)
    timings, losses = [], []
    model.train()
    for iteration in range(3):
        t0 = time.monotonic(); optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss, parts = model.teacher_and_autoregressive_loss(latents, commands)
        if not torch.isfinite(loss): raise ValueError('Nonfinite predictor loss')
        loss.backward()
        gradients = [v.grad for v in model.parameters() if v.grad is not None]
        if not gradients or not all(torch.isfinite(g).all() for g in gradients): raise ValueError('Invalid predictor gradients')
        optimizer.step(); torch.cuda.synchronize()
        timings.append(time.monotonic() - t0)
        losses.append({'total': loss.item(), **{k: v.item() for k, v in parts.items()}})
    model.eval()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        original = model(latents[:, :8], commands)
        altered_z = latents[:, :8].clone(); altered_z[:, 3:] += 10
        altered_a = commands.clone(); altered_a[:, 3:] += 1
        altered = model(altered_z, altered_a)
    torch.testing.assert_close(original[:, :3], altered[:, :3], atol=0, rtol=0)
    count = sum(v.numel() for v in model.parameters())
    predicted = original.mean(2).detach().float()
    observed = latents[:, :8].mean(2).detach().float()
    peak = torch.cuda.max_memory_allocated()
    del optimizer, model, original, altered, altered_z, altered_a
    gc.collect(); torch.cuda.empty_cache()
    valid = torch.ones((2, 8), dtype=torch.bool, device='cuda')
    # Synthetic labels exercise optimization only; no engineering outcome is a
    # scientific training label. Do not save these toy fitted weights as models.
    labels = torch.tensor([0., 1.], device='cuda')
    head = CausalFailureTransformer(activation='gelu').to('cuda')
    adapted = ProgressRiskEvaluator().to('cuda')
    head_loss = episode_failure_loss(head(predicted, valid), labels, valid)
    result = adapted(observed, predicted, torch.ones((2, 8), device='cuda'), valid)
    adapted_loss = episode_failure_loss(result['risk_logits'], labels, valid) + masked_progress_loss(
        result['progress_logits'], torch.linspace(0, 1, 8, device='cuda')[None].expand(2, -1), valid)
    (head_loss + adapted_loss).backward()
    assert all(torch.isfinite(v.grad).all() for m in (head, adapted) for v in m.parameters() if v.grad is not None)
    report = {'passed': True, 'engineering_only': True, 'scientific_model_trained': False,
        'encoder': 'encoder-verification.json', 'rgb': 'rgb-verification.json',
        'predictor_parameters': count, 'predictor_depth': 24, 'predictor_width': 1024,
        'predictor_heads': 16, 'context_frames': 8, 'physical_microbatch': 2,
        'precision': 'bf16 autocast, float32 parameters/normalized latents/loss, TF32 disabled',
        'exact_predictor_causality': True, 'optimizer_steps': 3, 'step_seconds': timings,
        'engineering_losses_not_performance': losses, 'peak_allocated_gpu_bytes': peak,
        'head_backward_passed': True, 'fierce_adaptation_backward_passed': True,
        'elapsed_seconds': time.monotonic() - start,
        'torch': torch.__version__, 'cuda': torch.version.cuda,
        'gpu': torch.cuda.get_device_name(),
        'next_gate': 'Freeze RGB acquisition, split sizes, command chunk adapter and storage before scientific collection/training.'}
    atomic_json(a.output / 'verification.json', report)
    atomic_json(a.output / 'status.json', {'state': 'complete', 'engineering_only': True, 'passed': True})
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__': main()
