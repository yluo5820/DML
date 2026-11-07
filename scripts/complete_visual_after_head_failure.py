"""Explicit CPU head repair after verified first-update MPS normalization failure.

Run as a module with original fit-source-2726ee8 imports first. No automatic retries; the earlier
post-fit deadline is retained. Prior features and Foresight model are immutable.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import time

import torch

from continue_visual_local import read, sha, atomic, run_stage
from fit_visual_local import readout_data, seed, head_loss, logits, save_model
from dml_pilot.paper_baselines.fierce_adaptation import ProgressRiskEvaluator
from dml_pilot.paper_baselines.fierce import episode_failure_loss


def cpu_head(a, config_path, cfg):
    from types import SimpleNamespace
    inputs = SimpleNamespace(data=a.run/'data', output=a.run/'fit',
                             config=config_path, protocol=cfg, device='cpu')
    train = readout_data(inputs, 'train')
    validation = readout_data(inputs, 'validation')
    name = 'fierce_inspired'
    seed(cfg['random_seeds'][name])
    model = ProgressRiskEvaluator().to('cpu')
    settings = cfg['head_training']
    optimizer = torch.optim.Adam(model.parameters(), lr=settings['lr'],
                                 weight_decay=settings['weight_decay'])
    dest = a.run/'fit/heads'
    best, selected = float('inf'), None
    for epoch in range(settings['epochs']):
        if time.time() >= a.deadline:
            raise TimeoutError('Original post-fit deadline reached; no extension')
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = head_loss(model, name, train)
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite CPU head loss')
        loss.backward()
        for key, parameter in model.named_parameters():
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                raise ValueError('Nonfinite CPU gradient: '+key)
        optimizer.step()
        model.eval()
        with torch.no_grad():
            value = float(episode_failure_loss(logits(model, name, validation),
                                               validation['success'], validation['valid']))
        if value < best:
            best, selected = value, epoch+1
            save_model(dest/f'{name}.pt', {'model': model.state_dict(), 'epoch': selected,
                       'validation_bce': best, 'protocol_sha256': sha(config_path)})
        row = {'epoch': epoch+1, 'training_objective': float(loss.detach()),
               'validation_bce': value, 'selected_epoch': selected}
        with (dest/f'{name}-training.jsonl').open('a') as stream:
            stream.write(json.dumps(row, allow_nan=False)+'\n')
        if (epoch+1) % 25 == 0:
            print(json.dumps({'stage': 'cpu_head', **row}), flush=True)
    atomic(dest/f'{name}-complete.json', {'passed': True, 'selected_epoch': selected,
           'validation_bce': best, 'model_sha256': sha(dest/f'{name}.pt'),
           'train_sources': train['sources'], 'validation_sources': validation['sources'],
           'explicit_training_device': 'cpu', 'all_gradients_finite': True})


def main():
    parser = argparse.ArgumentParser()
    for name in ('root', 'previous', 'run', 'fit-source', 'validation-source', 'python'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--deadline', type=float, required=True)
    a = parser.parse_args()
    for name in ('root', 'previous', 'run', 'fit_source', 'validation_source'):
        setattr(a, name, getattr(a, name).resolve())
    a.python = a.python.absolute()
    assert Path(head_loss.__code__.co_filename).resolve() == a.fit_source/'scripts/fit_visual_local.py'
    assert Path(run_stage.__code__.co_filename).resolve() == a.validation_source/'scripts/continue_visual_local.py'
    config_path = a.fit_source/'configs/visual_baselines_local_2026-11-06.json'
    cfg = read(config_path)
    failure = read(a.previous/'postfit-heads-supervisor.json')
    assert failure['status'] == 'failed' and failure['exit_code'] == 1
    for key in ('supervisor_pid', 'child_pid'):
        try:
            os.kill(failure[key], 0)
        except ProcessLookupError:
            pass
        else:
            raise RuntimeError('Failed-stage process is still alive; do not overlap')
    diagnostic = read(a.root/'runs/paper-baselines-2026-11-06/head-failure-diagnostic/results.json')
    devices = {row['device']: row for row in diagnostic['records']}
    assert set(devices['mps']['bad_grad']) == {'shared_adapter.0.weight', 'shared_adapter.0.bias'}
    assert not devices['cpu']['bad_grad'] and devices['cpu']['finite_validation']
    assert diagnostic['no_test_outcomes'] and diagnostic['train_sources'] == cfg['sources']['train']
    reference = read(a.root/'runs/paper-baselines-2026-11-06/resumed-feature-reference-check/verification.json')
    assert reference['passed'] and reference['all_32_candidates_reverse_replay_exact']
    assert read(a.previous/'continuation_workflow.json')['state'] == 'failed'
    assert not (a.previous/'fit/heads/fierce_inspired-training.jsonl').exists()
    assert not (a.previous/'fit/heads/fierce_inspired.pt').exists()
    assert not any((a.previous/'fit'/p).exists() for p in ('calibration', 'choices'))
    assert not (a.previous/'outcomes').exists()
    assert read(a.previous/'fit/features/manifest.json')['passed']
    foresight = read(a.previous/'fit/heads/foresight-complete.json')
    assert sha(a.previous/'fit/heads/foresight.pt') == foresight['model_sha256']
    history = [json.loads(s) for s in (a.previous/'fit/heads/foresight-training.jsonl').read_text().splitlines()]
    assert [r['epoch'] for r in history] == list(range(1, cfg['head_training']['epochs']+1))
    assert min(history, key=lambda r: (r['validation_bce'], r['epoch']))['epoch'] == foresight['selected_epoch']
    from datetime import datetime
    assert a.deadline == datetime.fromisoformat(failure['deadline_utc'].replace('Z', '+00:00')).timestamp()
    assert time.time() < a.deadline
    a.run.mkdir(exist_ok=False, parents=True)
    (a.run/'fit/heads').mkdir(parents=True)
    (a.run/'data').symlink_to((a.previous/'data').resolve(), target_is_directory=True)
    for name in ('encoded', 'predictor', 'features'):
        (a.run/'fit'/name).symlink_to((a.previous/'fit'/name).resolve(), target_is_directory=True)
    preserved = {}
    for old in (a.previous/'fit/heads').glob('foresight*'):
        new = a.run/'fit/heads'/old.name
        shutil.copy2(old, new)
        assert old.read_bytes() == new.read_bytes()
        preserved[old.name] = sha(new)
    for name in ('reuse-features.json', 'execution-amendment.json'):
        shutil.copy2(a.previous/name, a.run/name)
    atomic(a.run/'head-backend-amendment.json', {
        'reason': 'First-update shared adapter LayerNorm parameter gradients are nonfinite on MPS and finite on CPU with the same real training inputs',
        'previous_attempt': str(a.previous), 'preserved_foresight': preserved,
        'new_training_device_for_fierce_only': 'cpu', 'predictor_and_foresight_training_device': 'mps',
        'inference_device_unchanged': 'mps', 'same_architecture_data_seed_optimizer_epochs_and_selection': True,
        'cpu_dropout_stream_may_differ_from_mps': True,
        'no_test_outcomes_seen': True, 'no_new_postfit_budget': True,
        'deadline_unix': a.deadline, 'created_unix': time.time(),
        'protocol_sha256': sha(config_path), 'original_failed_supervisor_sha256': sha(a.previous/'postfit-heads-supervisor.json'),
        'features_manifest_sha256': sha(a.previous/'fit/features/manifest.json'),
        'repair_entrypoint_sha256': sha(Path(__file__)),
        'original_fit_helper_sha256': sha(Path(head_loss.__code__.co_filename))})
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    try:
        atomic(a.run/'continuation_workflow.json', {'state': 'running', 'stage': 'cpu_head', 'updated_unix': time.time()})
        cpu_head(a, config_path, cfg)
        common = ['--config', config_path, '--data', a.run/'data', '--output', a.run/'fit',
                  '--source', a.root/'runs/paper-baselines-2026-11-03/sources/vjepa2',
                  '--checkpoint', a.root/'runs/paper-baselines-2026-11-03/weights/vjepa2-ac-vitg.pt', '--device', 'mps']
        for stage in ('calibrate', 'lock'):
            run_stage(a, stage, [a.fit_source/'scripts/fit_visual_local.py', *common, '--stage', stage], a.fit_source, a.deadline-time.time())
        run_stage(a, 'prediction-gate', [a.validation_source/'scripts/check_visual_predictions.py', '--config', config_path,
                  '--data', a.run/'data', '--fit', a.run/'fit', '--source', a.root/'runs/paper-baselines-2026-11-03/sources/vjepa2', '--device', 'mps'], a.validation_source, a.deadline-time.time())
        run_stage(a, 'execute', [a.validation_source/'scripts/execute_visual_local.py', '--config', config_path,
                  '--data', a.run/'data', '--fit', a.run/'fit', '--inputs', a.root/'runs/mulligan-pilot-2026-11-01-inputs',
                  '--output', a.run/'outcomes', '--device', 'mps'], a.validation_source, cfg['local_budgets_seconds']['heldout_execution'])
        run_stage(a, 'audit', [a.validation_source/'scripts/audit_visual_local.py', '--config', config_path,
                  '--data', a.run/'data', '--fit', a.run/'fit', '--outcomes', a.run/'outcomes',
                  '--report', a.run/'independent-audit'], a.validation_source, 1800)
        assert read(a.run/'independent-audit/verification.json')['passed']
        atomic(a.run/'continuation_workflow.json', {'state': 'verified_delivery_pending', 'updated_unix': time.time(),
               'verification_sha256': sha(a.run/'independent-audit/verification.json'), 'manual_interpretation_and_delivery_required': True})
    except BaseException as error:
        atomic(a.run/'continuation_workflow.json', {'state': 'failed', 'updated_unix': time.time(), 'error': str(error), 'automatic_retry': False})
        raise


if __name__ == '__main__':
    main()
