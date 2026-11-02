"""Bounded Apple-GPU engineering benchmark; never collects pilot test sources."""
import argparse
import datetime
import json
import os
import pickle
from pathlib import Path
import resource
import time
import traceback

import numpy as np
import torch

from audit_mulligan_pilot import load_weights, numpy_q, sha
from mulligan_runtime import ReferencePolicy, Farm, atomic_json, flatten, placement, seed_for
from preflight_mulligan import rollout, compare, save_rollout


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--previous', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = {
        'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'scope': 'Excluded engineering source 30990 only; no scientific collection or backend change.',
        'device': 'mps', 'dtype': 'float32', 'cpu_fallback_enabled': os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK', '0'),
        'model_manifest_sha256': sha(args.inputs / 'manifest.json'),
        'snapshot_sha256': sha(args.previous / 'snapshot-30990.pkl'),
        'code_sha256': {p.name: sha(p) for p in [Path(__file__), Path(__file__).with_name('mulligan_runtime.py'), Path(__file__).with_name('preflight_mulligan.py')]},
        'timings': [], 'memory': [], 'passed': False,
    }
    farm = None

    def checkpoint(phase):
        report['phase'] = phase
        report['elapsed_seconds'] = time.monotonic() - started
        if torch.backends.mps.is_available():
            report['memory'].append({
                'phase': phase, 'gpu_current_allocated_bytes': torch.mps.current_allocated_memory(),
                'gpu_driver_allocated_bytes': torch.mps.driver_allocated_memory(),
                'gpu_recommended_max_bytes': torch.mps.recommended_max_memory(),
                'parent_max_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            })
        atomic_json(args.output / 'status.json', report)
        print(json.dumps({'phase': phase, 'elapsed_seconds': report['elapsed_seconds']}), flush=True)

    try:
        assert torch.backends.mps.is_available()
        assert report['cpu_fallback_enabled'] == '0'
        _, stats, weights = load_weights(args.inputs)
        with (args.previous / 'snapshot-30990.pkl').open('rb') as stream:
            snapshot = pickle.load(stream)
        assert snapshot['source'] == 30990 and snapshot['env']['timestep'] == 60
        obs = flatten(snapshot['obs'])
        checkpoint('identities_verified')
        policy = ReferencePolicy(args.inputs / 'divl/seed-1', device='mps')
        assert {p.device.type for p in policy.policy.parameters()} == {'mps'}
        report['deterministic_algorithms'] = torch.are_deterministic_algorithms_enabled()
        checkpoint('model_loaded')

        for batch_size in [1, 4, 16]:
            observations = [obs] * batch_size
            seeds = [seed_for('continuation', 30990, 100 + i, 1) for i in range(batch_size)]
            banks = []
            times = []
            for repeat in range(3):
                torch.mps.synchronize()
                before = time.monotonic()
                bank = policy.bank(observations, seeds, n=32)
                torch.mps.synchronize()
                times.append(time.monotonic() - before)
                if banks:
                    for key in ['normalized', 'commands', 'q_members', 'scores', 'choices']:
                        np.testing.assert_array_equal(bank[key], banks[0][key], err_msg=f'B{batch_size} repeat {repeat} {key}')
                else:
                    banks.append(bank)
                checkpoint(f'batch_{batch_size}_repeat_{repeat}')
            error = 0.
            for lane in range(batch_size):
                independent = numpy_q(obs, bank['normalized'][lane], stats, weights)
                np.testing.assert_allclose(independent, bank['q_members'][lane], atol=5e-5, rtol=2e-5)
                error = max(error, float(np.max(np.abs(independent - bank['q_members'][lane]))))
            native = policy.check_native_batch(observations, n=32)
            np.savez_compressed(args.output / f'bank-b{batch_size}.npz', **{k: v for k, v in bank.items() if k != 'noise_sha256'})
            warm = times[1:]
            # Full-length capacity scenario, not a measured experiment ETA.
            forecast = max(warm) * 56 * 32 * 32 * (16 / batch_size)
            report['timings'].append({
                'batch_size': batch_size, 'proposals_per_lane': 32, 'seconds': times,
                'exact_repeated_bank': True, 'native_api_errors': native,
                'numpy_q_max_absolute_error': error,
                'full_length_main_inference_hours': forecast / 3600,
                'full_length_main_inference_hours_with_20pct_margin': forecast * 1.2 / 3600,
                'forecast_excludes': 'early stopping, prefix/engineering, physics, audit, setup, and thermal changes',
            })
            checkpoint(f'batch_{batch_size}_verified')

        # The scientific workload batches 16 continuation streams. Test that exact
        # layout at a short horizon; this is not a substitute for the full gate.
        farm = Farm(16)
        farm.call('reset', [(30990, placement(30990))] * 16)
        bank = policy.bank([obs], [seed_for('proposal', 30990)])
        originals = {}
        replay_records = []
        for ordinal, candidate in enumerate([0, 1, 1, 0]):
            result = rollout(policy, farm, snapshot, bank['commands'][0, candidate], list(range(100, 116)), end_step=84, full=True)
            save_rollout(args.output / f'replay-{ordinal}-candidate-{candidate}.npz', result)
            if candidate in originals:
                compare(originals[candidate], result)
            else:
                originals[candidate] = result
            replay_records.append({k: result[k] for k in ['elapsed', 'inference_seconds', 'physics_seconds', 'queries']})
            report['short_rollout_timings'] = replay_records
            checkpoint(f'short_replay_{ordinal}_complete')
        report['short_replay_and_order_exact'] = True
        report['full_horizon_verified'] = False
        report['passed'] = True
        checkpoint('complete')
        atomic_json(args.output / 'verification.json', report)
    except BaseException as exc:
        report['error'] = repr(exc)
        report['traceback'] = traceback.format_exc()
        checkpoint('failed')
        atomic_json(args.output / 'failure.json', report)
        raise
    finally:
        if farm is not None:
            farm.close()


if __name__ == '__main__':
    main()
