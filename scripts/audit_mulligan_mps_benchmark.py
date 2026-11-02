"""Independent saved-array audit for the excluded Apple-GPU benchmark."""
import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np

from audit_mulligan_pilot import load_weights, sha


def critic_without_blas(observation, actions, stats, weights):
    state = (observation.astype(np.float32) - np.asarray(stats['state_mean'], np.float32)) / np.asarray(stats['state_std'], np.float32)
    actions = actions.reshape(-1, 42)
    x = np.concatenate([np.repeat(state[None], len(actions), axis=0), actions], axis=1).astype(np.float64)
    outputs = []
    with np.errstate(all='raise'):
        for model in weights:
            z = x.copy()
            for j in [0, 3, 6]:
                z = np.einsum('bi,oi->bo', z, model[f'mlp.network.{j}.weight'], optimize=False) + model[f'mlp.network.{j}.bias']
                z = (z - z.mean(1, keepdims=True)) / np.sqrt(z.var(1, keepdims=True) + 1e-5)
                z = np.maximum(z * model[f'mlp.network.{j+1}.weight'] + model[f'mlp.network.{j+1}.bias'], 0)
            outputs.append((np.einsum('bi,oi->bo', z, model['mlp.network.9.weight'], optimize=False) + model['mlp.network.9.bias'])[:, 0])
    return np.stack(outputs, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--inputs', type=Path, required=True)
    a = p.parse_args()
    short = a.base / 'mps-benchmark-001'
    full = a.base / 'mps-full-timing-001'
    summaries = [json.loads((d / 'verification.json').read_text()) for d in [short, full]]
    assert all(r['passed'] for r in summaries)
    assert summaries[1]['source'] == 30990 and not summaries[1]['scientific_collection_started']
    snapshot_path = a.base / 'local-replay-001/snapshot-30990.pkl'
    for folder, r in zip([short, full], summaries):
        assert r['model_manifest_sha256'] == sha(a.inputs / 'manifest.json')
        assert r['snapshot_sha256'] == sha(snapshot_path)
        for name, expected in r['code_sha256'].items():
            assert sha(folder / name) == expected, name
    _, stats, weights = load_weights(a.inputs)
    with snapshot_path.open('rb') as stream:
        snapshot = pickle.load(stream)
    assert snapshot['source'] == 30990 and snapshot['env']['timestep'] == 60
    observation = np.concatenate([snapshot['obs'][k].ravel() for k in ['robot0_eef_pos', 'robot0_eef_quat', 'robot0_gripper_qpos', 'object-state']])
    checks = []
    for path in [short / f'bank-b{b}.npz' for b in [1, 4, 16]] + [full / 'bank.npz']:
        with np.load(path) as bank:
            for key in ['normalized', 'commands', 'q_members', 'scores']:
                assert np.isfinite(bank[key]).all()
            prediction = critic_without_blas(observation, bank['normalized'], stats, weights).reshape(bank['q_members'].shape)
            assert np.isfinite(prediction).all()
            np.testing.assert_allclose(prediction, bank['q_members'], atol=5e-5, rtol=2e-5)
            np.testing.assert_array_equal(bank['scores'], bank['q_members'].min(-1))
            np.testing.assert_array_equal(bank['choices'], bank['scores'].argmax(1))
            checks.append({'file': str(path), 'sha256': sha(path), 'max_q_error': float(np.max(np.abs(prediction - bank['q_members'])))})
    files = {}
    state_count = 0
    for folder, prefix in [(short, 'replay'), (full, 'full')]:
        for candidate, first, second in [(0, 0, 3), (1, 1, 2)]:
            paths = [folder / f'{prefix}-{i}-candidate-{candidate}.npz' for i in [first, second]]
            with np.load(paths[0]) as x, np.load(paths[1]) as y:
                assert set(x.files) == set(y.files)
                for key in x.files:
                    np.testing.assert_array_equal(x[key], y[key], err_msg=str(paths[0]) + key)
                for lane in range(16):
                    steps = x[f'lane{lane}_steps']
                    np.testing.assert_array_equal(steps, np.arange(61, 61 + len(steps)))
                    states = x[f'lane{lane}_integration']
                    hashes = x[f'lane{lane}_integration_hashes']
                    assert len(states) == len(hashes) == len(steps)
                    for state, recorded in zip(states, hashes):
                        assert hashlib.sha256(state.tobytes()).digest() == recorded.tobytes()
                    state_count += len(states)
            for path in paths:
                files[str(path)] = sha(path)
    records = summaries[1]['records']
    assert [r['candidate'] for r in records] == [0, 1, 1, 0]
    assert all(0 < r['queries'] <= 56 and len(r['terminal_steps']) == 16 for r in records)
    raw_hours = [r['elapsed'] * 32 * 32 / 3600 for r in records]
    result = {'passed': True, 'source': 30990, 'scope': 'Engineering only; one source, two predetermined proposals. No scientific outcomes or performance conclusions.',
              'critic_checks': checks, 'trace_sha256': files, 'integration_state_hash_records_checked': state_count,
              'short_and_full_replay_order_exact': True,
              'projection_hours_if_all_banks_cost_like_engineering': [min(raw_hours), max(raw_hours)],
              'conservative_scenario_hours': max(raw_hours) * 1.2 + 40 / 60,
              'caveat': 'Scenario extrapolation from one engineering source, not a measured full-cohort ETA; includes 20% margin and 40-minute allowance only in conservative scenario.'}
    (full / 'independent-verification.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
