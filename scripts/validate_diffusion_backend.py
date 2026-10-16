"""Independent real-simulator checks against committed natural/branch traces."""
import importlib.util
import json
import pickle
from pathlib import Path

import numpy as np
import torch

from dml_pilot.diffusion_backend import DiffusionBackend, rotation_6d_to_matrix, to_sim_actions
from dml_pilot.engine import atomic_json, branch


def main():
    run = Path('runs/can-diffusion-pilot')
    config = json.loads((run/'manifest.json').read_text())['config']
    episode_dir = sorted(run.glob('episodes/episode-*'))[0]
    episode = json.loads((episode_dir/'episode.json').read_text())
    backend = DiffusionBackend(config['checkpoint'], config['upstream'], config['env_metadata'])
    try:
        obs = backend.reset(episode['seed'])
        observations, actions = [], []
        success = done = False
        while not (success or done):
            pending = backend.propose()
            for a in pending:
                observations.append(obs.copy()); actions.append(a.copy())
                obs, success, done = backend.step(a)
                if success or done:
                    break
        with np.load(episode_dir/'natural.npz') as natural:
            np.testing.assert_array_equal(observations, natural['observations'])
            np.testing.assert_array_equal(actions, natural['actions'])
            assert bool(natural['success']) == success
            natural_obs = natural['observations'].copy()
        with np.load(episode_dir/'proposals.npz') as proposals:
            for step, history, full in zip(proposals['steps'], proposals['observation_history'], proposals['full_prediction']):
                np.testing.assert_array_equal(history, natural_obs[[max(int(step)-1, 0), int(step)]])
                count = min(8, len(actions)-step)
                np.testing.assert_array_equal(to_sim_actions(full[1:1+count]), np.asarray(actions)[step:step+count])

        sid = episode['records'][0]['state_id']
        source_dir = episode_dir/sid
        source = json.loads((source_dir/'source.json').read_text())
        snapshot = pickle.loads((source_dir/'snapshot.pkl').read_bytes())
        backend.reset(episode['seed'])
        backend.restore(snapshot)
        nominal = np.asarray(source['nominal_action'])
        result = branch(backend, nominal, source['remaining_horizon'])
        with np.load(source_dir/'nominal.npz') as expected:
            np.testing.assert_array_equal(result['actions'], expected['actions'])
            np.testing.assert_array_equal(result['observations'], expected['observations'])
        # Same state under a different episode must not accidentally accept a snapshot.
        backend.reset(episode['seed']+1)
        rejected = False
        try:
            backend.restore(snapshot)
        except ValueError:
            rejected = True
        assert rejected
        spec = importlib.util.spec_from_file_location('reference_rotations', 'artifacts/upstream/DiffDAgger/diffdagger/util/rotations.py')
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        rotations = np.asarray(source['nominal_full_prediction'])[:, 3:9]
        reference = module.rotation_6d_to_matrix(torch.tensor(rotations, dtype=torch.float64)).numpy()
        rotation_error = float(np.max(np.abs(rotation_6d_to_matrix(rotations)-reference)))
        assert rotation_error < 1e-14
        report = {'status': 'passed', 'evidence_kind': 'robot_simulation',
                  'episode_seed': episode['seed'], 'natural_steps': len(actions), 'natural_success': success,
                  'uninterrupted_vs_branched_factual_trace_max_error': 0.,
                  'history_matches_two_latest_control_step_observations': True,
                  'executed_chunk_matches_upstream_slice': True,
                  'serialized_snapshot_after_fresh_reset_trace_max_error': 0.,
                  'different_episode_snapshot_rejected': rejected,
                  'rotation_matrix_error_vs_released_torch_reference': rotation_error,
                  'controller_uses_absolute_pose': not backend._raw.robots[0].controller.use_delta,
                  'limitations': ['Validation on this pinned native MuJoCo stack, not reproduction of the original benchmark success rate.']}
        output = Path('reports/diffusion-pilot-2026-10-16/backend_validation.json')
        output.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(output, report)
        print(json.dumps(report, indent=2))
    finally:
        backend.close()


if __name__ == '__main__':
    main()
