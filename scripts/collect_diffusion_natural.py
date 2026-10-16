"""Separate development-only natural rollout cohort, without interventions."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from dml_pilot.diffusion_backend import DiffusionBackend
from dml_pilot.engine import atomic_json, digest, source_hash


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/can_diffusion_pilot.json')
    parser.add_argument('--episodes', type=int, default=100)
    parser.add_argument('--seed', type=int, default=1000)
    parser.add_argument('--output', default='runs/can-diffusion-natural')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.episodes < 1:
        raise ValueError('Positive episode count required')
    config = json.loads(Path(args.config).read_text())
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    backend = DiffusionBackend(config['checkpoint'], config['upstream'], config['env_metadata'],
                               difficulty=config.get('difficulty'))
    split = config.get('split', 'pilot_development_natural')
    try:
        identity = {'episodes': args.episodes, 'seed': args.seed, 'split': split,
                    'source_hash': source_hash(), 'driver_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    'provenance': backend.provenance()}
        fingerprint = digest(identity)
        manifest = output/'manifest.json'
        if manifest.exists():
            if not args.resume or json.loads(manifest.read_text())['fingerprint'] != fingerprint:
                raise ValueError('Use a fresh output or resume with unchanged configuration/code')
        else:
            if any(output.glob('episode-*')):
                raise ValueError('Refusing orphan natural episodes')
            atomic_json(manifest, {**identity, 'fingerprint': fingerprint})
        episodes = []
        for i in range(args.episodes):
            path = output/f'episode-{i:05d}'
            if path.exists():
                episodes.append(json.loads((path/'episode.json').read_text()))
                continue
            stage = output/f'.partial-episode-{i:05d}'
            if stage.exists():
                stage.rename(output/f'.abandoned-{i:05d}-{time.time_ns()}')
            stage.mkdir()
            start = time.perf_counter()
            obs = backend.reset(args.seed+i)
            steps, histories, predictions, observations, actions = [], [], [], [], []
            success = done = False
            while not (success or done):
                chunk = backend.propose()
                context = backend.source_context()
                steps.append(len(actions)); histories.append(context['observation_history'])
                predictions.append(context['nominal_full_prediction'])
                for action in chunk:
                    observations.append(obs.copy()); actions.append(action.copy())
                    obs, success, done = backend.step(action)
                    if success or done:
                        break
            np.savez_compressed(stage/'natural.npz', observations=observations, actions=actions,
                                success=success, query_steps=steps, observation_history=histories,
                                full_prediction=predictions)
            row = {'episode_id': path.name, 'seed': args.seed+i, 'success': success,
                   'steps': len(actions), 'seconds': time.perf_counter()-start,
                   'split': split}
            atomic_json(stage/'episode.json', row)
            stage.rename(path)
            episodes.append(row)
            summary = {'requested_episodes': args.episodes, 'completed_episodes': len(episodes),
                       'complete': len(episodes) == args.episodes,
                       'successes': sum(r['success'] for r in episodes),
                       'failures': sum(not r['success'] for r in episodes),
                       'transitions': sum(r['steps'] for r in episodes),
                       'seconds': sum(r['seconds'] for r in episodes),
                       'split': split, 'seed_range': [args.seed, args.seed+args.episodes-1],
                       'limitations': ['Small local cohort; uncertainty must be reported at episode level.']}
            atomic_json(output/'summary.json', summary)
            print(json.dumps(row), flush=True)
    finally:
        backend.close()


if __name__ == '__main__':
    main()
