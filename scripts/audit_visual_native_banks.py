"""Independent released-critic verification for the fresh visual data banks."""
import argparse
import json
from pathlib import Path
import pickle
import time

import numpy as np
from audit_mulligan_pilot import load_weights, numpy_q, sha


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    assert not a.output.exists(), 'Preserve earlier verification'
    collection = json.loads((a.data/'collection.json').read_text())
    _, stats, weights = load_weights(a.inputs)
    records = []
    amin = np.asarray(stats['action_min'], np.float32)
    amax = np.asarray(stats['action_max'], np.float32)
    for row in collection['sources']:
        if not row['eligible']:
            assert row['early_success']
            continue
        source = row['source']
        directory = a.data/'sources'/str(source)
        for name in ('snapshot.pkl', 'bank.npz'):
            assert sha(directory/name) == row['files'][name]
        snapshot = pickle.loads((directory/'snapshot.pkl').read_bytes())
        assert snapshot['source'] == source and snapshot['env']['timestep'] == 60
        obs = np.concatenate([snapshot['obs'][key].ravel() for key in
                              ('robot0_eef_pos', 'robot0_eef_quat', 'robot0_gripper_qpos', 'object-state')])
        bank = np.load(directory/'bank.npz', allow_pickle=False)
        normalized = bank['normalized'][0]
        assert normalized.shape == (32, 6, 7)
        commands = normalized*((amax-amin)/2)+(amax+amin)/2
        np.testing.assert_allclose(commands, bank['commands'][0], atol=1e-7, rtol=1e-7)
        predicted = numpy_q(obs, normalized, stats, weights)
        np.testing.assert_allclose(predicted, bank['q_members'][0], atol=5e-5, rtol=2e-5)
        np.testing.assert_array_equal(bank['scores'][0], bank['q_members'][0].min(-1))
        assert int(np.argmax(bank['scores'][0])) == int(bank['choices'][0])
        records.append({'source': source, 'role': row['role'], 'bank_sha256': row['files']['bank.npz'],
                        'critic_max_abs_error': float(np.max(np.abs(predicted-bank['q_members'][0]))),
                        'command_max_abs_error': float(np.max(np.abs(commands-bank['commands'][0]))),
                        'independent_float64_argmax_matches_stored': int(predicted.min(-1).argmax()) == int(bank['choices'][0])})
    result = {'passed': True, 'created_unix': time.time(), 'no_outcomes_read': True,
              'sources': records, 'candidate_count': 32*len(records),
              'two_released_critic_members_verified': True,
              'input_model_manifest_sha256': sha(a.inputs/'manifest.json'),
              'data_collection_sha256': sha(a.data/'collection.json'),
              'independent_helper_sha256': sha(Path(numpy_q.__code__.co_filename)),
              'critic_tolerance': {'atol': 5e-5, 'rtol': 2e-5},
              'action_normalization_tolerance': {'atol': 1e-7, 'rtol': 1e-7}}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({'passed': True, 'sources': len(records), 'candidates': 32*len(records),
                      'maximum_critic_error': max(r['critic_max_abs_error'] for r in records),
                      'float64_choice_disagreements': sum(not r['independent_float64_argmax_matches_stored'] for r in records)}))


if __name__ == '__main__':
    main()
