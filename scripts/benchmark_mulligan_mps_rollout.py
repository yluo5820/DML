"""Full-horizon timing/replay extension on excluded engineering source 30990."""
import argparse
import datetime
import pickle
from pathlib import Path
import time
import traceback

import numpy as np

from audit_mulligan_pilot import load_weights, sha
from mulligan_runtime import ReferencePolicy, Farm, atomic_json, flatten, placement, seed_for
from preflight_mulligan import rollout, compare, save_rollout


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--previous', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = {'source': 30990, 'scientific_collection_started': False,
              'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'scope': 'Two fixed engineering proposals, 16 streams, forward/reversed order; not the complete scientific runtime gate.',
              'model_manifest_sha256': sha(a.inputs / 'manifest.json'),
              'snapshot_sha256': sha(a.previous / 'snapshot-30990.pkl'),
              'code_sha256': {f.name: sha(f) for f in [Path(__file__), Path(__file__).with_name('mulligan_runtime.py'), Path(__file__).with_name('preflight_mulligan.py')]},
              'records': [], 'passed': False}
    farm = None
    try:
        load_weights(a.inputs)
        with (a.previous / 'snapshot-30990.pkl').open('rb') as stream:
            snapshot = pickle.load(stream)
        assert snapshot['source'] == 30990 and snapshot['env']['timestep'] == 60
        policy = ReferencePolicy(a.inputs / 'divl/seed-1', device='mps')
        farm = Farm(16)
        farm.call('reset', [(30990, placement(30990))] * 16)
        bank = policy.bank([flatten(snapshot['obs'])], [seed_for('proposal', 30990)])
        np.savez_compressed(a.output / 'bank.npz', **{k: v for k, v in bank.items() if k != 'noise_sha256'})
        report['phase'] = 'full_rollouts_started'
        atomic_json(a.output / 'status.json', report)
        originals = {}
        for ordinal, candidate in enumerate([0, 1, 1, 0]):
            result = rollout(policy, farm, snapshot, bank['commands'][0, candidate], list(range(100, 116)), end_step=400, full=True)
            save_rollout(a.output / f'full-{ordinal}-candidate-{candidate}.npz', result)
            if candidate in originals:
                compare(originals[candidate], result)
            else:
                originals[candidate] = result
            record = {k: result[k] for k in ['elapsed', 'inference_seconds', 'physics_seconds', 'queries']}
            record.update({'candidate': candidate, 'ordinal': ordinal,
                           'terminal_steps': [int(row['step']) for row in result['rows']]})
            report['records'].append(record)
            report['phase'] = f'full_rollout_{ordinal}_complete'
            report['elapsed_seconds'] = time.monotonic() - started
            atomic_json(a.output / 'status.json', report)
            print(record, flush=True)
        report['passed'] = True
        report['full_horizon_replay_order_exact'] = True
        report['phase'] = 'complete'
        report['elapsed_seconds'] = time.monotonic() - started
        atomic_json(a.output / 'status.json', report)
        atomic_json(a.output / 'verification.json', report)
    except BaseException as exc:
        report.update({'phase': 'failed', 'error': repr(exc), 'traceback': traceback.format_exc(),
                       'elapsed_seconds': time.monotonic() - started})
        atomic_json(a.output / 'failure.json', report)
        atomic_json(a.output / 'status.json', report)
        raise
    finally:
        if farm is not None:
            farm.close()


if __name__ == '__main__':
    main()
