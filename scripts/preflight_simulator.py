"""Short CPU replay checks on development states; no new research labels."""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from dml_pilot.diffusion_backend import DiffusionBackend
from dml_pilot.engine import branch, compare_replays, atomic_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    config = json.loads(Path('configs/can_friction_test_0.json').read_text())
    backend = DiffusionBackend(config['checkpoint'],config['upstream'],config['env_metadata'],
                               difficulty=config['difficulty'])
    try:
        backend.reset(2002)
        friction = backend._raw.sim.model.geom_friction.copy()
        for _ in range(5):
            for action in backend.propose():
                backend.step(action)
        nominal = backend.propose()
        snapshot = pickle.loads(pickle.dumps(backend.snapshot()))
        bank = backend.candidate_bank(nominal,config)
        reference = branch(backend,nominal,24)
        forward = {}
        for candidate in bank:
            backend.restore(snapshot)
            forward[candidate['candidate_id']] = branch(backend,candidate['action'],24)
        nominal_check = compare_replays(reference,forward['nominal'],0.)
        assert nominal_check['passed']
        reverse = []
        for candidate in reversed(bank):
            backend.restore(snapshot)
            repeated = branch(backend,candidate['action'],24)
            check = compare_replays(forward[candidate['candidate_id']],repeated,0.)
            assert check['passed']
            reverse.append(check)
        backend.reset(2002)
        assert np.array_equal(backend._raw.sim.model.geom_friction,friction)
        backend.restore(snapshot)
        fresh = compare_replays(reference,branch(backend,nominal,24),0.)
        assert fresh['passed']
        atomic_json(args.output, {'status':'passed','development_seed':2002,'continuation_steps':24,
            'nominal_replay':nominal_check,'reverse_order':reverse,'fresh_reset_restore':fresh,
            'provenance':backend.provenance(),'scope':'Engineering replay only, not full-deadline research outcomes'})
    finally:
        backend.close()


if __name__ == '__main__':
    main()
