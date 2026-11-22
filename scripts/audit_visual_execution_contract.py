"""Supplement the numerical audit with exact source, future and trace contracts."""
import argparse
import json
import pickle
from pathlib import Path
import time

import numpy as np
from audit_visual_local import sha, write


def audit(config, data, fit, outcomes):
    cfg = json.loads(config.read_text())
    collection = json.loads((outcomes/'collection.json').read_text())
    start = json.loads((outcomes/'start.json').read_text())
    manifest = json.loads((fit/'choices/manifest.json').read_text())
    hashes = {r['source']: r['sha256'] for r in manifest['locks']}
    ids = cfg['sources']['test']
    assert len(ids) == len(set(ids))
    assert [r['source'] for r in collection['sources']] == ids == start['sources']
    assert start['futures'] == cfg['futures']
    assert set(p.name for p in (outcomes/'sources').iterdir()) == {str(s) for s in ids}
    checked = 0
    for row in collection['sources']:
        source = row['source']; directory = outcomes/'sources'/str(source)
        assert json.loads((directory/'complete.json').read_text()) == row
        lockpath = fit/'choices'/f'{source}.json'
        assert sha(lockpath) == hashes[source] == row['choice_lock_sha256']
        lock = json.loads(lockpath.read_text())
        if not row['eligible']:
            summary = json.loads((data/'sources'/str(source)/'complete.json').read_text())
            assert row['early_success'] and summary['early_success'] and not summary['eligible']
            assert set(p.name for p in directory.iterdir()) == {'complete.json'}
            assert all(v == [True]*len(cfg['futures']) for v in row['arms'].values())
            continue
        assert row['native_parity'] == {'normalized_actions': 0., 'min_q': 0.}
        snapfile = data/'sources'/str(source)/'snapshot.pkl'
        assert sha(snapfile) == lock['input_hashes']['snapshot.pkl']
        snapshot = pickle.loads(snapfile.read_bytes())
        assert snapshot['source'] == source and snapshot['env']['timestep'] == cfg['decision_step']
        initial = np.concatenate([snapshot['obs'][k].ravel() for k in
            ('robot0_eef_pos', 'robot0_eef_quat', 'robot0_gripper_qpos', 'object-state')]).astype(np.float32)
        slots = set(lock['representatives'].values())
        expected = {'complete.json'} | {f'candidate-{s:02d}.{ext}' for s in slots for ext in ('npz','json')}
        if source in cfg['order_checks']:
            expected |= {f'order-repeat-{s:02d}.npz' for s in slots}
        else:
            assert not row['exact_order_checks']
        assert set(p.name for p in directory.iterdir()) == expected
        for slot in slots:
            record = json.loads((directory/f'candidate-{slot:02d}.json').read_text())
            assert record['slot'] == slot and record['futures'] == cfg['futures']
            assert record['choice_lock_sha256'] == hashes[source]
            assert record['started_unix'] >= start['started_unix'] > lock['created_unix']
            with np.load(directory/f'candidate-{slot:02d}.npz', allow_pickle=False) as trace:
                assert len(record['success']) == len(record['terminal_steps']) == len(cfg['futures'])
                for lane in range(len(cfg['futures'])):
                    prefix = f'lane{lane}_'
                    np.testing.assert_array_equal(trace[prefix+'inputs'][0], initial)
                    # Continuation RNG first enters after the known six-command prefix.
                    for field in ('inputs','actions','integration','success','steps'):
                        np.testing.assert_array_equal(trace[prefix+field][:6], trace['lane0_'+field][:6])
                    checked += 1
    return {'passed': True, 'created_unix': time.time(), 'allocated_sources': len(ids),
            'checked_traces': checked, 'exact_future_and_slot_metadata': True,
            'exact_snapshot_first_observations': True, 'exact_shared_prefix_across_futures': True,
            'exact_selected_file_inventory': True, 'native_reference_parity': True,
            'outcome_collection_sha256': sha(outcomes/'collection.json'),
            'protocol_sha256': sha(config)}


def main():
    p = argparse.ArgumentParser()
    for flag in ('config','data','fit','outcomes','output'):
        p.add_argument('--'+flag, type=Path, required=True)
    a = p.parse_args()
    if a.output.exists(): raise ValueError('Preserve prior audit')
    result = audit(a.config, a.data, a.fit, a.outcomes)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    write(a.output, result); print(json.dumps(result))


if __name__ == '__main__': main()
