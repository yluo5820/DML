"""Independently verify the preserved feature attempt without resume helpers."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--original', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists(), 'Preserve prior verification'
    old, new = args.original, args.run
    cfg = read(args.config)
    amendment, reuse = read(new/'execution-amendment.json'), read(new/'reuse-features.json')
    manifest = read(new/'fit/features/manifest.json')
    collection = read(old/'data/collection.json')
    eligible = [r['source'] for r in collection['sources'] if r['eligible']]
    expected = [s for ids in cfg['sources'].values() for s in ids]
    assert [r['source'] for r in collection['sources']] == expected
    assert [r['source'] for r in manifest['sources']] == eligible
    assert collection['protocol_sha256'] == reuse['protocol_sha256'] == amendment['scientific_protocol_sha256'] == sha(args.config)
    terminal = read(old/'postfit-features-supervisor.json')
    assert terminal['status'] == 'budget_exhausted' and terminal['stop_reason'] == 'wall_time_limit'
    assert terminal['supervisor_exit_code'] == 124 and terminal['end_utc']
    assert read(old/'continuation_workflow.json')['state'] == 'failed'
    assert sha(old/'postfit-features-supervisor.json') == reuse['original_supervisor_sha256']
    assert sha(old/'postfit-features.log') == reuse['original_log_sha256']
    invocations = list((old/'fit').glob('invocation-features-*.json'))
    assert len(invocations) == 1 and sha(invocations[0]) == reuse['original_feature_invocation_sha256']
    invocation = read(invocations[0])
    assert invocation['collection_sha256'] == sha(old/'data/collection.json')
    assert invocation['protocol_sha256'] == sha(args.config)
    logged = []
    for line in (old/'postfit-features.log').read_text().splitlines():
        if not line.startswith('{'):
            continue
        event = json.loads(line)
        if event.get('stage') == 'readout_features':
            logged.append(event['source'])
            assert event['completed'] == len(logged)
    assert logged == eligible[:len(logged)] == amendment['reused_completed_sources']
    assert [r['source'] for r in reuse['files']] == logged
    assert amendment['remaining_feature_sources'] == eligible[len(logged):]
    unlogged = sorted(str(p) for p in (old/'fit/features').glob('*.npz') if int(p.stem) not in logged)
    assert unlogged == sorted(reuse['not_reused_unlogged_files'])
    records = []
    final = {r['source']: r for r in manifest['sources']}
    for row in reuse['files']:
        source = row['source']
        original = old/'fit/features'/f'{source}.npz'
        copied = new/'fit/features'/f'{source}.npz'
        assert original.resolve() == Path(row['path']).resolve()
        assert original.read_bytes() == copied.read_bytes()
        assert sha(original) == sha(copied) == row['sha256'] == final[source]['sha256']
        for name in ('prefix', 'bank'):
            assert sha(old/'data/sources'/str(source)/(name+'.npz')) == row[name+'_sha256'] == final[source][name+'_sha256']
        records.append({'source': source, 'sha256': row['sha256']})
    for row in manifest['sources']:
        source = row['source']
        path = new/'fit/features'/f'{source}.npz'
        assert sha(path) == row['sha256']
        data = np.load(path, allow_pickle=False)
        bank = np.load(old/'data/sources'/str(source)/'bank.npz', allow_pickle=False)
        nominal = int(bank['choices'][0])
        slots = np.arange(32) if source in cfg['sources']['test'] else np.array([nominal])
        np.testing.assert_array_equal(data['slots'], slots)
        assert int(data['nominal']) == nominal
        assert data['predicted'].shape == (len(slots), 26, 1408)
        assert data['observed'].shape == (21, 1408)
        for key in ('predicted', 'observed', 'remaining', 'progress'):
            assert np.isfinite(data[key]).all()
    for name in ('encoded', 'predictor'):
        assert (new/'fit'/name).is_symlink() and (new/'fit'/name).resolve() == (old/'fit'/name).resolve()
    assert (new/'data').resolve() == (old/'data').resolve()
    assert sha(new/'fit/predictor/predictor.pt') == reuse['predictor_sha256'] == manifest['predictor_sha256']
    result = {'passed': True, 'created_unix': time.time(), 'protocol_sha256': sha(args.config),
              'reused_files_exact': records, 'new_sources': amendment['remaining_feature_sources'],
              'complete_feature_sources': eligible, 'unlogged_original_files_not_reused': unlogged,
              'original_log_completion_prefix_verified': True, 'original_terminal_guard_verified': True,
              'source_input_hashes_verified': True, 'frozen_predictor_and_encoding_reused': True,
              'no_outcomes_read': True, 'reuse_manifest_sha256': sha(new/'reuse-features.json'),
              'features_manifest_sha256': sha(new/'fit/features/manifest.json'),
              'amendment_sha256': sha(new/'execution-amendment.json')}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({'passed': True, 'reused': len(records), 'total_sources': len(eligible)}))


if __name__ == '__main__':
    main()
