"""Read-only closeout of the fixed Nov 21 visual-baseline evaluation."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile
import time

import numpy as np

root = Path.cwd()
run = root / 'runs/visual-baselines-fresh-2026-11-21-cluster'
bundle = root / 'runs/visual-baselines-fresh-2026-11-21-inputs'
output = root / 'runs/visual-baselines-fresh-2026-11-21-local-audit/provenance-verification.json'
assert not output.exists()

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def entries(fileobj):
    with tarfile.open(fileobj=fileobj, mode='r:*') as archive:
        result = {}
        for item in archive:
            assert item.name not in result
            content = hashlib.sha256(archive.extractfile(item).read()).hexdigest() if item.isfile() else None
            result[item.name] = [item.type.decode(), item.mode, item.linkname, content]
        return result

manifest_hash = sha(bundle / 'manifest.json')
assert manifest_hash == 'c105d8ac5b329cb9ea472e40e550acab48a71a610e85636a927a01f36e5c4c49'
manifest = read(bundle / 'manifest.json')
assert len(manifest['files']) == 489
for rel, expected in manifest['files'].items():
    assert sha(bundle / rel) == expected, rel
print('All 489 frozen input hashes verified', flush=True)

archives = []
for filename, repo, revision, paths in [
    ('dml-source.tar.gz', root, 'aad77492861ee941991c00d45c901ca52e255123', ['src', 'scripts', 'cluster', 'configs', 'tests']),
    ('mulligan-source.tar.gz', root/'runs/mulligan-reference-2026-11-01/source', 'bc42da1fe42274e41b59e6d5c84d4fceb7ad5ef8', []),
    ('vjepa2-source.tar.gz', root/'runs/paper-baselines-2026-11-03/sources/vjepa2', '204698b45b3712590f06245fbfba32d3be539812', []),
]:
    expected = subprocess.check_output(['git', '-C', str(repo), 'archive', revision, *paths])
    with (run/'receipts'/filename).open('rb') as f:
        actual_entries = entries(f)
    assert actual_entries == entries(io.BytesIO(expected)), filename
    archives.append({'archive': filename, 'revision': revision, 'sha256': sha(run/'receipts'/filename), 'exact_entries': len(actual_entries)})
assert (run/'receipts/dml-revision.txt').read_text().strip() == archives[0]['revision']
print('All three source archives match their fixed Git revisions', flush=True)

phases = []
for phase in ('engineering', 'evaluation'):
    base = run / phase
    receipt = read(base/'frozen-model-receipt.json')
    assert receipt['bundle_manifest_sha256'] == manifest_hash
    assert receipt['training_or_calibration_performed'] is False
    preserved = 0
    for rel, expected in manifest['files'].items():
        relpath = Path(rel)
        if relpath.parts[0] == 'development':
            target = base/'data/sources'/Path(*relpath.parts[1:])
        elif relpath.parts[0] == 'fit':
            target = base/relpath
        elif relpath.parts[0] in ('encoded', 'features') and relpath.suffix == '.npz':
            target = base/'fit'/relpath
        else:
            continue
        assert sha(target) == expected, (phase, rel)
        preserved += 1
    collection = read(base/'data/collection.json')
    source_records = {r['source']: r for r in collection['sources']}
    enc = read(base/'fit/encoded/manifest.json')
    feat = read(base/'fit/features/manifest.json')
    assert enc['protocol_sha256'] == receipt['evaluation_protocol_sha256']
    assert enc['backbone_sha256'] == '0b5e3c4bf77a473cd8c61d32fbd87b28cdbba043fb3b8267f3b8bcfb1d5b9e6b'
    eligible = {s for s, r in source_records.items() if r['eligible']}
    assert {r['source'] for r in enc['sources']} == eligible
    assert {r['source'] for r in feat['sources']} == eligible
    encoded_rows = {r['source']: r for r in enc['sources']}
    for row in feat['sources']:
        s = row['source']; src = base/'data/sources'/str(s)
        e = encoded_rows[s]
        assert e['role'] == row['role'] == source_records[s]['role']
        assert row['prefix_sha256'] == sha(src/'prefix.npz')
        assert row['bank_sha256'] == sha(src/'bank.npz')
        assert row['sha256'] == sha(base/'fit/features'/f'{s}.npz')
        assert e['cache_sha256'] == sha(base/'fit/encoded'/f'{s}.npz')
        input_file = src/('prefix.npz' if e['role'] == 'test' else 'episode.npz')
        assert e['input_sha256'] == sha(input_file)
        with np.load(base/'fit/encoded'/f'{s}.npz', allow_pickle=False) as cached, np.load(src/'prefix.npz', allow_pickle=False) as prefix:
            np.testing.assert_array_equal(cached['steps'], np.arange(40, 61))
            np.testing.assert_array_equal(cached['steps'], prefix['rgb_steps'])
            assert cached['encoded'].shape == (21, 256, 1408)
            assert np.isfinite(cached['encoded']).all()
        if e['role'] == 'test':
            assert not (src/'episode.npz').exists(), 'Fresh source must have no natural future episode input'
    phases.append({'phase': phase, 'preserved_bundle_files': preserved, 'encoded_and_feature_sources': len(eligible), 'pre_action_frame_steps': [40, 60]})
    print(phase, 'frozen data and causal feature provenance verified', flush=True)

workflow = read(run/'workflow_status.json')
assert workflow['state'] == 'complete' and workflow['passed']
assert workflow['verification_sha256'] == sha(run/'evaluation/audit/verification.json')
assert read(run/'supervisor_status.json')['passed']
assert not any(p.is_symlink() for p in run.rglob('*')), 'Download must dereference every symlink'
result = {'passed': True, 'created_unix': time.time(), 'bundle_manifest_sha256': manifest_hash,
          'input_files_verified': 489, 'archives': archives, 'phases': phases,
          'no_remaining_symlinks': True, 'node_completion_verification_hash_matches': True,
          'script_sha256': sha(__file__)}
output.write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps(result))
