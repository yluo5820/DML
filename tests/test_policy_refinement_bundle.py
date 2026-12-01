"""Submission packaging checks using tiny synthetic repositories and records."""
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import prepare_policy_refinement_bundle as bundle


def repo(path, files):
    path.mkdir(parents=True)
    for name, content in files.items():
        p = path / name; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(content)
    subprocess.run(['git', 'init', '-q', str(path)], check=True)
    subprocess.run(['git', '-C', str(path), 'add', '.'], check=True)
    subprocess.run(['git', '-C', str(path), '-c', 'user.name=Bundle Test', '-c', 'user.email=test@example.invalid',
                    '-c', 'commit.gpgsign=false', 'commit', '-qm', 'synthetic fixture'], check=True)
    return bundle.git(path, 'rev-parse', 'HEAD')


@pytest.fixture
def prepared_args(tmp_path, monkeypatch):
    source_text = Path(bundle.__file__).read_text()
    root = tmp_path / 'project'
    revision = repo(root, {'scripts/prepare_policy_refinement_bundle.py': source_text,
        'scripts/run_policy_refinement_pilot.py': '# synthetic runner\n',
        'cluster/policy_refinement_pilot.sbatch': '# synthetic launcher\n'})
    monkeypatch.setattr(bundle, '__file__', str(root / 'scripts/prepare_policy_refinement_bundle.py'))
    dependencies = tmp_path / 'dependencies'; pins = {}
    for name in ('gtsam', 'GTDynamics'):
        pins[name] = repo(dependencies / name, {'src.cpp': '// synthetic pinned upstream\n'})
    reference, encoder = tmp_path / 'reference', tmp_path / 'encoder'
    pins['reference'] = repo(reference, {'uv.lock': 'synthetic lock\n'})
    pins['vjepa2'] = repo(encoder, {'hubconf.py': '# pinned encoder\n', 'unused.yaml': 'old\n',
                                  'src/models.py': '# frozen executable source\n'})
    (encoder / 'unused.yaml').write_text('user edit stays local\n')
    monkeypatch.setattr(bundle, 'PINS', pins)
    records = tmp_path / 'records'; records.mkdir()
    contents = {'gate.json': {'screen_passed': True, 'nonzero_passed': 32, 'nonzero_required': 32},
        'audit.json': {'independent_record_consistency_verified': True, 'frozen_controller_screen_passed': True},
        'config.json': {'sources': {'development': list(range(8)), 'fresh': list(range(8, 40))}},
        'geometry.json': {'static': 'robot'}, 'workspace.json': {'static': 'table'},
        'passive.json': {'density': 1.2}}
    for name, content in contents.items():
        bundle.write(records / name, content)
    parent = tmp_path / 'engineering-parent'; parent.mkdir()
    bundle.write(parent / 'protocol.json', {'fixed': True})
    for sid in (66990, 66991):
        directory = parent / 'inputs' / str(sid); directory.mkdir(parents=True)
        for name in ('snapshot.pkl', 'bank.npz', 'choice.json', 'complete.json'):
            (directory / name).write_bytes(f'{sid}:{name}'.encode())
    original = tmp_path / 'original-gate'; original.mkdir(); bundle.write(original / 'lock.json', {'original': True})
    return SimpleNamespace(output=tmp_path / 'submission', config=records / 'config.json',
        local_gate=records / 'gate.json', local_audit=records / 'audit.json',
        geometry=records / 'geometry.json', workspace=records / 'workspace.json', passive=records / 'passive.json',
        engineering_parent=parent, dependencies=dependencies, reference_source=reference,
        encoder_source=encoder, original_gate=original, revision=revision)


def test_successful_gate_and_archive_roundtrip_preserve_pins_inputs_and_local_edits(prepared_args):
    a = prepared_args; bundle.prepare(a)
    manifest = bundle.verify(a.output)
    assert manifest['dml_revision'] == a.revision
    assert manifest['encoder_worktree_changes_excluded_from_pinned_archive'] == ['unused.yaml']
    destination = a.output.parent / 'unpacked'
    bundle.unpack(SimpleNamespace(bundle=a.output, output=destination))
    assert (destination / 'vjepa2/unused.yaml').read_text() == 'old\n'
    assert (a.encoder_source / 'unused.yaml').read_text() == 'user edit stays local\n'
    # These are the exact identity/source-clean checks in the frozen encoder API.
    assert bundle.git(destination / 'vjepa2', 'rev-parse', 'HEAD') == bundle.PINS['vjepa2']
    assert bundle.git(destination / 'vjepa2', 'diff', 'HEAD', '--', 'src') == ''
    for name in ('gtsam', 'GTDynamics'):
        assert bundle.git(destination / 'dependencies' / name, 'rev-parse', 'HEAD') == bundle.PINS[name]
        subprocess.run(['git', '-C', str(destination / 'dependencies' / name), 'diff', '--exit-code', '--quiet', 'HEAD'], check=True)
    for sid in (66990, 66991):
        for name in ('snapshot.pkl', 'bank.npz', 'choice.json', 'complete.json'):
            assert (destination / 'pilot-inputs/engineering-parent/inputs' / str(sid) / name).read_bytes() == (
                a.engineering_parent / 'inputs' / str(sid) / name).read_bytes()
    with pytest.raises(FileExistsError):
        bundle.unpack(SimpleNamespace(bundle=a.output, output=destination))


def test_modified_encoder_executable_source_is_rejected(prepared_args):
    a = prepared_args
    (a.encoder_source / 'src/models.py').write_text('# changed executable source\n')
    with pytest.raises(ValueError, match='executable source is modified'):
        bundle.prepare(a)


@pytest.mark.parametrize('which,patch', [
    ('local_gate', {'screen_passed': False, 'nonzero_passed': 31, 'nonzero_required': 32}),
    ('local_audit', {'independent_record_consistency_verified': True, 'frozen_controller_screen_passed': False}),
    ('local_audit', {'passed': True}),
])
def test_failed_or_incorrectly_shaped_local_gates_reject_before_staging(prepared_args, which, patch):
    a = prepared_args; bundle.write(getattr(a, which), patch)
    with pytest.raises(ValueError):
        bundle.prepare(a)
    assert not a.output.exists()


def test_changed_archive_is_rejected_before_unpack(prepared_args):
    a = prepared_args; bundle.prepare(a)
    with (a.output / 'pilot-inputs.tar.gz').open('ab') as f:
        f.write(b'tampered')
    destination = a.output.parent / 'bad-unpack'
    with pytest.raises(ValueError, match='identity mismatch'):
        bundle.unpack(SimpleNamespace(bundle=a.output, output=destination))
    assert not destination.exists()


def test_archive_path_escape_is_rejected_even_with_matching_archive_digest(prepared_args):
    a = prepared_args; bundle.prepare(a)
    archive = a.output / 'pilot-inputs.tar.gz'
    with tarfile.open(archive, 'w:gz') as f:
        member = tarfile.TarInfo('../escape.txt'); member.size = 4
        f.addfile(member, io.BytesIO(b'nope'))
    manifest = bundle.read(a.output / 'manifest.json')
    manifest['archives'][archive.name] = bundle.archive_info(archive)
    bundle.write(a.output / 'manifest.json', manifest)
    with pytest.raises(ValueError, match='unsafe archive member'):
        bundle.unpack(SimpleNamespace(bundle=a.output, output=a.output.parent / 'unsafe-unpack'))
    assert not (a.output.parent / 'escape.txt').exists()
