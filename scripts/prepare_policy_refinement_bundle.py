#!/usr/bin/env python3
"""Pack immutable pilot inputs and pinned source trees; never upload or submit.

Only archives and compact receipts occupy persistent staging inodes. Build
trees, environments, checkpoints and expanded inputs belong to node storage.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tarfile
import tempfile
import time


PINS = {
    'gtsam': '43ed4c07232375d5ac8ac9399e7f0f6cc09df453',
    'GTDynamics': '6e8347469d7619c963e9c6adfa597bd3c29f2482',
    'reference': 'bc42da1fe42274e41b59e6d5c84d4fceb7ad5ef8',
    'vjepa2': '204698b45b3712590f06245fbfba32d3be539812',
}
FROZEN_MANIFEST = 'c105d8ac5b329cb9ea472e40e550acab48a71a610e85636a927a01f36e5c4c49'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def git(repo, *args):
    return subprocess.check_output(['git', '-C', str(repo), *args], text=True).strip()


def git_archive(repo, revision, prefix, output):
    with output.open('xb') as f:
        subprocess.run(['git', '-C', str(repo), 'archive', '--format=tar.gz',
                        '--prefix=' + prefix + '/', revision], stdout=f, check=True)


def add_git_identity(archive, repo, prefix):
    """Keep only self-contained offline Git identity, not hooks or reflogs."""
    metadata = repo / '.git'
    if not metadata.is_dir() or metadata.is_symlink() or (metadata / 'objects/info/alternates').exists():
        raise ValueError('source requires a self-contained ordinary Git checkout')
    for name in ('HEAD', 'index', 'config', 'shallow', 'packed-refs', 'refs', 'objects', 'info'):
        path = metadata / name
        if path.exists():
            archive.add(path, arcname=prefix + '/.git/' + name)


def encoder_archive(repo, revision, output):
    """Preserve committed files plus Git checks required by the frozen loader.

    The existing unrelated YAML edits remain untouched and are not included.
    Executable source edits are rejected by the same check as the loader.
    """
    if git(repo, 'diff', 'HEAD', '--', 'src'):
        raise ValueError('V-JEPA executable source is modified')
    with tempfile.TemporaryDirectory(prefix='dml-encoder-archive-') as temporary:
        committed = Path(temporary) / 'committed.tar'
        with committed.open('xb') as stream:
            subprocess.run(['git', '-C', str(repo), 'archive', '--format=tar',
                            '--prefix=vjepa2/', revision], stdout=stream, check=True)
        with tarfile.open(committed) as original, tarfile.open(output, 'x:gz', compresslevel=6) as target:
            for member in original:
                target.addfile(member, original.extractfile(member) if member.isfile() else None)
            add_git_identity(target, repo, 'vjepa2')


def dependency_archive(repo, name, output):
    """Keep offline Git identity required by the existing isolated build helper.

    Sparse GTDynamics checkout is retained; absent assets are not fetched. Git
    hooks/reflogs and all untracked build artifacts are excluded.
    """
    if git(repo, 'rev-parse', 'HEAD') != PINS[name]:
        raise ValueError(f'{name} revision differs from the pinned dependency')
    subprocess.run(['git', '-C', str(repo), 'diff', '--exit-code', '--quiet', 'HEAD'], check=True)
    files = subprocess.check_output(['git', '-C', str(repo), 'ls-files', '-z']).decode().split('\0')
    prefix = 'dependencies/' + name
    with tarfile.open(output, 'x:gz', compresslevel=6) as archive:
        for relative in sorted(filter(None, files)):
            path = repo / relative
            if path.exists() or path.is_symlink():
                archive.add(path, arcname=prefix + '/' + relative, recursive=False)
        add_git_identity(archive, repo, prefix)


def archive_info(path):
    with tarfile.open(path) as archive:
        members = archive.getmembers()
    return {'sha256': sha(path), 'bytes': path.stat().st_size,
            'expanded_file_bytes': sum(m.size for m in members if m.isfile()),
            'expanded_members': len(members)}


def prepare(a):
    root = Path(__file__).resolve().parents[1]
    gate, audit = read(a.local_gate), read(a.local_audit)
    if gate.get('screen_passed') is not True or gate.get('nonzero_passed') != 32 or gate.get('nonzero_required') != 32:
        raise ValueError('all32 local controller refinements must pass before preparing a submission bundle')
    if (audit.get('independent_record_consistency_verified') is not True
            or audit.get('frozen_controller_screen_passed') is not True):
        raise ValueError('independent local controller audit must pass')
    if git(root, 'rev-parse', a.revision + '^{commit}') != a.revision:
        raise ValueError('provide a full committed DML revision')
    for required in ('scripts/run_policy_refinement_pilot.py', 'cluster/policy_refinement_pilot.sbatch'):
        subprocess.run(['git', '-C', str(root), 'cat-file', '-e', a.revision + ':' + required], check=True)
    a.output.mkdir(parents=True, exist_ok=False)
    archives = {}
    for name, repo in [('reference', a.reference_source), ('vjepa2', a.encoder_source)]:
        if git(repo, 'rev-parse', 'HEAD') != PINS[name]:
            raise ValueError(f'{name} checkout does not match pinned source')
        path = a.output / (name + '-source.tar.gz')
        if name == 'vjepa2':
            encoder_archive(repo, PINS[name], path)
        else:
            git_archive(repo, PINS[name], name, path)
        archives[path.name] = archive_info(path)
    for name in ('gtsam', 'GTDynamics'):
        path = a.output / (name + '-source.tar.gz')
        dependency_archive(a.dependencies / name, name, path)
        archives[path.name] = archive_info(path)
    path = a.output / 'dml-source.tar.gz'
    git_archive(root, a.revision, 'source', path)
    archives[path.name] = archive_info(path)
    with tempfile.TemporaryDirectory(prefix='dml-pilot-pack-') as temp:
        staged = Path(temp) / 'pilot-inputs'; staged.mkdir()
        for source, name in [(a.geometry, 'panda-model.json'), (a.workspace, 'static-workspace-collision.json'),
                             (a.passive, 'static-robot-passive.json'), (a.local_gate, 'local-gate.json'),
                             (a.local_audit, 'local-audit.json')]:
            shutil.copy2(source, staged / name)
        if (a.local_gate.parent / 'lock.json').exists():
            shutil.copy2(a.local_gate.parent / 'lock.json', staged / 'local-gate-lock.json')
        shutil.copytree(a.original_gate, staged / 'original-gate-reference')
        parent = staged / 'engineering-parent'; parent.mkdir()
        shutil.copy2(a.engineering_parent / 'protocol.json', parent / 'protocol.json')
        for source in (66990, 66991):
            destination = parent / 'inputs' / str(source); destination.mkdir(parents=True)
            for name in ('snapshot.pkl', 'bank.npz', 'choice.json', 'complete.json'):
                shutil.copy2(a.engineering_parent / 'inputs' / str(source) / name, destination / name)
        write(staged / 'manifest.json', {'files': {p.relative_to(staged).as_posix(): sha(p)
                                                for p in sorted(staged.rglob('*')) if p.is_file()}})
        path = a.output / 'pilot-inputs.tar.gz'
        with tarfile.open(path, 'x:gz', compresslevel=6) as archive:
            archive.add(staged, arcname='pilot-inputs')
        archives[path.name] = archive_info(path)
    shutil.copy2(a.config, a.output / 'pilot-config.json')
    shutil.copy2(__file__, a.output / 'prepare_policy_refinement_bundle.py')
    manifest = {'schema': 'dml-policy-refinement-submission-bundle-v1',
        'created_unix': time.time(), 'dml_revision': a.revision, 'dependency_revisions': PINS,
        'archives': archives, 'files': {name: sha(a.output / name) for name in
            ('pilot-config.json', 'prepare_policy_refinement_bundle.py')},
        'frozen_model_bundle_manifest_sha256': FROZEN_MANIFEST,
        'local_gate_sha256': sha(a.local_gate), 'local_audit_sha256': sha(a.local_audit),
        'encoder_worktree_changes_excluded_from_pinned_archive': git(a.encoder_source, 'diff', '--name-only', 'HEAD').splitlines(),
        'persistent_staging_files': len(archives) + 3,
        'archive_bytes': sum(r['bytes'] for r in archives.values()),
        'expanded_file_bytes': sum(r['expanded_file_bytes'] for r in archives.values()),
        'local_gate_passed': True, 'local_independent_audit_passed': True,
        'submitted': False, 'scientific_states_run': False}
    write(a.output / 'manifest.json', manifest)
    print(json.dumps({'output': str(a.output), 'manifest_sha256': sha(a.output / 'manifest.json'),
                      'archive_bytes': manifest['archive_bytes'], 'files': manifest['persistent_staging_files']}))


def verify(bundle):
    manifest = read(bundle / 'manifest.json')
    if manifest['schema'] != 'dml-policy-refinement-submission-bundle-v1':
        raise ValueError('unsupported submission bundle')
    for name, record in manifest['archives'].items():
        if Path(name).name != name or sha(bundle / name) != record['sha256']:
            raise ValueError('archive identity mismatch: ' + name)
    for name, expected in manifest['files'].items():
        if Path(name).name != name or sha(bundle / name) != expected:
            raise ValueError('bundle file identity mismatch: ' + name)
    if not manifest['local_gate_passed'] or not manifest['local_independent_audit_passed']:
        raise ValueError('local submission prerequisites have not passed')
    return manifest


def unpack(a):
    manifest = verify(a.bundle)
    a.output.mkdir(parents=True, exist_ok=False)
    destination = a.output.resolve()
    for name in manifest['archives']:
        with tarfile.open(a.bundle / name) as archive:
            for member in archive.getmembers():
                path = PurePosixPath(member.name)
                if path.is_absolute() or '..' in path.parts or not (member.isfile() or member.isdir() or member.issym() or member.islnk()):
                    raise ValueError('unsafe archive member: ' + member.name)
                if member.issym() or member.islnk():
                    link = destination / path.parent / member.linkname if member.issym() else destination / member.linkname
                    if not link.resolve().is_relative_to(destination):
                        raise ValueError('archive link escapes temporary work directory')
            archive.extractall(destination)
    shutil.copy2(a.bundle / 'pilot-config.json', destination / 'pilot-config.json')
    shutil.copy2(a.bundle / 'manifest.json', destination / 'submission-manifest.json')
    print(json.dumps({'unpacked': str(destination), 'dml_revision': manifest['dml_revision']}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest='command', required=True)
    q = commands.add_parser('prepare')
    for name in ('output', 'config', 'local-gate', 'local-audit', 'geometry', 'workspace', 'passive',
                 'engineering-parent', 'dependencies', 'reference-source', 'encoder-source', 'original-gate'):
        q.add_argument('--' + name, type=Path, required=True)
    q.add_argument('--revision', required=True)
    q = commands.add_parser('verify'); q.add_argument('--bundle', type=Path, required=True)
    q = commands.add_parser('unpack'); q.add_argument('--bundle', type=Path, required=True)
    q.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.command == 'prepare': prepare(a)
    elif a.command == 'unpack': unpack(a)
    else: print(json.dumps({'passed': True, 'revision': verify(a.bundle)['dml_revision']}))


if __name__ == '__main__':
    main()
