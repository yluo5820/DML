#!/usr/bin/env python3
"""Package the new relative-to-nominal experiment without changing its parent.

Reuse only SHA256-authenticated immutable archives. A new full committed source
revision, frozen model archive and config get their own submission manifest.
This tool never uploads, queues a job, or expands dependencies on project storage.
"""
from __future__ import annotations

import argparse
import copy
import errno
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tarfile
import time

import prepare_policy_refinement_bundle as parent


PARENT_MANIFEST_SHA256 = '93bb1a191391e2de2434a95470b3dda09455a21561d93d35dbd9aa489f9092b0'
INHERITED_ARCHIVES = ('reference-source.tar.gz', 'vjepa2-source.tar.gz',
                      'gtsam-source.tar.gz', 'GTDynamics-source.tar.gz', 'pilot-inputs.tar.gz')
MODEL_SCHEMA = 'dml-relative-refinement-model-v1'


def model_files(directory):
    """Require a self-contained ordinary-file model, with an exact inventory."""
    directory = Path(directory)
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError('Model directory must be an ordinary directory')
    manifest_path = directory / 'manifest.json'
    if manifest_path.is_symlink():
        raise ValueError('Model manifest must not be a symlink')
    manifest = parent.read(manifest_path)
    if manifest.get('schema') != MODEL_SCHEMA or not manifest.get('files'):
        raise ValueError('Unsupported or empty relative model manifest')
    expected = manifest['files']
    if 'manifest.json' in expected:
        raise ValueError('Model manifest cannot include its own hash')
    actual = set()
    for path in directory.rglob('*'):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError('Model payload must contain only ordinary files/directories')
        if path.is_file():
            actual.add(path.relative_to(directory).as_posix())
    if actual != set(expected) | {'manifest.json'}:
        raise ValueError('Model manifest must bind every payload file, with no extras')
    for name, digest in expected.items():
        path = PurePosixPath(name)
        if path.is_absolute() or '..' in path.parts or path.as_posix() != name:
            raise ValueError('Unsafe relative model path')
        if parent.sha(directory / name) != digest:
            raise ValueError('Relative model payload identity mismatch: ' + name)
    required = {'model.npz', 'training-arrays.npz', 'cv-results.json', 'prediction-fixtures.npz'}
    if not required <= set(expected):
        raise ValueError('Relative model is missing frozen training/inference records')
    return manifest, sorted(actual)


def validate_config(config, model_digest):
    sources = config['sources']
    fresh = sources['fresh']
    if len(fresh) != 64 or len(set(fresh)) != 64 or not all(type(x) is int for x in fresh):
        raise ValueError('All64 distinct fresh source IDs are required')
    inspected = set(range(69000, 69008)) | set(range(69100, 69132)) | {66990, 66991}
    if set(fresh) & inspected or set(fresh) & set(sources['dev']):
        raise ValueError('Fresh sources overlap inspected development/engineering inputs')
    if config['futures']['fresh'] != list(range(100, 108)):
        raise ValueError('Eight original paired future streams are required')
    if config['runtime_budget_seconds'] != 43200 or config['storage_budget_inodes'] != 6000:
        raise ValueError('Expected the separately authorized12h/6000-inode new experiment')
    if config['paths']['relative_model_bundle'] != 'relative-model':
        raise ValueError('Relative model must be staged inside the immutable payload')
    if config['relative_model_manifest_sha256'] != model_digest:
        raise ValueError('Config does not bind the trained relative model')


def copy_or_link(source, destination, copy_only=False):
    if copy_only:
        shutil.copy2(source, destination)
        return 'copy'
    try:
        os.link(source, destination)
        return 'hardlink'
    except OSError as error:
        if error.errno not in (errno.EXDEV, errno.EPERM, errno.EACCES, errno.ENOTSUP):
            raise
        shutil.copy2(source, destination)
        return 'copy'


def committed_file(root, revision, name, destination):
    content = subprocess.check_output(['git', '-C', str(root), 'show', revision + ':' + name])
    with destination.open('xb') as stream:
        stream.write(content)


def prepare(args):
    root = Path(__file__).resolve().parents[1]
    old_path = args.parent_bundle / 'manifest.json'
    if parent.sha(old_path) != PARENT_MANIFEST_SHA256:
        raise ValueError('Require the exact completed pilot parent manifest')
    old = parent.verify(args.parent_bundle)
    if old['dependency_revisions'] != parent.PINS or old['frozen_model_bundle_manifest_sha256'] != parent.FROZEN_MANIFEST:
        raise ValueError('Pinned parent dependencies/models changed')
    model_manifest, payload_files = model_files(args.relative_model)
    model_digest = parent.sha(args.relative_model / 'manifest.json')
    config = parent.read(args.config)
    validate_config(config, model_digest)
    if parent.git(root, 'rev-parse', args.revision + '^{commit}') != args.revision:
        raise ValueError('Provide a full committed DML revision')
    required = ['scripts/run_policy_refinement_pilot.py', 'scripts/audit_policy_refinement_pilot.py',
                'scripts/prepare_policy_refinement_bundle.py', 'scripts/prepare_relative_refinement_bundle.py',
                'scripts/relative_refinement_scorer.py', 'cluster/relative_refinement.sbatch',
                'configs/relative_refinement_2026-12-06.json']
    for name in required:
        subprocess.run(['git', '-C', str(root), 'cat-file', '-e', args.revision + ':' + name], check=True)
    frozen_config = subprocess.check_output(['git', '-C', str(root), 'show',
        args.revision + ':configs/relative_refinement_2026-12-06.json'])
    if frozen_config != args.config.read_bytes():
        raise ValueError('Submission config must exactly equal the committed config')
    helper = subprocess.check_output(['git', '-C', str(root), 'show',
        args.revision + ':scripts/prepare_relative_refinement_bundle.py'])
    if helper != Path(__file__).read_bytes():
        raise ValueError('Bundle preparation implementation must be committed at the submitted revision')
    args.output.mkdir(parents=True, exist_ok=False)
    archives, transport = {}, {}
    for name in INHERITED_ARCHIVES:
        expected = old['archives'][name]
        transport[name] = copy_or_link(args.parent_bundle / name, args.output / name, args.copy_inherited)
        actual = parent.archive_info(args.output / name)
        if actual != expected:
            raise ValueError('Inherited archive changed while staging: ' + name)
        archives[name] = actual
    source_archive = args.output / 'dml-source.tar.gz'
    parent.git_archive(root, args.revision, 'source', source_archive)
    archives[source_archive.name] = parent.archive_info(source_archive)
    relative_archive = args.output / 'relative-model.tar.gz'
    with tarfile.open(relative_archive, 'x:gz', compresslevel=6) as archive:
        for name in payload_files:
            archive.add(args.relative_model / name, arcname='relative-model/' + name, recursive=False)
    archives[relative_archive.name] = parent.archive_info(relative_archive)
    # Detect a concurrent local change instead of binding an unstable model.
    if model_files(args.relative_model)[0] != model_manifest or parent.sha(args.relative_model / 'manifest.json') != model_digest:
        raise ValueError('Relative model changed during packaging')
    shutil.copy2(args.config, args.output / 'pilot-config.json')
    shutil.copy2(old_path, args.output / 'parent-submission-manifest.json')
    for name in ('prepare_policy_refinement_bundle.py', 'prepare_relative_refinement_bundle.py'):
        committed_file(root, args.revision, 'scripts/' + name, args.output / name)
    files = {name: parent.sha(args.output / name) for name in
             ('pilot-config.json', 'parent-submission-manifest.json',
              'prepare_policy_refinement_bundle.py', 'prepare_relative_refinement_bundle.py')}
    manifest = {'schema': 'dml-policy-refinement-submission-bundle-v1',
        'experiment': 'relative-refinement-2026-12-06', 'created_unix': time.time(),
        'dml_revision': args.revision, 'dependency_revisions': copy.deepcopy(parent.PINS),
        'archives': archives, 'files': files,
        'frozen_model_bundle_manifest_sha256': parent.FROZEN_MANIFEST,
        'relative_model_manifest_sha256': model_digest,
        'parent_submission_manifest_sha256': PARENT_MANIFEST_SHA256,
        'parent_revision': old['dml_revision'],
        'inherited_archives': list(INHERITED_ARCHIVES), 'inherited_archive_transport': transport,
        'local_gate_sha256': old['local_gate_sha256'], 'local_audit_sha256': old['local_audit_sha256'],
        'encoder_worktree_changes_excluded_from_pinned_archive': old.get('encoder_worktree_changes_excluded_from_pinned_archive', []),
        'persistent_staging_files': len(archives) + len(files) + 1,
        'archive_bytes': sum(v['bytes'] for v in archives.values()),
        'expanded_file_bytes': sum(v['expanded_file_bytes'] for v in archives.values()),
        'local_gate_passed': True, 'local_independent_audit_passed': True,
        'new_allocation_budget_seconds': 43200, 'parent_gpu_budget_carried_over': False,
        'submitted': False, 'scientific_states_run': False}
    parent.write(args.output / 'manifest.json', manifest)
    verify(args.output)
    print(json.dumps({'output': str(args.output), 'manifest_sha256': parent.sha(args.output / 'manifest.json'),
                      'model_manifest_sha256': model_digest, 'files': manifest['persistent_staging_files']}))


def verify(bundle):
    manifest = parent.verify(bundle)
    if manifest.get('parent_submission_manifest_sha256') != PARENT_MANIFEST_SHA256 or parent.sha(bundle / 'parent-submission-manifest.json') != PARENT_MANIFEST_SHA256:
        raise ValueError('Original parent provenance changed')
    if manifest.get('inherited_archives') != list(INHERITED_ARCHIVES):
        raise ValueError('Unexpected inherited dependency inventory')
    old = parent.read(bundle / 'parent-submission-manifest.json')
    for name in INHERITED_ARCHIVES:
        if manifest['archives'][name] != old['archives'][name]:
            raise ValueError('Inherited archive differs from original parent')
    if manifest.get('new_allocation_budget_seconds') != 43200 or manifest.get('parent_gpu_budget_carried_over') is not False:
        raise ValueError('New experiment allocation scope changed')
    validate_config(parent.read(bundle / 'pilot-config.json'), manifest['relative_model_manifest_sha256'])
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    q = commands.add_parser('prepare')
    for name in ('parent-bundle', 'config', 'relative-model', 'output'):
        q.add_argument('--' + name, type=Path, required=True)
    q.add_argument('--revision', required=True)
    q.add_argument('--copy-inherited', action='store_true')
    for name in ('verify', 'unpack'):
        q = commands.add_parser(name); q.add_argument('--bundle', type=Path, required=True)
        if name == 'unpack': q.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args)
    elif args.command == 'verify':
        print(json.dumps({'passed': True, 'revision': verify(args.bundle)['dml_revision']}))
    else:
        verify(args.bundle)
        parent.unpack(args)
        model_files(args.output / 'relative-model')


if __name__ == '__main__':
    main()
