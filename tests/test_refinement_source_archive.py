"""Exercise the collector's evidence package through the independent platform audit."""
import json
import os
import subprocess
import tarfile
from pathlib import Path

import pytest

from audit_refinement_controller_model import verify_backend_build
from check_refinement_controller_model import archive_sources, sha


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def platform_archive(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    archive = tmp_path / 'source'
    archive.mkdir()
    parent = tmp_path / 'parent'
    parent.mkdir()
    (parent / 'protocol.json').write_text('{}')
    geometry = tmp_path / 'panda-model.json'
    geometry.write_text('{}')
    binary = tmp_path / 'gtdynamics_refinement'
    binary.write_bytes(b'platform-binary-test-fixture')
    hashes = archive_sources(archive,
        'configs/policy_refinement_engineering_constrained_model_2026-12-01.json',
        'configs/policy_refinement_engineering_gtdynamics_2026-12-01.json',
        {'geometry_receipt': str(geometry), 'parent_run': str(parent)}, binary)

    # The existing pinned build receipt supplies the actual planner-source
    # identities. Stub numerical receipts here; a fresh excluded-state screen
    # separately exercises the complete independent numerical/replay audit.
    build = json.loads((ROOT / 'reports/policy-refinement-pilot-2026-12-01/backend-build-receipt.json').read_text())
    build['binary_sha256'] = sha(binary)
    build_path = tmp_path / 'build.json'
    build_path.write_text(json.dumps(build))
    weights = {'fixture': 'unchanged objective'}
    original = tmp_path / 'original'
    original.mkdir()
    (original / 'planner-lock.json').write_text(json.dumps(
        {'hashes': build['project_sources_sha256'], 'weights': weights}))
    check = dict(passed=True, neutral_exact=True, fk_configurations=70,
        fk_max_matrix_abs_error=0., measured_site_max_position_abs_error_m=0.,
        measured_site_max_rotation_abs_error=0., model_sha256=sha(geometry),
        fixed_objective=weights, refinements=[dict(binary_sha256=sha(binary),
            weights=weights, iteration_cap_reached=False, position_error_m=[0.],
            max_joint_limit_violation_rad=0.) for _ in range(16)])
    check_path = tmp_path / 'check.json'
    check_path.write_text(json.dumps(check))
    return archive, original, build_path, check_path, hashes


def test_collector_archive_satisfies_platform_source_identity_audit(platform_archive):
    archive, original, build_path, check_path, hashes = platform_archive
    result = verify_backend_build(archive, original, build_path, check_path)
    assert result['pinned_sources_verified']
    for name in ('cpp/gtdynamics_refinement/main.cpp', 'cpp/gtdynamics_refinement/CMakeLists.txt'):
        assert hashes[name] == sha(archive / Path(name).name)


@pytest.mark.parametrize('name', ['main.cpp', 'CMakeLists.txt'])
def test_missing_planner_evidence_still_blocks_platform_audit(platform_archive, name):
    archive, original, build_path, check_path, _ = platform_archive
    (archive / name).unlink()
    with pytest.raises(FileNotFoundError, match=name):
        verify_backend_build(archive, original, build_path, check_path)


def test_altered_planner_evidence_still_blocks_platform_audit(platform_archive):
    archive, original, build_path, check_path, _ = platform_archive
    (archive / 'main.cpp').write_text('different implementation')
    with pytest.raises(ValueError, match='Unchanged planner implementation'):
        verify_backend_build(archive, original, build_path, check_path)


def test_launcher_archive_preserves_subsecond_action_order(tmp_path):
    evidence = tmp_path / 'node-controller-gate'
    evidence.mkdir()
    locked_at = 1796444258.5034425
    outcome = evidence / 'forward-00.npz'
    outcome.write_bytes(b'recorded-outcome')
    os.utime(outcome, ns=(1796444258750000000, 1796444258750000000))
    packed = tmp_path / 'gate.tar.gz'
    subprocess.run(['tar', '--format=pax', '-C', str(tmp_path), '-czf',
                    str(packed), evidence.name], check=True)
    extracted = tmp_path / 'extracted'
    with tarfile.open(packed) as archive:
        archive.extractall(extracted, filter='data')
    restored = extracted / evidence.name / outcome.name
    assert restored.stat().st_mtime == outcome.stat().st_mtime
    assert restored.stat().st_mtime > locked_at
    assert restored.read_bytes() == outcome.read_bytes()
    launcher = (ROOT / 'cluster/policy_refinement_pilot.sbatch').read_text()
    for line in launcher.splitlines():
        if 'tar ' in line and 'node-controller-gate' in line:
            assert '--format=pax' in line  # success and failure paths
