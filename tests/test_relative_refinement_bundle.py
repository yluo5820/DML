"""Packaging and launcher checks without simulation, uploads or submission."""
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import prepare_relative_refinement_bundle as bundle
import prepare_policy_refinement_bundle as parent


def commit(root):
    subprocess.run(['git', 'init', '-q', str(root)], check=True)
    subprocess.run(['git', '-C', str(root), 'add', '.'], check=True)
    subprocess.run(['git', '-C', str(root), '-c', 'user.name=Bundle Test',
        '-c', 'user.email=test@example.invalid', '-c', 'commit.gpgsign=false',
        'commit', '-qm', 'fixture'], check=True)
    return parent.git(root, 'rev-parse', 'HEAD')


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    project = tmp_path / 'project'; project.mkdir()
    model = tmp_path / 'model'; model.mkdir()
    for name in ('model.npz', 'training-arrays.npz', 'cv-results.json', 'prediction-fixtures.npz'):
        (model/name).write_bytes(('frozen ' + name).encode())
    parent.write(model/'manifest.json', {'schema': bundle.MODEL_SCHEMA,
        'files': {p.name: parent.sha(p) for p in model.iterdir()}})
    config = {'sources': {'engineering': [66990, 66991], 'dev': [], 'fresh': list(range(69300, 69364))},
              'futures': {'dev': list(range(100, 104)), 'fresh': list(range(100, 108))},
              'runtime_budget_seconds': 43200, 'storage_budget_inodes': 6000,
              'paths': {'relative_model_bundle': 'relative-model'},
              'relative_model_manifest_sha256': parent.sha(model/'manifest.json')}
    files = {'scripts/run_policy_refinement_pilot.py': '# fixed runner\n',
             'scripts/audit_policy_refinement_pilot.py': '# independent checks\n',
             'scripts/prepare_policy_refinement_bundle.py': Path(parent.__file__).read_text(),
             'scripts/prepare_relative_refinement_bundle.py': Path(bundle.__file__).read_text(),
             'scripts/relative_refinement_scorer.py': '# fixed model loader\n',
             'cluster/relative_refinement.sbatch': '# isolated job\n',
             'configs/relative_refinement_2026-12-06.json': json.dumps(config, indent=2)+'\n'}
    for name, content in files.items():
        path=project/name; path.parent.mkdir(parents=True, exist_ok=True); path.write_text(content)
    revision = commit(project)
    monkeypatch.setattr(bundle, '__file__', str(project/'scripts/prepare_relative_refinement_bundle.py'))
    old=tmp_path/'old'; old.mkdir(); archives={}
    for name in (*bundle.INHERITED_ARCHIVES, 'dml-source.tar.gz'):
        with tarfile.open(old/name, 'w:gz') as archive:
            data=b'original immutable bytes'
            member=tarfile.TarInfo(name.removesuffix('.tar.gz')+'/file.txt');member.size=len(data)
            archive.addfile(member, io.BytesIO(data))
        archives[name]=parent.archive_info(old/name)
    (old/'pilot-config.json').write_text('{"original": true}\n')
    (old/'prepare_policy_refinement_bundle.py').write_text('# original helper\n')
    parent.write(old/'manifest.json', {'schema':'dml-policy-refinement-submission-bundle-v1',
        'dml_revision':'1'*40,'dependency_revisions':parent.PINS,
        'frozen_model_bundle_manifest_sha256':parent.FROZEN_MANIFEST,
        'archives':archives,'files':{name:parent.sha(old/name) for name in
                                  ('pilot-config.json','prepare_policy_refinement_bundle.py')},
        'local_gate_passed':True,'local_independent_audit_passed':True,
        'local_gate_sha256':'2'*64,'local_audit_sha256':'3'*64})
    monkeypatch.setattr(bundle, 'PARENT_MANIFEST_SHA256', parent.sha(old/'manifest.json'))
    return SimpleNamespace(parent_bundle=old, relative_model=model,
        config=project/'configs/relative_refinement_2026-12-06.json',
        revision=revision,output=tmp_path/'new',copy_inherited=True)


def test_new_bundle_roundtrip_preserves_parent_and_binds_frozen_model(prepared):
    a=prepared; before={p.name:parent.sha(p) for p in a.parent_bundle.iterdir()}
    bundle.prepare(a); manifest=bundle.verify(a.output)
    assert manifest['dml_revision']==a.revision
    assert manifest['parent_revision']=='1'*40
    assert manifest['relative_model_manifest_sha256']==parent.sha(a.relative_model/'manifest.json')
    assert manifest['parent_gpu_budget_carried_over'] is False
    assert manifest['persistent_staging_files']==len(list(a.output.iterdir()))
    assert {p.name:parent.sha(p) for p in a.parent_bundle.iterdir()}==before
    destination=a.output.parent/'unpacked'
    parent.unpack(SimpleNamespace(bundle=a.output,output=destination))
    model, files=bundle.model_files(destination/'relative-model')
    assert model['files']==parent.read(a.relative_model/'manifest.json')['files']
    assert set(files)==set(model['files'])|{'manifest.json'}
    assert (destination/'source/configs/relative_refinement_2026-12-06.json').read_bytes()==a.config.read_bytes()
    with pytest.raises(FileExistsError):bundle.prepare(a)


def test_changed_parent_rejected_before_creating_output(prepared):
    (prepared.parent_bundle/'manifest.json').write_text('{}')
    with pytest.raises(ValueError,match='exact completed pilot parent'):bundle.prepare(prepared)
    assert not prepared.output.exists()


@pytest.mark.parametrize('corruption', ['extra','digest','symlink'])
def test_incomplete_or_unbound_model_rejected_before_staging(prepared,corruption):
    if corruption=='extra':(prepared.relative_model/'unexpected.json').write_text('{}')
    elif corruption=='digest':(prepared.relative_model/'model.npz').write_bytes(b'changed')
    else:(prepared.relative_model/'extra-link').symlink_to(prepared.config)
    with pytest.raises(ValueError):bundle.prepare(prepared)
    assert not prepared.output.exists()


def test_config_must_be_committed_at_exact_submitted_revision(prepared):
    # A whitespace-only change is still outside the submitted source identity.
    prepared.config.write_text(prepared.config.read_text()+'\n')
    with pytest.raises(ValueError,match='exactly equal the committed config'):bundle.prepare(prepared)
    assert not prepared.output.exists()


@pytest.mark.parametrize('change', ['source_overlap','too_few_sources','wrong_model','old_budget'])
def test_invalid_scientific_allocation_or_model_identity_rejected(prepared,change):
    config=parent.read(prepared.config)
    if change=='source_overlap':config['sources']['fresh'][0]=69100
    elif change=='too_few_sources':config['sources']['fresh'].pop()
    elif change=='wrong_model':config['relative_model_manifest_sha256']='0'*64
    else:config['runtime_budget_seconds']=28800
    parent.write(prepared.config,config)
    with pytest.raises(ValueError):bundle.prepare(prepared)
    assert not prepared.output.exists()


def test_modified_archive_is_rejected_before_unpack(prepared):
    bundle.prepare(prepared)
    with (prepared.output/'relative-model.tar.gz').open('ab') as f:f.write(b'tampered')
    destination=prepared.output.parent/'invalid-unpack'
    with pytest.raises(ValueError,match='archive identity mismatch'):
        parent.unpack(SimpleNamespace(bundle=prepared.output,output=destination))
    assert not destination.exists()


def test_hardlink_reuse_is_exact_and_never_overwrites(prepared):
    prepared.copy_inherited=False;bundle.prepare(prepared)
    for name in bundle.INHERITED_ARCHIVES:
        assert (prepared.output/name).stat().st_ino==(prepared.parent_bundle/name).stat().st_ino
    assert parent.sha(prepared.parent_bundle/'manifest.json')==bundle.PARENT_MANIFEST_SHA256


def launcher_script():
    return (Path(__file__).resolve().parents[1]/'cluster/relative_refinement.sbatch').read_text()


@pytest.mark.parametrize('limit,valid', [('12:00:00',True),('12:00:01',False),('16:00:00',False)])
def test_launcher_enforces_new_12h_budget_without_scheduler_roundoff(tmp_path,limit,valid):
    source=launcher_script()
    code=source.split('"$bootstrap" - "$results" "$prior_seconds" <<\'PY\'\n',1)[1].split('\nPY\n',1)[0]
    (tmp_path/'receipts').mkdir()
    (tmp_path/'receipts/slurm.txt').write_text(
        'StartTime=2026-12-07T04:00:00 EndTime=2026-12-07T16:00:01 TimeLimit='+limit)
    result=subprocess.run([sys.executable,'-',str(tmp_path),'0'],input=code,text=True,capture_output=True)
    assert (result.returncode==0)==valid,result.stderr
    if valid:
        receipt=parent.read(tmp_path/'receipts/allocation-budget.json')
        assert receipt['original_total_seconds']==43200
        assert receipt['effective_allocation_end_unix']-receipt['actual_start_unix']==43200
        assert receipt['workflow_deadline_unix']==receipt['effective_allocation_end_unix']-120
        assert receipt['parent_gpu_budget_carried_over'] is False


def test_launcher_retains_node_gates_and_strict_cuda_runtime():
    text=launcher_script()
    for literal in ['--cpus-per-task=12','--mem=64G','--time=12:00:00','--partition=coc-gpu,ice-gpu',
                    'node-controller-gate','node-controller-audit','platform-identity',
                    "'torch':'2.11.0+cu128'", "'numpy':'2.2.6'", "'scipy':'1.17.1'",
                    'relative-model-contract','--expected-manifest-sha256',
                    'run_bounded 43200 workflow','--stage all']:
        assert literal in text,literal
    path=Path(__file__).resolve().parents[1]/'cluster/relative_refinement.sbatch'
    subprocess.run(['bash','-n',str(path)],check=True)
