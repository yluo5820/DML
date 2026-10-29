"""Freeze and start the approved local follow-up under its absolute deadline."""
from datetime import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time


def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path, data): path.write_text(json.dumps(data, indent=2)+'\n')


def main():
    root=Path(__file__).resolve().parents[1]
    cp=root/'configs/presentation_action_utility_2026-10-29.json'
    protocol=json.loads(cp.read_text())
    deadline=datetime.fromisoformat(protocol['latest_finish']).timestamp()
    if deadline-time.time()<7200: raise RuntimeError('The conservative two-hour bound no longer fits')
    engineering=root/'runs/presentation-action-utility-engineering-2026-10-29'
    receipt=json.loads((engineering/'scoring/preflight.json').read_text())
    assert receipt['passed'] and receipt['neural_future_padding_independence']
    run=root/'runs/presentation-action-utility-2026-10-29'
    if run.exists(): raise RuntimeError('Refusing to overwrite an existing run; inspect before resume')
    run.mkdir()
    for name in ['configs','data','logs','evaluation']: (run/name).mkdir()
    shutil.copy2(cp,run/'protocol.json')
    bundle=run/'collector-source';bundle.mkdir()
    revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()
    archive=subprocess.check_output(['git','archive',revision],cwd=root)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar: tar.extractall(bundle,filter='data')
    assert digest(bundle/'scripts/presentation_action_utility.py')==digest(root/'scripts/presentation_action_utility.py')
    assert digest(bundle/'configs'/cp.name)==digest(cp)
    parent=root/protocol['parent_run'];initial=json.loads((parent/'frozen_models.json').read_text())
    files={**initial['files_sha256'],**initial['development_inputs_sha256']}
    for path,expected in files.items(): assert digest(path)==expected, path
    extra=[run/'protocol.json',parent/'frozen_models.json',parent/'evaluation/results.json',
           root/protocol['collection']['checkpoint'],root/protocol['collection']['env_metadata'],
           engineering/'scoring/preflight.json',engineering/'data/summary.json']
    for top in ['src','scripts','configs']:
        extra.extend(p for p in (bundle/top).rglob('*') if p.is_file())
    extra.extend((root/protocol['collection']['upstream']).rglob('*.py'))
    for path in extra: files[str(path.resolve())]=digest(path)
    save(run/'frozen.json',{'frozen_unix':time.time(),'source_revision':revision,'sha256':files,
        'fresh_followup_test_seen':False,'no_models_retrained':True,
        'initial_observational_test_seen':True,'engineering_preflight_seed':4004})
    env=os.environ.copy()
    env.update({key:'1' for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']})
    env['PYTHONPATH']=str(bundle/'src')+os.pathsep+str(bundle/'scripts')
    env['PYTHONHASHSEED']='0'
    command=[sys.executable,str(bundle/'scripts/local_job_supervisor.py'),
        '--seconds',str(int(deadline-time.time())),'--cwd',str(root),
        '--status',str(run/'supervisor_status.json'),'--log',str(run/'logs/workflow.log'),'--',
        sys.executable,str(bundle/'scripts/presentation_action_utility.py'),'run','--run',str(run)]
    with (run/'logs/supervisor-launch.log').open('ab') as log:
        process=subprocess.Popen(command,cwd=root,env=env,stdin=subprocess.DEVNULL,
            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    record={'started_unix':time.time(),'supervisor_pid':process.pid,'source_revision':revision,
            'command':command,'deadline':protocol['latest_finish'],'workers':protocol['workers'],
            'protocol_sha256':digest(run/'protocol.json'),'frozen_sha256':digest(run/'frozen.json'),
            'resource':'local CPU; same six-worker limit as the completed initial run',
            'engineering_seconds':json.loads((engineering/'data/summary.json').read_text())['collection_ledger']['seconds'],
            'conservative_minutes':120,'expected_completion':'05:30–06:00 Eastern; hard cutoff 06:15'}
    save(run/'launch.json',record)
    report=root/'reports/presentation-action-utility-2026-10-29';report.mkdir(exist_ok=True)
    for name in ['protocol.json','frozen.json','launch.json']: shutil.copy2(run/name,report/name)
    shutil.copy2(engineering/'scoring/preflight.json',report/'preflight.json')
    print(json.dumps(record,indent=2))


if __name__=='__main__':main()
