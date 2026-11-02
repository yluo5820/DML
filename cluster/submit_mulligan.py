"""One-time login-node staging/submission; no training or simulation here."""
from pathlib import Path
import argparse,datetime,hashlib,json,subprocess


def main():
    p=argparse.ArgumentParser();p.add_argument('--revision',required=True);a=p.parse_args()
    assert len(a.revision)==40 and all(c in '0123456789abcdef' for c in a.revision)
    project=Path('/storage/ice1/9/8/yluo432/dml-mulligan-pilot-2026-11-01')
    output=Path('/home/hice1/yluo432/dml-runs/mulligan-pilot-2026-11-01')
    banks=Path('/storage/ice1/9/8/yluo432/dml-mulligan-banks-2026-11-01')
    if not project.exists():
        subprocess.run(['git','clone','--shared','--no-checkout','/storage/ice1/9/8/yluo432/dml.git',str(project)],check=True)
        subprocess.run(['git','sparse-checkout','set','--no-cone','/scripts/','/cluster/','/configs/','/tests/','/.gitignore','/reports/mulligan-pilot-2026-11-01/'],cwd=project,check=True)
        subprocess.run(['git','checkout','--detach',a.revision],cwd=project,check=True)
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=project,text=True).strip()==a.revision
    assert not subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=project,text=True).strip()
    receipt=project/'.mulligan-submission.json';attempt=project/'.mulligan-submission-attempt.json'
    if receipt.exists():print(receipt.read_text());return
    assert not attempt.exists(),'Prior submission attempt requires reconciliation; do not duplicate the job'
    assert not output.exists() and not banks.exists(),'Fresh output paths required'
    quota=subprocess.run(['quota','-w','-p'],text=True,capture_output=True)
    row=next(l.split() for l in quota.stdout.splitlines() if ':/ice/ice_home/' in l)
    home_free=(int(row[3])-int(row[1].rstrip('*')))*1024
    disk=subprocess.run(['lfs','quota','-u','yluo432','/storage/ice1'],text=True,capture_output=True,check=True)
    row=next(l.split() for l in disk.stdout.splitlines() if l.strip().startswith('/storage/ice1 '))
    storage_free=(int(row[3])-int(row[1].rstrip('*')))*1024
    assert home_free>=1024**3 and storage_free>=1024**3
    checks=json.loads((project/'reports/mulligan-pilot-2026-11-01/local-checks.json').read_text())
    assert checks['passed'] and checks['software_checks']==11 and checks['supervisor_checks']==6
    for name,h in checks['script_sha256'].items():assert hashlib.sha256((project/name).read_bytes()).hexdigest()==h
    (project/'runs/slurm').mkdir(parents=True,exist_ok=True)
    cmd=['sbatch','--parsable','--chdir',str(project),'--export',f'ALL,DML_PROJECT={project},DML_RESULTS={output},DML_BANKS={banks},DML_REVISION={a.revision}',str(project/'cluster/mulligan_pilot.sbatch')]
    record={'phase':'submitting','revision':a.revision,'project':str(project),'output':str(output),'banks':str(banks),'gpus':1,'gpu_type':'h200','cpus':32,'memory_gib':64,'wall_limit_hours':8,'command':cmd,'submitted_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'home_free_bytes':home_free,'project_free_bytes':storage_free,'scientific_collection_started':False}
    attempt.write_text(json.dumps(record,indent=2)+'\n')
    response=subprocess.run(cmd,text=True,capture_output=True)
    record.update(phase='submitted' if response.returncode==0 else 'submission_failed',sbatch_stdout=response.stdout,sbatch_stderr=response.stderr,sbatch_exit_code=response.returncode)
    if response.returncode==0:record['job_id']=int(response.stdout.strip().split(';')[0])
    receipt.write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record,indent=2));raise SystemExit(response.returncode)


if __name__=='__main__':main()
