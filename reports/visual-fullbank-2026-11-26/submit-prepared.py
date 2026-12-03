import datetime,hashlib,json,os,re,subprocess
from pathlib import Path
from zoneinfo import ZoneInfo
project=Path('/storage/ice1/9/8/yluo432/dml-visual-fullbank-2026-11-26')
revision='bab9f974dabdf1b651576cb5a58f5ff5ab30669c'
assert not (project/'runs/slurm/submission.json').exists()
assert not subprocess.check_output(['squeue','-u','yluo432','-h','--name=dml-visual-fullbank','-o','%i'],text=True).strip(),'An active full-bank job already exists; do not duplicate'
subprocess.run(['git','-C',str(project),'checkout','--detach',revision],check=True)
assert subprocess.check_output(['git','-C',str(project),'rev-parse','HEAD'],text=True).strip()==revision
assert not subprocess.check_output(['git','-C',str(project),'status','--porcelain','--untracked-files=no'],text=True).strip()
base='/storage/ice1/9/8/yluo432'
env=dict(os.environ,DML_PROJECT=str(project),DML_REVISION=revision,
 DML_RESULTS=base+'/dml-runs/visual-fullbank-2026-11-26',
 DML_PARENT=base+'/dml-runs/visual-baselines-fresh-2026-11-21',
 DML_PREVIOUS=base+'/dml-runs/visual-fullbank-2026-11-22',
 DML_BUNDLE=base+'/dml-inputs/visual-baselines-fresh-2026-11-21')
assert not Path(env['DML_RESULTS']).exists()
protocol_sha=hashlib.sha256((project/'configs/visual_fullbank_2026-11-26.json').read_bytes()).hexdigest()
assert protocol_sha=='9c5024f080e035140ae0adef5213745c2b0410e9183e0895a4e3cd956c27f613'
q=subprocess.check_output(['lfs','quota','-u','yluo432','/storage/ice1'],text=True)
v=next(x.split() for x in q.splitlines() if x.strip().startswith('/storage/ice1'))
freebytes=(int(v[3])-int(v[1].rstrip('*')))*1024;freeinodes=int(v[7])-int(v[5].rstrip('*'))
assert freebytes>10*1024**3 and freeinodes>8000
record=dict(state='submitting',revision=revision,protocol_sha256=protocol_sha,
 submitted_eastern=datetime.datetime.now(ZoneInfo('America/New_York')).isoformat(),
 paths={k:v for k,v in env.items() if k.startswith('DML_')},project_free_bytes=freebytes,project_free_inodes=freeinodes,
 resources=dict(gpus=1,gpu_type='H200',cpus=32,memory_GiB=96,wall_seconds=57300),prior_gpu_seconds=207,cumulative_max_gpu_seconds=57507,
 all_128_sources_required=True,local_parity_passed=True,cleanup_performed=False)
(project/'runs/slurm/submission-intent.json').write_text(json.dumps(record,indent=2)+'\n')
proc=subprocess.run(['sbatch','--parsable','cluster/visual_fullbank_pipeline.sbatch'],cwd=project,env=env,capture_output=True,text=True,check=True)
assert re.fullmatch(r'\d+(;[^\s]+)?',proc.stdout.strip()),proc.stdout
record.update(state='submitted',job_id=int(proc.stdout.strip().split(';')[0]),sbatch_stdout=proc.stdout,sbatch_stderr=proc.stderr)
with (project/'runs/slurm/submission.json').open('x') as f:json.dump(record,f,indent=2)
print(json.dumps(record,indent=2))
