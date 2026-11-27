"""Single authorized two-job submission. Never rerun after a partial submission."""
import datetime,hashlib,json,os,re,subprocess,sys
from pathlib import Path
from zoneinfo import ZoneInfo
project=Path('/storage/ice1/9/8/yluo432/dml-visual-fullbank-2026-11-27')
revision=sys.argv[1]
receipt=project/'runs/slurm';receipt.mkdir(parents=True,exist_ok=True)
assert not (receipt/'submission-intent.json').exists() and not (receipt/'submission.json').exists()
assert not subprocess.check_output(['squeue','-u','yluo432','-h','--name=dml-visual-fullbank','-o','%i'],text=True).strip(),'Active full-bank job exists'
assert subprocess.check_output(['git','-C',str(project),'rev-parse','HEAD'],text=True).strip()==revision
assert not subprocess.check_output(['git','-C',str(project),'status','--porcelain','--untracked-files=no'],text=True).strip()
base='/storage/ice1/9/8/yluo432'
env=dict(os.environ,DML_PROJECT=str(project),DML_REVISION=revision,DML_RESULTS=base+'/dml-runs/visual-fullbank-2026-11-27',
 DML_PARENT=base+'/dml-runs/visual-baselines-fresh-2026-11-21',DML_PREVIOUS=base+'/dml-runs/visual-fullbank-2026-11-22',DML_BUNDLE=base+'/dml-inputs/visual-baselines-fresh-2026-11-21')
assert not Path(env['DML_RESULTS']).exists()
protocol=project/'configs/visual_fullbank_2026-11-27.json';cfg=json.loads(protocol.read_text())
assert cfg['resources']['wall_seconds']==43200 and cfg['execution_plan']['max_cumulative_gpu_seconds']==86819
q=subprocess.check_output(['lfs','quota','-u','yluo432','/storage/ice1'],text=True)
v=next(x.split() for x in q.splitlines() if x.strip().startswith('/storage/ice1'))
freebytes=(int(v[3])-int(v[1].rstrip('*')))*1024;freeinodes=int(v[7])-int(v[5].rstrip('*'))
assert freebytes>=10*1024**3+128*1024**2 and freeinodes>=8256
record=dict(state='submitting',fixed_revision=revision,protocol_sha256=hashlib.sha256(protocol.read_bytes()).hexdigest(),
 submitted_eastern=datetime.datetime.now(ZoneInfo('America/New_York')).isoformat(),paths={k:v for k,v in env.items() if k.startswith('DML_')},
 resources_per_job=cfg['resources'],prior_gpu_seconds=419,max_new_gpu_seconds=86400,max_cumulative_gpu_seconds=86819,
 project_free_bytes=freebytes,project_free_inodes=freeinodes,all_128_sources_required=True,cleanup_performed=False,jobs=[])
(receipt/'submission-intent.json').write_text(json.dumps(record,indent=2)+'\n')
for i in (0,1):
 args=['sbatch','--parsable']+(['--hold'] if i==0 else ['--dependency=afterok:'+str(record['jobs'][0]['job_id'])])+['cluster/visual_fullbank_shards.sbatch']
 proc=subprocess.run(args,cwd=project,env=dict(env,DML_SHARD=str(i)),capture_output=True,text=True,check=True)
 assert re.fullmatch(r'\d+(;[^\s]+)?',proc.stdout.strip()),proc.stdout
 record['jobs'].append(dict(shard_index=i,job_id=int(proc.stdout.strip().split(';')[0]),source_ids=cfg['execution_plan']['shards'][i],sbatch_stdout=proc.stdout,sbatch_stderr=proc.stderr))
 (receipt/'submission-intent.json').write_text(json.dumps(record,indent=2)+'\n')
record['state']='both_submitted_first_held'
(receipt/'submission.json').write_text(json.dumps(record,indent=2)+'\n')
subprocess.run(['scontrol','release',str(record['jobs'][0]['job_id'])],check=True)
record['state']='submitted';record['first_released_eastern']=datetime.datetime.now(ZoneInfo('America/New_York')).isoformat()
(receipt/'submission.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record,indent=2))
