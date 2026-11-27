"""Read-only frozen-input and storage verification; no simulation on login nodes."""
import hashlib,json,subprocess,sys,time
from pathlib import Path
project=Path('/storage/ice1/9/8/yluo432/dml-visual-fullbank-2026-11-27')
base=Path('/storage/ice1/9/8/yluo432')
parent=base/'dml-runs/visual-baselines-fresh-2026-11-21'
bundle=base/'dml-inputs/visual-baselines-fresh-2026-11-21'
previous=base/'dml-runs/visual-fullbank-2026-11-22'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
assert subprocess.check_output(['git','-C',str(project),'rev-parse','HEAD'],text=True).strip()==sys.argv[1]
assert not subprocess.check_output(['git','-C',str(project),'status','--porcelain','--untracked-files=no'],text=True).strip()
cfg=read(project/'configs/visual_fullbank_2026-11-27.json')
original=read(project/'configs/visual_fullbank_2026-11-26.json')
assert {k:v for k,v in cfg.items() if k not in ('resources','pipeline','execution_plan')}=={k:v for k,v in original.items() if k not in ('resources','pipeline')}
assert cfg['execution_plan']['shards']==[list(range(67000,67064)),list(range(67064,67128))]
assert sha(bundle/'manifest.json')==cfg['bundle_manifest_sha256']
for name,h in read(bundle/'manifest.json')['files'].items():assert sha(bundle/name)==h,name
for name,h in cfg['parent_files'].items():assert sha(parent/name)==h,name
assert read(parent/'workflow_status.json')['passed'] and read(parent/'evaluation/audit/verification.json')['passed']
locks=read(parent/'evaluation/fit/choices/manifest.json');assert locks['source_ids']==cfg['source_ids'] and not locks['test_outcomes_seen']
for r in locks['locks']:
 path=parent/'evaluation/fit/choices'/f"{r['source']}.json";assert sha(path)==r['sha256']
 lock=read(path);assert not lock['test_outcomes_seen'] and lock['protocol_sha256']==cfg['parent_protocol_sha256']
 for name,h in lock['model_sha256'].items():assert sha(parent/'evaluation/fit/heads'/f'{name}.pt')==h
 for name,h in lock.get('input_hashes',{}).items():assert sha(parent/'evaluation/data/sources'/str(r['source'])/name)==h
 if lock['eligible']:assert sha(parent/'evaluation/fit/features'/f"{r['source']}.npz")==lock['features_sha256']
assert sha(previous/'engineering/verification.json')==cfg['pipeline']['previous_engineering_sha256']
for name,h in read(previous/'engineering/verification.json')['files'].items():assert sha(previous/'engineering'/name)==h
q=subprocess.check_output(['lfs','quota','-u','yluo432','/storage/ice1'],text=True)
v=next(x.split() for x in q.splitlines() if x.strip().startswith('/storage/ice1'))
freebytes=(int(v[3])-int(v[1].rstrip('*')))*1024;freeinodes=int(v[7])-int(v[5].rstrip('*'))
assert freebytes>=10*1024**3+128*1024**2 and freeinodes>=8256
assert not (base/'dml-runs/visual-fullbank-2026-11-27').exists()
print(json.dumps(dict(passed=True,checked_unix=time.time(),revision=sys.argv[1],protocol_sha256=sha(project/'configs/visual_fullbank_2026-11-27.json'),
 bundle_files=len(read(bundle/'manifest.json')['files']),parent_sources=128,parent_receipts=len(cfg['parent_files']),
 previous_engineering_files=len(read(previous/'engineering/verification.json')['files']),project_free_bytes=freebytes,project_free_inodes=freeinodes,cleanup_performed=False),indent=2))
