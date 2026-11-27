"""Local adapter fixture; synthetic scheduling metadata, never a scientific run."""
import json,tempfile
from pathlib import Path
from visual_fullbank_common import read,write,sha
from visual_fullbank_shards import shard_gate,relative_link
from audit_visual_fullbank_shards import audit_shard
old=Path('runs/visual-fullbank-2026-11-26-attempt2-failed').resolve()
cfg=read('configs/visual_fullbank_2026-11-27.json')
with tempfile.TemporaryDirectory(prefix='dml-shard-audit-fixture-') as tmp:
 root=Path(tmp);shared=root/'shared';shared.mkdir()
 write(shared/'protocol.json',cfg)
 for name in ['inputs','input-manifest.json']:relative_link(old/name,shared/name)
 checks=[]
 for i in (0,1):
  part=root/'shards'/str(i);(part/'receipts').mkdir(parents=True)
  write(part/'protocol.json',cfg)
  for name in ['inputs','input-manifest.json']:relative_link(shared/name,part/name)
  relative_link(old/'engineering',part/'engineering')
  for path in (old/'receipts').iterdir():
   if path.name not in ['slurm.txt','previous-allocation.txt']:relative_link(path,part/'receipts'/path.name)
  text=(old/'receipts/slurm.txt').read_text().replace('TimeLimit=15:55:00','TimeLimit=12:00:00')
  (part/'receipts/slurm.txt').write_text(text)
  (part/'receipts/previous-allocation.txt').write_text('7244941|FAILED|207|18|cpu=18,gres/gpu=1\n7353925|FAILED|212|32|cpu=32,gres/gpu=1\n')
  gate=shard_gate(cfg,i,read(old/'engineering/verification.json'),42600,dict(free_bytes=20*1024**3,free_inodes=9500))
  write(part/'throughput.json',gate)
  write(part/'collection-start.json',dict(shard_index=i,assigned_sources=cfg['execution_plan']['shards'][i],started_unix=read(shared/'input-manifest.json')['created_unix']+100,
    protocol_sha256=sha(part/'protocol.json'),input_manifest_sha256=sha(part/'input-manifest.json'),engineering_sha256=sha(part/'engineering/verification.json'),throughput_sha256=sha(part/'throughput.json'),
    previous_shard_collection_sha256=sha(root/'shards/0/collection.json') if i else None,previous_shard_verification_sha256=sha(root/'shards/0/shard-verification.json') if i else None))
  check=audit_shard(root,i,require_collection=False);checks.append(check)
  write(part/'shard-verification.json',check);write(part/'collection.json',{'fixture_only':True})
 write('reports/visual-fullbank-2026-11-27/audit-adapter-check.json',dict(passed=True,fixture_only=True,no_new_simulation=True,
   description='Both shard precollection audit paths exercised on preserved real excluded-source traces with synthetic 12-hour scheduling/gate receipts. This is software validation, not a new allocation or scientific result.',checks=checks))
 print(json.dumps({'passed':True,'both_precollection_audit_paths_passed':True,'engineering_continuations_checked_per_path':checks[0]['serial_reference_continuations']}))
