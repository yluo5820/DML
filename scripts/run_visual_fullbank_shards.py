"""Two scheduled allocations; frozen per-source collection and full-cohort statistics."""
import argparse
import subprocess
import sys
import time
from pathlib import Path
from visual_fullbank_common import read,write,sha,quota,stage_inputs,validate_parent
from visual_fullbank_shards import contract,shard_gate,relative_link,verify_shared,assemble
from visual_fullbank_pipeline import AsyncFarm
from run_visual_fullbank_pipeline import engineering,collect_source
from audit_visual_fullbank_shards import audit_shard


def main():
    p=argparse.ArgumentParser()
    for key in ('config','parent','previous','bundle','root'): p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--shard',type=int,choices=[0,1],required=True)
    p.add_argument('--deadline',type=float,required=True)
    a=p.parse_args(); cfg=read(a.config); contract(cfg)
    output=a.root/'shards'/str(a.shard); shared=a.root/'shared'
    assert not (output/'protocol.json').exists(),'Preserve prior attempt'
    output.mkdir(parents=True,exist_ok=True)
    write(output/'protocol.json',cfg)
    state=lambda **kw:write(output/'workflow_status.json',dict(updated_unix=time.time(),**kw))
    farms=[]
    try:
        state(state='running',phase='input_verification')
        if a.shard==0:
            assert not shared.exists(); shared.mkdir()
            write(shared/'protocol.json',cfg); stage_inputs(cfg,a.parent,a.bundle,shared)
        else:
            prior=a.root/'shards/0'
            assert read(prior/'workflow_status.json')['state']=='complete' and read(prior/'shard-verification.json')['passed']
            audit_shard(a.root,0)
        validate_parent(cfg,a.parent,a.bundle); verify_shared(shared,cfg)
        relative_link(shared/'inputs',output/'inputs'); relative_link(shared/'input-manifest.json',output/'input-manifest.json')
        from visual_fullbank_runtime import ParentCompatiblePolicy
        policy=ParentCompatiblePolicy(a.bundle/'inputs/divl/seed-1','cuda')
        for _ in range(2): farms.append(AsyncFarm(16,cfg['model_portability']))
        state(state='running',phase='engineering')
        eng=engineering(cfg,a.parent,a.previous,output,policy,farms)
        gate=shard_gate(cfg,a.shard,eng,a.deadline-time.time(),quota()); write(output/'throughput.json',gate)
        if not gate['passed']: raise RuntimeError('Fixed 64-source allocation time/storage gate failed; preserve all artifacts')
        ids=cfg['execution_plan']['shards'][a.shard]
        write(output/'collection-start.json',dict(started_unix=time.time(),shard_index=a.shard,assigned_sources=ids,
              previous_shard_collection_sha256=sha(a.root/'shards/0/collection.json') if a.shard else None,
              previous_shard_verification_sha256=sha(a.root/'shards/0/shard-verification.json') if a.shard else None,
              protocol_sha256=sha(output/'protocol.json'),input_manifest_sha256=sha(output/'input-manifest.json'),
              engineering_sha256=sha(output/'engineering/verification.json'),throughput_sha256=sha(output/'throughput.json'),no_model_or_score_changes=True))
        audit_shard(a.root,a.shard,require_collection=False)
        rows=[];state(state='running',phase='collection')
        for source in ids:
            space=quota()
            if space['free_bytes']<cfg['gate']['project_reserve_bytes']+128*1024**2 or space['free_inodes']<cfg['gate']['project_reserve_inodes']+80:
                raise RuntimeError('Live storage reserve reached; preserve outputs')
            rows.append(collect_source(cfg,a.parent,output,source,policy,farms,a.deadline))
            progress=dict(state='running',shard_index=a.shard,completed_sources=len(rows),last_source=source,updated_unix=time.time())
            write(output/'collection_status.json',progress)
            write(a.root/'workflow_status.json',dict(progress,completed_sources=64*a.shard+len(rows),allocated_sources=128))
            print(__import__('json').dumps(progress),flush=True)
        for farm in farms: farm.close()
        farms=[]
        write(output/'collection.json',dict(sources=rows,protocol_sha256=sha(output/'protocol.json'),independent_audit_pending=True))
        state(state='running',phase='shard_audit')
        write(output/'shard-verification.json',audit_shard(a.root,a.shard))
        validate_parent(cfg,a.parent,a.bundle)
        if a.shard==1:
            state(state='running',phase='combined_audit'); assemble(a.root)
            with (a.root/'audit.log').open('x') as log:
                subprocess.run([sys.executable,'scripts/audit_visual_fullbank_shards.py','--run',str(a.root),'--parent',str(a.parent),
                      '--bundle',str(a.bundle),'--report',str(a.root/'evaluation')],check=True,stdout=log,stderr=subprocess.STDOUT,
                      timeout=max(1,a.deadline-time.time()))
            write(a.root/'workflow_status.json',dict(state='complete',passed=True,completed_sources=128,local_download_audit_pending=True,
                  verification_sha256=sha(a.root/'evaluation/verification.json'),updated_unix=time.time()))
        else:
            write(a.root/'workflow_status.json',dict(state='awaiting_second_allocation',completed_sources=64,allocated_sources=128,
                  full_scientific_audit_pending=True,updated_unix=time.time()))
        state(state='complete',passed=True,completed_sources=64,full_cohort_complete=a.shard==1)
    except BaseException as error:
        write(output/'failure-status.json',dict(type=type(error).__name__,error=str(error),updated_unix=time.time()))
        state(state='failed',passed=False)
        write(a.root/'workflow_status.json',dict(state='failed',failed_shard=a.shard,passed=False,updated_unix=time.time()))
        raise
    finally:
        for farm in farms: farm.close()


if __name__=='__main__': main()
