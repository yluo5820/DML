"""Bounded natural-rollout detector workflow using an immutable collector bundle."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def save(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(path)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True)
    p.add_argument('--protocol',default='configs/presentation_detector_2026-10-29.json')
    args=p.parse_args();root=Path.cwd();out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    config=json.loads(Path(args.protocol).read_text());bundle=out/'collector-source'
    if config['status']!='frozen_before_collection':
        raise ValueError('This experiment is a draft awaiting user approval')
    if not bundle.is_dir(): raise RuntimeError('Create the immutable collector source bundle first')
    existing=out/'protocol.json'
    if existing.exists() and json.loads(existing.read_text())!=config: raise ValueError('Protocol changed')
    save(existing,config)
    identity=out/'launch_identity.json'
    if identity.exists():
        saved=json.loads(identity.read_text());start=saved['started_unix'];deadline=saved['deadline_unix']
        assert saved['protocol_sha256']==hashlib.sha256(existing.read_bytes()).hexdigest()
    else:
        start=time.time();deadline=start+config['wall_budget_seconds']
        save(identity,{'started_unix':start,'deadline_unix':deadline,
                       'protocol_sha256':hashlib.sha256(existing.read_bytes()).hexdigest()})
    if time.time()>=deadline: raise TimeoutError('Original wall budget is exhausted')
    env=os.environ.copy();env.update(PYTHONPATH=str(bundle/'src'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    (out/'logs').mkdir(exist_ok=True);(out/'configs').mkdir(exist_ok=True)
    def status(stage,**kw): save(out/'workflow_status.json',{'stage':stage,'elapsed_seconds':time.time()-start,**kw})
    def run(cmd,log):
        with log.open('a') as f:
            subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,env=env,cwd=root,
                           timeout=max(1,deadline-time.time()),check=True)
    def collect(role):
        allocation=config['splits'][role];jobs=[]
        for offset in range(0,allocation['episodes'],32):
            shard=offset//32;path=out/'data'/role/f'shard-{shard:03d}';path.parent.mkdir(parents=True,exist_ok=True)
            cp=out/'configs'/f'{role}-{shard:03d}.json'
            save(cp,{**config['collection'],'split':'presentation_'+role})
            cmd=[sys.executable,str(bundle/'scripts/collect_diffusion_natural.py'),'--config',str(cp),
                 '--episodes',str(min(32,allocation['episodes']-offset)),'--seed',str(allocation['seed']+offset),
                 '--output',str(path),'--resume']
            jobs.append((cmd,out/'logs'/f'{role}-{shard:03d}.log'))
        with ThreadPoolExecutor(max_workers=config['workers']) as pool:
            futures=[pool.submit(run,*job) for job in jobs]
            for n,f in enumerate(as_completed(futures),1):
                f.result();status('collecting',role=role,complete_shards=n,total_shards=len(jobs))
        rows=[json.loads(p.read_text()) for p in (out/'data'/role).glob('shard-*/episode-*/episode.json')]
        expected=set(range(allocation['seed'],allocation['seed']+allocation['episodes']))
        assert len(rows)==len(expected) and {r['seed'] for r in rows}==expected
        save(out/f'{role}-receipt.json',{'episodes':len(rows),'seeds':sorted(expected),'successes':sum(r['success'] for r in rows),
             'transitions':sum(r['steps'] for r in rows),'collector_seconds':sum(r['seconds'] for r in rows)})
    try:
        status('starting')
        for role in ['train','selection','calibration']: collect(role)
        status('training')
        if not (out/'frozen_models.json').exists():
            run([sys.executable,str(bundle/'scripts/presentation_detector.py'),'train','--run',str(out)],out/'logs/training.log')
        frozen=json.loads((out/'frozen_models.json').read_text())
        assert frozen['complete'] is True
        for name,digest in frozen['files_sha256'].items():
            assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest
        collect('test')
        status('evaluating')
        run([sys.executable,str(bundle/'scripts/presentation_detector.py'),'evaluate','--run',str(out)],out/'logs/evaluation.log')
        status('complete',complete=True)
    except BaseException as exc:
        status('failed',error=repr(exc));raise


if __name__=='__main__': main()
