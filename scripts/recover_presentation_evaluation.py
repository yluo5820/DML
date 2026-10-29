"""Resume scoring after the NumPy seed type error, preserving frozen inputs.

The recovery copy differs by one integer conversion only. It never recollects,
trains, or selects models, and keeps the original source and failed logs intact.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def read(path): return json.loads(Path(path).read_text())


def sha(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b''): value.update(chunk)
    return value.hexdigest()


def save(path,value):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True)
    args=parser.parse_args();run=Path(args.run).resolve();recovery=run/'evaluation-recovery-001'
    identity=read(run/'launch_identity.json');start=identity['started_unix'];deadline=identity['deadline_unix']
    receipt=read(recovery/'receipt.json');original=run/'collector-source/scripts/presentation_detector.py'
    repaired=recovery/'presentation_detector.py'
    assert sha(original)==receipt['original_evaluator_sha256']
    assert sha(repaired)==receipt['repaired_evaluator_sha256']
    before=original.read_text();old='manual_seed(seed+197)';new='manual_seed(int(seed+197))'
    assert before.count(old)==1 and repaired.read_text()==before.replace(old,new)
    assert sha(run/'frozen_models.json')==receipt['frozen_models_sha256']
    assert sha(run/'protocol.json')==receipt['protocol_sha256']
    frozen=read(run/'frozen_models.json');assert frozen['complete'] and not frozen['test_seen']
    for path,value in {**frozen['files_sha256'],**frozen['development_inputs_sha256']}.items():
        assert sha(path)==value,path
    cfg=read(run/'protocol.json')
    for role,allocation in cfg['splits'].items():
        rows=[read(p) for p in (run/'data'/role).glob('shard-*/episode-*/episode.json')]
        expected=set(range(allocation['seed'],allocation['seed']+allocation['episodes']))
        assert len(rows)==len(expected) and {r['seed'] for r in rows}==expected
    def status(stage,**extra):
        save(run/'workflow_status.json',{'stage':stage,'elapsed_seconds':time.time()-start,
             'recovery_receipt':str(recovery/'receipt.json'),**extra})
    env=os.environ.copy();bundle=run/'collector-source'
    env.update(PYTHONPATH=os.pathsep.join([str(bundle/'src'),str(bundle/'scripts')]),
               OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    try:
        status('evaluating',recovery='NumPy integer conversion for diffusion-loss seed')
        assert deadline>time.time()
        subprocess.run([sys.executable,str(repaired),'evaluate','--run',str(run)],env=env,
                       check=True,timeout=max(1,deadline-time.time()))
        assert read(run/'evaluation/results.json')['complete']
        assert sha(original)==receipt['original_evaluator_sha256']
        assert sha(repaired)==receipt['repaired_evaluator_sha256']
        save(recovery/'completion.json',{'complete':True,'finished_unix':time.time(),
             'receipt_sha256':sha(recovery/'receipt.json'),
             'results_sha256':sha(run/'evaluation/results.json')})
        status('complete',complete=True)
    except BaseException as exc:
        status('failed',error=repr(exc));raise


if __name__=='__main__': main()
