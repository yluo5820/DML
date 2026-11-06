"""Continue the existing fixed local run after its live predictor process exits.

This does not launch or restart training, change scientific choices, expand
budgets, or retry failed stages. Every transition is recorded and failures stop.
"""
from __future__ import annotations
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


def read(path):return json.loads(Path(path).read_text())
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda:f.read(1024*1024),b''):h.update(part)
    return h.hexdigest()
def atomic(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def training_receipt(run,config):
    status=read(run/'predictor-supervisor.json')
    if status['status']!='completed' or status['exit_code']!=0 or status.get('supervisor_exit_code')!=0:
        raise RuntimeError('Predictor supervisor did not complete successfully; no dependent stage is authorized')
    directory=run/'fit/predictor';receipt=read(directory/'complete.json')
    expected=config['prediction_training']['epochs']
    if not receipt['passed'] or receipt['epochs']!=expected or receipt['selection']!='final epoch, validation not used for selection':raise ValueError('Wrong predictor completion')
    history=[json.loads(line) for line in (directory/'training.jsonl').read_text().splitlines()]
    if [r['epoch'] for r in history]!=list(range(1,expected+1)):raise ValueError('Incomplete epoch history')
    if sha(directory/'predictor.pt')!=receipt['model_sha256']:raise ValueError('Predictor checkpoint changed')
    return receipt


def environment(root,source):
    env=os.environ.copy();env.update(PYTHONPATH=os.pathsep.join(str(p) for p in [root/'runs/paper-baselines-2026-11-06/python-extra',source/'src',source/'scripts']),
        PYTORCH_ENABLE_MPS_FALLBACK='0',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4',VECLIB_MAXIMUM_THREADS='4')
    return env


def run_stage(a,name,command,source,seconds):
    if seconds<=0:raise RuntimeError(f'Original budget exhausted before {name}; no extension')
    status_path=a.run/f'postfit-{name}-supervisor.json';log=a.run/f'postfit-{name}.log'
    if status_path.exists() or log.exists():raise RuntimeError(f'Preserve existing {name} attempt; no automatic restart')
    atomic(a.run/'continuation_workflow.json',{'state':'running','stage':name,'updated_unix':time.time(),'pid':os.getpid(),'budget_seconds':seconds})
    call=[str(a.python),str(a.validation_source/'scripts/local_job_supervisor.py'),'--seconds',str(seconds),'--cwd',str(a.root),'--status',str(status_path),'--log',str(log),'--',str(a.python),*map(str,command)]
    result=subprocess.run(call,cwd=a.root,env=environment(a.root,source),check=False)
    receipt=read(status_path)
    if result.returncode!=0 or receipt['status']!='completed' or receipt['exit_code']!=0:raise RuntimeError(f'{name} failed; preserve artifacts and inspect {log}')
    print(json.dumps({'completed_stage':name,'elapsed_seconds':receipt['elapsed_seconds'],'supervisor':str(status_path)}),flush=True)
    return receipt


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--run',type=Path,required=True);p.add_argument('--fit-source',type=Path,required=True);p.add_argument('--validation-source',type=Path,required=True);p.add_argument('--python',type=Path,required=True);a=p.parse_args()
    for name in ('root','run','fit_source','validation_source'):setattr(a,name,getattr(a,name).resolve())
    # Preserve the venv executable path: resolving its symlink would select the
    # base interpreter and silently discard the pinned environment.
    a.python=a.python.absolute()
    lock=(a.run/'continuation_workflow.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    config_path=a.fit_source/'configs/visual_baselines_local_2026-11-06.json';config=read(config_path)
    if sha(config_path)!=read(a.run/'data-launch.json')['protocol_sha256']:raise ValueError('Frozen protocol mismatch')
    try:
        while True:
            status=read(a.run/'predictor-supervisor.json')
            if status['status']=='completed':break
            if status['status'] not in ('starting','running'):raise RuntimeError(f"Predictor terminal state: {status['status']}; no restart")
            for pid in [status['supervisor_pid'],status['child_pid']]:
                if pid is None:continue
                try:os.kill(pid,0)
                except ProcessLookupError:
                    # A terminal receipt may be in flight. Recheck the same job,
                    # never interpret a missing handle as permission to resubmit.
                    time.sleep(1);latest=read(a.run/'predictor-supervisor.json')
                    if latest['status']!='completed':raise RuntimeError('Training process disappeared without a completion receipt; requires inspection')
            atomic(a.run/'continuation_workflow.json',{'state':'waiting_for_live_predictor','supervisor_pid':status['supervisor_pid'],'child_pid':status['child_pid'],'updated_unix':time.time(),'pid':os.getpid()})
            time.sleep(30)
        trained=training_receipt(a.run,config)
        atomic(a.run/'postfit-training-gate.json',{'passed':True,'predictor_sha256':trained['model_sha256'],'protocol_sha256':sha(config_path),'created_unix':time.time()})
        common=['--config',config_path,'--data',a.run/'data','--output',a.run/'fit','--source',a.root/'runs/paper-baselines-2026-11-03/sources/vjepa2','--checkpoint',a.root/'runs/paper-baselines-2026-11-03/weights/vjepa2-ac-vitg.pt','--device','mps']
        budget=float(config['local_budgets_seconds']['readouts']);start=time.monotonic();wall_start=time.time()
        def remaining():return budget-max(time.monotonic()-start,time.time()-wall_start)
        for stage in ('features','heads','calibrate','lock'):
            run_stage(a,stage,[a.fit_source/'scripts/fit_visual_local.py',*common,'--stage',stage],a.fit_source,remaining())
        run_stage(a,'prediction-gate',[a.validation_source/'scripts/check_visual_predictions.py','--config',config_path,'--data',a.run/'data','--fit',a.run/'fit','--source',a.root/'runs/paper-baselines-2026-11-03/sources/vjepa2','--device','mps'],a.validation_source,remaining())
        run_stage(a,'execute',[a.validation_source/'scripts/execute_visual_local.py','--config',config_path,'--data',a.run/'data','--fit',a.run/'fit','--inputs',a.root/'runs/mulligan-pilot-2026-11-01-inputs','--output',a.run/'outcomes','--device','mps'],a.validation_source,config['local_budgets_seconds']['heldout_execution'])
        run_stage(a,'audit',[a.validation_source/'scripts/audit_visual_local.py','--config',config_path,'--data',a.run/'data','--fit',a.run/'fit','--outcomes',a.run/'outcomes','--report',a.run/'independent-audit'],a.validation_source,1800)
        verified=read(a.run/'independent-audit/verification.json')
        if not verified['passed']:raise RuntimeError('Final audit did not pass')
        atomic(a.run/'continuation_workflow.json',{'state':'verified_delivery_pending','updated_unix':time.time(),'pid':os.getpid(),'verification_sha256':sha(a.run/'independent-audit/verification.json'),'report':str(a.run/'independent-audit'),'manual_interpretation_and_delivery_required':True})
    except BaseException as error:
        atomic(a.run/'continuation_workflow.json',{'state':'failed','updated_unix':time.time(),'pid':os.getpid(),'error':str(error),'type':type(error).__name__,'automatic_retry':False})
        raise
if __name__=='__main__':main()
