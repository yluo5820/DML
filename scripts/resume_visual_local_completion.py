"""One explicit resource-guard continuation; preserve the original attempt.

No retraining, additional source, score choice, or outcome-dependent decision.
The original feature attempt must already have stopped at its time guard.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import shutil
import time
from types import SimpleNamespace
import numpy as np
from continue_visual_local import read,sha,atomic,training_receipt,run_stage
from fit_visual_local import source_rows,cache
from dml_pilot.paper_baselines.visual_features import decision_prefix
from dml_pilot.paper_baselines.feature_resume import completed_prefix,validate_feature


def verify_stopped(original):
    status=read(original/'postfit-features-supervisor.json')
    workflow=read(original/'continuation_workflow.json')
    if status['status']!='budget_exhausted' or status['stop_reason']!='wall_time_limit':
        raise ValueError('Only the preserved feature time-guard stop is eligible')
    if workflow['state']!='failed' or not status.get('end_utc'):
        raise ValueError('Original workflow has not stopped')
    for key in ('supervisor_pid','child_pid'):
        try:os.kill(status[key],0)
        except ProcessLookupError:pass
        else:raise ValueError('Original process is still live; do not overlap attempts')
    if any((original/'fit'/name).exists() for name in ('heads','calibration','choices')) or (original/'outcomes').exists():
        raise ValueError('Unexpected later stages; inspect rather than replay')
    return status


def prepare(a,config_path,config):
    old=verify_stopped(a.original);trained=training_receipt(a.original,config)
    previous=SimpleNamespace(data=a.original/'data',output=a.original/'fit',config=config_path,protocol=config)
    rows=source_rows(previous);eligible=[r for r in rows if r['eligible']]
    ids=completed_prefix(a.original/'postfit-features.log',[r['source'] for r in eligible])
    if not ids:raise ValueError('No completed feature artifacts to preserve; inspect the original failure')
    invocations=list((a.original/'fit').glob('invocation-features-*.json'))
    if len(invocations)!=1:raise ValueError('Ambiguous original feature invocation')
    invocation=read(invocations[0])
    assert invocation['protocol_sha256']==sha(config_path)
    assert invocation['collection_sha256']==sha(a.original/'data/collection.json')
    for relative,digest in invocation['code'].items():
        if sha(a.fit_source/relative)!=digest:raise ValueError('Original executed source changed')
    records=[]
    for row in eligible[:len(ids)]:
        source=row['source'];directory=a.original/'data/sources'/str(source)
        with np.load(directory/'prefix.npz',allow_pickle=False) as prefix, np.load(directory/'bank.npz',allow_pickle=False) as bank:
            z=cache(previous,source);observed,_=decision_prefix(z['encoded'],z['steps'],prefix['commands'])
            nominal=int(bank['choices'][0]);slots=list(range(32)) if row['role']=='test' else [nominal]
            path=a.original/'fit/features'/f'{source}.npz'
            digest=validate_feature(path,observed=observed,progress=prefix['progress'],slots=slots,nominal=nominal)
            records.append({'source':source,'path':str(path),'sha256':digest,'prefix_sha256':sha(directory/'prefix.npz'),'bank_sha256':sha(directory/'bank.npz')})
    a.run.mkdir(parents=True,exist_ok=False);(a.run/'fit').mkdir()
    (a.run/'data').symlink_to(a.original/'data',target_is_directory=True)
    for name in ('encoded','predictor'):(a.run/'fit'/name).symlink_to(a.original/'fit'/name,target_is_directory=True)
    for name in ('data-launch.json','predictor-supervisor.json'):shutil.copy2(a.original/name,a.run/name)
    receipt={'protocol_sha256':sha(config_path),'predictor_sha256':trained['model_sha256'],'original_feature_invocation_sha256':sha(invocations[0]),'original_supervisor_sha256':sha(a.original/'postfit-features-supervisor.json'),'original_log_sha256':sha(a.original/'postfit-features.log'),'files':records,'not_reused_unlogged_files':[str(p) for p in sorted((a.original/'fit/features').glob('*.npz')) if int(p.stem) not in ids]}
    atomic(a.run/'reuse-features.json',receipt)
    atomic(a.run/'execution-amendment.json',{'reason':'Measured canonical full-bank extraction exceeds the original one-hour combined post-fit guard','scientific_protocol_sha256':sha(config_path),'original_attempt':str(a.original),'original_stage_status':old['status'],'original_postfit_guard_seconds':3600,'additional_postfit_guard_seconds':5400,'total_postfit_guard_seconds':9000,'heldout_execution_guard_seconds':config['local_budgets_seconds']['heldout_execution'],'reused_completed_sources':ids,'remaining_feature_sources':[r['source'] for r in eligible[len(ids):]],'no_retraining_or_method_change':True,'no_test_outcomes_seen':True,'preserves_all_original_outputs':True,'created_unix':time.time()})


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--original',type=Path,required=True);p.add_argument('--run',type=Path,required=True);p.add_argument('--fit-source',type=Path,required=True);p.add_argument('--validation-source',type=Path,required=True);p.add_argument('--repair-source',type=Path,required=True);p.add_argument('--python',type=Path,required=True);a=p.parse_args()
    for name in ('root','original','run','fit_source','validation_source','repair_source'):setattr(a,name,getattr(a,name).resolve())
    a.python=a.python.absolute();config_path=a.fit_source/'configs/visual_baselines_local_2026-11-06.json';config=read(config_path)
    started=time.monotonic();wall=time.time()
    prepare(a,config_path,config)
    common=['--config',config_path,'--data',a.run/'data','--output',a.run/'fit','--source',a.root/'runs/paper-baselines-2026-11-03/sources/vjepa2','--checkpoint',a.root/'runs/paper-baselines-2026-11-03/weights/vjepa2-ac-vitg.pt','--device','mps']
    def remaining():return 5400-max(time.monotonic()-started,time.time()-wall)
    try:
        run_stage(a,'features',[a.repair_source/'scripts/fit_visual_local.py',*common,'--stage','features','--reuse-features',a.run/'reuse-features.json'],a.repair_source,remaining())
        for stage in ('heads','calibrate','lock'):
            run_stage(a,stage,[a.fit_source/'scripts/fit_visual_local.py',*common,'--stage',stage],a.fit_source,remaining())
        run_stage(a,'prediction-gate',[a.validation_source/'scripts/check_visual_predictions.py','--config',config_path,'--data',a.run/'data','--fit',a.run/'fit','--source',a.root/'runs/paper-baselines-2026-11-03/sources/vjepa2','--device','mps'],a.validation_source,remaining())
        run_stage(a,'execute',[a.validation_source/'scripts/execute_visual_local.py','--config',config_path,'--data',a.run/'data','--fit',a.run/'fit','--inputs',a.root/'runs/mulligan-pilot-2026-11-01-inputs','--output',a.run/'outcomes','--device','mps'],a.validation_source,config['local_budgets_seconds']['heldout_execution'])
        run_stage(a,'audit',[a.validation_source/'scripts/audit_visual_local.py','--config',config_path,'--data',a.run/'data','--fit',a.run/'fit','--outcomes',a.run/'outcomes','--report',a.run/'independent-audit'],a.validation_source,1800)
        if not read(a.run/'independent-audit/verification.json')['passed']:raise RuntimeError('Independent audit did not pass')
        atomic(a.run/'continuation_workflow.json',{'state':'verified_delivery_pending','updated_unix':time.time(),'verification_sha256':sha(a.run/'independent-audit/verification.json'),'manual_interpretation_and_delivery_required':True})
    except BaseException as error:
        atomic(a.run/'continuation_workflow.json',{'state':'failed','updated_unix':time.time(),'error':str(error),'type':type(error).__name__,'automatic_retry':False});raise
if __name__=='__main__':main()
