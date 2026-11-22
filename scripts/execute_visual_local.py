"""Execute only blind pre-locked visual diagnostic choices on paired futures."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import pickle
import shutil
import time
import numpy as np
from mulligan_runtime import ReferencePolicy,Farm,placement,atomic_json,digest
from preflight_mulligan import rollout,compare,save_rollout
from dml_pilot.paper_baselines.visual_world_model import sha256


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--data',type=Path,required=True)
    p.add_argument('--fit',type=Path,required=True);p.add_argument('--inputs',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',choices=['cpu','mps','cuda'],required=True);a=p.parse_args();cfg=json.loads(a.config.read_text())
    locks=a.fit/'choices';manifest=json.loads((locks/'manifest.json').read_text())
    prediction_gate=a.fit/'features/causal_verification.json'
    gate=json.loads(prediction_gate.read_text())
    if not gate['passed'] or gate['test_outcomes_seen'] or gate['protocol_sha256']!=sha256(a.config):raise ValueError('Trained predictor gate missing or invalid')
    if gate['predictor_sha256']!=sha256(a.fit/'predictor/predictor.pt'):raise ValueError('Verified predictor changed')
    if not manifest['passed'] or manifest['source_ids']!=cfg['sources']['test'] or manifest['test_outcomes_seen']:raise ValueError('Incomplete or contaminated choice locks')
    frozen={row['source']:row['sha256'] for row in manifest['locks']}
    if set(frozen)!=set(cfg['sources']['test']):raise ValueError('Wrong allocated cohort')
    # All choices, models and input hashes are checked BEFORE any execution.
    choices={}
    for source in cfg['sources']['test']:
        path=locks/f'{source}.json'
        if sha256(path)!=frozen[source]:raise ValueError('Choice lock changed')
        lock=json.loads(path.read_text());choices[source]=lock
        if lock['protocol_sha256']!=sha256(a.config) or lock['test_outcomes_seen']:raise ValueError('Protocol/lock mismatch')
        for method,h in lock['model_sha256'].items():
            if sha256(a.fit/'heads'/f'{method}.pt')!=h:raise ValueError('Selected model changed')
        if sha256(a.fit/'calibration/calibration.json')!=lock['calibration_sha256']:raise ValueError('Calibration changed')
        for name,h in lock.get('input_hashes',{}).items():
            if sha256(a.data/'sources'/str(source)/name)!=h:raise ValueError('Causal source input changed')
    if shutil.disk_usage(a.output.parent).free<2*1024**3:raise RuntimeError('Need 2 GiB free local storage')
    a.output.mkdir(exist_ok=False,parents=True)
    atomic_json(a.output/'start.json',{'started_unix':time.time(),'choice_manifest_sha256':sha256(locks/'manifest.json'),'predictor_gate_sha256':sha256(prediction_gate),'protocol_sha256':sha256(a.config),'sources':cfg['sources']['test'],'futures':cfg['futures']})
    policy=ReferencePolicy(a.inputs/'divl/seed-1',a.device)
    if sha256(a.inputs/'divl/seed-1/policy.pt')!=cfg['mulligan_policy_sha256']:raise ValueError('Continuation policy changed')
    farm=Farm(len(cfg['futures']));records=[]
    try:
        for source in cfg['sources']['test']:
            dest=a.output/'sources'/str(source);dest.mkdir(parents=True)
            lock=choices[source];directory=a.data/'sources'/str(source)
            status={'state':'running','source':source,'completed_sources':len(records),'updated_unix':time.time()};atomic_json(a.output/'status.json',status)
            if not lock['eligible']:
                if not lock['early_success']:raise ValueError('Unaccounted ineligible source')
                row={'source':source,'eligible':False,'early_success':True,'choice_lock_sha256':frozen[source],'arms':{name:[True]*len(cfg['futures']) for name in cfg['selection_arms']},'allocated':True}
                atomic_json(dest/'complete.json',row);records.append(row);continue
            with (directory/'snapshot.pkl').open('rb') as f:snapshot=pickle.load(f)
            if snapshot['env']['timestep']!=60:raise ValueError('Wrong source decision time')
            farm.call('reset',[(source,placement(source))]*len(cfg['futures']))
            obs=farm.call('restore',[(snapshot,)]*len(cfg['futures']))
            native=policy.check_native_batch(obs)
            bank=np.load(directory/'bank.npz',allow_pickle=False);commands=bank['commands'][0]
            unique=sorted(set(lock['representatives'].values()));saved={};outcomes={}
            for slot in unique:
                for name,selected in lock['choices'].items():
                    if lock['representatives'][name]==slot:
                        np.testing.assert_array_equal(commands[selected],commands[slot])
                        if digest(commands[selected])!=lock['selected_command_sha256'][name]:raise ValueError('Executed choice differs from lock')
                start=time.time();result=rollout(policy,farm,snapshot,commands[slot],cfg['futures'],400,True)
                path=dest/f'candidate-{slot:02d}.npz';save_rollout(path,result)
                outcome={'slot':slot,'futures':cfg['futures'],'success':[bool(r['success']) for r in result['rows']],
                         'terminal_steps':[int(r['step']) for r in result['rows']],
                         'final_state_sha256':[r['final_state_sha256'] for r in result['rows']],
                         'started_unix':start,'elapsed_seconds':result['elapsed'],'trace_sha256':sha256(path),
                         'choice_lock_sha256':frozen[source],'command_sha256':digest(commands[slot])}
                atomic_json(dest/f'candidate-{slot:02d}.json',outcome);outcomes[slot]=outcome
                if source in cfg['order_checks']:saved[slot]=result
            order=[]
            if source in cfg['order_checks']:
                for slot in reversed(unique):
                    repeated=rollout(policy,farm,snapshot,commands[slot],cfg['futures'],400,True)
                    receipt=compare(saved[slot],repeated);path=dest/f'order-repeat-{slot:02d}.npz';save_rollout(path,repeated)
                    order.append({'slot':slot,**receipt,'trace_sha256':sha256(path)})
            row={'source':source,'eligible':True,'early_success':False,'allocated':True,'choice_lock_sha256':frozen[source],
                 'representatives':lock['representatives'],'native_parity':native,'exact_order_checks':order,
                 'arms':{name:outcomes[lock['representatives'][name]]['success'] for name in cfg['selection_arms']},
                 'files':{path.name:sha256(path) for path in dest.iterdir() if path.is_file()}}
            atomic_json(dest/'complete.json',row);records.append(row)
            print(json.dumps({'source':source,'completed_sources':len(records),'distinct_selected_prefixes':len(unique)}),flush=True)
        atomic_json(a.output/'collection.json',{'passed':True,'sources':records,'protocol_sha256':sha256(a.config),'independent_audit_pending':True})
        atomic_json(a.output/'status.json',{'state':'collected_audit_pending','completed_sources':len(records)})
    except BaseException as error:
        atomic_json(a.output/'failure.json',{'error':str(error),'type':type(error).__name__,'completed_sources':len(records)});raise
    finally:farm.close()
if __name__=='__main__':main()
