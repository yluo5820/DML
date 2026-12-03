"""Bounded all-candidate completion of the immutable visual baseline banks."""
import argparse
import json
from pathlib import Path
import pickle
import subprocess
import sys
import time
import numpy as np
from visual_fullbank_common import (sha,read,write,digest,representatives,quota,
    budget_gate,stage_inputs,save_candidate,compare_parent,validate_parent)


def parent_candidates(parent,phase,source):
    directory=parent/phase/'outcomes/sources'/str(source)
    complete=read(directory/'complete.json')
    result={}
    for slot in sorted(set(complete.get('representatives',{}).values())):
        receipt=read(directory/f'candidate-{slot:02d}.json')
        path=directory/f'candidate-{slot:02d}.npz'
        assert sha(path)==receipt['trace_sha256']
        assert receipt['futures']==[100,101,102,103]
        result[slot]=(path,receipt)
    return result


def load_source(output,source):
    directory=output/'inputs'/str(source)
    lock=read(directory/'choice.json')
    if not lock['eligible']:return lock,None,None
    snapshot=pickle.loads((directory/'snapshot.pkl').read_bytes())
    assert snapshot['source']==source and snapshot['env']['timestep']==60
    with np.load(directory/'bank.npz',allow_pickle=False) as f:
        commands=f['commands'][0].copy()
    assert commands.shape==(32,6,7) and np.isfinite(commands).all()
    return lock,snapshot,commands


def engineering(cfg,parent,output,policy,farm):
    from mulligan_runtime import placement
    from preflight_mulligan import rollout,compare
    dest=output/'engineering';dest.mkdir()
    timings=[];records=[]
    for source in cfg['engineering_sources']:
        lock,snapshot,commands=load_source(output,source)
        assert lock['eligible'],'Engineering source ended early; no replacement'
        farm.call('reset',[(source,placement(source))]*16)
        obs=farm.call('restore',[(snapshot,)]*16)
        native=policy.check_native_batch(obs)
        # The published 4-lane continuation is the exact cross-batch reference.
        prior=parent_candidates(parent,'engineering',source)
        slots=sorted({0,1,int(lock['choices']['mulligan_min_q32'])})
        saved={};overlap=0
        for slot in slots:
            r=rollout(policy,farm,snapshot,commands[slot],cfg['futures'],400,True)
            if slot in prior:overlap+=compare_parent(r,prior[slot][0])
            saved[slot]=r
            before=time.perf_counter()
            save_candidate(dest/f'{source}-candidate-{slot:02d}.npz',r,{'source':source,'slot':slot,'futures':cfg['futures'],'engineering':True})
            storage=time.perf_counter()-before
            full=(r['elapsed']+storage)*57/(r['queries']+1)
            timings.append(full)
        checks=[]
        for slot in reversed(slots):
            repeated=rollout(policy,farm,snapshot,commands[slot],cfg['futures'],400,True)
            checks.append({'slot':slot,**compare(saved[slot],repeated)})
            save_candidate(dest/f'{source}-repeat-{slot:02d}.npz',repeated,{'source':source,'slot':slot,'futures':cfg['futures'],'engineering':True})
        assert overlap>=4
        records.append({'model_identities':farm.call('model_identity',[[]]*16),'source':source,'native_parity':native,'exact_order_checks':checks,'exact_old_future_traces':overlap,
            'timings':[{k:r[k] for k in ('elapsed','inference_seconds','physics_seconds','queries')} for r in saved.values()]})
        write(dest/'status.json',{'state':'running','completed_sources':len(records)})
    result={'passed':True,'device':'cuda','lanes':16,'inference_batches':[4,12],'sources':records,
            'full_horizon_seconds_per_candidate':max(timings),'scientific_collection_started':False,
            'files':{p.name:sha(p) for p in dest.glob('*.npz')}}
    write(dest/'verification.json',result);return result


def collect_source(cfg,parent,output,source,policy,farm,deadline):
    from mulligan_runtime import placement
    from preflight_mulligan import rollout,compare
    directory=output/'sources'/str(source);directory.mkdir(parents=True,exist_ok=False)
    lock,snapshot,commands=load_source(output,source)
    lock_sha=sha(output/'inputs'/str(source)/'choice.json')
    if not lock['eligible']:
        assert lock['early_success']
        row={'source':source,'eligible':False,'early_success':True,'allocated':True,'choice_sha256':lock_sha,'files':{}}
        write(directory/'complete.json',row);return row
    prior=parent_candidates(parent,'evaluation',source)
    farm.call('reset',[(source,placement(source))]*16)
    obs=farm.call('restore',[(snapshot,)]*16);native=policy.check_native_batch(obs)
    reps=representatives(commands);overlap=0;unique=sorted(set(reps));files={}
    full=source in cfg['order_checks']
    for slot in unique:
        if time.time()>deadline-cfg['gate']['audit_reserve_seconds']:
            raise TimeoutError('Original allocation reserve reached; preserve incomplete cohort')
        started=time.time();r=rollout(policy,farm,snapshot,commands[slot],cfg['futures'],400,full)
        old=None;old_slot=None
        matches=[s for s in prior if reps[s]==slot]
        assert len(matches)<=1,'Parent selected records must already be deduplicated'
        if matches:
            old_slot=matches[0]
            overlap+=compare_parent(r,prior[old_slot][0]);old=prior[old_slot][1]['trace_sha256']
        record={'source':source,'slot':slot,'futures':cfg['futures'],'started_unix':started,
                'elapsed_seconds':r['elapsed'],'choice_sha256':lock_sha,'command_sha256':digest(commands[slot]),
                'success':[bool(x['success']) for x in r['rows']],
                'terminal_steps':[int(x['step']) for x in r['rows']],
                'final_state_sha256':[x['final_state_sha256'] for x in r['rows']],
                'parent_four_future_trace_sha256':old,'parent_slot':old_slot,'exact_parent_overlap':old is not None,
                'full_integration_vectors':full}
        path=directory/f'candidate-{slot:02d}.npz';save_candidate(path,r,record);files[path.name]=sha(path)
        write(output/'collection_status.json',{'state':'running','source':source,'candidate':slot,'updated_unix':time.time()})
    order=[]
    if full:
        # Replay the full bank in reverse order, with identical native streams.
        for slot in reversed(unique):
            if time.time()>deadline-cfg['gate']['audit_reserve_seconds']:raise TimeoutError('Order-check reserve reached')
            repeated=rollout(policy,farm,snapshot,commands[slot],cfg['futures'],400,True)
            with np.load(directory/f'candidate-{slot:02d}.npz',allow_pickle=False) as old:
                for lane,trace in enumerate(repeated['traces']):
                    for k,v in trace.items():np.testing.assert_array_equal(v,old[f'lane{lane}_{k}'])
                    np.testing.assert_array_equal(repeated['integration'][lane],old[f'lane{lane}_integration'])
            path=directory/f'order-repeat-{slot:02d}.npz'
            save_candidate(path,repeated,{'source':source,'slot':slot,'futures':cfg['futures'],'exact':True})
            files[path.name]=sha(path);order.append({'slot':slot,'exact':True})
    row={'source':source,'allocated':True,'eligible':True,'early_success':False,
         'model_identities':farm.call('model_identity',[[]]*16),'choice_sha256':lock_sha,'representatives':reps,'native_parity':native,
         'exact_parent_future_traces':overlap,'exact_order_checks':order,'files':files}
    write(directory/'complete.json',row);return row


def main():
    p=argparse.ArgumentParser()
    for key in ('config','parent','bundle','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--deadline',type=float,required=True)
    a=p.parse_args();cfg=read(a.config)
    assert cfg['source_ids']==list(range(67000,67128)) and cfg['futures']==list(range(100,116))
    assert cfg['candidates']==32 and cfg['horizon']==400
    assert not (a.output/'input-manifest.json').exists(),'Preserve previous attempt'
    a.output.mkdir(parents=True,exist_ok=True)
    write(a.output/'protocol.json',cfg)
    state=lambda **kw:write(a.output/'workflow_status.json',{'updated_unix':time.time(),**kw})
    farm=None
    try:
        state(state='running',phase='input_verification')
        stage_inputs(cfg,a.parent,a.bundle,a.output)
        from visual_fullbank_runtime import PortableFarm,ParentCompatiblePolicy
        policy=ParentCompatiblePolicy(a.bundle/'inputs/divl/seed-1','cuda');farm=PortableFarm(16,cfg['model_portability'])
        state(state='running',phase='engineering')
        eng=engineering(cfg,a.parent,a.output,policy,farm)
        gate=budget_gate(cfg,eng['full_horizon_seconds_per_candidate'],a.deadline-time.time(),quota())
        write(a.output/'throughput.json',gate)
        if not gate['passed']:raise RuntimeError('Full-cohort time/storage gate failed; no scientific collection')
        write(a.output/'collection-start.json',{'started_unix':time.time(),'protocol_sha256':sha(a.output/'protocol.json'),
            'input_manifest_sha256':sha(a.output/'input-manifest.json'),'engineering_sha256':sha(a.output/'engineering/verification.json'),
            'throughput_sha256':sha(a.output/'throughput.json'),'no_model_or_score_changes':True})
        rows=[];state(state='running',phase='collection')
        for source in cfg['source_ids']:
            space=quota()
            if space['free_bytes']<cfg['gate']['project_reserve_bytes']+128*1024**2 or space['free_inodes']<cfg['gate']['project_reserve_inodes']+80:
                raise RuntimeError('Live storage reserve reached; preserve outputs')
            rows.append(collect_source(cfg,a.parent,a.output,source,policy,farm,a.deadline))
            write(a.output/'collection_status.json',{'state':'running','completed_sources':len(rows),'last_source':source,'updated_unix':time.time()})
            print(json.dumps({'source':source,'completed_sources':len(rows)}),flush=True)
        farm.close();farm=None
        assert sum(r.get('exact_parent_future_traces',0) for r in rows)==2288
        write(a.output/'collection.json',{'sources':rows,'protocol_sha256':sha(a.output/'protocol.json'),'independent_audit_pending':True})
        state(state='running',phase='audit')
        with (a.output/'audit.log').open('w') as log:
            subprocess.run([sys.executable,'scripts/audit_visual_fullbank.py','--run',str(a.output),'--parent',str(a.parent),
                            '--bundle',str(a.bundle),'--report',str(a.output/'evaluation')],check=True,stdout=log,stderr=subprocess.STDOUT,
                           timeout=max(1,a.deadline-time.time()))
        validate_parent(cfg,a.parent,a.bundle)
        state(state='complete',passed=True,local_download_audit_pending=True,
              verification_sha256=sha(a.output/'evaluation/verification.json'))
    except BaseException as error:
        write(a.output/'failure-status.json',{'type':type(error).__name__,'error':str(error),'updated_unix':time.time()})
        state(state='failed',passed=False);raise
    finally:
        if farm is not None:farm.close()


if __name__=='__main__':main()
