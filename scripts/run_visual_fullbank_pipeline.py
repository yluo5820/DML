"""Authorized execution-only retry, with overlapped groups and explicit startup profiling."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import numpy as np
from visual_fullbank_common import (sha, read, write, digest, representatives, quota,
    stage_inputs, save_candidate, compare_parent, validate_parent)
from run_visual_fullbank import parent_candidates, load_source
from visual_fullbank_pipeline import AsyncFarm, rollout_pair, execution_contract, pipeline_gate


def exact_saved(result, path):
    with np.load(path, allow_pickle=False) as old:
        for i, trace in enumerate(result['traces']):
            for k, v in trace.items(): np.testing.assert_array_equal(v, old[f'lane{i}_{k}'])
            np.testing.assert_array_equal(result['integration'][i], old[f'lane{i}_integration'])
    return True


def prepare_source(source, snapshot, policy, farms):
    from mulligan_runtime import placement
    begin = time.perf_counter()
    for farm in farms: farm.submit('reset', [(source, placement(source))]*len(farm.pipes))
    for farm in farms: farm.finish()
    obs = [f.call('restore', [(snapshot,)]*len(f.pipes)) for f in farms]
    np.testing.assert_array_equal(obs[0], obs[1])
    native = policy.check_native_batch(obs[0])
    return native, time.perf_counter()-begin


def engineering(cfg, parent, previous, output, policy, farms):
    from preflight_mulligan import compare
    dest = output/'engineering'; dest.mkdir()
    old_eng = read(previous/'engineering/verification.json')
    assert old_eng['passed'] and sha(previous/'engineering/verification.json') == cfg['pipeline']['previous_engineering_sha256']
    # Preserve an independently auditable serial reference alongside this attempt.
    refs = output/'receipts/previous-engineering'; refs.mkdir()
    shutil.copy2(previous/'engineering/verification.json', refs/'verification.json')
    for name, h in old_eng['files'].items():
        assert sha(previous/'engineering'/name) == h
        shutil.copy2(previous/'engineering'/name, refs/name)
    sources, pair_samples, cold = [], [], []
    for source in cfg['engineering_sources']:
        lock, snapshot, commands = load_source(output, source)
        assert lock['eligible'], 'Engineering source ended early; no replacements'
        native, setup = prepare_source(source, snapshot, policy, farms)
        # Explicitly charge cold first stepping once to the allocation, then restore.
        # Warm-up is fixed before new outcomes and is never pooled into science.
        begun = time.perf_counter()
        warm, wt = rollout_pair(policy, farms, snapshot, [commands[0], commands[0]], cfg['futures'], 66, True)
        compare(warm[0], warm[1])
        with np.load(refs/f'{source}-candidate-00.npz', allow_pickle=False) as ref:
            for r in warm:
                for i,t in enumerate(r['traces']):
                    for k,v in t.items(): np.testing.assert_array_equal(v, ref[f'lane{i}_{k}'][:len(v)])
                    np.testing.assert_array_equal(r['integration'][i], ref[f'lane{i}_integration'][:len(r['integration'][i])])
        for group,r in enumerate(warm):
            save_candidate(dest/f'{source}-warm-{group}.npz',r,
                           {'source':source,'group':group,'slot':0,'futures':cfg['futures'],'engineering':True,'end_step':66})
        cold.append(dict(source=source, seconds=time.perf_counter()-begun, timing=wt, exact=True))
        prior = parent_candidates(parent, 'engineering', source)
        native_slot = int(lock['choices']['mulligan_min_q32'])
        pairs = [[native_slot if x=='native' else x for x in p] for p in cfg['pipeline']['profile_pair_slots']]
        saved, checks, overlap, checked = {}, [], 0, set()
        for index, slots in enumerate(pairs):
            rr, timing = rollout_pair(policy, farms, snapshot, [commands[s] for s in slots], cfg['futures'], 400, True)
            save_start = time.perf_counter()
            for slot, r in zip(slots, rr):
                assert exact_saved(r, refs/f'{source}-candidate-{slot:02d}.npz')
                path = dest/f'{source}-candidate-{slot:02d}.npz'
                if slot not in saved:
                    saved[slot] = r
                    if slot in prior: overlap += compare_parent(r, prior[slot][0])
                    save_candidate(path, r, {'source':source,'slot':slot,'futures':cfg['futures'],'engineering':True})
                else:
                    check = compare(saved[slot], r)
                    if slot not in checked:
                        checks.append({'slot':slot, **check}); checked.add(slot)
                        save_candidate(dest/f'{source}-repeat-{slot:02d}.npz', r,
                                       {'source':source,'slot':slot,'futures':cfg['futures'],'engineering':True})
            timing.update(source=source, pair_index=index, slots=slots, serialization_seconds=time.perf_counter()-save_start)
            pair_samples.append(timing)
        assert checked == set(saved) and overlap >= 4
        identities = [f.call('model_identity', [[]]*16) for f in farms]
        assert identities[0] == identities[1]
        sources.append(dict(source=source, source_setup_seconds=setup+cold[-1]['seconds'], native_parity=native,
                            model_identities=identities[0], second_group_model_identities=identities[1],
                            exact_order_checks=checks, exact_old_future_traces=overlap,
                            exact_previous_serial_slots=sorted(saved)))
        write(dest/'status.json', {'state':'running', 'completed_sources':len(sources)})
    result = dict(passed=True,device='cuda',lanes=16,groups=2,inference_batches=[4,12],
                  sources=sources,pair_samples=pair_samples,cold_start_seconds=sum(x['seconds'] for x in cold),
                  cold_start=cold,scientific_collection_started=False,
                  files={p.name:sha(p) for p in dest.glob('*.npz')})
    write(dest/'verification.json', result)
    return result


def collect_source(cfg, parent, output, source, policy, farms, deadline):
    directory=output/'sources'/str(source); directory.mkdir(parents=True,exist_ok=False)
    lock,snapshot,commands=load_source(output,source)
    lock_sha=sha(output/'inputs'/str(source)/'choice.json')
    if not lock['eligible']:
        assert lock['early_success']
        row=dict(source=source,eligible=False,early_success=True,allocated=True,choice_sha256=lock_sha,files={})
        write(directory/'complete.json',row); return row
    prior=parent_candidates(parent,'evaluation',source)
    native,setup=prepare_source(source,snapshot,policy,farms)
    reps=representatives(commands); overlap=0; unique=sorted(set(reps)); files={}
    full=source in cfg['order_checks']; timings=[]
    for index in range(0,len(unique),2):
        if time.time()>deadline-cfg['gate']['audit_reserve_seconds']:
            raise TimeoutError('Original allocation reserve reached; preserve incomplete cohort')
        slots=unique[index:index+2]; started=time.time()
        rr,timing=rollout_pair(policy,farms,snapshot,[commands[s] for s in slots],cfg['futures'],400,full)
        before=time.perf_counter()
        for slot,r in zip(slots,rr):
            old=None; old_slot=None
            matches=[s for s in prior if reps[s]==slot]
            assert len(matches)<=1,'Parent selected records must already be deduplicated'
            if matches:
                old_slot=matches[0]
                overlap+=compare_parent(r,prior[old_slot][0]); old=prior[old_slot][1]['trace_sha256']
            record=dict(source=source,slot=slot,futures=cfg['futures'],started_unix=started,
                        elapsed_seconds=r['elapsed'],choice_sha256=lock_sha,command_sha256=digest(commands[slot]),
                        success=[bool(x['success']) for x in r['rows']],
                        terminal_steps=[int(x['step']) for x in r['rows']],
                        final_state_sha256=[x['final_state_sha256'] for x in r['rows']],
                        parent_four_future_trace_sha256=old,parent_slot=old_slot,exact_parent_overlap=old is not None,
                        full_integration_vectors=full)
            path=directory/f'candidate-{slot:02d}.npz'; save_candidate(path,r,record); files[path.name]=sha(path)
        timing.update(slots=slots,serialization_seconds=time.perf_counter()-before); timings.append(timing)
        write(output/'collection_status.json',dict(state='running',source=source,candidate=slots[-1],updated_unix=time.time()))
    order=[]; reverse=list(reversed(unique))
    if full:
        for index in range(0,len(reverse),2):
            if time.time()>deadline-cfg['gate']['audit_reserve_seconds']: raise TimeoutError('Order-check reserve reached')
            slots=reverse[index:index+2]
            rr,timing=rollout_pair(policy,farms,snapshot,[commands[s] for s in slots],cfg['futures'],400,True)
            before=time.perf_counter()
            for slot,r in zip(slots,rr):
                exact_saved(r,directory/f'candidate-{slot:02d}.npz')
                path=directory/f'order-repeat-{slot:02d}.npz'
                save_candidate(path,r,{'source':source,'slot':slot,'futures':cfg['futures'],'exact':True})
                files[path.name]=sha(path); order.append({'slot':slot,'exact':True})
            timing.update(slots=slots,serialization_seconds=time.perf_counter()-before,order_repeat=True); timings.append(timing)
    identities=[f.call('model_identity',[[]]*16) for f in farms]
    assert identities[0]==identities[1]
    row=dict(source=source,allocated=True,eligible=True,early_success=False,
             model_identities=identities[0],second_group_model_identities=identities[1],
             choice_sha256=lock_sha,representatives=reps,native_parity=native,
             exact_parent_future_traces=overlap,exact_order_checks=order,files=files,
             source_setup_seconds=setup,pipeline_timings=timings)
    write(directory/'complete.json',row); return row


def main():
    p=argparse.ArgumentParser()
    for key in ('config','parent','previous','bundle','output'): p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--deadline',type=float,required=True)
    a=p.parse_args(); cfg=read(a.config)
    original=Path('configs/visual_fullbank_2026-11-22.json')
    assert sha(original)==cfg['pipeline']['original_protocol_sha256']
    execution_contract(cfg,read(original))
    assert not (a.output/'input-manifest.json').exists(),'Preserve previous attempt'
    a.output.mkdir(parents=True,exist_ok=True); write(a.output/'protocol.json',cfg)
    state=lambda **kw:write(a.output/'workflow_status.json',{'updated_unix':time.time(),**kw})
    farms=[]
    try:
        state(state='running',phase='input_verification')
        stage_inputs(cfg,a.parent,a.bundle,a.output)
        from visual_fullbank_runtime import ParentCompatiblePolicy
        policy=ParentCompatiblePolicy(a.bundle/'inputs/divl/seed-1','cuda')
        for _ in range(2): farms.append(AsyncFarm(16,cfg['model_portability']))
        state(state='running',phase='engineering')
        eng=engineering(cfg,a.parent,a.previous,a.output,policy,farms)
        gate=pipeline_gate(cfg,eng,a.deadline-time.time(),quota()); write(a.output/'throughput.json',gate)
        if not gate['passed']: raise RuntimeError('Full-cohort pipeline time/storage gate failed; no scientific collection')
        write(a.output/'collection-start.json',dict(started_unix=time.time(),protocol_sha256=sha(a.output/'protocol.json'),
              input_manifest_sha256=sha(a.output/'input-manifest.json'),engineering_sha256=sha(a.output/'engineering/verification.json'),
              throughput_sha256=sha(a.output/'throughput.json'),no_model_or_score_changes=True))
        rows=[]; state(state='running',phase='collection')
        for source in cfg['source_ids']:
            space=quota()
            if space['free_bytes']<cfg['gate']['project_reserve_bytes']+128*1024**2 or space['free_inodes']<cfg['gate']['project_reserve_inodes']+80:
                raise RuntimeError('Live storage reserve reached; preserve outputs')
            rows.append(collect_source(cfg,a.parent,a.output,source,policy,farms,a.deadline))
            write(a.output/'collection_status.json',dict(state='running',completed_sources=len(rows),last_source=source,updated_unix=time.time()))
            print(json.dumps({'source':source,'completed_sources':len(rows)}),flush=True)
        for farm in farms: farm.close()
        farms=[]
        assert sum(r.get('exact_parent_future_traces',0) for r in rows)==2288
        write(a.output/'collection.json',dict(sources=rows,protocol_sha256=sha(a.output/'protocol.json'),independent_audit_pending=True))
        state(state='running',phase='audit')
        with (a.output/'audit.log').open('w') as log:
            subprocess.run([sys.executable,'scripts/audit_visual_fullbank_pipeline.py','--run',str(a.output),'--parent',str(a.parent),
                            '--bundle',str(a.bundle),'--report',str(a.output/'evaluation')],check=True,stdout=log,stderr=subprocess.STDOUT,
                           timeout=max(1,a.deadline-time.time()))
        validate_parent(cfg,a.parent,a.bundle)
        state(state='complete',passed=True,local_download_audit_pending=True,verification_sha256=sha(a.output/'evaluation/verification.json'))
    except BaseException as error:
        write(a.output/'failure-status.json',dict(type=type(error).__name__,error=str(error),updated_unix=time.time()))
        state(state='failed',passed=False); raise
    finally:
        for farm in farms: farm.close()


if __name__=='__main__': main()
