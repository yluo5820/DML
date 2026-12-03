"""Independent full-bank identities, exact records and source-level statistics."""
import argparse
import gzip
import json
from pathlib import Path
import pickle
import subprocess
import time
import numpy as np
from visual_fullbank_common import sha,read,write,digest,validate_parent
from visual_fullbank_statistics import summarize
from audit_mulligan_pilot import load_weights,numpy_q,paired_primary,archive_entries


FIELDS=('inputs','actions','rewards','success','steps','integration_hashes')


def audit_model_identities(identities,snapshot,cfg):
    assert len(identities)==16
    for identity in identities:
        assert identity['source']==snapshot['source'] and identity['exact_relocated_xml_match']
        assert identity['original_xml_sha256']==snapshot['model_hash']
        assert len(identity['current_xml_sha256'])==64
        assert identity['asset_count']==len(cfg['model_portability']['assets'])
    assert all(i==identities[0] for i in identities)


def validate_trace(trace,lane,commands,initial,metadata,full):
    pre=f'lane{lane}_';steps=trace[pre+'steps'];actions=trace[pre+'actions'];success=trace[pre+'success']
    assert 1<=len(steps)<=340 and np.array_equal(steps,np.arange(61,61+len(steps)))
    assert all(len(trace[pre+k])==len(steps) for k in FIELDS)
    assert trace[pre+'inputs'].shape==(len(steps),23) and actions.shape==(len(steps),7)
    assert trace[pre+'integration_hashes'].shape==(len(steps),32)
    for key in ('inputs','actions','rewards'):assert np.isfinite(trace[pre+key]).all()
    np.testing.assert_array_equal(trace[pre+'inputs'][0],initial)
    np.testing.assert_array_equal(actions[:min(6,len(steps))],commands[:min(6,len(steps))])
    assert not success[:-1].any() and bool(success[-1])==metadata['success'][lane]
    assert int(steps[-1])==metadata['terminal_steps'][lane]
    assert success[-1] or steps[-1]==400
    assert trace[pre+'integration_hashes'][-1].tobytes().hex()==metadata['final_state_sha256'][lane]
    for field in FIELDS:np.testing.assert_array_equal(trace[pre+field][:6],trace['lane0_'+field][:6])
    if full:
        states=trace[pre+'integration'];assert len(states)==len(steps)
        for state,h in zip(states,trace[pre+'integration_hashes']):assert bytes.fromhex(digest(state))==h.tobytes()
    else:assert pre+'integration' not in trace
    return len(steps)


def audit(run,parent,bundle,report):
    assert not (report/'verification.json').exists(),'Preserve earlier audit'
    cfg=read(run/'protocol.json');assert cfg['source_ids']==list(range(67000,67128))
    assert cfg['futures']==list(range(100,116)) and cfg['split_a']==list(range(100,108)) and cfg['split_b']==list(range(108,116))
    assert cfg['candidates']==32 and cfg['horizon']==400 and cfg['candidate_commands']==6
    validate_parent(cfg,parent,bundle)
    manifest=read(run/'input-manifest.json');start=read(run/'collection-start.json')
    assert start['input_manifest_sha256']==sha(run/'input-manifest.json') and start['protocol_sha256']==sha(run/'protocol.json')
    eng=read(run/'engineering/verification.json');gate=read(run/'throughput.json')
    assert cfg['inference_batches']==eng['inference_batches']==[4,12]
    assert eng['passed'] and gate['passed'] and not gate['scientific_collection_started']
    assert start['engineering_sha256']==sha(run/'engineering/verification.json') and start['throughput_sha256']==sha(run/'throughput.json')
    assert manifest['created_unix']<start['started_unix']
    for filename,h in eng['files'].items():assert sha(run/'engineering'/filename)==h
    assert [r['source'] for r in eng['sources']]==cfg['engineering_sources']
    for entry in eng['sources']:
        assert entry['exact_old_future_traces']>=4 and max(entry['native_parity'].values())==0
        snapshot=pickle.loads((run/'inputs'/str(entry['source'])/'snapshot.pkl').read_bytes())
        audit_model_identities(entry['model_identities'],snapshot,cfg)
        old_dir=parent/'engineering/outcomes/sources'/str(entry['source'])
        old_slots=set(read(old_dir/'complete.json')['representatives'].values())
        overlap=0
        for order in entry['exact_order_checks']:
            assert order['exact'] and order['max_integration_error']==0
            name=f"{entry['source']}-candidate-{order['slot']:02d}.npz"
            repeat=f"{entry['source']}-repeat-{order['slot']:02d}.npz"
            with np.load(run/'engineering'/name,allow_pickle=False) as a,np.load(run/'engineering'/repeat,allow_pickle=False) as b:
                assert set(a.files)==set(b.files)
                for key in a.files:
                    if key!='metadata_json':np.testing.assert_array_equal(a[key],b[key])
                for lane in range(16):
                    for state,h in zip(a[f'lane{lane}_integration'],a[f'lane{lane}_integration_hashes']):assert bytes.fromhex(digest(state))==h.tobytes()
                if order['slot'] in old_slots:
                    old_path=old_dir/f"candidate-{order['slot']:02d}.npz"
                    assert sha(old_path)==read(old_path.with_suffix('.json'))['trace_sha256']
                    with np.load(old_path,allow_pickle=False) as old:
                        for lane in range(4):
                            for key in FIELDS+('integration',):np.testing.assert_array_equal(a[f'lane{lane}_{key}'],old[f'lane{lane}_{key}'])
                    overlap+=4
        assert overlap==entry['exact_old_future_traces']
    revision=(run/'receipts/dml-revision.txt').read_text().strip()
    archive=gzip.decompress((run/'receipts/dml-source.tar.gz').read_bytes())
    assert archive_entries(archive)==archive_entries(subprocess.check_output(['git','archive',revision,'src','scripts','cluster','configs','tests']))
    assert archive_entries(gzip.decompress((run/'receipts/reference-source.tar.gz').read_bytes()))==archive_entries(gzip.decompress((parent/'receipts/mulligan-source.tar.gz').read_bytes()))
    _,stats,weights=load_weights(bundle/'inputs')
    source_inputs={r['source']:r for r in manifest['sources']}
    assert set(source_inputs)==set(cfg['source_ids']+cfg['engineering_sources'])
    for source,entry in source_inputs.items():
        for name,h in entry['files'].items():assert sha(run/'inputs'/str(source)/name)==h
    collection=read(run/'collection.json');assert [r['source'] for r in collection['sources']]==cfg['source_ids']
    assert collection['protocol_sha256']==sha(run/'protocol.json')
    assert {p.name for p in (run/'sources').iterdir()}=={str(s) for s in cfg['source_ids']}
    ys=[];locks=[];qs=[];raw=[];checked=0;steps_checked=0;overlaps=0;max_q_error=0.
    for source in cfg['source_ids']:
        directory=run/'sources'/str(source);inputs=run/'inputs'/str(source)
        row=read(directory/'complete.json');assert row==collection['sources'][source-cfg['source_ids'][0]]
        for name,h in source_inputs[source]['files'].items():assert sha(inputs/name)==h
        original=parent/'evaluation/fit/choices'/f'{source}.json'
        assert sha(inputs/'choice.json')==sha(original)==row['choice_sha256']
        lock=read(inputs/'choice.json');assert lock['created_unix']<start['started_unix'] and not lock['test_outcomes_seen']
        assert row['allocated'] and row['eligible']==lock['eligible']
        if not row['eligible']:
            assert row['early_success'] and lock['early_success'] and not lock['eligible']
            assert set(p.name for p in directory.iterdir())=={'complete.json'}
            y=np.ones((32,16),dtype=float);q=np.zeros(32)
        else:
            snapshot=pickle.loads((inputs/'snapshot.pkl').read_bytes())
            assert snapshot['source']==source and snapshot['env']['timestep']==60
            audit_model_identities(row['model_identities'],snapshot,cfg)
            initial=np.concatenate([snapshot['obs'][k].ravel() for k in ('robot0_eef_pos','robot0_eef_quat','robot0_gripper_qpos','object-state')]).astype(np.float32)
            with np.load(inputs/'bank.npz',allow_pickle=False) as bank:
                commands=bank['commands'][0];normalized=bank['normalized'][0];members=bank['q_members'][0];q=bank['scores'][0]
            reproduced=numpy_q(initial,normalized,stats,weights)
            np.testing.assert_allclose(reproduced,members,atol=5e-5,rtol=2e-5)
            max_q_error=max(max_q_error,float(np.max(np.abs(reproduced-members))))
            np.testing.assert_array_equal(q,members.min(-1))
            amin=np.asarray(stats['action_min'],np.float32);amax=np.asarray(stats['action_max'],np.float32)
            np.testing.assert_allclose(normalized*((amax-amin)/2)+(amax+amin)/2,commands,atol=1e-7,rtol=1e-7)
            assert lock['choices']['mulligan_min_q32']==int(np.argmax(q))
            for name,arm in [('foresight','foresight_full_prefix_min_risk'),('fierce_inspired','fierce_inspired_full_prefix_min_risk')]:
                assert lock['choices'][arm]==int(np.argmin(lock['logits'][name]))
            lock['native_min_q']=q.tolist()
            reps=[]
            for slot in range(32):reps.append(next(j for j in range(slot+1) if commands[j].tobytes()==commands[slot].tobytes()))
            assert reps==row['representatives'] and max(row['native_parity'].values())==0
            unique=sorted(set(reps));full=source in cfg['order_checks']
            expected={f'candidate-{s:02d}.npz' for s in unique}
            if full:expected|={f'order-repeat-{s:02d}.npz' for s in unique}
            assert set(row['files'])==expected
            assert {p.name for p in directory.iterdir()}==expected|{'complete.json'}
            y=np.zeros((32,16),dtype=float);source_overlap=0
            old_complete=read(parent/'evaluation/outcomes/sources'/str(source)/'complete.json')
            old_slots=set(old_complete['representatives'].values())
            for slot in unique:
                path=directory/f'candidate-{slot:02d}.npz';assert sha(path)==row['files'][path.name]
                with np.load(path,allow_pickle=False) as trace:
                    meta=json.loads(str(trace['metadata_json']))
                    assert meta['source']==source and meta['slot']==slot and meta['futures']==cfg['futures']
                    assert meta['choice_sha256']==row['choice_sha256'] and meta['command_sha256']==digest(commands[slot])
                    assert meta['started_unix']>=start['started_unix'] and meta['full_integration_vectors']==full
                    expected_keys={'metadata_json'}|{f'lane{i}_{k}' for i in range(16) for k in FIELDS}
                    if full:expected_keys|={f'lane{i}_integration' for i in range(16)}
                    assert set(trace.files)==expected_keys
                    for lane in range(16):
                        steps_checked+=validate_trace(trace,lane,commands[slot],initial,meta,full);checked+=1
                    for j,rep in enumerate(reps):
                        if rep==slot:y[j]=meta['success']
                    matches=[s for s in old_slots if reps[s]==slot]
                    assert len(matches)<=1
                    if matches:
                        assert meta['parent_slot']==matches[0]
                        old_path=parent/'evaluation/outcomes/sources'/str(source)/f'candidate-{matches[0]:02d}.npz'
                        old_meta=read(old_path.with_suffix('.json'))
                        assert meta['exact_parent_overlap'] and sha(old_path)==meta['parent_four_future_trace_sha256']==old_meta['trace_sha256']
                        with np.load(old_path,allow_pickle=False) as old:
                            for lane in range(4):
                                for field in FIELDS:np.testing.assert_array_equal(trace[f'lane{lane}_{field}'],old[f'lane{lane}_{field}'])
                                if full:np.testing.assert_array_equal(trace[f'lane{lane}_integration'],old[f'lane{lane}_integration'])
                        source_overlap+=4
                    else:assert not meta['exact_parent_overlap'] and meta['parent_four_future_trace_sha256'] is None and meta['parent_slot'] is None
                    if full:
                        repeat=directory/f'order-repeat-{slot:02d}.npz';assert sha(repeat)==row['files'][repeat.name]
                        with np.load(repeat,allow_pickle=False) as again:
                            assert set(again.files)==set(trace.files)
                            for key in trace.files:
                                if key!='metadata_json':np.testing.assert_array_equal(trace[key],again[key])
            assert source_overlap==row['exact_parent_future_traces'];overlaps+=source_overlap
            if full:assert row['exact_order_checks']==[{'slot':s,'exact':True} for s in reversed(unique)]
            else:assert not row['exact_order_checks']
        ys.append(y);qs.append(q);locks.append(lock)
        raw.append({'source':source,'eligible':row['eligible'],'outcomes':y.tolist(),'native_min_q':q.tolist(),
                    'frozen_choices':lock['choices'],'raw_failure_logits':lock.get('logits',{}),'choice_sha256':row['choice_sha256']})
    assert overlaps==2288
    result=summarize(np.asarray(ys),locks,cfg)
    independent,*_=paired_primary(np.asarray(ys),np.asarray(qs),cfg['bootstrap_draws'],cfg['bootstrap_seed'])
    assert result['primary']==independent
    report.mkdir(parents=True,exist_ok=True)
    write(report/'results.json',result);write(report/'raw_predictions.json',{'sources':raw})
    lines=['# Full candidate-bank mechanism diagnostic','',
           'All 128 inspected starting sources; 32 fixed candidates and 16 paired futures per eligible source. This is a post-result diagnostic, not a fresh confirmatory cohort.','',
           '| Method | Terminal success | Difference versus native [95% source interval] |','|---|---:|---:|']
    for name,r in result['methods'].items():
        v=r['versus_native'];lo,hi=v['interval_95']
        lines.append(f"| {name} | {100*r['success']['mean']:.2f}% | {100*v['mean']:+.2f} pp [{100*lo:+.2f}, {100*hi:+.2f}] |")
    lines+=['','The opposite-half selector uses privileged outcomes; same-bank hindsight is optimistic. Neither is a deployable method or a known oracle. Futures remain nested within sources. Full rescues/losses, concordance/tie denominators and repeatability are in results.json.','',
            'Foresight is an independent reconstruction and FIERCE-inspired is an adaptation; unequal training/input histories prevent a causal paradigm ranking. All original models, choices and results remain preserved.']
    (report/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    receipt={'passed':True,'created_unix':time.time(),'sources':128,'eligible_sources':sum(r['eligible'] for r in raw),
             'checked_continuations':checked,'checked_trace_steps':steps_checked,'exact_old_future_traces':overlaps,
             'full_reverse_order_sources':cfg['order_checks'],'numpy_critic_max_abs_error':max_q_error,
             'numpy_critic_tolerance':{'atol':5e-5,'rtol':2e-5},'independent_primary':independent,
             'fixed_revision':revision,'protocol_sha256':sha(run/'protocol.json'),
             'input_manifest_sha256':sha(run/'input-manifest.json'),'collection_sha256':sha(run/'collection.json'),
             'outputs':{p.name:sha(p) for p in report.iterdir() if p.is_file()}}
    write(report/'verification.json',receipt);print(json.dumps(receipt,indent=2));return receipt


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('run','parent','bundle','report'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();audit(a.run,a.parent,a.bundle,a.report)
