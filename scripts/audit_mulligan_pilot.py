"""Independent raw-bank, frozen-source, NumPy-critic and source-bootstrap audit.

Does not import the collector, its statistics, or its normalization helpers.
Run with the pinned reference environment to decode its trusted checkpoints.
"""
from pathlib import Path
import argparse
import gzip
import hashlib
import io
import json
import pickle
import subprocess
import tarfile
import numpy as np


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()


def seed(*parts):
    return int.from_bytes(hashlib.sha256(json.dumps(parts,separators=(',',':')).encode()).digest()[:8],'little')%(2**63-1)


def archive_entries(data):
    with tarfile.open(fileobj=io.BytesIO(data),mode='r:') as archive:
        return {m.name:(m.type,m.mode,m.linkname,hashlib.sha256(archive.extractfile(m).read()).hexdigest() if m.isfile() else None) for m in archive.getmembers()}


def numpy_q(observation,actions,stats,weights):
    state=(np.asarray(observation,np.float32)-np.asarray(stats['state_mean'],np.float32))/np.asarray(stats['state_std'],np.float32)
    x=np.concatenate([np.repeat(state[None],len(actions),axis=0),np.asarray(actions).reshape(len(actions),42)],axis=1).astype(np.float64)
    result=[]
    for model in weights:
        z=x.copy()
        assert np.isfinite(z).all() and all(np.isfinite(w).all() for w in model.values())
        for j in [0,3,6]:
            # Explicit contractions avoid spurious Accelerate matmul floating-point
            # flags on macOS; prediction tolerances remain unchanged.
            z=np.einsum('bi,oi->bo',z,model[f'mlp.network.{j}.weight'],optimize=False)+model[f'mlp.network.{j}.bias']
            z=(z-z.mean(1,keepdims=True))/np.sqrt(z.var(1,keepdims=True)+1e-5)
            z=np.maximum(z*model[f'mlp.network.{j+1}.weight']+model[f'mlp.network.{j+1}.bias'],0)
            assert np.isfinite(z).all()
        last=np.einsum('bi,oi->bo',z,model['mlp.network.9.weight'],optimize=False)+model['mlp.network.9.bias']
        assert np.isfinite(last).all()
        result.append(last[:,0])
    return np.stack(result,1)


def load_weights(inputs):
    manifest=json.loads((inputs/'manifest.json').read_text())
    for row in manifest['files']:assert sha(inputs/row['path'])==row['sha256']
    import torch
    # Trusted published tensors only after pinned release hash checks above.
    model=torch.load(inputs/'divl/seed-1/policy.pt',map_location='cpu',weights_only=False)
    weights=[{k:v.detach().numpy().astype(np.float64) for k,v in d.items()} for d in model['critics_state_dicts']]
    return manifest,json.loads((inputs/'divl/seed-1/stats.json').read_text()),weights


def paired_primary(y,q,draws=10000,root=2026110121):
    # Separate loops and integer wins preserve earlier-slot ties independently of
    # the reporting implementation's vectorized half-mean calculation.
    cross=[];critic=[];a=[];b=[]
    for row,scores in zip(y,q):
        ia=int(np.argmax(row[:,:8].sum(axis=1)));ib=int(np.argmax(row[:,8:].sum(axis=1)))
        a.append(ia);b.append(ib);cross.append(np.r_[row[ib,:8],row[ia,8:]])
        critic.append(row[int(np.argmax(scores))])
    cross=np.asarray(cross);critic=np.asarray(critic);d=(cross-critic).mean(1)
    picks=np.random.default_rng(root).choice(len(y),size=(draws,len(y)),replace=True)
    interval=np.percentile(d[picks].mean(1),[2.5,97.5])
    return {'mean':float(d.mean()),'interval_95':interval.tolist(),
            'rescues':int(((cross==1)&(critic==0)).sum()),'lost_successes':int(((cross==0)&(critic==1)).sum()),
            'sources_improved':int((d>0).sum()),'sources_worsened':int((d<0).sum()),'sources_tied':int((d==0).sum())},cross,critic,picks,a,b


def audit(run,inputs,reference,revision,report_dir):
    cfg=json.loads((run/'protocol.json').read_text())
    assert cfg['source_ids']==list(range(31000,31032)) and cfg['futures']==list(range(100,116))
    assert cfg['engineering_ids']==[30990,30991] and cfg['order_check_ids']==[31000,31016]
    assert cfg['decision_step']==60 and cfg['deadline']==400 and cfg['candidates']==32
    assert sorted(int(p.name) for p in (run/'test').iterdir())==cfg['source_ids']
    assert (run/'receipts/dml-revision.txt').read_text().strip()==revision
    dml_archive=gzip.decompress((run/'receipts/dml-source.tar.gz').read_bytes())
    expected=subprocess.check_output(['git','archive',revision,'scripts','cluster','configs','tests'])
    assert archive_entries(dml_archive)==archive_entries(expected),'Frozen DML source archive mismatch'
    ref_archive=gzip.decompress((run/'receipts/reference-source.tar.gz').read_bytes())
    expected_ref=subprocess.check_output(['git','archive',cfg['reference_revision']],cwd=reference)
    assert archive_entries(ref_archive)==archive_entries(expected_ref),'Pinned reference archive mismatch'
    manifest,stats,weights=load_weights(inputs)
    assert json.loads((run/'receipts/model-manifest.json').read_text())==manifest
    assert json.loads((run/'engineering-contract/runtime-contract.json').read_text())['passed']
    engineering=json.loads((run/'engineering/verification.json').read_text())
    assert engineering['passed'] and engineering['full_horizon'] and engineering['device']=='cuda' and engineering['lanes']==16
    assert [r['source'] for r in engineering['sources']]==[30990,30991]
    for record in engineering['sources']:
        assert record['live_vs_restored_exact'] and record['exact_replay_and_order']
        for field in ['native_prediction_max_error','native_batch_prediction_max_error','native_n1_prediction_max_error']:
            assert max(record[field].values())==0
        source=record['source'];p=run/'engineering'
        with np.load(p/f'live-restore-{source}.npz') as traces:
            for key in traces.files:
                if key.startswith('live_'):np.testing.assert_array_equal(traces[key],traces[key.replace('live_','restored_',1)])
        for i,j,action in [(0,3,0),(1,2,1)]:
            with np.load(p/f'engineering-{source}-order{i}-action{action}.npz') as x,np.load(p/f'engineering-{source}-order{j}-action{action}.npz') as z:
                assert set(x.files)==set(z.files)
                for key in x.files:np.testing.assert_array_equal(x[key],z[key])
                for lane in range(16):
                    states=x[f'lane{lane}_integration'];hashes=x[f'lane{lane}_integration_hashes']
                    assert len(states)==len(hashes)
                    for state,h in zip(states,hashes):assert hashlib.sha256(state.tobytes()).digest()==h.tobytes()
    locations=json.loads((run/'manifest.json').read_text());assert locations['source_ids']==cfg['source_ids']
    frozen_time=locations['created_unix'];outcomes=[];qs=[];raw=[];max_q_error=0.;eligible=0;unique=0
    for source in cfg['source_ids']:
        rng=np.random.default_rng(seed('mulligan-pilot-placement-v1',source))
        # Reproduce the Linux collector's two binary64 roundings exactly.
        # macOS NumPy can fuse multiply/add inside uniform(), changing the
        # least-significant bits. Draw identical PCG64 uniforms, then perform
        # separate Python float operations. Do not replace equality by tolerance.
        unit=rng.random(3)
        expected={name:lo+((hi-lo)*float(u)) for name,lo,hi,u in zip(
            ['nut_x','nut_y','nut_yaw'],[-.115,.110,-float(np.pi)],[-.110,.225,float(np.pi)],unit)}
        assert locations['placements'][str(source)]==expected
        folder=run/'test'/str(source);complete=json.loads((folder/'complete.json').read_text());assert complete['source']==source
        for name,h in complete['sha256'].items():assert sha(folder/name)==h
        with (folder/'snapshot.pkl').open('rb') as f:snapshot=pickle.load(f)
        assert snapshot['source']==source
        prefix=snapshot['prefix_trace'];assert len(prefix['steps'])==snapshot['env']['timestep']<=60
        np.testing.assert_array_equal(prefix['steps'],np.arange(1,len(prefix['steps'])+1))
        assert hashlib.sha256(snapshot['integration'].tobytes()).digest()==prefix['integration_hashes'][-1].tobytes()
        if not complete['eligible']:
            assert complete['early_success'] and prefix['success'][-1]
            y=np.ones((32,16));q=np.zeros(32)
        else:
            eligible+=1;assert snapshot['env']['timestep']==60 and not prefix['success'].any()
            lock=json.loads((folder/'choices.json').read_text());assert lock['source']==source and frozen_time<=lock['locked_unix']
            assert lock['protocol_sha256']==sha(run/'protocol.json') and lock['model_manifest_sha256']==sha(run/'receipts/model-manifest.json')
            for name,h in lock['files'].items():assert sha(folder/name)==h
            assert max(lock['native_check'].values())==0
            with np.load(folder/'bank.npz') as f:bank={k:f[k] for k in f.files}
            obs=np.concatenate([snapshot['obs'][k].ravel() for k in ['robot0_eef_pos','robot0_eef_quat','robot0_gripper_qpos','object-state']])
            np.testing.assert_array_equal(obs,bank['source_obs'])
            np.testing.assert_array_equal(bank['original_slots'],np.random.default_rng(seed('slot-order',source)).permutation(32))
            amin=np.asarray(stats['action_min'],np.float32);amax=np.asarray(stats['action_max'],np.float32)
            denormalized=bank['normalized']*((amax-amin)/2)+(amax+amin)/2
            np.testing.assert_allclose(denormalized,bank['commands'],atol=1e-7,rtol=1e-7)
            independently=numpy_q(obs,bank['normalized'],stats,weights)
            max_q_error=max(max_q_error,float(np.max(np.abs(independently-bank['q_members']))))
            np.testing.assert_allclose(independently,bank['q_members'],atol=5e-5,rtol=2e-5)
            q=bank['q_members'].min(1);np.testing.assert_array_equal(q,bank['scores']);assert lock['primary_choice']==int(q.argmax())
            seen={};reps=[]
            for c,a in enumerate(bank['commands']):reps.append(seen.setdefault(a.tobytes(),c))
            assert reps==complete['representatives'];unique+=len(seen);y=np.empty((32,16))
            for c in sorted(set(reps)):
                row=json.loads((folder/f'candidate-{c:02}.json').read_text())
                assert row['candidate']==c and row['source']==source and row['futures']==cfg['futures']
                assert row['started_unix']>=lock['locked_unix'] and row['choice_lock_sha256']==sha(folder/'choices.json')
                assert row['trace_file']==f'candidate-{c:02}.npz' and sha(folder/row['trace_file'])==row['trace_sha256']
                with np.load(folder/row['trace_file']) as t:
                    for lane in range(16):
                        steps=t[f'lane{lane}_steps'];success=t[f'lane{lane}_success'];actions=t[f'lane{lane}_actions'];obs0=t[f'lane{lane}_inputs'][0]
                        np.testing.assert_array_equal(steps,np.arange(61,61+len(steps)));assert len(steps)>0 and steps[-1]<=400
                        assert len(success)==len(actions)==len(steps)
                        np.testing.assert_array_equal(obs0,obs.astype(np.float32))
                        np.testing.assert_array_equal(actions[:min(6,len(steps))],bank['commands'][c,:min(6,len(steps))])
                        assert bool(success.any())==row['success'][lane] and not success[:-1].any()
                        assert row['terminal_steps'][lane]==int(steps[-1]) and (success[-1] or steps[-1]==400)
                        discounted=float(np.sum(t[f'lane{lane}_rewards']*.99**(steps-61)))
                        assert abs(discounted-row['discounted_reward'][lane])<1e-12
                for k,rep in enumerate(reps):
                    if rep==c:y[k]=row['success']
            if source in cfg['order_check_ids']:
                assert json.loads((folder/'order-check.json').read_text())['passed']
                for c in [1,0]:
                    with np.load(folder/f'order-replay-{c}.npz') as a,np.load(folder/f'candidate-{reps[c]:02}.npz') as b:
                        assert set(a.files)==set(b.files)
                        for key in a.files:np.testing.assert_array_equal(a[key],b[key])
        outcomes.append(y);qs.append(q);raw.append({'source':source,'outcomes':y.tolist(),'scores':q.tolist()})
    y=np.asarray(outcomes);q=np.asarray(qs)
    primary,cross,critic,draws,ca,cb=paired_primary(y,q,cfg['bootstrap_draws'],cfg['bootstrap_seed'])
    result=json.loads((run/'evaluation/results.json').read_text());reported=json.loads((run/'evaluation/raw_predictions.json').read_text())
    assert [r['source'] for r in reported]==cfg['source_ids']
    for a,b in zip(raw,reported):
        np.testing.assert_array_equal(a['outcomes'],b['outcomes']);np.testing.assert_array_equal(a['scores'],b['scores'])
    for k,v in primary.items():np.testing.assert_allclose(v,result['primary'][k],atol=1e-12,rtol=0)
    assert ca==result['split_a_choices'] and cb==result['split_b_choices']
    arms={'first_proposal':y[:,0],'uniform_expected':y.mean(1),'cross_evaluated_selector':cross,'same_bank_hindsight':y[np.arange(32),y.mean(2).argmax(1)]}
    for k in [1,2,4,8,16,32]:
        choice=q[:,:k].argmax(1);assert choice.tolist()==result['critic_choices'][str(k)];arms['q_k'+str(k)]=y[np.arange(32),choice]
    for name,x in arms.items():
        for label,values in [('success',x),('versus_uniform',x-arms['uniform_expected']),('versus_first_proposal',x-y[:,0])]:
            per_source=values.mean(1);expected={'mean':float(per_source.mean()),'interval_95':np.percentile(per_source[draws].mean(1),[2.5,97.5])}
            for k,v in expected.items():np.testing.assert_allclose(v,result['methods'][name][label][k],atol=1e-12,rtol=0)
    for n in [1,32]:
        rows=[];ids=[]
        for offset in [0,16]:
            p=run/'native-fidelity';f=json.loads((p/f'n{n}-batch{offset}.json').read_text());ids+=f['sources'];rows+=f['success']
            assert sha(p/f['trace_file'])==f['trace_sha256']
            with np.load(p/f['trace_file']) as t:
                for lane in range(16):
                    steps=t[f'lane{lane}_steps'];success=t[f'lane{lane}_success']
                    np.testing.assert_array_equal(steps,np.arange(1,len(steps)+1));assert f['steps'][lane]==steps[-1]<=400
                    assert bool(success.any())==f['success'][lane] and not success[:-1].any() and (success[-1] or steps[-1]==400)
        assert ids==cfg['source_ids'] and rows==result['native_fidelity'][str(n)]['outcomes']
    receipt={'passed':True,'allocated_sources':32,'eligible_sources':eligible,'unique_action_banks':unique,'main_continuations':unique*16,
             'primary_independent':primary,'numpy_critic_max_absolute_error':max_q_error,'numpy_critic_atol':5e-5,'numpy_critic_rtol':2e-5,
             'fixed_revision':revision,'model_manifest_sha256':sha(inputs/'manifest.json'),'protocol_sha256':sha(run/'protocol.json'),
             'dml_source_archive_sha256':sha(run/'receipts/dml-source.tar.gz'),'reference_source_archive_sha256':sha(run/'receipts/reference-source.tar.gz'),
             'verified_report_files':{p.name:sha(p) for p in (run/'evaluation').iterdir() if p.is_file()},
             'scope':'Complete IDs, pre-action identities, causal source inputs, NumPy critic/normalization, exact stored replay/order traces, all paired intervals and rescues/losses. No claim of physical replay on another hardware/runtime.'}
    report_dir.mkdir(parents=True,exist_ok=True);(report_dir/'independent-verification.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2));return receipt


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--inputs',type=Path,required=True);p.add_argument('--reference-source',type=Path,required=True);p.add_argument('--revision',required=True);p.add_argument('--report',type=Path,required=True)
    a=p.parse_args();audit(a.run,a.inputs,a.reference_source,a.revision,a.report)
