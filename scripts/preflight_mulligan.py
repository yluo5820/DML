"""Engineering-only replay, normalization, throughput and output-size checks."""
from pathlib import Path
import argparse
import io
import json
import pickle
import time
import numpy as np
from mulligan_runtime import ReferencePolicy,SquareState,Farm,seed_for,placement,atomic_json,trace_arrays,digest


def prefix(policy,farm,source,decision_step=60):
    if decision_step <= 0 or decision_step % 6:
        raise ValueError('Decision must be on a positive six-command boundary')
    b=len(farm.pipes);obs=farm.call('reset',[(source,placement(source)) for _ in range(b)])
    recorded=[]
    # One reference source; cloning its complete snapshot ensures identical branches.
    for chunk in range(decision_step // 6):
        bank=policy.bank([obs[0]],[seed_for('prefix',source,chunk)])
        commands=bank['commands'][0,int(bank['choices'][0])]
        rows=farm.call('commands',[(commands,False)]*b);obs=[r['obs'] for r in rows]
        recorded.extend(rows[0]['trace'])
        if rows[0]['success']:break
    snapshots=farm.call('snapshot',[()]*b)
    for s in snapshots[1:]:np.testing.assert_array_equal(s['integration'],snapshots[0]['integration'])
    assert all(s['env']['timestep']==snapshots[0]['env']['timestep'] for s in snapshots)
    snapshots[0]['prefix_trace']=trace_arrays(recorded)
    return snapshots[0],obs[0]


def rollout(policy,farm,snapshot,commands,futures,end_step=400,full=True,absolute_seeds=False):
    b=len(farm.pipes);assert b==len(futures)
    start_step=snapshot['env']['timestep']
    if end_step <= start_step:
        raise ValueError('Rollout must end after the snapshot')
    obs=farm.call('restore',[(snapshot,)]*b)
    traces=[[] for _ in range(b)];states=[[] for _ in range(b)];started=time.perf_counter();inference=0.;physics=0.;queries=0
    rows=None
    for chunk in range((end_step-start_step+5)//6):
        if chunk==0:actions=np.repeat(commands[None],b,axis=0)
        else:
            before=time.perf_counter()
            seed_chunk=start_step//6+chunk if absolute_seeds else chunk
            bank=policy.bank(obs,[seed_for('continuation',snapshot['source'],int(f),seed_chunk) for f in futures])
            actions=bank['commands'][np.arange(b),bank['choices']];inference+=time.perf_counter()-before;queries+=1
        step=min(6,end_step-(start_step+6*chunk));before=time.perf_counter()
        rows=farm.call('commands',[(a[:step],full) for a in actions]);physics+=time.perf_counter()-before
        obs=[r['obs'] for r in rows]
        for j,r in enumerate(rows):traces[j].extend(r['trace']);states[j].extend(r['integration'])
        if all(r['success'] or r['step']>=end_step for r in rows):break
    elapsed=time.perf_counter()-started
    return {'rows':rows,'traces':[trace_arrays(t) for t in traces],
            'integration':[np.asarray(v) for v in states],'elapsed':elapsed,
            'inference_seconds':inference,'physics_seconds':physics,'queries':queries}


def compare(a,b):
    assert len(a['traces'])==len(b['traces'])
    max_state=0.
    for x,y,s,t in zip(a['traces'],b['traces'],a['integration'],b['integration']):
        assert x.keys()==y.keys()
        for key in x:np.testing.assert_array_equal(x[key],y[key],err_msg=key)
        np.testing.assert_array_equal(s,t)
        if s.size:max_state=max(max_state,float(np.max(np.abs(s-t))))
    assert [(r['success'],r['step'],r['final_state_sha256']) for r in a['rows']]==[(r['success'],r['step'],r['final_state_sha256']) for r in b['rows']]
    return {'exact':True,'max_integration_error':max_state}


def save_rollout(path,result):
    arrays={}
    for i,trace in enumerate(result['traces']):
        arrays.update({f'lane{i}_{k}':v for k,v in trace.items()})
        if result['integration'][i].size:arrays[f'lane{i}_integration']=result['integration'][i]
    np.savez_compressed(path,**arrays)


def main():
    p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cpu');p.add_argument('--lanes',type=int,default=1);p.add_argument('--full',action='store_true')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    policy=ReferencePolicy(a.inputs/'divl/seed-1',a.device);farm=Farm(a.lanes);start=time.time()
    results=[]
    try:
        for source in ([30990,30991] if a.full else [30990]):
            snapshot,obs=prefix(policy,farm,source)
            if snapshot['env']['timestep']<60:raise RuntimeError('Engineering source ended before decision; requires review, not replacement')
            with (a.output/f'snapshot-{source}.pkl').open('wb') as f:pickle.dump(snapshot,f)
            native=policy.check_native(obs)
            batch_native=policy.check_native_batch([obs]*a.lanes)
            one_sample_native=policy.check_native_batch([obs]*a.lanes,n=1)
            bank=policy.bank([obs],[seed_for('proposal',source)])
            repeated=policy.bank([obs],[seed_for('proposal',source)])
            for key in ['commands','normalized','q_members','scores','choices']:np.testing.assert_array_equal(bank[key],repeated[key])
            np.testing.assert_array_equal(bank['scores'],bank['q_members'].min(-1))
            assert np.all(np.isfinite(bank['commands']))
            np.savez_compressed(a.output/f'bank-{source}.npz',**{k:v for k,v in bank.items() if k!='noise_sha256'})
            futures=list(range(100,100+a.lanes));end=400 if a.full else 84
            # Compare an uninterrupted live source with a restored copy under the
            # exact same command sequence before policy continuation checks.
            direct=farm.call('commands',[(bank['commands'][0,0],True)]*a.lanes)
            farm.call('restore',[(snapshot,)]*a.lanes)
            restored=farm.call('commands',[(bank['commands'][0,0],True)]*a.lanes)
            for r,s in zip(direct,restored):
                for field in ['obs','integration']:np.testing.assert_array_equal(r[field],s[field])
                assert r['final_state_sha256']==s['final_state_sha256']
                for field in trace_arrays(r['trace']):
                    np.testing.assert_array_equal(trace_arrays(r['trace'])[field],trace_arrays(s['trace'])[field])
            np.savez_compressed(a.output/f'live-restore-{source}.npz',
                **{f'{label}_{i}_{key}':value for label,rows in [('live',direct),('restored',restored)]
                   for i,row in enumerate(rows) for key,value in trace_arrays(row['trace']).items()})
            runs={}
            for ordinal,action in enumerate([0,1,1,0]):
                r=rollout(policy,farm,snapshot,bank['commands'][0,action],futures,end,True)
                save_rollout(a.output/f'engineering-{source}-order{ordinal}-action{action}.npz',r)
                if action in runs:compare(runs[action],r)
                else:runs[action]=r
                atomic_json(a.output/'status.json',{'state':'running','source':source,'completed_order_slots':ordinal+1,'updated_unix':time.time()})
            timings=[{k:r[k] for k in ['elapsed','inference_seconds','physics_seconds','queries']} for r in runs.values()]
            records=sum(len(t['steps']) for r in runs.values() for t in r['traces'])
            raw_bytes=sum(v.nbytes for r in runs.values() for trace in r['traces'] for v in trace.values())
            results.append({'source':source,'native_prediction_max_error':native,'exact_replay_and_order':True,
                'native_batch_prediction_max_error':batch_native,'native_n1_prediction_max_error':one_sample_native,
                'live_vs_restored_exact':True,
                'timings':timings,'recorded_steps':records,'recorded_array_bytes':raw_bytes,'retained_bytes_per_step':raw_bytes/max(records,1)})
        result={'passed':True,'full_horizon':a.full,'device':a.device,'lanes':a.lanes,'sources':results,
                'elapsed_seconds':time.time()-start,'scientific_collection_started':False,
                'comparison_contract':'Exact commands, causal policy inputs, integration traces and outcome replay within fixed device/batch layout.'}
        atomic_json(a.output/'verification.json',result);print(json.dumps(result,indent=2),flush=True)
    finally:farm.close()


if __name__=='__main__':main()
