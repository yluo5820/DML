"""Frozen natural-detector evaluation on fresh, same-state action branches.

Only past proposals and the pending candidate form inference inputs. Branch
outcomes are evaluation labels. No fitting or checkpoint selection occurs here.
"""
import argparse
from datetime import datetime
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

from dml_pilot.engine import atomic_json
from presentation_detector import read, sha, load_model, predict, baseline_scores


def contexts(paths, protocol, strict=True):
    rows = sorted([(read(p), p) for p in paths], key=lambda v: v[0]['seed'])
    n = len(rows); k = 3; length = 16; q = 5
    if strict:
        assert [r['seed'] for r, _ in rows] == list(range(protocol['seed'], protocol['seed'] + protocol['episodes']))
    data = {'x': np.zeros((n*k, length, 127), np.float32),
            'full': np.zeros((n*k, length, 10, 10), np.float32),
            'valid': np.zeros((n*k, length), bool),
            'milestone': np.zeros((n*k, length), bool),
            'seeds': np.repeat([r['seed'] for r, _ in rows], k)}
    success = np.zeros((n, k), bool); eligible = np.zeros(n, bool)
    inputs = {}; reverse_checks = 0; distances = []
    for i, (row, path) in enumerate(rows):
        inputs[str(path)] = sha(path)
        if row['natural_steps'] <= 40 and row['natural_success'] and not row['records']:
            success[i] = True
            distances.append([0., 0., 0.])
            continue
        records = {r['candidate_id']: r for r in row['records'] if r['source_step'] == 40}
        assert set(protocol['candidate_order']) <= records.keys(), (row['seed'], records.keys())
        if strict: assert len(records) == 3
        distances.append([records[c]['action_distance'] for c in protocol['candidate_order']])
        checks = [c for c in row['checks'] if c['state_id'] == records['nominal']['state_id']]
        assert len(checks) == 1 and checks[0]['nominal_replay']['passed']
        assert checks[0]['nominal_replay']['maximum_error'] == 0.
        check = checks[0]['candidate_order']
        if check['checked']:
            assert check['passed'] and all(c['maximum_error'] == 0. for c in check['comparisons'])
            reverse_checks += 1
        state = path.parent / records['nominal']['state_id']
        source = read(state/'source.json')
        assert source['snapshot_sha256'] == sha(state/'snapshot.pkl')
        for p in [state/'source.json', state/'snapshot.pkl', path.with_name('proposals.npz')]:
            inputs[str(p)] = sha(p)
        with np.load(path.with_name('proposals.npz'), allow_pickle=False) as d:
            steps = d['steps'][:q+1]
            assert np.array_equal(steps, np.arange(q+1)*8)
            histories = d['observation_history'][:q+1].astype(np.float32)
            full = d['full_prediction'][:q+1].astype(np.float32)
        assert histories.shape == (6, 2, 23) and full.shape == (6, 10, 10)
        for j, candidate in enumerate(protocol['candidate_order']):
            record = records[candidate]; h = i*k+j
            pending = np.asarray(record['full_prediction'], np.float32)
            if j == 0: assert np.array_equal(pending, full[-1])
            data['full'][h, :q+1] = full
            data['full'][h, q] = pending
            for t in range(q+1):
                data['x'][h, t] = np.r_[histories[t].ravel(), data['full'][h,t,1:9].ravel(), steps[t]/400.]
            data['valid'][h, :q+1] = True; data['milestone'][h, q] = True
            success[i,j] = record['success']
            trace = state/f'{candidate}.npz'; inputs[str(trace)] = sha(trace)
            with np.load(trace, allow_pickle=False) as d:
                assert len(d['actions']) == record['elapsed_steps']
            assert record['elapsed_steps'] <= 360
            if not record['success']: assert record['elapsed_steps'] == 360
        assert success[i,0] == row['natural_success']
        eligible[i] = True
    assert np.isfinite(data['x']).all() and np.isfinite(data['full']).all()
    return data, success, eligible, {'input_hashes': inputs, 'reversed_states': reverse_checks,
                                   'seeds': [r['seed'] for r, _ in rows],
                                   'candidate_distance_from_nominal': distances}


def infer(data, eligible, protocol, output):
    parent = Path(protocol['parent_run']).resolve(); config = read(parent/'protocol.json')
    n = len(eligible); risks = {}; member_scores = {}
    for name in config['models']['methods']:
        values = np.stack([predict(load_model(parent/'models'/f'{name}-{s}.pt'), data)[:,5]
                           for s in config['models']['seeds']])
        member_scores[name] = values.reshape(3,n,3)
        risks[name] = values.mean(0).reshape(n,3)
    empty = {key: value[:0] for key, value in data.items()}
    papers = baseline_scores(empty, data, config, output)
    for name, values in papers.items(): risks[name] = values['test'][:,5].reshape(n,3)
    control_spread = {}
    for name, values in risks.items():
        assert np.isfinite(values[eligible]).all(), name
        values[~eligible] = 0.
        if name in protocol['observation_only_controls']:
            control_spread[name] = float(np.ptp(values, axis=1).max())
            # Identical observations imply identical mathematical scores; remove
            # irrelevant batched floating-point differences before tie-breaking.
            assert control_spread[name] < 1e-4, (name, control_spread[name])
            values[:] = values[:,0,None]
    np.savez_compressed(output/'supervised_members.npz', **member_scores)
    return risks, control_spread


def summarize(success, eligible, risks, protocol):
    n = len(success); nominal = success[:,0].astype(float); ids = np.arange(n)
    rng = np.random.default_rng(protocol['bootstrap_seed'])
    draws = rng.integers(0,n,size=(protocol['bootstrap_repetitions'],n))
    calibration = read(Path(protocol['parent_run'])/'evaluation/results.json')['metrics']['40']['methods']
    ci = lambda v: np.quantile(np.asarray(v)[draws].mean(1), [.025,.975]).tolist()
    def describe(values):
        values = np.asarray(values, float)
        return {'success_rate':float(values.mean()),'success_95pct':ci(values),
                'minus_nominal':float((values-nominal).mean()),'paired_95pct':ci(values-nominal)}
    controls = {'nominal':describe(nominal), 'uniform_random_expected':describe(success.mean(1)),
                'realized_hindsight':describe(success.max(1))}
    result = {}; choices = {}
    mixed = eligible & (success.min(1) != success.max(1))
    for method, risk in risks.items():
        choice = risk.argmin(1); choice[~eligible] = 0
        threshold = calibration[method]['threshold']
        gate = eligible & (risk[:,0] > threshold)
        for mode, selected in [('ungated',choice), ('gated',np.where(gate,choice,0))]:
            values = success[ids,selected].astype(float); name = method+'_'+mode
            row = describe(values)
            row.update(rescues=int(((nominal==0)&(values==1)).sum()),
                       lost_successes=int(((nominal==1)&(values==0)).sum()),
                       changes=int((selected!=0).sum()), choices=np.bincount(selected,minlength=3).tolist(),
                       regret_to_realized_hindsight=float((success.max(1)-values).mean()))
            result[name] = row; choices[name] = selected
        concordance = np.full(n,np.nan)
        for i in np.flatnonzero(mixed):
            good = risk[i,success[i]]; bad = risk[i,~success[i]]
            concordance[i] = np.mean((good[:,None]<bad[None,:]) + .5*(good[:,None]==bad[None,:]))
        b=[]
        for draw in draws:
            vals=concordance[draw]; vals=vals[np.isfinite(vals)]
            if len(vals): b.append(float(vals.mean()))
        result[method+'_ungated'].update(within_state_concordance=float(np.nanmean(concordance)) if mixed.any() else None,
            concordance_95pct=np.quantile(b,[.025,.975]).tolist() if b else None,
            risk_spread_mean=float(np.ptp(risk[eligible],axis=1).mean()))
    delta = success[ids,choices['predictive_gru_ungated']].astype(float)-success[ids,choices['action_gru_ungated']]
    return {'complete':True,'episodes':n,'eligible_states':int(eligible.sum()),'mixed_outcome_states':int(mixed.sum()),
            'early_success_seeds':(protocol['seed']+np.flatnonzero(~eligible)).tolist(),
            'nominal_successes':int(nominal.sum()),'controls':controls,'methods':result,
            'primary':result['predictive_gru_ungated'],
            'predictive_minus_temporal':{'difference':float(delta.mean()),'paired_95pct':ci(delta)},
            'exploratory':True}, choices


def verify_frozen(run):
    frozen=read(run/'frozen.json')
    for path,digest in frozen['sha256'].items(): assert sha(path)==digest, ('Frozen file changed',path)
    return frozen


def score(run):
    protocol=read(run/'protocol.json'); verify_frozen(run)
    paths=list((run/'data').glob('shard-*/episodes/episode-*/episode.json'))
    data,success,eligible,audit=contexts(paths,protocol)
    expected_shards=(protocol['episodes']+protocol['shard_size']-1)//protocol['shard_size']
    assert audit['reversed_states']==expected_shards
    out=run/'evaluation';out.mkdir(exist_ok=True)
    risks,spread=infer(data,eligible,protocol,out)
    result,choices=summarize(success,eligible,risks,protocol)
    np.savez_compressed(out/'raw.npz',success=success,eligible=eligible,seeds=data['seeds'][::3],
                        **risks,**{k+'_choice':v for k,v in choices.items()})
    result.update(protocol_sha256=sha(run/'protocol.json'),frozen_sha256=sha(run/'frozen.json'))
    audit.update(control_numerical_spread_before_exact_ties=spread,source_files_unchanged=True,
                 full_cohort_verified=True,verified_unix=time.time())
    verify_frozen(run)
    atomic_json(out/'audit.json',audit);atomic_json(out/'results.json',result)
    print('COMPLETE',result['primary'],flush=True)


def run_workflow(run):
    protocol=read(run/'protocol.json'); verify_frozen(run)
    deadline=datetime.fromisoformat(protocol['latest_finish']).timestamp()
    pending=[];active=[];completed=0
    for offset in range(0,protocol['episodes'],protocol['shard_size']):
        index=offset//protocol['shard_size']; config={**protocol['collection'],
            'seed':protocol['seed']+offset,'max_episodes':min(protocol['shard_size'],protocol['episodes']-offset),
            'target_states':min(protocol['shard_size'],protocol['episodes']-offset)}
        cp=run/'configs'/f'shard-{index:02d}.json';atomic_json(cp,config)
        pending.append((index,cp,run/'data'/f'shard-{index:02d}'))
    def status(phase,**extra):
        atomic_json(run/'workflow_status.json',{'phase':phase,'updated_unix':time.time(),
            'completed_shards':completed,'remaining_shards':len(pending),'active_shards':len(active),**extra})
    try:
        while pending or active:
            if time.time()>deadline-1200: raise TimeoutError('Collection reserve reached; completed artifacts retained')
            while pending and len(active)<protocol['workers']:
                i,cp,directory=pending.pop(0);log=(run/'logs'/f'collect-{i:02d}.log').open('a')
                p=subprocess.Popen([sys.executable,'-m','dml_pilot','collect','--config',str(cp),
                                    '--output',str(directory),'--resume'],stdout=log,stderr=subprocess.STDOUT)
                active.append((p,log,i))
            for p,log,i in list(active):
                code=p.poll()
                if code is not None:
                    log.close();active.remove((p,log,i))
                    if code: raise RuntimeError(f'Shard {i} failed with exit {code}')
                    completed+=1
            status('collecting')
            if active: time.sleep(5)
        status('scoring');score(run);status('complete')
    except BaseException as e:
        status('failed',error=repr(e));raise
    finally:
        for p,log,i in active:
            if p.poll() is None:
                p.terminate()
                try:p.wait(timeout=5)
                except subprocess.TimeoutExpired:p.kill();p.wait()
            log.close()


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['run','score','preflight'])
    p.add_argument('--run',required=True);p.add_argument('--episode');p.add_argument('--protocol')
    a=p.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    run=Path(a.run).resolve();run.mkdir(parents=True,exist_ok=True)
    if a.mode=='preflight':
        protocol=read(a.protocol);d,y,eligible,audit=contexts([Path(a.episode)],protocol,strict=False)
        # Verify causal truncation by changing every future proposal in an engineering copy.
        tmp=run/'causal_check';shutil.copytree(Path(a.episode).parent,tmp,dirs_exist_ok=True)
        file=tmp/'proposals.npz'
        with np.load(file) as src: modified={k:v.copy() for k,v in src.items()}
        later=modified['steps']>40
        modified['observation_history'][later]+=123.;modified['full_prediction'][later]-=456.
        np.savez_compressed(file,**modified)
        d2,_,_,_=contexts([tmp/'episode.json'],protocol,strict=False)
        assert np.array_equal(d['x'],d2['x']) and np.array_equal(d['full'],d2['full'])
        probe={**d,'x':d['x'].copy()};probe['x'][:,6:]+=1234.
        pc=read(Path(protocol['parent_run'])/'protocol.json')
        for method in pc['models']['methods']:
            model=load_model(Path(protocol['parent_run'])/'models'/f"{method}-{pc['models']['seeds'][0]}.pt")
            assert np.array_equal(predict(model,d)[:,5],predict(model,probe)[:,5]), method
        risks,spread=infer(d,eligible,protocol,run)
        result,choices=summarize(y,eligible,risks,protocol)
        assert all(choices[m+'_ungated'][0]==0 for m in protocol['observation_only_controls'])
        atomic_json(run/'preflight.json',{'passed':True,'causal_future_mutation_check':True,
            'neural_future_padding_independence':True,
            'observation_only_ties':True,'engineering_seed':int(d['seeds'][0]),'spread':spread,
            'all_seven_methods_finite':True,'fresh_followup_test_outcomes_seen':False,'completed_unix':time.time()})
    elif a.mode=='score':score(run)
    else:run_workflow(run)


if __name__=='__main__':main()
