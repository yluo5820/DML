"""Bounded, resumable execution checks and geometric diagnostic (no optimizer)."""
from __future__ import annotations
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import inspect
import json
from pathlib import Path
import pickle
import random
import subprocess
import sys
import time
import numpy as np
from dml_pilot.engine import atomic_json, compare_replays
from dml_pilot.mechanism_actions import geometric_probe, audit_correction


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def seed_for(config, namespace, source, stream, step):
    phase = 'discovery' if stream < 100 else 'evaluation' if stream < 200 else 'preflight'
    key = [config['rng_root'], namespace, phase, int(source), int(stream), int(step)]
    return int.from_bytes(hashlib.sha256(json.dumps(key).encode()).digest()[:4], 'little')


@contextmanager
def env_randomness(config, source, stream, step):
    py, nr = random.getstate(), np.random.get_state()
    random.seed(seed_for(config, 'environment-python', source, stream, step))
    np.random.seed(seed_for(config, 'environment-numpy', source, stream, step))
    try:
        yield
    finally:
        random.setstate(py)
        np.random.set_state(nr)


def policy_query(backend, config, source, stream):
    assert backend.device.type == 'cpu', 'This RNG isolation is CPU-only'
    if stream is None:
        return backend.propose(), None
    torch = backend._torch
    step = backend._episode_steps
    seed = seed_for(config, 'policy-torch', source, stream, step)
    before = torch.get_rng_state().clone()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        action = backend.propose()
    assert torch.equal(before, torch.get_rng_state()), 'Policy stream leaked into global RNG'
    return action, {'step': step, 'seed': seed,
                    'prediction_sha256': hashlib.sha256(backend._full_prediction.tobytes()).hexdigest()}


def rollout(backend, config, source, initial, stream=None):
    started = time.perf_counter()
    obs, actions, traces, queries, goals = [], [], [], [], []
    success = done = False
    pending = initial
    while backend._episode_steps < config['deadline'] and not (success or done):
        assert pending.shape == (8,7) and backend._episode_steps+8 <= config['deadline']
        for action in pending:
            step = backend._episode_steps
            if stream is None:
                ob, success, done = backend.step(action)
            else:
                with env_randomness(config, source, stream, step):
                    ob, success, done = backend.step(action)
            assert np.array_equal(backend._history[-1], ob), 'History did not ingest actual observation'
            controller = backend._raw.robots[0].controller
            goal_error = float(np.max(np.abs(np.asarray(controller.goal_pos)-action[:3])))
            if goal_error > 1e-12:
                raise RuntimeError(f'Absolute command changed inside controller: {goal_error}')
            goals.append(goal_error)
            obs.append(ob.copy()); actions.append(action.copy()); traces.append(backend.state_vector().copy())
            if success or done:
                break
        if not (success or done) and backend._episode_steps < config['deadline']:
            pending, query = policy_query(backend, config, source, stream)
            if query is not None:
                queries.append(query)
    return {'success': bool(success), 'elapsed_steps': len(actions),
            'termination_reason': 'success' if success else 'deadline' if backend._episode_steps == config['deadline'] else 'environment_done',
            'seconds': time.perf_counter()-started, 'queries': queries,
            'maximum_controller_position_error': max(goals, default=0.),
            'observations': np.asarray(obs), 'actions': np.asarray(actions), 'trace': np.asarray(traces)}


def save_run(folder, name, result, stream):
    target = folder/f'{name}.npz'
    tmp = target.with_suffix('.npz.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f, **{k: result[k] for k in ['observations','actions','trace']})
    tmp.replace(target)
    meta = {k: v for k,v in result.items() if k not in ['observations','actions','trace']}
    meta.update(stream=stream, trace_file=target.name, trace_sha256=sha(target))
    atomic_json(folder/f'{name}.json', meta)
    return meta


def existing_run(folder, name):
    path = folder/f'{name}.json'
    if not path.exists():
        return None
    rec = read(path)
    assert sha(folder/rec['trace_file']) == rec['trace_sha256'], 'Stored trajectory changed'
    return rec


def execute_and_save(backend, config, source, action, folder, name, stream):
    attempt = folder/f'attempt-{name}-{time.time_ns()}.json'
    atomic_json(attempt,{'name':name,'stream':stream,'state':'started','started_unix':time.time()})
    result = rollout(backend,config,source,action,stream)
    record = save_run(folder,name,result,stream)
    atomic_json(attempt,{'name':name,'stream':stream,'state':'complete','elapsed_steps':result['elapsed_steps'],
                         'seconds':result['seconds'],'completed_unix':time.time()})
    return record


def run_once(backend, snapshot, config, source, action, folder, name, stream):
    cached = existing_run(folder,name)
    if cached is not None:
        assert cached['stream'] == stream
        return cached
    backend.restore(snapshot)
    return execute_and_save(backend,config,source,action,folder,name,stream)


def make_backend(config):
    from dml_pilot.diffusion_backend import DiffusionBackend
    return DiffusionBackend(**config['collection'])


def assert_same_tree(a, b, path='snapshot'):
    if isinstance(a, np.ndarray):
        assert isinstance(b,np.ndarray) and a.dtype == b.dtype and np.array_equal(a,b), path
    elif hasattr(a,'detach'):
        assert_same_tree(a.detach().cpu().numpy(),b.detach().cpu().numpy(),path)
    elif isinstance(a,dict):
        assert a.keys() == b.keys(), path
        for k in a:
            assert_same_tree(a[k],b[k],f'{path}.{k}')
    elif isinstance(a,(tuple,list,deque)):
        assert len(a) == len(b), path
        for i,(x,y) in enumerate(zip(a,b)):
            assert_same_tree(x,y,f'{path}[{i}]')
    elif hasattr(a,'__dict__'):
        assert type(a) is type(b), path
        assert_same_tree(vars(a),vars(b),path)
    else:
        assert a == b, path


def advance_source(backend, config):
    features = []
    while backend._episode_steps <= config['source_step']:
        actions = backend.propose()
        features.append(np.r_[backend._query_history.ravel(),backend._full_prediction[1:9].ravel(),backend._episode_steps/config['deadline']].astype(np.float32))
        if backend._episode_steps == config['source_step']:
            return np.asarray(features),actions,False
        for action in actions:
            _,success,done = backend.step(action)
            if success or done:
                return None,None,True
    raise RuntimeError('Source step is not a chunk boundary')


def source_state(backend, config, source, folder):
    backend.reset(source)
    receipt = folder/'source.json'
    if receipt.exists():
        data = read(receipt)
        if not data['eligible']:
            return None,data
        for name,digest in data['files'].items():
            assert sha(folder/name) == digest, 'Source artifact changed'
        with (folder/'snapshot.pkl').open('rb') as f:
            snapshot = pickle.load(f)
        if folder.parent.name == 'preflight' and not (folder/'natural.json').exists():
            # Reconstruct an interrupted uninterrupted reference from reset, without
            # overwriting its frozen source receipt or using a restored trajectory.
            features,actions,early = advance_source(backend,config)
            assert not early
            with np.load(folder/'source_inputs.npz',allow_pickle=False) as d:
                assert np.array_equal(features,d['x']) and np.array_equal(actions,d['nominal'])
                assert np.array_equal(backend._full_prediction,d['full'])
            assert_same_tree(snapshot,backend.snapshot())
            return snapshot,data
        backend.restore(snapshot)
        data['restored_source'] = True
        return snapshot,data
    features,actions,early = advance_source(backend,config)
    if early:
        data = {'seed':source,'eligible':False,'reason':'early_terminal','steps':backend._episode_steps}
        atomic_json(receipt,data)
        return None,data
    assert backend._episode_steps == config['source_step'] and actions.shape == (8,7)
    snapshot = backend.snapshot()
    with (folder/'snapshot.pkl').open('wb') as f:
        pickle.dump(snapshot,f)
    np.savez_compressed(folder/'source_inputs.npz',x=np.asarray(features),full=backend._full_prediction,
                        nominal=actions,query_history=backend._query_history)
    controller = backend._raw.robots[0].controller
    import robosuite.controllers.osc as osc
    (folder/'controller_set_goal.py.txt').write_text(inspect.getsource(osc.OperationalSpaceController.set_goal))
    assert controller.use_delta is False and controller.position_limits is None
    # Fail closed if an unhandled per-object RNG is exposed in the runtime objects.
    objects = [backend._raw,controller,backend.policy,*backend._raw._observables.values()]
    owned_rngs = [f'{type(obj).__name__}.{key}' for obj in objects for key,value in vars(obj).items()
                  if isinstance(value,(np.random.Generator,np.random.RandomState,random.Random))]
    assert not owned_rngs, f'Unhandled object-owned RNG: {owned_rngs}'
    data = {'seed':source,'eligible':True,'source_step':backend._episode_steps,
            'source_prefix_steps':backend._episode_steps,'provenance':backend.provenance(),
            'controller':{'use_delta':bool(controller.use_delta),'position_limits':controller.position_limits,
                          'orientation_limits':controller.orientation_limits},
            'owned_rng_probe':{'objects_checked':[type(o).__name__ for o in objects],'found':owned_rngs,
                               'scope':'direct attributes of environment, controller, policy and observables; not arbitrary dependency internals'},
            'files':{p:sha(folder/p) for p in ['snapshot.pkl','source_inputs.npz','controller_set_goal.py.txt']}}
    atomic_json(receipt,data)
    return snapshot,data


def score_probe(config, features, bank):
    import torch
    from presentation_detector import load_model
    torch.set_num_threads(1)
    x = np.repeat(features[None],len(bank),axis=0)
    for i,row in enumerate(bank):
        x[i,-1,46:126] = row['full_prediction'][1:9].ravel()
    assert np.array_equal(x[:,:-1],np.repeat(features[None,:-1],len(bank),axis=0))
    assert np.array_equal(x[:,-1,:46],np.repeat(features[None,-1,:46],len(bank),axis=0))
    members = []
    for path in config['score_models']:
        model = load_model(path)
        with torch.inference_mode():
            a = model(torch.from_numpy(x))[0][:,-1].numpy()
            b = model(torch.from_numpy(x))[0][:,-1].numpy()
        assert np.array_equal(a,b) and np.isfinite(a).all(), 'Scoring is not deterministic'
        members.append(a)
    return {'negative_mean_failure_logit':(-np.mean(members,axis=0)).tolist(),
            'member_failure_logits':np.asarray(members).tolist(),
            'model_hashes':{p:sha(p) for p in config['score_models']},
            'causal_inputs_sha256':hashlib.sha256(x.tobytes()).hexdigest(),
            'used_for_discovery_selection':False}


def verify_inputs(output):
    manifest = read(output/'inputs.json')
    for path,digest in manifest['files'].items():
        assert sha(path) == digest, f'Frozen input changed: {path}'
    assert sha(output/'protocol.json') == manifest['protocol_sha256']
    recovery = output/'recovery_inputs.json'
    if recovery.exists():
        for path,digest in read(recovery)['files'].items():
            assert sha(path) == digest, f'Recovery input changed: {path}'


def verify_completed(folder, config, phase):
    result = read(folder/'complete.json')
    data = read(folder/'source.json')
    assert result['eligible'] == data['eligible'] and result['seed'] == data['seed']
    if not result['eligible']:
        return
    for name,digest in data['files'].items():
        assert sha(folder/name) == digest
    if phase == 'preflight':
        names = ['natural','replay',*[f'future-{s}' for s in config['preflight_future_streams']]]
    else:
        manifest = read(folder/'candidate_manifest.json')
        assert manifest['sha256'] == sha(folder/'candidate_inputs.npz')
        assert manifest['ids'] == config['candidate_order']
        choice = read(folder/'choice.json')
        assert choice == result['choice']
        names = [f'discovery-{s}-{c}' for s in config['discovery_streams'] for c in config['candidate_order']]
        names += [f'evaluation-{s}-{c}' for s in config['evaluation_streams'] for c in dict.fromkeys(['nominal',choice['selected_id']])]
    for name in names:
        assert existing_run(folder,name) is not None, f'Missing saved run: {name}'


def worker(output, phase, source):
    verify_inputs(output)
    config = read(output/'protocol.json')
    folder = output/phase/f'episode-{source}'
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():
        verify_completed(folder,config,phase)
        return
    backend = make_backend(config)
    try:
        snapshot,data = source_state(backend,config,source,folder)
        if snapshot is None:
            atomic_json(folder/'complete.json',{'eligible':False,'seed':source,'phase':phase})
            return
        with np.load(folder/'source_inputs.npz',allow_pickle=False) as d:
            full,nominal,features = d['full'],d['nominal'],d['x']
        bank = geometric_probe(full,config['probe_axis'],config['correction_limits_m'])
        assert [r['candidate_id'] for r in bank] == config['candidate_order']
        from dml_pilot.diffusion_backend import to_sim_actions
        audits = [audit_correction(full,row['full_prediction'],row['z'],config['correction_limits_m']) for row in bank]
        assert np.array_equal(to_sim_actions(bank[0]['full_prediction'][1:9]),nominal)
        if phase == 'preflight':
            if existing_run(folder,'natural') is None:
                assert not data.get('restored_source'), 'Uninterrupted reference missing; preserve and reconstruct source before resume'
                execute_and_save(backend,config,source,nominal,folder,'natural',None)
            run_once(backend,snapshot,config,source,nominal,folder,'replay',None)
            backend.restore(snapshot)
            assert_same_tree(snapshot,backend.snapshot())
            def load_trace(name):
                with np.load(folder/f'{name}.npz',allow_pickle=False) as d:
                    return {**read(folder/f'{name}.json'),**{k:d[k] for k in d.files}}
            replay = compare_replays(load_trace('natural'),load_trace('replay'),0.)
            assert replay['passed'], f'Exact replay failed: {replay}'
            predictions = []
            for stream in [200,200,201]:
                backend.restore(snapshot)
                backend._proposal_pending = False
                policy_query(backend,config,source,stream)
                predictions.append(backend._full_prediction.copy())
            assert np.array_equal(predictions[0],predictions[1])
            assert not np.array_equal(predictions[0],predictions[2]), 'No stochastic policy variation observed'
            for stream in config['preflight_future_streams']:
                run_once(backend,snapshot,config,source,nominal,folder,f'future-{stream}',stream)
            result = {'eligible':True,'seed':source,'phase':phase,'replay':replay,
                      'correction_audits':audits,'score_audit':score_probe(config,features,bank),
                      'same_seed_policy_draw_equal':True,'different_seed_policy_draw_differs':True,
                      'no_extra_environment_noise_added':True}
        else:
            records = []
            scores = score_probe(config,features,bank)
            if not (folder/'candidate_manifest.json').exists():
                np.savez_compressed(folder/'candidate_inputs.npz',full=np.asarray([r['full_prediction'] for r in bank]),
                                    z=np.asarray([r['z'] for r in bank]))
                atomic_json(folder/'candidate_manifest.json',{'ids':[r['candidate_id'] for r in bank],
                            'sha256':sha(folder/'candidate_inputs.npz'),'scores':scores,'audits':audits})
            else:
                manifest = read(folder/'candidate_manifest.json')
                assert manifest['sha256'] == sha(folder/'candidate_inputs.npz')
                assert manifest['scores'] == scores
            for stream in config['discovery_streams']:
                for row in bank:
                    name = f'discovery-{stream}-{row["candidate_id"]}'
                    rec = run_once(backend,snapshot,config,source,to_sim_actions(row['full_prediction'][1:9]),folder,name,stream)
                    records.append({'candidate_id':row['candidate_id'],'stream':stream,'success':rec['success']})
                atomic_json(folder/'status.json',{'phase':'discovery','completed_stream':stream})
            rates = [float(np.mean([r['success'] for r in records if r['candidate_id'] == row['candidate_id']])) for row in bank]
            selected = int(np.argmax(rates))
            choice = {'selected_index':selected,'selected_id':bank[selected]['candidate_id'],
                      'discovery_rates':rates,'nominal_first_ties':True,
                      'locked_before_evaluation':True,'evaluation_streams':config['evaluation_streams']}
            if (folder/'choice.json').exists():
                assert read(folder/'choice.json') == choice, 'Frozen choice changed'
            else:
                atomic_json(folder/'choice.json',choice)
            evaluated = []
            for stream in config['evaluation_streams']:
                for index in sorted({0,selected}):
                    row = bank[index]
                    rec = run_once(backend,snapshot,config,source,to_sim_actions(row['full_prediction'][1:9]),folder,
                                   f'evaluation-{stream}-{row["candidate_id"]}',stream)
                    evaluated.append({'candidate_id':row['candidate_id'],'stream':stream,'success':rec['success']})
            result = {'eligible':True,'seed':source,'phase':phase,'choice':choice,
                      'discovery':records,'evaluation':evaluated,'score_diagnostic':scores}
        verify_inputs(output)
        atomic_json(folder/'complete.json',result)
        verify_completed(folder,config,phase)
    finally:
        backend.close()


def run_subprocess(output, phase, source):
    log = output/'logs'/f'{phase}-{source}.log'
    with log.open('a') as f:
        p = subprocess.run([sys.executable,__file__,'--output',str(output),'--phase',phase,'--seed',str(source)],stdout=f,stderr=subprocess.STDOUT)
    if p.returncode:
        raise RuntimeError(f'{phase} {source} failed ({p.returncode}); see {log}')


def workflow(output, protocol, workers):
    output.mkdir(parents=True,exist_ok=True)
    (output/'logs').mkdir(exist_ok=True)
    config = read(protocol)
    if (output/'inputs.json').exists():
        assert read(output/'protocol.json') == config
        verify_inputs(output)
    else:
        atomic_json(output/'protocol.json',config)
        files = [protocol,config['collection']['checkpoint'],config['collection']['env_metadata'],*config['score_models']]
        files += [str(p) for pattern in ['src/dml_pilot/*.py','scripts/*.py','requirements/*.txt'] for p in Path('.').glob(pattern)]
        atomic_json(output/'inputs.json',{'files':{str(Path(p).resolve()):sha(p) for p in sorted(set(files))},
                    'protocol_sha256':sha(output/'protocol.json'),'created_unix':time.time(),
                    'git_revision':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()})
    for phase,ids in [('preflight',config['preflight_seeds']),('pilot',config['pilot_seeds'])]:
        atomic_json(output/'workflow_status.json',{'state':'running','phase':phase,'updated_unix':time.time()})
        with ThreadPoolExecutor(max_workers=min(workers,len(ids))) as pool:
            list(pool.map(lambda seed:run_subprocess(output,phase,seed),ids))
        results = [read(output/phase/f'episode-{seed}'/'complete.json') for seed in ids]
        if phase == 'preflight':
            assert all(r['eligible'] and r['replay']['passed'] for r in results), 'Execution checks did not pass for every planned source'
            atomic_json(output/'preflight_passed.json',{'passed':True,'sources':ids,'completed_unix':time.time()})
    verify_inputs(output)
    atomic_json(output/'workflow_status.json',{'state':'complete','phase':'pilot','updated_unix':time.time()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',required=True)
    parser.add_argument('--protocol',default='configs/mechanism_pilot_2026-10-29.json')
    parser.add_argument('--phase',choices=['workflow','preflight','pilot'],default='workflow')
    parser.add_argument('--seed',type=int)
    parser.add_argument('--workers',type=int,default=4)
    args = parser.parse_args()
    out = Path(args.output).resolve()
    try:
        if args.phase == 'workflow':
            workflow(out,args.protocol,args.workers)
        else:
            worker(out,args.phase,args.seed)
    except Exception as e:
        if args.phase == 'workflow':
            atomic_json(out/'workflow_status.json',{'state':'failed','error':repr(e),'updated_unix':time.time()})
        raise
