"""Resumable prospective evaluation of frozen continuous correction searches."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

import continuous_geometry as search
import geometry_fresh
import run_mechanism_pilot as base
import run_paired_supervision as collection
from run_score_selection_pilot import bounded_executions
from paired_supervision import verify_frozen
from dml_pilot.diffusion_backend import to_sim_actions
from dml_pilot.engine import compare_replays
from dml_pilot.mechanism_actions import audit_correction


def validate(cfg):
    assert cfg['schema']=='dml-continuous-geometry-v1'
    assert cfg['test_seeds']==list(range(30000,30064)) and cfg['preflight_seeds']==[29990,29991]
    assert cfg['train_seeds']==cfg['selection_seeds']==[]
    assert cfg['source_step']==40 and cfg['deadline']==400 and cfg['probe_axis']==0
    assert cfg['correction_limits_m']==[.01]*3 and cfg['evaluation_streams']==list(range(100,108))
    assert cfg['order_check_seeds']==[30000,30032] and cfg['methods']==list(search.METHODS)
    assert cfg['model_bundle_manifest_sha256']==search.MANIFEST
    assert cfg['max_attempts_per_source']==36 and cfg['max_terminal_executions']==2312
    assert cfg['bootstrap_repetitions']==10000 and cfg['bootstrap_seed']==2026110102
    expected={'anchors':list(search.ANCHORS),'slots':37,'rounds':4,'population':8,'elite_distinct_actions':2,
              'initial_mean':0.,'initial_std':.5,'smoothing':.5,'minimum_std':.05,'seed_root':2026110102,'dense_diagnostic_points':1001}
    assert all(cfg['search'][k]==v for k,v in expected.items())
    assert cfg['training']['new_updates']==0


def initialize(output,protocol):
    cfg=base.read(protocol);validate(cfg);bundle=Path(cfg['model_bundle'])
    manifest,selected=geometry_fresh.verify_bundle(bundle,search.MANIFEST)
    assert selected['updates']['object_centered']==100
    stage=base.read(cfg['search']['stage_a_receipt'])
    assert stage['passed'] and stage['collection_gate_passed'] and not stage['outcomes_loaded']
    assert stage['search_module_sha256']==base.sha(Path(__file__).with_name('continuous_geometry.py'))
    output.mkdir(parents=True,exist_ok=True);(output/'logs').mkdir(exist_ok=True)
    if (output/'inputs.json').exists():
        assert base.read(output/'protocol.json')==cfg;base.verify_inputs(output);verify_frozen(output);return cfg
    assert not (output/'test').exists()
    assets=base.read('configs/diffusion_assets.json')
    assert base.sha(cfg['collection']['checkpoint'])==assets['checkpoint']['sha256']
    upstream=cfg['collection']['upstream']
    assert subprocess.check_output(['git','-C',upstream,'rev-parse','HEAD'],text=True).strip()==assets['policy_source']['revision']
    assert not subprocess.check_output(['git','-C',upstream,'status','--porcelain','--untracked-files=no'],text=True).strip()
    base.atomic_json(output/'protocol.json',cfg)
    files=[Path(protocol),Path(cfg['collection']['checkpoint']),Path(cfg['collection']['env_metadata']),
           Path(cfg['search']['stage_a_receipt']),bundle/'manifest.json',*[bundle/n for n in manifest['files']]]
    files += [p for pattern in ['scripts/*.py','src/dml_pilot/*.py','requirements/*.txt','cluster/*.sh','cluster/*.sbatch'] for p in Path('.').glob(pattern)]
    base.atomic_json(output/'inputs.json',{'files':{str(p.resolve()):base.sha(p) for p in sorted(set(files))},
        'protocol_sha256':base.sha(output/'protocol.json'),'created_unix':time.time(),'project_root':str(Path.cwd()),
        'git_revision':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()})
    paths=[str(bundle/f'object_centered-{seed}.pt') for seed in (11,22,33)]
    base.atomic_json(output/'selection.json',{'update':100,'members':[11,22,33],'paths':paths,
        'original_selection_sha256':base.sha(bundle/'selection.json'),'bundle_manifest_sha256':search.MANIFEST,
        'no_new_selection':True,'methods':list(search.METHODS)})
    locked=[output/'selection.json',output/'protocol.json',bundle/'manifest.json',*[bundle/n for n in manifest['files']]]
    base.atomic_json(output/'frozen_models.json',{'test_seen':False,'frozen_unix':time.time(),
        'files':{str(p.resolve()):base.sha(p) for p in locked}})
    return cfg


def selected_bank(score,records):
    predictions=np.stack([score.candidate(records[m]['choice']['z']) for m in search.METHODS])
    actions=np.stack([to_sim_actions(p[1:9]) for p in predictions])
    aliases={};seen={}
    for method,act in zip(search.METHODS,actions):
        digest=hashlib.sha256(act.tobytes()).hexdigest()
        aliases[method]=seen.setdefault(digest,method)
    return predictions,actions,aliases


def portable_search_check(bundle):
    """Verify the new scalar scorer on all archived development nominal inputs."""
    with np.load(Path(bundle)/'development-gold.npz') as f:raw=f['x'].copy();gold=f['object_centered'].copy();ids=f['seeds'].copy()
    assert ids.tolist()==list(range(28200,28232));maximum=0.
    for i,x in enumerate(raw):
        full=np.zeros((10,10),dtype=np.float32);full[1:9]=x[0,-1,46:126].reshape(8,10)
        score=search.FrozenScore(bundle,x[0],full)
        prediction=np.asarray([score.query(z)['member_success_logits'] for z in search.ANCHORS]).T
        np.testing.assert_allclose(prediction,gold[:,i],atol=2e-5,rtol=2e-5)
        assert int(prediction.mean(0).argmax())==int(gold[:,i].mean(0).argmax())
        maximum=max(maximum,float(np.max(np.abs(prediction-gold[:,i]))))
    return {'passed':True,'development_sources':32,'maximum_old_five_logit_error':maximum}


def verify_complete(folder,cfg,*,portable=False):
    row=base.read(folder/'complete.json');source=base.read(folder/'source.json')
    assert row['seed']==source['seed'] and row['seed'] in cfg['test_seeds'] and row['eligible']==source['eligible']
    for name,digest in row['files'].items():assert base.sha(folder/name)==digest,f'Changed output {folder/name}'
    if not row['eligible']:
        assert row['terminal_success'] and not list(folder.glob('attempt-*.json'));return
    for name,digest in source['files'].items():assert base.sha(folder/name)==digest
    lock=base.read(folder/'choices.json');payload=lock['payload'];choice_hash=base.sha(folder/'choices.json')
    assert payload['source_sha256']==base.sha(folder/'source.json')
    assert payload['selected_input_sha256']==base.sha(folder/'selected_inputs.npz')
    events=[json.loads(line) for line in (folder/'execution-events.jsonl').read_text().splitlines()]
    attempts=list(folder.glob('attempt-*.json'))
    assert len(events)==len(attempts)<=cfg['max_attempts_per_source']
    assert all(e['started_unix']>=lock['locked_unix'] and e['choices_sha256']==choice_hash for e in events)
    assert all(base.read(p).get('started_unix',base.read(p).get('completed_unix'))>=lock['locked_unix'] for p in attempts)
    with np.load(folder/'source_inputs.npz',allow_pickle=False) as f:full=f['full'].copy();nominal=f['nominal'].copy()
    with np.load(folder/'selected_inputs.npz',allow_pickle=False) as f:predictions=f['full'].copy();actions=f['actions'].copy()
    assert predictions.shape==(4,10,10) and actions.shape==(4,8,7)
    expected_aliases={};seen={};expected=set()
    for i,method in enumerate(search.METHODS):
        selected=payload['search'][method]['choice'];z=selected['z']
        audit_correction(full,predictions[i],[z,0,0],[.01]*3)
        assert hashlib.sha256(predictions[i].tobytes()).hexdigest()==selected['action_sha256']
        reconstructed=to_sim_actions(predictions[i,1:9])
        if portable:
            np.testing.assert_allclose(reconstructed[:,3:6],nominal[:,3:6],atol=1e-14,rtol=0)
            reconstructed[:,3:6]=nominal[:,3:6]
        np.testing.assert_array_equal(reconstructed,actions[i])
        digest=hashlib.sha256(actions[i].tobytes()).hexdigest();expected_aliases[method]=seen.setdefault(digest,method)
    assert expected_aliases==payload['method_to_action']
    for method in dict.fromkeys(expected_aliases.values()):
        i=search.METHODS.index(method)
        for stream in cfg['evaluation_streams']:
            name=f'branch-{stream}-{method}';expected.add(name);rec=base.existing_run(folder,name)
            assert rec is not None and rec['stream']==stream and rec['maximum_controller_position_error']<=1e-12
            assert rec['elapsed_steps']<=cfg['deadline']-cfg['source_step']
            with np.load(folder/rec['trace_file'],allow_pickle=False) as f:
                n=min(8,len(f['actions']));np.testing.assert_array_equal(f['actions'][:n],actions[i,:n])
            for query in rec['queries']:assert query['seed']==base.seed_for(cfg,'policy-torch',row['seed'],stream,query['step'])
        if row['seed'] in cfg['order_check_seeds']:
            check=compare_replays(collection.trace(folder,f'branch-100-{method}'),collection.trace(folder,f'reversed-100-{method}'),0.)
            assert check['passed'],check
    assert {p.stem for p in folder.glob('branch-*.json')}==expected
    for m,a in expected_aliases.items():assert row['outcomes'][m]==[float(base.read(folder/f'branch-{s}-{a}.json')['success']) for s in cfg['evaluation_streams']]


def worker(output,phase,seed):
    torch.set_num_threads(1);cfg=base.read(output/'protocol.json');validate(cfg);base.verify_inputs(output);verify_frozen(output)
    assert seed in cfg[phase+'_seeds'];folder=output/phase/f'episode-{seed}';folder.mkdir(parents=True,exist_ok=True)
    if phase=='preflight':
        with bounded_executions(folder,4):base.worker(output,phase,seed)
        return
    assert base.read(output/'preflight_passed.json')['passed']
    if (folder/'complete.json').exists():verify_complete(folder,cfg);return
    backend=base.make_backend(cfg)
    try:
        snapshot,source=base.source_state(backend,cfg,seed,folder)
        if snapshot is None:
            backend.reset(seed);_,_,early=base.advance_source(backend,cfg)
            assert early and bool(backend._raw._check_success())
            base.atomic_json(folder/'complete.json',{'seed':seed,'eligible':False,'terminal_success':True,
                'files':{'source.json':base.sha(folder/'source.json')}});return
        backend.restore(snapshot);base.assert_same_tree(snapshot,backend.snapshot())
        with np.load(folder/'source_inputs.npz',allow_pickle=False) as f:full=f['full'].copy();x=f['x'].copy()
        score=search.FrozenScore(cfg['model_bundle'],x,full);records=search.choices(score,seed)
        predictions,actions,aliases=selected_bank(score,records)
        path=folder/'selected_inputs.npz'
        if path.exists():
            with np.load(path,allow_pickle=False) as f:
                np.testing.assert_array_equal(predictions,f['full']);np.testing.assert_array_equal(actions,f['actions'])
        else:
            assert not list(folder.glob('attempt-*.json'));np.savez_compressed(path,full=predictions,actions=actions)
        selection=base.read(output/'selection.json')
        payload={'seed':seed,'search':search.without_timing(records),'method_to_action':aliases,
            'source_sha256':base.sha(folder/'source.json'),'selected_input_sha256':base.sha(path),
            'selection_sha256':base.sha(output/'selection.json'),'protocol_sha256':base.sha(output/'protocol.json'),
            'model_sha256':{p:base.sha(p) for p in selection['paths']}}
        choice_hash=collection.freeze(folder/'choices.json',payload)
        if not (folder/'search_timing.json').exists():base.atomic_json(folder/'search_timing.json',{m:records[m]['seconds'] for m in search.METHODS})
        # This diagnostic is downstream of locked choices and never feeds a selector.
        if not (folder/'score_sweep.json').exists():base.atomic_json(folder/'score_sweep.json',search.sweep(score))
        distinct=list(dict.fromkeys(aliases.values()))
        with bounded_executions(folder,36),collection.compact_trajectories(seed in cfg['order_check_seeds']),collection.execution_journal(folder,choice_hash):
            for stream in cfg['evaluation_streams']:
                for method in distinct:
                    assert base.sha(folder/'choices.json')==choice_hash
                    base.run_once(backend,snapshot,cfg,seed,actions[search.METHODS.index(method)],folder,f'branch-{stream}-{method}',stream)
                base.atomic_json(folder/'status.json',{'phase':'collecting','completed_stream':stream,'updated_unix':time.time()})
            if seed in cfg['order_check_seeds']:
                for method in reversed(distinct):base.run_once(backend,snapshot,cfg,seed,actions[search.METHODS.index(method)],folder,f'reversed-100-{method}',100)
        files={p.name:base.sha(p) for p in folder.iterdir() if p.suffix in ('.json','.jsonl','.npz','.pkl','.txt') and p.name not in ('complete.json','status.json')}
        outcomes={m:[float(base.read(folder/f'branch-{s}-{a}.json')['success']) for s in cfg['evaluation_streams']] for m,a in aliases.items()}
        base.atomic_json(folder/'complete.json',{'seed':seed,'eligible':True,'outcomes':outcomes,'files':files})
        verify_complete(folder,cfg)
    finally:backend.close()


def subprocess_worker(output,phase,seed):
    with (output/'logs'/f'{phase}-{seed}.log').open('a') as log:
        subprocess.run([sys.executable,__file__,'--output',str(output),'--phase',phase,'--seed',str(seed)],stdout=log,stderr=subprocess.STDOUT,check=True)


def workflow(output,protocol,workers,budget):
    output.mkdir(parents=True,exist_ok=True);lock=(output/'workflow.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cfg=initialize(output,protocol);start=time.time()
    if not (output/'workflow_identity.json').exists():base.atomic_json(output/'workflow_identity.json',{'start_unix':start,'cutoff_unix':start+budget,'protocol_sha256':base.sha(output/'protocol.json')})
    identity=base.read(output/'workflow_identity.json');assert identity['protocol_sha256']==base.sha(output/'protocol.json');cutoff=identity['cutoff_unix']
    def status(phase):base.atomic_json(output/'workflow_status.json',{'state':'running','phase':phase,'updated_unix':time.time(),'deadline_unix':cutoff,'workers':workers})
    def collect(phase,seeds):
        assert time.time()<cutoff-600,'Reserve final ten minutes for verification'
        status(phase)
        with ThreadPoolExecutor(max_workers=min(workers,len(seeds))) as pool:list(pool.map(lambda s:subprocess_worker(output,phase,s),seeds))
    try:
        status('portable_checks');base.atomic_json(output/'portable_check.json',geometry_fresh.check_portable(Path(cfg['model_bundle'])))
        base.atomic_json(output/'continuous_portable_check.json',portable_search_check(cfg['model_bundle']))
        collect('preflight',cfg['preflight_seeds'])
        for seed in cfg['preflight_seeds']:assert base.read(output/'preflight'/f'episode-{seed}'/'complete.json')['replay']['passed']
        base.atomic_json(output/'preflight_passed.json',{'passed':True,'created_unix':time.time()})
        if not (output/'throughput.json').exists():
            collect('test',[cfg['test_seeds'][0]])
            rows=[base.read(p) for p in (output/'test'/f"episode-{cfg['test_seeds'][0]}").glob('branch-*.json')]
            mean=float(np.mean([r['seconds'] for r in rows])) if rows else 15.
            estimate=(63*32+4)*mean/workers*2.5+1800
            base.atomic_json(output/'throughput.json',{'mean_branch_seconds':mean,'workers':workers,'conservative_remaining_seconds':estimate,
                'remaining_budget_seconds':cutoff-time.time(),'fits_budget':estimate<=cutoff-time.time()})
            assert estimate<=cutoff-time.time(),'Full cohort does not fit; outputs preserved'
        collect('test',cfg['test_seeds']);status('verification_and_report')
        from report_continuous_geometry import report
        report(output);base.verify_inputs(output);verify_frozen(output)
        attempts=len(list(output.glob('*/episode-*/attempt-*.json')));assert attempts<=cfg['max_terminal_executions']
        base.atomic_json(output/'workflow_status.json',{'state':'complete','phase':'audited','attempts':attempts,'elapsed_seconds':time.time()-start,'updated_unix':time.time()})
    except BaseException as e:
        base.atomic_json(output/'workflow_status.json',{'state':'failed','error':repr(e),'updated_unix':time.time()});raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--protocol',type=Path,default=Path('configs/continuous_geometry_2026-11-01.json'))
    p.add_argument('--workers',type=int,default=32);p.add_argument('--budget-seconds',type=int,default=6900)
    p.add_argument('--phase',choices=['preflight','test']);p.add_argument('--seed',type=int);p.add_argument('--initialize-only',action='store_true');a=p.parse_args()
    if a.initialize_only:initialize(a.output.resolve(),a.protocol.resolve())
    elif a.phase:worker(a.output.resolve(),a.phase,a.seed)
    else:workflow(a.output.resolve(),a.protocol.resolve(),a.workers,a.budget_seconds)
