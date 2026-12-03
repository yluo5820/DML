"""Collect the frozen 128-source geometry comparison using the tested bank worker."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

import geometry_fresh as geometry
import paired_supervision as learning
import run_mechanism_pilot as base
import run_paired_supervision as collection


def validate(config):
    assert config['schema'] == 'dml-geometry-fresh-v1'
    assert config['source_step'] == 40 and config['deadline'] == 400
    assert config['candidate_order'] == ['nominal','minus_full','minus_half','plus_half','plus_full']
    assert config['probe_axis'] == 0 and config['correction_limits_m'] == [.01,.01,.01]
    assert config['evaluation_streams'] == list(range(100,108))
    assert config['preflight_seeds'] == [28990,28991]
    assert config['test_seeds'] == list(range(29000,29128))
    assert config['train_seeds'] == config['selection_seeds'] == []
    assert config['order_check_seeds'] == [29000,29064]
    assert config['max_attempts_per_source'] == 48 and config['max_terminal_executions'] == 6152
    assert config['checkpoint_selection']['candidates'] == list(geometry.STEPS)
    assert config['checkpoint_selection']['development_ids'] == list(range(28200,28232))
    assert config['training']['seeds'] == list(geometry.SEEDS) and config['training']['new_updates'] == 0
    assert config['model_bundle_manifest_sha256']


def initialize(output, protocol):
    cfg = base.read(protocol); validate(cfg)
    bundle = Path(cfg['model_bundle'])
    manifest, selected = geometry.verify_bundle(bundle, cfg['model_bundle_manifest_sha256'])
    output.mkdir(parents=True,exist_ok=True); (output/'logs').mkdir(exist_ok=True)
    if (output/'inputs.json').exists():
        assert base.read(output/'protocol.json') == cfg
        base.verify_inputs(output); learning.verify_frozen(output)
        return cfg
    assert not (output/'test').exists(), 'Fresh collection predates the identity freeze'
    # Verify the continued policy and pinned upstream before simulator setup.
    assets = base.read(Path('configs/diffusion_assets.json'))
    assert base.sha(cfg['collection']['checkpoint']) == assets['checkpoint']['sha256']
    upstream = cfg['collection']['upstream']
    assert subprocess.check_output(['git','-C',upstream,'rev-parse','HEAD'],text=True).strip() == assets['policy_source']['revision']
    assert not subprocess.check_output(['git','-C',upstream,'status','--porcelain','--untracked-files=no'],text=True).strip()
    base.atomic_json(output/'protocol.json',cfg)
    files = [str(protocol),cfg['collection']['checkpoint'],cfg['collection']['env_metadata'],str(bundle/'manifest.json')]
    files += [str(bundle/name) for name in manifest['files']]
    files += [str(p) for pattern in ['scripts/*.py','src/dml_pilot/*.py','requirements/*.txt','cluster/*.sh','cluster/*.sbatch'] for p in Path('.').glob(pattern)]
    base.atomic_json(output/'inputs.json',{'files':{str(Path(p).resolve()):base.sha(p) for p in sorted(set(files))},
          'protocol_sha256':base.sha(output/'protocol.json'), 'created_unix':time.time(),
          'project_root':str(Path.cwd()), 'git_revision':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()})
    paths = {arm:[str(bundle/f'{arm}-{seed}.pt') for seed in geometry.SEEDS] for arm in geometry.ARMS}
    base.atomic_json(output/'selection.json',{**selected,'paths':paths,'bundle_manifest_sha256':base.sha(bundle/'manifest.json')})
    locked = {str(p.resolve()):base.sha(p) for p in [output/'selection.json',output/'protocol.json',bundle/'manifest.json',*[bundle/name for name in manifest['files']]]}
    base.atomic_json(output/'frozen_models.json',{'test_seen':False,'frozen_unix':time.time(),'files':locked})
    return cfg


def worker(output, phase, seed):
    torch.set_num_threads(1)
    collection.worker(output,phase,seed,validator=validate,scorer=geometry.scores)


def subprocess_worker(output, phase, seed):
    with (output/'logs'/f'{phase}-{seed}.log').open('a') as log:
        subprocess.run([sys.executable,__file__,'--output',str(output),'--phase',phase,'--seed',str(seed)],
                       check=True,stdout=log,stderr=subprocess.STDOUT)


def workflow(output, protocol, workers, budget):
    output.mkdir(parents=True,exist_ok=True)
    lock = (output/'workflow.lock').open('a'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cfg = initialize(output,protocol)
    start = time.time()
    identity_path = output/'workflow_identity.json'
    if identity_path.exists():
        identity = base.read(identity_path)
        assert identity['protocol_sha256'] == base.sha(output/'protocol.json')
        cutoff = identity['cutoff_unix']
    else:
        cutoff = start+budget
        base.atomic_json(identity_path,{'start_unix':start,'cutoff_unix':cutoff,'protocol_sha256':base.sha(output/'protocol.json')})
    def status(phase,**extra):
        base.atomic_json(output/'workflow_status.json',{'state':'running','phase':phase,'updated_unix':time.time(),
                         'deadline_unix':cutoff,'workers':workers,**extra})
    def collect(phase,ids):
        assert time.time() < cutoff-600, 'Reserve the final ten minutes for verification'
        status(phase)
        with ThreadPoolExecutor(max_workers=min(workers,len(ids))) as pool:
            list(pool.map(lambda seed:subprocess_worker(output,phase,seed),ids))
    try:
        status('portable_inference_check')
        check = geometry.check_portable(Path(cfg['model_bundle']))
        base.atomic_json(output/'portable_check.json',check)
        collect('preflight',cfg['preflight_seeds'])
        for seed in cfg['preflight_seeds']:
            row = base.read(output/'preflight'/f'episode-{seed}'/'complete.json')
            assert row['eligible'] and row['replay']['passed']
        base.atomic_json(output/'preflight_passed.json',{'passed':True,'created_unix':time.time()})
        # One preassigned test source supplies throughput only; its outcomes do not alter models or inclusion.
        if not (output/'throughput.json').exists():
            benchmark = cfg['test_seeds'][0]; collect('test',[benchmark])
            records = [base.read(p) for p in (output/'test'/f'episode-{benchmark}').glob('branch-*.json')]
            mean = float(np.mean([r['seconds'] for r in records])) if records else 15.
            estimate = (127*40+10)*mean/workers*2.5 + 1800
            base.atomic_json(output/'throughput.json',{'mean_branch_seconds':mean,'measured':bool(records),'workers':workers,
                'conservative_remaining_seconds':estimate,'remaining_budget_seconds':cutoff-time.time(),
                'fits_budget':estimate<=cutoff-time.time(),'created_unix':time.time(),
                'early_success_benchmark_fallback_seconds':15.})
            assert estimate<=cutoff-time.time(), 'Throughput cannot fit the full allocation; outputs preserved'
        collect('test',cfg['test_seeds'])
        status('verification_and_evaluation')
        import report_geometry_fresh
        report_geometry_fresh.report(output)
        base.verify_inputs(output); learning.verify_frozen(output)
        attempts = len(list(output.glob('*/episode-*/attempt-*.json')))
        assert attempts <= cfg['max_terminal_executions']
        base.atomic_json(output/'workflow_status.json',{'state':'complete','phase':'audited','attempts':attempts,
            'elapsed_seconds':time.time()-start,'updated_unix':time.time()})
    except BaseException as error:
        base.atomic_json(output/'workflow_status.json',{'state':'failed','error':repr(error),'updated_unix':time.time()})
        raise


if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--protocol',type=Path,default=Path('configs/geometry_fresh_2026-11-01.json'))
    parser.add_argument('--workers',type=int,default=32);parser.add_argument('--budget-seconds',type=int,default=13800)
    parser.add_argument('--phase',choices=['preflight','test']);parser.add_argument('--seed',type=int)
    parser.add_argument('--initialize-only',action='store_true');args=parser.parse_args()
    if args.initialize_only:initialize(args.output.resolve(),args.protocol.resolve())
    elif args.phase:worker(args.output.resolve(),args.phase,args.seed)
    else:workflow(args.output.resolve(),args.protocol.resolve(),args.workers,args.budget_seconds)
