"""Fresh CUDA evaluation of frozen local models. Never trains or recalibrates."""
from __future__ import annotations
import argparse
import copy
import gc
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8*1024**2), b''): h.update(block)
    return h.hexdigest()


def read(path): return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def verify_bundle(bundle, cfg):
    manifest = read(bundle/'manifest.json')
    assert sha(bundle/'manifest.json') == cfg['frozen_bundle_manifest_sha256']
    assert {p.relative_to(bundle).as_posix() for p in bundle.rglob('*') if p.is_file()} == set(manifest['files']) | {'manifest.json'}
    for name, expected in manifest['files'].items():
        assert sha(bundle/name) == expected, name
    original = read(bundle/'training-protocol.json')
    assert sha(bundle/'training-protocol.json') == cfg['frozen_training_protocol_sha256']
    mutable = {'schema','scope','sources','engineering_sources','order_checks','device',
               'uncertainty_unit','primary_reporting','local_budgets_seconds','training_started','test_outcomes_seen','random_seeds'}
    for key, value in original.items():
        if key not in mutable: assert cfg[key] == value, key
    for role in ('train','validation','calibration'):
        assert cfg['sources'][role] == original['sources'][role]
    old = {s for ids in original['sources'].values() for s in ids} | set(original['engineering_sources'])
    assert not old.intersection(cfg['sources']['test']+cfg['engineering_sources'])
    assert len(cfg['sources']['test']) == 128 and len(set(cfg['sources']['test'])) == 128
    assert not set(cfg['sources']['test']).intersection(cfg['engineering_sources'])
    return manifest


def prepare(a):
    cfg = read(a.config); bundle = a.bundle
    a.output.mkdir(exist_ok=False)
    data = a.output/'data'; data.mkdir(); (data/'sources').mkdir()
    development = read(bundle/'development-collection.json')['sources']
    for row in development:
        assert row['role'] != 'test'
        (data/'sources'/str(row['source'])).symlink_to(bundle/'development'/str(row['source']), target_is_directory=True)
    fit = a.output/'fit'; fit.mkdir()
    for name in ('heads','predictor','calibration'):
        (fit/name).symlink_to(bundle/'fit'/name, target_is_directory=True)
    write(data/'protocol.json', cfg)
    write(a.output/'frozen-model-receipt.json', {'bundle_manifest_sha256': sha(bundle/'manifest.json'),
        'training_protocol_sha256': sha(bundle/'training-protocol.json'),
        'evaluation_protocol_sha256': sha(a.config), 'training_or_calibration_performed': False})


def collect(a):
    from collect_visual_local import collect_source
    from preflight_visual_baselines import VisualSquare
    from mulligan_runtime import ReferencePolicy
    cfg = read(a.config); rows = read(a.bundle/'development-collection.json')['sources']
    policy = ReferencePolicy(a.bundle/'inputs/divl/seed-1', 'cuda')
    identity = sha(a.bundle/'inputs/divl/seed-1/policy.pt')
    assert identity == cfg['mulligan_policy_sha256']
    env = VisualSquare()
    try:
        for s in cfg['sources']['test']:
            row = collect_source(env, policy, s, 'test', a.output/'data/sources'/str(s), cfg, identity)
            rows.append(row)
            write(a.output/'collection_status.json', {'last_source': s, 'completed_test_sources': sum(r['role']=='test' for r in rows)})
            print(json.dumps({'source': s, 'elapsed_seconds': row['elapsed_seconds']}), flush=True)
    finally:
        env.renderer.close(); env.env.close()
    write(a.output/'data/collection.json', {'passed': True, 'engineering_only': False,
        'protocol_sha256': sha(a.config), 'sources': rows, 'test_outcomes_collected': False,
        'frozen_development_collection_sha256': sha(a.bundle/'development-collection.json')})


def encode(a):
    import numpy as np
    import torch
    from dml_pilot.paper_baselines.visual_world_model import load_encoder
    from fit_visual_local import source_rows
    args = stage_args(a); dest = args.output/'encoded'; dest.mkdir()
    old = read(a.bundle/'encoded/manifest.json')
    rows = source_rows(args); records = []
    for r in old['sources']:
        row = next(x for x in rows if x['source'] == r['source'])
        assert row['role'] != 'test'
        assert sha(args.data/'sources'/str(row['source'])/'episode.npz') == r['input_sha256']
        (dest/f"{r['source']}.npz").symlink_to(a.bundle/'encoded'/f"{r['source']}.npz")
        records.append(r)
    assert sha(a.checkpoint) == old['backbone_sha256']
    model = load_encoder(a.source, a.checkpoint, microbatch=1).to('cuda').eval()
    for row in rows:
        if row['role'] != 'test': continue
        path = args.data/'sources'/str(row['source'])/'prefix.npz'
        with np.load(path, allow_pickle=False) as d:
            take = d['rgb_steps'] <= args.protocol['decision_step']
            images = d['rgb'][take]; steps = d['rgb_steps'][take]
        started = time.monotonic()
        with torch.no_grad():
            z = model(torch.from_numpy(images)[None].to('cuda'))[0].cpu().numpy() if len(images) else np.empty((0,256,1408),np.float32)
        out = dest/f"{row['source']}.npz"; np.savez_compressed(out, encoded=z, steps=steps)
        records.append({'source': row['source'], 'role': 'test', 'eligible': row['eligible'],
            'input_sha256': sha(path), 'cache_sha256': sha(out), 'frames': len(images), 'seconds': time.monotonic()-started})
        print(json.dumps({'source': row['source'], 'seconds': records[-1]['seconds']}), flush=True)
    write(dest/'manifest.json', {'passed': True, 'backbone_sha256': old['backbone_sha256'],
        'protocol_sha256': sha(a.config), 'sources': records})
    del model; gc.collect(); torch.cuda.empty_cache()


def stage_args(a):
    return SimpleNamespace(config=a.config, protocol=read(a.config), data=a.output/'data',
        output=a.output/'fit', source=a.source, checkpoint=a.checkpoint, device='cuda')


def features(a):
    from fit_visual_local import features as original_features
    args = stage_args(a); reuse = []
    for row in read(a.bundle/'features/manifest.json')['sources']:
        assert row['role'] != 'test'
        reuse.append({**row, 'path': str(a.bundle/'features'/f"{row['source']}.npz")})
    args.reuse_features = a.output/'feature-reuse.json'
    write(args.reuse_features, {'protocol_sha256': sha(a.config),
        'predictor_sha256': sha(a.bundle/'fit/predictor/predictor.pt'), 'files': reuse})
    original_features(args)


def lock(a):
    from fit_visual_local import lock_choices
    lock_choices(stage_args(a))


def throughput(engineering, cfg, remaining):
    times = read(engineering/'stage-times.json')
    n = len(read(engineering/'data/protocol.json')['sources']['test'])
    # Normalize execution to full remaining horizon; never rely on early wins.
    candidates = [read(p) for p in (engineering/'outcomes/sources').glob('*/candidate-*.json')]
    if not candidates: raise ValueError('Engineering had no eligible candidates; cannot estimate budget')
    full_candidate_seconds = max(r['elapsed_seconds'] * 340 / max(1,max(r['terminal_steps'])-60) for r in candidates)
    upstream = sum(times[s] for s in ('collect','encode','features','lock')) / n
    count = len(cfg['sources']['test'])
    seconds = 1.5*(count*(upstream+5*full_candidate_seconds) + 2*times['prediction'] + 10*full_candidate_seconds) + 1800
    return {'passed': seconds < remaining, 'estimated_seconds_with_margin': seconds,
        'remaining_seconds': remaining, 'sources': count, 'max_selected_candidates_per_source': 5,
        'paired_futures': cfg['futures'], 'full_horizon_seconds_per_candidate': full_candidate_seconds,
        'safety_multiplier': 1.5, 'audit_reserve_seconds': 1800,
        'scope': 'engineering-only measured gate, no scientific outcomes inspected'}


def command(a, stage, output, config):
    common = ['--config',str(config),'--data',str(output/'data'),'--fit',str(output/'fit')]
    if stage == 'prediction':
        return ['scripts/check_visual_predictions.py',*common,'--source',str(a.source),'--device','cuda']
    if stage == 'execute':
        return ['scripts/execute_visual_local.py',*common,'--inputs',str(a.bundle/'inputs'),
            '--output',str(output/'outcomes'),'--device','cuda']
    if stage == 'audit':
        return ['scripts/audit_visual_local.py',*common,'--outcomes',str(output/'outcomes'),'--report',str(output/'audit')]
    if stage == 'contract':
        return ['scripts/audit_visual_execution_contract.py',*common,'--outcomes',str(output/'outcomes'),
            '--output',str(output/'audit/execution-contract.json')]
    if stage == 'native':
        return ['scripts/audit_visual_native_banks.py','--data',str(output/'data'),'--inputs',str(a.bundle/'inputs'),
            '--output',str(output/'native-bank-verification.json')]
    return [str(Path(__file__).absolute()),'--stage',stage,'--config',str(config),'--bundle',str(a.bundle),
        '--output',str(output),'--source',str(a.source),'--checkpoint',str(a.checkpoint),'--deadline',str(a.deadline)]


def pipeline(a, output, config):
    times = {}
    for stage in ('prepare','collect','encode','features','lock','native','prediction','execute','audit','contract'):
        write(a.output/'workflow_status.json', {'state':'running','phase': output.name, 'stage':stage,'updated_unix':time.time()})
        started = time.monotonic(); remaining = a.deadline-time.time()
        if remaining < 60: raise TimeoutError('Original allocation deadline reached')
        with (a.output/'logs'/f'{output.name}-{stage}.log').open('x') as log:
            subprocess.run([sys.executable,*command(a,stage,output,config)],stdout=log,stderr=subprocess.STDOUT,
                timeout=remaining,check=True)
        times[stage] = time.monotonic()-started
        write(output/'stage-times.json', times)
    assert read(output/'audit/verification.json')['passed']
    assert read(output/'audit/execution-contract.json')['passed']


def main():
    p = argparse.ArgumentParser()
    for name in ('config','bundle','output','source','checkpoint'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--stage', choices=['all','prepare','collect','encode','features','lock'], default='all')
    p.add_argument('--deadline',type=float,required=True)
    a = p.parse_args()
    for name in ('config','bundle','output','source','checkpoint'): setattr(a,name,getattr(a,name).absolute())
    if a.stage != 'all':
        import torch
        torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False
        globals()[a.stage](a); return
    cfg = read(a.config)
    try:
        verify_bundle(a.bundle,cfg)
        assert read(a.bundle/'local-verification.json')['passed']
        assert read(a.bundle/'local-execution-contract.json')['passed']
        engineering = copy.deepcopy(cfg)
        engineering['sources']['test'] = cfg['engineering_sources']
        engineering['order_checks'] = cfg['engineering_sources']
        engineering['engineering_sources'] = []
        engconfig = a.output/'receipts/engineering-protocol.json'; write(engconfig,engineering)
        # Actual CUDA image/physics replay, using excluded engineering IDs only.
        with (a.output/'logs/rgb-engineering.log').open('x') as log:
            subprocess.run([sys.executable,'scripts/collect_visual_local.py','--config',str(a.config),
                '--inputs',str(a.bundle/'inputs'),'--output',str(a.output/'rgb-engineering'),
                '--device','cuda','--engineering'],stdout=log,stderr=subprocess.STDOUT,
                check=True,timeout=min(1800,a.deadline-time.time()))
        pipeline(a,a.output/'engineering',engconfig)
        gate = throughput(a.output/'engineering',cfg,a.deadline-time.time())
        write(a.output/'throughput.json',gate)
        if not gate['passed']: raise RuntimeError('Full cohort does not fit remaining original allocation; no scientific collection started')
        pipeline(a,a.output/'evaluation',a.config)
        verify_bundle(a.bundle,cfg)
        write(a.output/'workflow_status.json',{'state':'complete','passed':True,'local_download_audit_pending':True,
            'updated_unix':time.time(),'verification_sha256':sha(a.output/'evaluation/audit/verification.json')})
    except BaseException as error:
        write(a.output/'failure-status.json',{'type':type(error).__name__,'error':str(error),'updated_unix':time.time()})
        write(a.output/'workflow_status.json',{'state':'failed','passed':False,'updated_unix':time.time()})
        raise


if __name__ == '__main__': main()
