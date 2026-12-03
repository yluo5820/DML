"""Artifact contracts for the frozen visual full-bank diagnostic."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time
import numpy as np


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
    return h.hexdigest()


def read(path):return json.loads(Path(path).read_text())


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temp.replace(path)


def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def representatives(commands):
    seen={}
    return [seen.setdefault(digest(c),i) for i,c in enumerate(commands)]


def quota():
    text=subprocess.check_output(['lfs','quota','-u',str(__import__('os').getuid()),'/storage/ice1'],text=True)
    values=next(line.split() for line in text.splitlines() if line.strip().startswith('/storage/ice1'))
    return {'free_bytes':(int(values[3])-int(values[1].rstrip('*')))*1024,
            'free_inodes':int(values[7])-int(values[5].rstrip('*'))}


def budget_gate(cfg,seconds_per_candidate,remaining,space):
    # Every candidate, all 16 futures, plus complete reverse-order banks on two sources.
    groups=(len(cfg['source_ids'])+len(cfg['order_checks']))*cfg['candidates']
    seconds=groups*seconds_per_candidate*cfg['gate']['time_safety_multiplier']+cfg['gate']['audit_reserve_seconds']+cfg['gate']['stop_reserve_seconds']
    fits_time=seconds<remaining
    fits_storage=(space['free_bytes']>cfg['gate']['conservative_output_bytes']+cfg['gate']['project_reserve_bytes'] and
                  space['free_inodes']>cfg['gate']['conservative_output_inodes']+cfg['gate']['project_reserve_inodes'])
    return {'passed':fits_time and fits_storage,'fits_time':fits_time,'fits_storage':fits_storage,
            'estimated_seconds_with_margin':seconds,'remaining_seconds':remaining,
            'full_horizon_seconds_per_16_future_candidate':seconds_per_candidate,
            'candidate_groups_including_order_repeats':groups,'space':space,'scientific_collection_started':False}


def validate_parent(cfg,parent,bundle):
    parent=Path(parent);bundle=Path(bundle)
    for name,h in cfg['parent_files'].items():assert sha(parent/name)==h,name
    assert read(parent/'workflow_status.json')['passed'] and read(parent/'evaluation/audit/verification.json')['passed']
    assert sha(bundle/'manifest.json')==cfg['bundle_manifest_sha256']
    for name,h in read(bundle/'manifest.json')['files'].items():assert sha(bundle/name)==h,name
    assert sha(bundle/'inputs/divl/seed-1/policy.pt')==cfg['policy_sha256']
    choices=read(parent/'evaluation/fit/choices/manifest.json')
    assert choices['source_ids']==cfg['source_ids'] and not choices['test_outcomes_seen']
    assert read(parent/'evaluation/outcomes/collection.json')['protocol_sha256']==cfg['parent_protocol_sha256']
    locks={r['source']:r['sha256'] for r in choices['locks']}
    for source in cfg['source_ids']:
        path=parent/'evaluation/fit/choices'/f'{source}.json';assert sha(path)==locks[source]
        lock=read(path)
        assert lock['protocol_sha256']==cfg['parent_protocol_sha256'] and not lock['test_outcomes_seen']
        for name,h in lock['model_sha256'].items():assert sha(parent/'evaluation/fit/heads'/f'{name}.pt')==h
        for name,h in lock.get('input_hashes',{}).items():assert sha(parent/'evaluation/data/sources'/str(source)/name)==h
        if lock['eligible']:
            assert sha(parent/'evaluation/fit/features'/f'{source}.npz')==lock['features_sha256']
        else:assert lock['early_success']
    return locks


def stage_inputs(cfg,parent,bundle,output):
    locks=validate_parent(cfg,parent,bundle);records=[]
    for phase,ids in [('evaluation',cfg['source_ids']),('engineering',cfg['engineering_sources'])]:
        for source in ids:
            dest=output/'inputs'/str(source);dest.mkdir(parents=True,exist_ok=False)
            lockpath=parent/phase/'fit/choices'/f'{source}.json'
            lock=read(lockpath);hashes={}
            files={'choice.json':lockpath,'complete.json':parent/phase/'data/sources'/str(source)/'complete.json'}
            if lock['eligible']:
                files.update({name:parent/phase/'data/sources'/str(source)/name for name in ('snapshot.pkl','bank.npz')})
            for name,path in files.items():
                shutil.copy2(path,dest/name);hashes[name]=sha(dest/name)
            records.append({'source':source,'phase':phase,'eligible':lock['eligible'],'files':hashes})
    manifest={'created_unix':time.time(),'sources':records,'parent_files':cfg['parent_files'],
              'frozen_choice_hashes':{str(k):v for k,v in locks.items()},'models_and_scores_unchanged':True}
    write(output/'input-manifest.json',manifest);return manifest


def save_candidate(path,result,metadata):
    path=Path(path);assert not path.exists()
    arrays={'metadata_json':np.asarray(json.dumps(metadata,sort_keys=True,allow_nan=False))}
    for lane,trace in enumerate(result['traces']):
        arrays.update({f'lane{lane}_{k}':v for k,v in trace.items()})
        if result['integration'][lane].size:arrays[f'lane{lane}_integration']=result['integration'][lane]
    temporary=path.with_name(path.name+'.tmp')
    with temporary.open('wb') as f:np.savez_compressed(f,**arrays)
    temporary.replace(path)


def compare_parent(result,parent_trace,lanes=4):
    """Require exact identities on every retained old field, not just success."""
    with np.load(parent_trace,allow_pickle=False) as old:
        for lane in range(lanes):
            for field,value in result['traces'][lane].items():
                np.testing.assert_array_equal(value,old[f'lane{lane}_{field}'],err_msg=f'{parent_trace}:{lane}:{field}')
            if result['integration'][lane].size:
                np.testing.assert_array_equal(result['integration'][lane],old[f'lane{lane}_integration'])
    return lanes
