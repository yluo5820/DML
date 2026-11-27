"""Independent per-allocation evidence checks and unchanged 128-source scientific audit."""
import argparse
import gzip
import json
import math
import pickle
import re
import subprocess
from pathlib import Path
import numpy as np
from visual_fullbank_common import read,write,sha,validate_parent
from visual_fullbank_shards import contract, verify_shared, PRIOR
from audit_visual_fullbank import audit,audit_model_identities
from audit_mulligan_pilot import archive_entries


def audit_shard(root,index,require_collection=True):
    root=Path(root); part=root/'shards'/str(index)
    cfg=read(part/'protocol.json'); contract(cfg); ids=cfg['execution_plan']['shards'][index]
    manifest=verify_shared(root/'shared',cfg)
    assert sha(part/'input-manifest.json')==sha(root/'shared/input-manifest.json')
    assert (part/'inputs').resolve()==(root/'shared/inputs').resolve()
    previous=[s.split('|') for s in (part/'receipts/previous-allocation.txt').read_text().splitlines() if s.strip()]
    assert len(previous)==2
    for row,expected in zip(sorted(previous),PRIOR):
        assert row[:4]==[str(expected['job_id']),expected['state'],str(expected['seconds']),str(expected['cpus'])]
        assert 'gres/gpu=1' in row[4]
    slurm=(part/'receipts/slurm.txt').read_text()
    assert re.search(r'TimeLimit=12:00:00(?:\s|$)',slurm) and re.search(r'NumCPUs=32(?:\s|$)',slurm)
    assert re.search(r'(?:gres/gpu:h200=1|gres/gpu:h200:1|gpu:h200:1)',slurm)
    eng=read(part/'engineering/verification.json'); gate=read(part/'throughput.json')
    assert eng['passed'] and eng['groups']==2 and eng['lanes']==16 and eng['device']=='cuda'
    assert eng['inference_batches']==[4,12] and len(eng['cold_start'])==2 and all(x['exact'] for x in eng['cold_start'])
    assert eng['cold_start_seconds']==sum(x['seconds'] for x in eng['cold_start'])
    for name,h in eng['files'].items(): assert sha(part/'engineering'/name)==h
    refs=part/'receipts/previous-engineering'
    assert sha(refs/'verification.json')==cfg['pipeline']['previous_engineering_sha256']
    for name,h in read(refs/'verification.json')['files'].items(): assert sha(refs/name)==h
    expected=[]
    for source in cfg['engineering_sources']:
        native=read(part/'inputs'/str(source)/'choice.json')['choices']['mulligan_min_q32']
        expected.extend((source,i,[native if x=='native' else x for x in pair]) for i,pair in enumerate(cfg['pipeline']['profile_pair_slots']))
    samples=eng['pair_samples']; assert [(s['source'],s['pair_index'],s['slots']) for s in samples]==expected
    rates=[]
    for s in samples:
        assert len(s['group_chunks'])==2 and all(1<=x<=57 for x in s['group_chunks'])
        for k in ('pair_wall_seconds','serialization_seconds','restore_seconds'): assert math.isfinite(s[k]) and s[k]>=0
        rates.append((s['pair_wall_seconds']+s['serialization_seconds'])/min(s['group_chunks'])*57)
    assert [r['source'] for r in eng['sources']]==[66990,66991]
    projected=(1040*max(rates)+64*max(s['source_setup_seconds'] for s in eng['sources']))*1.15+1800+300
    np.testing.assert_allclose(gate['all_normalized_pair_seconds'],rates,atol=1e-10,rtol=0)
    assert abs(projected-gate['projected_seconds'])<1e-6
    assert gate['passed'] and projected<gate['remaining_seconds']<=43200 and gate['pair_groups']==1040
    assert gate['shard_index']==index and gate['assigned_sources']==ids and gate['full_experiment_sources']==cfg['source_ids']
    assert gate['space']['free_bytes']>=6*1024**3+128*1024**2 and gate['space']['free_inodes']>=5256
    assert gate['cold_start_already_charged_to_deadline'] and gate['previous_gpu_seconds']==419
    assert gate['cold_start_seconds']==eng['cold_start_seconds'] and not gate['scientific_collection_started']
    starts=read(part/'collection-start.json')
    assert starts['shard_index']==index and starts['assigned_sources']==ids
    if index==1:
        for field,name in [('previous_shard_collection_sha256','collection.json'),('previous_shard_verification_sha256','shard-verification.json')]:
            assert starts[field]==sha(root/'shards/0'/name)
    assert manifest['created_unix']<starts['started_unix']
    for field,path in [('protocol_sha256','protocol.json'),('input_manifest_sha256','input-manifest.json'),
                       ('engineering_sha256','engineering/verification.json'),('throughput_sha256','throughput.json')]:
        assert starts[field]==sha(part/path)
    checked=0
    for row in eng['sources']:
        source=row['source']; snapshot=pickle.loads((part/'inputs'/str(source)/'snapshot.pkl').read_bytes())
        for group in (0,1):
            with np.load(part/'engineering'/f'{source}-warm-{group}.npz',allow_pickle=False) as warm, np.load(refs/f'{source}-candidate-00.npz',allow_pickle=False) as ref:
                assert set(warm.files)==set(ref.files)
                for key in warm.files:
                    if key!='metadata_json': np.testing.assert_array_equal(warm[key],ref[key][:6])
        assert row['model_identities']==row['second_group_model_identities']
        audit_model_identities(row['model_identities'],snapshot,cfg)
        assert max(row['native_parity'].values())==0
        assert row['exact_previous_serial_slots']==sorted({0,1,read(part/'inputs'/str(source)/'choice.json')['choices']['mulligan_min_q32']})
        assert {r['slot'] for r in row['exact_order_checks']}==set(row['exact_previous_serial_slots'])
        for slot in row['exact_previous_serial_slots']:
            name=f'{source}-candidate-{slot:02d}.npz'; repeat=f'{source}-repeat-{slot:02d}.npz'
            with np.load(part/'engineering'/name,allow_pickle=False) as a,np.load(refs/name,allow_pickle=False) as b,np.load(part/'engineering'/repeat,allow_pickle=False) as c:
                assert set(a.files)==set(b.files)==set(c.files)
                for key in a.files:
                    if key!='metadata_json': np.testing.assert_array_equal(a[key],b[key]); np.testing.assert_array_equal(a[key],c[key])
            checked+=16
    revision=(part/'receipts/dml-revision.txt').read_text().strip()
    archived=gzip.decompress((part/'receipts/dml-source.tar.gz').read_bytes())
    assert archive_entries(archived)==archive_entries(subprocess.check_output(['git','archive',revision,'src','scripts','cluster','configs','tests']))
    if require_collection:
        collection=read(part/'collection.json')
        assert collection['protocol_sha256']==sha(part/'protocol.json')
        assert [r['source'] for r in collection['sources']]==ids
        assert {p.name for p in (part/'sources').iterdir()}=={str(s) for s in ids}
        for row in collection['sources']:
            directory=part/'sources'/str(row['source'])
            assert read(directory/'complete.json')==row and row['allocated']
            assert sha(part/'inputs'/str(row['source'])/'choice.json')==row['choice_sha256']
            for name,h in row['files'].items(): assert sha(directory/name)==h
            assert {p.name for p in directory.iterdir()}==set(row['files'])|{'complete.json'}
            if row['eligible']:
                assert row['model_identities']==row['second_group_model_identities']
                snapshot=pickle.loads((part/'inputs'/str(row['source'])/'snapshot.pkl').read_bytes())
                audit_model_identities(row['model_identities'],snapshot,cfg)
                assert max(row['native_parity'].values())==0
                for path in directory.glob('candidate-*.npz'):
                    with np.load(path,allow_pickle=False) as data:
                        meta=json.loads(str(data['metadata_json']))
                        assert meta['started_unix']>=starts['started_unix'] and meta['source']==row['source']
    return dict(passed=True,shard_index=index,assigned_sources=ids,serial_reference_continuations=checked,
                projected_seconds=projected,remaining_seconds=gate['remaining_seconds'],
                source_and_file_integrity_verified=require_collection,full_scientific_audit_pending=True,
                fixed_revision=revision,protocol_sha256=sha(part/'protocol.json'))


def audit_all(root,parent,bundle,report):
    root=Path(root); report=Path(report)
    checks=[audit_shard(root,i) for i in (0,1)]
    assert checks[0]['fixed_revision']==checks[1]['fixed_revision']
    cfg=read(root/'shared/protocol.json'); contract(cfg); validate_parent(cfg,parent,bundle)
    parts=[root/'shards'/str(i) for i in (0,1)]
    job_ids=[re.search(r'JobId=(\d+)',(p/'receipts/slurm.txt').read_text()).group(1) for p in parts]
    assert len(set(job_ids))==2
    for p in parts:
        assert archive_entries(gzip.decompress((p/'receipts/reference-source.tar.gz').read_bytes()))==archive_entries(gzip.decompress((Path(parent)/'receipts/mulligan-source.tar.gz').read_bytes()))
    combined=root/'combined'
    assert (combined/'inputs').resolve()==(root/'shared/inputs').resolve()
    for i,part in enumerate(parts):
        for source in cfg['execution_plan']['shards'][i]:
            assert (combined/'sources'/str(source)).resolve()==(part/'sources'/str(source)).resolve()
    for filename,field in [('throughput.json','original_shard_gate_hashes'),('collection-start.json','original_shard_start_hashes'),('collection.json','original_shard_collection_hashes')]:
        assert read(combined/filename)[field]==[sha(p/filename) for p in parts]
    assert read(combined/'collection.json')['sources']==sum([read(p/'collection.json')['sources'] for p in parts],[])
    assert read(combined/'collection-start.json')['started_unix']==min(read(p/'collection-start.json')['started_unix'] for p in parts)
    result=audit(combined,Path(parent),Path(bundle),report)
    write(report/'shard-verification.json',dict(passed=True,shards=checks,all_128_sources_exactly_once=True,
          original_scientific_auditor_unchanged=True,prior_gpu_seconds=419,max_new_gpu_seconds=86400,
          max_cumulative_gpu_seconds=86819,scientific_verification_sha256=sha(report/'verification.json')))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('run','parent','bundle','report'): p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args(); audit_all(a.run,a.parent,a.bundle,a.report)
