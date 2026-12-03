"""Execution-only partition of the unchanged 128-source full-bank experiment."""
import copy
import os
from pathlib import Path
from visual_fullbank_common import read, write, sha
from visual_fullbank_pipeline import pipeline_gate


BASE = Path('configs/visual_fullbank_2026-11-26.json')
BASE_SHA = '9c5024f080e035140ae0adef5213745c2b0410e9183e0895a4e3cd956c27f613'
PRIOR = [dict(job_id=7244941, state='FAILED', seconds=207, cpus=18, gpus=1),
         dict(job_id=7353925, state='FAILED', seconds=212, cpus=32, gpus=1)]


def contract(cfg):
    assert sha(BASE) == BASE_SHA
    base = read(BASE)
    assert {k:v for k,v in cfg.items() if k not in ('resources','pipeline','execution_plan')} == {
        k:v for k,v in base.items() if k not in ('resources','pipeline')}
    resources = dict(base['resources'], wall_seconds=43200)
    assert cfg['resources'] == resources
    pipeline = dict(base['pipeline'], previous_gpu_seconds=419, previous_jobs=[7244941,7353925])
    pipeline.pop('previous_job')
    assert cfg['pipeline'] == pipeline
    plan = cfg['execution_plan']
    assert plan['kind'] == 'two_fixed_source_shards_sequential'
    assert plan['shards'] == [list(range(67000,67064)), list(range(67064,67128))]
    assert plan['prior_allocations'] == PRIOR
    assert plan['max_new_gpu_seconds'] == 2 * resources['wall_seconds'] == 86400
    assert plan['max_cumulative_gpu_seconds'] == 86400 + sum(r['seconds'] for r in PRIOR)
    assert plan['base_protocol_sha256'] == BASE_SHA
    assert plan['per_shard_output_bytes'] == 4*1024**3 and plan['per_shard_output_inodes'] == 3000
    assert plan['extra_receipt_reserve_bytes'] == 128*1024**2 and plan['extra_receipt_reserve_inodes'] == 256
    assert plan['shared_inputs_once'] and plan['full_combined_audit_in_final_shard'] and plan['no_automatic_retries']
    assert plan['resource_extension_authorized'].startswith('2026-11-27: user requested')
    assert resources['wall_seconds'] <= 57600 and resources['cpus'] * resources['wall_seconds']/60 <= 30720
    return True


def scoped_config(cfg, index):
    contract(cfg)
    assert index in (0,1)
    scoped = copy.deepcopy(cfg)
    scoped['source_ids'] = cfg['execution_plan']['shards'][index]
    scoped['order_checks'] = [s for s in cfg['order_checks'] if s in scoped['source_ids']]
    plan = cfg['execution_plan']
    scoped['gate']['conservative_output_bytes'] = plan['per_shard_output_bytes'] + plan['extra_receipt_reserve_bytes']
    scoped['gate']['conservative_output_inodes'] = plan['per_shard_output_inodes'] + plan['extra_receipt_reserve_inodes']
    return scoped


def shard_gate(cfg, index, profile, remaining, space):
    # Only scheduling cardinalities change; never pass this scoped view to collection/statistics.
    scoped = scoped_config(cfg,index)
    gate = pipeline_gate(scoped,profile,remaining,space)
    gate.update(shard_index=index, assigned_sources=scoped['source_ids'],
                full_experiment_sources=cfg['source_ids'], scope='fixed 64-source allocation',
                source_assignment_before_outcomes=True)
    return gate


def relative_link(target, link):
    target, link = Path(target), Path(link)
    assert target.exists() and not link.exists() and not link.is_symlink(), (str(target),str(link))
    link.symlink_to(os.path.relpath(target.resolve(),link.parent.resolve()), target_is_directory=target.is_dir())


def verify_shared(shared, cfg):
    assert read(shared/'protocol.json') == cfg
    manifest = read(shared/'input-manifest.json')
    assert [r['source'] for r in manifest['sources']] == cfg['source_ids'] + cfg['engineering_sources']
    for row in manifest['sources']:
        for name,h in row['files'].items():
            assert sha(shared/'inputs'/str(row['source'])/name) == h
    return manifest


def assemble(root):
    """Create a portable view; preserve both original shards and their individual locks."""
    root = Path(root); combined = root/'combined'
    assert not combined.exists()
    parts = [root/'shards'/str(i) for i in (0,1)]
    cfg = read(parts[0]/'protocol.json'); contract(cfg)
    for i,part in enumerate(parts):
        assert read(part/'protocol.json') == cfg
        assert read(part/'shard-verification.json')['passed']
        assert read(part/'shard-verification.json')['shard_index'] == i
    rows = sum([read(p/'collection.json')['sources'] for p in parts],[])
    assert [r['source'] for r in rows] == cfg['source_ids']
    combined.mkdir(); (combined/'sources').mkdir()
    for name in ('protocol.json','input-manifest.json','inputs'):
        relative_link(root/'shared'/name,combined/name)
    for name in ('engineering','receipts'):
        relative_link(parts[0]/name,combined/name)
    for i,part in enumerate(parts):
        for source in cfg['execution_plan']['shards'][i]:
            relative_link(part/'sources'/str(source),combined/'sources'/str(source))
    gates = [read(p/'throughput.json') for p in parts]
    starts = [read(p/'collection-start.json') for p in parts]
    write(combined/'throughput.json',dict(passed=all(g['passed'] for g in gates),
          scientific_collection_started=False, scope='summary of two original pre-collection shard gates',
          projected_seconds=sum(g['projected_seconds'] for g in gates),
          original_shard_gate_hashes=[sha(p/'throughput.json') for p in parts]))
    write(combined/'collection-start.json',dict(started_unix=min(s['started_unix'] for s in starts),
          record_kind='assembled view of earlier per-shard pre-action receipts; not a new choice lock',
          protocol_sha256=sha(combined/'protocol.json'),input_manifest_sha256=sha(combined/'input-manifest.json'),
          engineering_sha256=sha(combined/'engineering/verification.json'),throughput_sha256=sha(combined/'throughput.json'),
          original_shard_start_hashes=[sha(p/'collection-start.json') for p in parts]))
    write(combined/'collection.json',dict(sources=rows,protocol_sha256=sha(combined/'protocol.json'),
          independent_audit_pending=True,original_shard_collection_hashes=[sha(p/'collection.json') for p in parts]))
    return combined
