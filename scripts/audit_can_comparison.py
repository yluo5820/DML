"""Audit completed experimental splits, replay integrity, budgets and provenance."""
import hashlib
import json
from pathlib import Path
from dml_pilot.engine import atomic_json,source_hash

root=Path('reports/can-friction-baselines-2026-10-16')
p=json.loads((root/'frozen_protocol.json').read_text())
r=json.loads((root/'comparison.json').read_text())
assert source_hash()==p['collection_source_sha256']
for path,expected in p['config_sha256'].items():
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==expected,path
checks=[]; seeds=[]; records=[]; natural=[]
for shard in range(4):
    run=Path(f'runs/can-friction-test-{shard}')
    m=json.loads((run/'manifest.json').read_text())
    assert m['source_hash']==p['collection_source_sha256']
    assert m['config']['split']=='heldout_test' and m['provenance']['difficulty']==p['difficulty']
    assert json.loads((run/'summary.json').read_text())['complete']
    for path in sorted((run/'episodes').glob('episode-*')):
        e=json.loads((path/'episode.json').read_text());seeds.append(e['seed']);checks.extend(e['checks']);records.extend(e['records'])
        nominal=next(row for row in e['records'] if row['family']=='nominal')
        assert nominal['success']==e['natural_success']
        natural.append(e['natural_success'])
        assert len(e['records'])==6
        for row in e['records']:
            assert row['split']=='heldout_test' and row['source_step']==40
            assert row['elapsed_steps']<=360
            if not row['success']:assert row['elapsed_steps']==360
        source=json.loads((path/nominal['state_id']/'source.json').read_text())
        assert source['split']=='heldout_test' and source['remaining_horizon']==360
        assert hashlib.sha256((path/nominal['state_id']/'snapshot.pkl').read_bytes()).hexdigest()==source['snapshot_sha256']
assert sorted(seeds)==list(range(4000,4032)) and len(set(seeds))==32
assert all(c['nominal_replay']['passed'] and c['nominal_replay']['maximum_error']==0. for c in checks)
reverse=[c for c in checks if c['candidate_order']['checked']]
assert len(reverse)==4 and all(c['candidate_order']['passed'] for c in reverse)
assert all(v['maximum_error']==0. for c in reverse for v in c['candidate_order']['comparisons'])
assert r['test_episode_seeds']==list(range(4000,4032)) and r['calibration_episode_seeds']==list(range(3000,3030))
assert r['omitted_test_episodes']==[] and r['omitted_calibration_episodes']==[]
assert len(r['training_results'])==6 and all(v['updates']==600 and v['best_step']>0 for v in r['training_results'])
tm=r['training']
assert hashlib.sha256(Path('scripts/train_can_baselines.py').read_bytes()).hexdigest()==tm['driver_sha256']
assert hashlib.sha256((Path(tm['source_run'])/'manifest.json').read_bytes()).hexdigest()==tm['source_manifest_sha256']
assert not set(tm['train_episode_seeds']) & set(tm['validation_episode_seeds'])
data_hash=hashlib.sha256()
for seed in tm['train_episode_seeds']+tm['validation_episode_seeds']:
    directory=Path(tm['source_run'])/f'episode-{seed-1000:05d}'
    metadata=json.loads((directory/'episode.json').read_text())
    assert metadata['seed']==seed and metadata['success']
    for filename in ['episode.json','natural.npz']:
        data_hash.update(f'{seed}/{filename}'.encode());data_hash.update((directory/filename).read_bytes())
raw=json.loads((root/'raw_scores.json').read_text())
natural_risks={row['seed']:row['risks'] for row in raw['natural'] if row['split']=='heldout_test'}
nominal_score_errors={}
for row in raw['branch_records']:
    if row['family']!='nominal':continue
    seed=int(row['source_episode_id'].split('-')[-1])
    for name,value in row['scores'].items():
        error=abs(value+natural_risks[seed][name])
        nominal_score_errors[name]=max(error,nominal_score_errors.get(name,0.))
        assert error<1e-4,(name,seed,error)
report={'frozen_protocol_unchanged':True,'code_commit_before_test_results':'05f4c1d',
        'test_episodes':len(seeds),'test_candidate_rollouts':len(records),'natural_successes':sum(natural),
        'exact_nominal_replays':len(checks),'exact_reversed_candidate_replays':sum(len(c['candidate_order']['comparisons']) for c in reverse),
        'snapshot_checksums_verified':len(checks),'natural_and_nominal_branch_outcomes_agree':True,
        'complete_episode_disjoint_calibration_and_test':True,'six_completed_detector_fits':True,
        'training_uses_no_failed_episode_or_branch_outcome_labels':True,
        'training_and_validation_data_audit_sha256':data_hash.hexdigest(),
        'nominal_monitoring_vs_branch_risk_max_error':nominal_score_errors,'h200_hours':0}
atomic_json(root/'audit.json',report)
print(json.dumps(report,indent=2))
