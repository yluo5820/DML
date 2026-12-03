"""Read-only artifact and timing audit of the stopped engineering attempt; not a result audit."""
import gzip
import json
import pickle
import subprocess
from pathlib import Path
import numpy as np
from visual_fullbank_common import read, write, sha, digest, validate_parent
from visual_fullbank_pipeline import execution_contract
from audit_visual_fullbank import audit_model_identities, FIELDS
from audit_mulligan_pilot import archive_entries

run=Path('runs/visual-fullbank-2026-11-26-attempt2-failed')
parent=Path('runs/visual-baselines-fresh-2026-11-21-cluster')
bundle=Path('runs/visual-baselines-fresh-2026-11-21-inputs')
report=Path('reports/visual-fullbank-2026-11-26/attempt2-failure')
cfg=read(run/'protocol.json'); eng=read(run/'engineering/verification.json'); gate=read(run/'throughput.json')
assert sha(run/'protocol.json')=='9c5024f080e035140ae0adef5213745c2b0410e9183e0895a4e3cd956c27f613'
assert cfg==read('configs/visual_fullbank_2026-11-26.json')
execution_contract(cfg,read('configs/visual_fullbank_2026-11-22.json'))
validate_parent(cfg,parent,bundle)
assert eng['passed'] and eng['groups']==2 and eng['lanes']==16 and eng['inference_batches']==[4,12]
assert not gate['passed'] and gate['storage_passed'] and not gate['scientific_collection_started']
assert not (run/'collection-start.json').exists() and not (run/'sources').exists() and not (run/'collection.json').exists()
assert read(run/'workflow_status.json')['state']=='failed' and read(run/'supervisor_status.json')['exit_code']==1
assert read(run/'failure-status.json')['error']=='Full-cohort pipeline time/storage gate failed; no scientific collection'
revision=(run/'receipts/dml-revision.txt').read_text().strip()
assert revision=='bab9f974dabdf1b651576cb5a58f5ff5ab30669c'
assert archive_entries(gzip.decompress((run/'receipts/dml-source.tar.gz').read_bytes()))==archive_entries(subprocess.check_output(['git','archive',revision,'src','scripts','cluster','configs','tests']))
assert archive_entries(gzip.decompress((run/'receipts/reference-source.tar.gz').read_bytes()))==archive_entries(gzip.decompress((parent/'receipts/mulligan-source.tar.gz').read_bytes()))
manifest=read(run/'input-manifest.json')
assert [r['source'] for r in manifest['sources']]==cfg['source_ids']+cfg['engineering_sources']
for record in manifest['sources']:
    source=record['source']; phase=record['phase']
    for name,h in record['files'].items():
        target=run/'inputs'/str(source)/name
        assert sha(target)==h
        original=parent/phase/('fit/choices' if name=='choice.json' else 'data/sources')
        original=original/f'{source}.json' if name=='choice.json' else original/str(source)/name
        assert sha(original)==h
assert len(manifest['sources'])==130
refs=run/'receipts/previous-engineering'
assert sha(refs/'verification.json')==cfg['pipeline']['previous_engineering_sha256']
previous=read(refs/'verification.json')
for name,h in previous['files'].items(): assert sha(refs/name)==h
assert set(eng['files'])=={p.name for p in (run/'engineering').glob('*.npz')}
for name,h in eng['files'].items(): assert sha(run/'engineering'/name)==h
old_futures=0; serial_futures=0; repeats=0; integration_states=0; warm_prefixes=0
for row in eng['sources']:
    source=row['source']; folder=run/'inputs'/str(source)
    snapshot=pickle.loads((folder/'snapshot.pkl').read_bytes())
    for field in ['model_identities','second_group_model_identities']:
        audit_model_identities(row[field],snapshot,cfg)
    assert row['model_identities']==row['second_group_model_identities'] and max(row['native_parity'].values())==0
    slots=sorted({0,1,read(folder/'choice.json')['choices']['mulligan_min_q32']})
    assert row['exact_previous_serial_slots']==slots
    assert sorted(c['slot'] for c in row['exact_order_checks'])==slots
    assert all(c['exact'] and c['max_integration_error']==0 for c in row['exact_order_checks'])
    prior_dir=parent/'engineering/outcomes/sources'/str(source)
    old_slots=set(read(prior_dir/'complete.json')['representatives'].values()); overlap=0
    for slot in slots:
        name=f'{source}-candidate-{slot:02d}.npz'
        with np.load(run/'engineering'/name,allow_pickle=False) as current,np.load(refs/name,allow_pickle=False) as serial,np.load(run/'engineering'/f'{source}-repeat-{slot:02d}.npz',allow_pickle=False) as again:
            assert set(current.files)==set(serial.files)==set(again.files)
            metadata=json.loads(str(current['metadata_json']))
            assert metadata=={'source':source,'slot':slot,'futures':cfg['futures'],'engineering':True}
            for k in current.files:
                if k!='metadata_json':
                    np.testing.assert_array_equal(current[k],serial[k]);np.testing.assert_array_equal(current[k],again[k])
            for lane in range(16):
                for state,h in zip(current[f'lane{lane}_integration'],current[f'lane{lane}_integration_hashes']):
                    assert bytes.fromhex(digest(state))==h.tobytes();integration_states+=1
            if slot in old_slots:
                old_path=prior_dir/f'candidate-{slot:02d}.npz'
                assert sha(old_path)==read(old_path.with_suffix('.json'))['trace_sha256']
                with np.load(old_path,allow_pickle=False) as old:
                    for lane in range(4):
                        for field in FIELDS+('integration',):np.testing.assert_array_equal(current[f'lane{lane}_{field}'],old[f'lane{lane}_{field}'])
                overlap+=4
        serial_futures+=16;repeats+=1
    assert overlap==row['exact_old_future_traces'];old_futures+=overlap
    for group in range(2):
        with np.load(run/'engineering'/f'{source}-warm-{group}.npz',allow_pickle=False) as warm,np.load(refs/f'{source}-candidate-00.npz',allow_pickle=False) as old:
            assert set(warm.files)==set(old.files)
            for k in warm.files:
                if k!='metadata_json':np.testing.assert_array_equal(warm[k],old[k][:6])
        warm_prefixes+=16
rates=[];expected=[]
for source in cfg['engineering_sources']:
    native=read(run/'inputs'/str(source)/'choice.json')['choices']['mulligan_min_q32']
    expected.extend((source,index,[native if x=='native' else x for x in pair]) for index,pair in enumerate(cfg['pipeline']['profile_pair_slots']))
assert [(s['source'],s['pair_index'],s['slots']) for s in eng['pair_samples']]==expected
for sample in eng['pair_samples']:
    assert len(sample['group_chunks'])==2 and min(sample['group_chunks'])>0
    rates.append((sample['pair_wall_seconds']+sample['serialization_seconds'])*57/min(sample['group_chunks']))
np.testing.assert_array_equal(rates,gate['all_normalized_pair_seconds'])
setup=128*max(s['source_setup_seconds'] for s in eng['sources'])
projection=(max(rates)*2080+setup)*1.15+2100
assert projection==gate['projected_seconds'] and setup==gate['source_setup_total_seconds']
assert projection>gate['remaining_seconds']
assert gate['space']['free_bytes']>=10*1024**3 and gate['space']['free_inodes']>=8000
assert gate['cold_start_seconds']==eng['cold_start_seconds']==sum(c['seconds'] for c in eng['cold_start'])
assert gate['previous_gpu_seconds']==207 and (run/'receipts/previous-allocation.txt').read_text().strip().split('|')[:4]==['7244941','FAILED','207','18']
status=read('runs/visual-fullbank-2026-11-26-monitor/status-2026-11-27-0023.json')
assert '7353925|FAILED|2026-11-26T23:55:28|2026-11-26T23:59:00|212|1:0' in status['accounting']['stdout']
record=dict(artifact_and_engineering_checks_passed=True,full_scientific_experiment_completed=False,
 fixed_revision=revision,allocated_scientific_sources=128,scientific_sources_run=0,staged_source_sets=130,
 input_files=sum(len(x['files']) for x in manifest['sources']),serial_reference_continuations=serial_futures,
 exact_reverse_candidate_pairs=repeats,old_four_future_overlap_traces=old_futures,warmup_prefixes=warm_prefixes,
 integration_states_checked=integration_states,frozen_code_archives_verified=True,all_parent_bundle_hashes_verified=True,
 gate_independently_recomputed=True,projection_seconds=projection,remaining_seconds=gate['remaining_seconds'],
 shortfall_seconds=projection-gate['remaining_seconds'],projected_hours=projection/3600,
 remaining_hours=gate['remaining_seconds']/3600,storage_passed=True,
 gpu_seconds_this_attempt=212,gpu_seconds_previous_attempt=207,cumulative_gpu_seconds=419,
 remaining_original_gpu_seconds=57600-419,automatic_retry_launched=False)
write(report/'independent-failure-audit.json',record)
print(json.dumps(record,indent=2))
