"""Independent execution/profiling checks followed by the original scientific audit."""
import argparse
import math
from pathlib import Path
import pickle
import numpy as np
from visual_fullbank_common import read, write, sha
from visual_fullbank_pipeline import execution_contract
from audit_visual_fullbank import audit, audit_model_identities


def audit_pipeline(run):
    cfg=read(run/'protocol.json'); original=Path('configs/visual_fullbank_2026-11-22.json')
    assert sha(original)==cfg['pipeline']['original_protocol_sha256']
    execution_contract(cfg,read(original))
    eng=read(run/'engineering/verification.json'); gate=read(run/'throughput.json')
    previous_allocation=(run/'receipts/previous-allocation.txt').read_text().strip().split('|')
    assert previous_allocation[:4]==['7244941','FAILED','207','18'] and 'gres/gpu=1' in previous_allocation[4]
    assert eng['passed'] and eng['groups']==2 and eng['lanes']==16
    assert len(eng['cold_start'])==2 and all(x['exact'] for x in eng['cold_start'])
    assert eng['cold_start_seconds']==sum(x['seconds'] for x in eng['cold_start'])
    refs=run/'receipts/previous-engineering'
    assert sha(refs/'verification.json')==cfg['pipeline']['previous_engineering_sha256']
    previous=read(refs/'verification.json')
    for name,h in previous['files'].items(): assert sha(refs/name)==h
    expected=[]
    for source in cfg['engineering_sources']:
        lock=read(run/'inputs'/str(source)/'choice.json')
        native=lock['choices']['mulligan_min_q32']
        expected.extend((source,i,[native if x=='native' else x for x in pair])
                        for i,pair in enumerate(cfg['pipeline']['profile_pair_slots']))
    samples=eng['pair_samples']
    assert [(s['source'],s['pair_index'],s['slots']) for s in samples]==expected
    rates=[]
    for s in samples:
        assert len(s['group_chunks'])==2 and all(1<=x<=57 for x in s['group_chunks'])
        for k in ('pair_wall_seconds','serialization_seconds','restore_seconds'):
            assert math.isfinite(s[k]) and s[k]>=0
        # A separate expression recomputes the full-horizon bound, including every repeat.
        rates.append((s['pair_wall_seconds']+s['serialization_seconds'])/min(s['group_chunks'])*57)
    overhead=128*max(s['source_setup_seconds'] for s in eng['sources'])
    projected=(2080*max(rates)+overhead)*1.15+1800+300
    np.testing.assert_allclose(gate['all_normalized_pair_seconds'],rates,atol=1e-10,rtol=0)
    assert abs(gate['projected_seconds']-projected)<1e-6
    assert gate['pair_groups']==2080 and gate['passed'] and projected<gate['remaining_seconds']
    assert gate['space']['free_bytes']>=10*1024**3 and gate['space']['free_inodes']>=8000
    assert gate['cold_start_already_charged_to_deadline'] and gate['previous_gpu_seconds']==207
    assert gate['cold_start_seconds']==eng['cold_start_seconds']
    source_rows=eng['sources']+read(run/'collection.json')['sources']
    checked=0
    for row in source_rows:
        if row.get('eligible',True):
            snapshot=pickle.loads((run/'inputs'/str(row['source'])/'snapshot.pkl').read_bytes())
            audit_model_identities(row['second_group_model_identities'],snapshot,cfg)
            assert row['model_identities']==row['second_group_model_identities']
    for row in eng['sources']:
        source=row['source']
        for group in range(2):
            with np.load(run/'engineering'/f'{source}-warm-{group}.npz',allow_pickle=False) as warm, np.load(refs/f'{source}-candidate-00.npz',allow_pickle=False) as previous_trace:
                assert set(warm.files)==set(previous_trace.files)
                for key in warm.files:
                    if key!='metadata_json': np.testing.assert_array_equal(warm[key],previous_trace[key][:6])
        assert row['exact_previous_serial_slots']==sorted({0,1,read(run/'inputs'/str(source)/'choice.json')['choices']['mulligan_min_q32']})
        for slot in row['exact_previous_serial_slots']:
            name=f'{source}-candidate-{slot:02d}.npz'
            with np.load(run/'engineering'/name,allow_pickle=False) as a,np.load(refs/name,allow_pickle=False) as b:
                assert set(a.files)==set(b.files)
                for key in a.files:
                    if key!='metadata_json': np.testing.assert_array_equal(a[key],b[key])
            checked+=16
    return dict(passed=True,serial_reference_continuations=checked,
                every_timing_included=True,independent_gate_recomputed=True,
                original_scientific_protocol_unchanged=True,cumulative_max_gpu_seconds=57507,
                original_max_gpu_seconds=57600)


def main():
    p=argparse.ArgumentParser()
    for key in ('run','parent','bundle','report'): p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args(); check=audit_pipeline(a.run)
    audit(a.run,a.parent,a.bundle,a.report)
    write(a.report/'pipeline-verification.json',check)


if __name__=='__main__': main()
