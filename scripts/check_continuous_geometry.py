"""Outcome-blind development inspection; writes no new model weights."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from continuous_geometry import FrozenScore, METHODS, MANIFEST, choices, sweep, without_timing, verify_bundle
from run_mechanism_pilot import sha, atomic_json
from dml_pilot.mechanism_actions import audit_correction


def main(output, report):
    torch.set_num_threads(1)
    bundle = Path('runs/geometry-fresh-2026-11-01-inputs')
    verify_bundle(bundle, MANIFEST)
    with np.load(bundle/'development-gold.npz', allow_pickle=False) as f:
        seeds=f['seeds'].copy(); gold=f['object_centered'].copy(); inputs=f['x'].copy()
    assert seeds.tolist() == list(range(28200,28232))
    output.mkdir(parents=True, exist_ok=False); report.mkdir(parents=True, exist_ok=True)
    started=time.time(); records=[]; hashes={}; maximum_error=0.
    for i, seed in enumerate(seeds):
        folder=Path('runs/paired-supervision-2026-10-29-cluster/selection')/f'episode-{seed}'
        source=json.loads((folder/'source.json').read_text()); path=folder/'source_inputs.npz'
        assert sha(path)==source['files']['source_inputs.npz']
        hashes[str(path)]=sha(path)
        with np.load(path, allow_pickle=False) as f: x=f['x'].copy(); full=f['full'].copy()
        np.testing.assert_array_equal(x,inputs[i,0])
        score=FrozenScore(bundle,x,full); selected=choices(score,int(seed))
        new=np.asarray([r['member_success_logits'] for r in selected['grid5']['queries']]).T
        np.testing.assert_allclose(new,gold[:,i],atol=2e-5,rtol=2e-5)
        assert int(new.mean(0).argmax())==int(gold[:,i].mean(0).argmax())
        maximum_error=max(maximum_error,float(np.max(np.abs(new-gold[:,i]))))
        # Repeat with a new scorer and reversed query order, using no cache from the first pass.
        repeat=FrozenScore(bundle,x,full)
        for method in reversed(METHODS):
            for row in reversed(selected[method]['queries']):
                assert repeat.query(row['z'])=={k:v for k,v in row.items() if k!='slot'}
        dense=sweep(score)
        for row in dense['points']:
            audit_correction(full,score.candidate(row['z']),[row['z'],0,0],[.01]*3)
        np.testing.assert_array_equal(score.candidate(0.).view(np.uint32),full.view(np.uint32))
        records.append({'seed':int(seed),'search':selected,'sweep':dense})
    raw=output/'score-inspection.json';atomic_json(raw,{'outcomes_loaded':False,'sources':records})
    summary={'passed':True,'outcomes_loaded':False,'sources':seeds.tolist(),'models_manifest_sha256':MANIFEST,
             'input_sha256':hashes,'maximum_old_five_logit_error':maximum_error,
             'raw_path':str(raw),'raw_sha256':sha(raw),'elapsed_seconds':time.time()-started,
             'script_sha256':sha(__file__),'search_module_sha256':sha(Path(__file__).with_name('continuous_geometry.py')),
             'methods':{}}
    for method in METHODS:
        rows=[r['search'][method]['choice'] for r in records]
        gains=[a['score']-r['search']['grid5']['choice']['score'] for a,r in zip(rows,records)]
        gaps=[r['sweep']['best']['score']-a['score'] for a,r in zip(rows,records)]
        summary['methods'][method]={'changed_encoded_choices_vs_grid5':sum(a['action_sha256']!=r['search']['grid5']['choice']['action_sha256'] for a,r in zip(rows,records)),
            'strict_score_improvements_vs_grid5':sum(g>0 for g in gains),'mean_score_gain_vs_grid5':float(np.mean(gains)),
            'mean_dense_minus_selected_score':float(np.mean(gaps)),'max_dense_minus_selected_score':float(max(gaps)),
            'boundary_choices':sum(abs(a['z'])==1 for a in rows),
            'off_original_amplitude_choices':sum(a['z'] not in (0.,-1.,-.5,.5,1.) for a in rows),
            'total_score_slots':sum(r['search'][method]['score_slots'] for r in records),
            'total_unique_head_evaluations':sum(r['search'][method]['unique_head_evaluations'] for r in records),
            'total_search_seconds':sum(r['search'][method]['seconds'] for r in records)}
    summary['collection_gate_passed']=summary['methods']['cem37']['changed_encoded_choices_vs_grid5']>0
    atomic_json(report/'stage-a.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k in ['passed','collection_gate_passed','maximum_old_five_logit_error','methods','elapsed_seconds']}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--report',type=Path,required=True)
    a=p.parse_args();main(a.output,a.report)
