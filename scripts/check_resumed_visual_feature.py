"""Replay the first newly computed source using the original frozen predictor API.

Verification only: no outcome reads, model fitting, or action choice changes.
Run with the original fit-source-2726ee8 src/scripts on PYTHONPATH.
"""
import argparse
import inspect
import json
from pathlib import Path
import time
import numpy as np
import torch
from dml_pilot.paper_baselines.visual_world_model import build_predictor,sha256
from dml_pilot.paper_baselines.visual_features import decision_prefix,readout_features,past_risk_features


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise ValueError('Preserve previous verification')
    amendment=json.loads((a.run/'execution-amendment.json').read_text());source=amendment['remaining_feature_sources'][0]
    assert amendment['no_test_outcomes_seen'] and source==65068
    fit=a.run/'fit';directory=a.run/'data/sources'/str(source)
    manifest=json.loads((fit/'features/manifest.json').read_text());row=next(r for r in manifest['sources'] if r['source']==source)
    for name in ('prefix','bank'):
        assert sha256(directory/(name+'.npz'))==row[name+'_sha256']
    assert sha256(fit/'features'/f'{source}.npz')==row['sha256']
    encoded=json.loads((fit/'encoded/manifest.json').read_text());record=next(r for r in encoded['sources'] if r['source']==source)
    assert sha256(fit/'encoded'/f'{source}.npz')==record['cache_sha256']
    model_path=fit/'predictor/predictor.pt';identity=sha256(model_path);assert identity==manifest['predictor_sha256']
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    if not torch.backends.mps.is_available():raise RuntimeError('MPS required for exact layout replay')
    model=build_predictor(a.source).to('mps');model.load_state_dict(torch.load(model_path,map_location='cpu',weights_only=True)['model']);model.eval()
    cache=np.load(fit/'encoded'/f'{source}.npz',allow_pickle=False);prefix=np.load(directory/'prefix.npz',allow_pickle=False);bank=np.load(directory/'bank.npz',allow_pickle=False)
    z,controls=decision_prefix(cache['encoded'],cache['steps'],prefix['commands']);observed=torch.from_numpy(z).to('mps');executed=torch.from_numpy(controls).to('mps');past=past_risk_features(model,observed,executed)
    stored=np.load(fit/'features'/f'{source}.npz',allow_pickle=False);np.testing.assert_array_equal(stored['slots'],np.arange(32))
    for slot in reversed(range(32)):
        f=readout_features(model,observed,executed,torch.from_numpy(bank['commands'][0,slot:slot+1]).to('mps'),past=past)
        np.testing.assert_array_equal(f['predicted'][0].cpu().numpy(),stored['predicted'][slot])
        np.testing.assert_array_equal(f['observed'].cpu().numpy(),stored['observed'])
        np.testing.assert_array_equal(f['remaining'][0].cpu().numpy(),stored['remaining'])
    implementation=Path(inspect.unwrap(readout_features).__code__.co_filename)
    result={'passed':True,'source':source,'selection':'first remaining source in pre-outcome execution amendment','all_32_candidates_reverse_replay_exact':True,'predictor_sha256':identity,'features_sha256':row['sha256'],'reference_feature_implementation':str(implementation.resolve()),'reference_implementation_sha256':sha256(implementation),'no_outcomes_read':True,'no_action_choices_changed':True,'created_unix':time.time()}
    a.output.mkdir(parents=True,exist_ok=False);(a.output/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
