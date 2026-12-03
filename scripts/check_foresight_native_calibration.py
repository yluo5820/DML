"""Real-input check of the paper's band equations, separate from pilot ranking.

Uses only existing calibration sources and causal past predicted features.
No model refit, alpha search, test labels, or alternative action selections.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from dml_pilot.paper_baselines.foresight import CausalFailureTransformer,functional_band,paper_band_alarms
from dml_pilot.paper_baselines.visual_world_model import sha256
from dml_pilot.paper_baselines.numpy_visual_heads import export_state,causal_head


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--fit',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    cfg=json.loads(a.config.read_text());rows=json.loads((a.data/'collection.json').read_text())['sources'];model_path=a.fit/'heads/foresight.pt';receipt=json.loads((a.fit/'heads/foresight-complete.json').read_text())
    assert sha256(model_path)==receipt['model_sha256'];torch.set_num_threads(1);model=CausalFailureTransformer(activation='gelu');model.load_state_dict(torch.load(model_path,map_location='cpu',weights_only=True)['model']);model.eval();state=export_state(model.state_dict())
    records=[];curves=[];labels=[];maximum=0.;features=json.loads((a.fit/'features/manifest.json').read_text())
    for source in cfg['sources']['calibration']:
        row=next(r for r in rows if r['source']==source)
        if not row['eligible']:
            assert row['early_success'];continue
        path=a.fit/'features'/f'{source}.npz';assert sha256(path)==next(r['sha256'] for r in features['sources'] if r['source']==source)
        data=np.load(path,allow_pickle=False);past=data['predicted'][:1,:20]
        with torch.no_grad():logits=model(torch.from_numpy(past)).numpy()
        independent=causal_head(state,past);np.testing.assert_allclose(logits,independent,atol=5e-5,rtol=2e-5);maximum=max(maximum,float(np.max(np.abs(logits-independent))))
        probability=np.exp(-np.logaddexp(0.,-logits.astype(np.float64)))[0]
        curves.append(probability);labels.append(row['success']);records.append({'source':source,'success':row['success'],'features_sha256':sha256(path)})
    curves=np.array(curves);success=np.array(labels,bool);positive=curves[success]
    if len(positive)<2:raise ValueError('Insufficient real successful calibration episodes; do not fabricate')
    scale=np.maximum(positive.std(0,ddof=1),cfg['calibration']['scale_floor']);band=functional_band(positive,scale,alpha=cfg['calibration']['alpha'],quantile_method='linear')
    # Independent literal reconstruction, without calling the band's helper.
    mean=np.sum(positive,axis=0)/len(positive);residual=np.max((positive-mean)/scale,axis=1);order=np.sort(residual);rank=(len(order)-1)*(1-cfg['calibration']['alpha']);lower=int(np.floor(rank));upper=int(np.ceil(rank));q=order[lower]+(rank-lower)*(order[upper]-order[lower]);threshold=mean+q*scale
    np.testing.assert_allclose(band['threshold'],threshold,rtol=1e-13,atol=1e-13)
    alarms=paper_band_alarms(curves,band['threshold'])
    for i,curve in enumerate(curves):
        indices=np.flatnonzero(curve>=band['threshold']);expected=int(indices[0]) if len(indices) else -1
        assert alarms['first_crossing_index'][i]==expected
        np.testing.assert_array_equal(alarms['latched'][i],np.array([expected>=0 and j>=expected for j in range(curves.shape[1])]))
    a.output.mkdir(exist_ok=False,parents=True)
    np.savez_compressed(a.output/'scores-and-band.npz',sources=[r['source'] for r in records],success=success,scores=curves,threshold=band['threshold'],first_crossing_index=alarms['first_crossing_index'])
    result={'passed':True,'model_sha256':sha256(model_path),'protocol_sha256':sha256(a.config),'sources':records,'queries':20,'query_grid':'causal one-command predictions 41..60; no imagined candidate-future queries','alpha':cfg['calibration']['alpha'],'mean_source':'successful calibration sources','scale':'sample std, ddof1, floor .02 (declared reconstruction choice)','quantile_method':'linear empirical quantile (declared reconstruction choice)','alarm_boundary':'>=; first crossing latches','independent_numpy_head_max_abs_error':maximum,'no_test_data_used':True,'no_ranking_or_pilot_protocol_change':True,'interpretation':'real-input software verification of native band equations; not a paper-scale monitoring result or empirical coverage guarantee','scores_sha256':sha256(a.output/'scores-and-band.npz')}
    (a.output/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
