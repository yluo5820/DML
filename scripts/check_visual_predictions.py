"""Exact trained-predictor replay/order gate before held-out execution."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from dml_pilot.paper_baselines.visual_world_model import build_predictor,sha256
from dml_pilot.paper_baselines.visual_features import decision_prefix,readout_features,past_risk_features
from mulligan_runtime import atomic_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--fit',type=Path,required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--device',choices=['mps','cpu','cuda'],required=True)
    a=p.parse_args();cfg=json.loads(a.config.read_text());dest=a.fit/'features/causal_verification.json'
    if dest.exists():raise ValueError('Preserve existing predictor verification')
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    path=a.fit/'predictor/predictor.pt';identity=sha256(path);receipt=json.loads((a.fit/'predictor/complete.json').read_text());assert identity==receipt['model_sha256']
    model=build_predictor(a.source).to(a.device);model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model'],strict=True);model.eval();rows=[]
    for source in cfg['order_checks']:
        directory=a.data/'sources'/str(source);summary=json.loads((directory/'complete.json').read_text())
        if not summary['eligible']:
            assert summary['early_success'];rows.append({'source':source,'early_success':True,'no_candidate_prediction':True});continue
        cache=np.load(a.fit/'encoded'/f'{source}.npz',allow_pickle=False);prefix=np.load(directory/'prefix.npz',allow_pickle=False);bank=np.load(directory/'bank.npz',allow_pickle=False)
        z,controls=decision_prefix(cache['encoded'],cache['steps'],prefix['commands']);observed=torch.from_numpy(z).to(a.device);executed=torch.from_numpy(controls).to(a.device);past=past_risk_features(model,observed,executed)
        stored=np.load(a.fit/'features'/f'{source}.npz',allow_pickle=False);assert stored['slots'].tolist()==list(range(32))
        for slot in reversed(range(32)):
            commands=torch.from_numpy(bank['commands'][0,slot:slot+1]).to(a.device)
            f=readout_features(model,observed,executed,commands,past=past)
            np.testing.assert_array_equal(f['predicted'][0].cpu().numpy(),stored['predicted'][slot])
            np.testing.assert_array_equal(f['observed'].cpu().numpy(),stored['observed'])
        # Change later observed tokens and controls; earlier teacher predictions
        # must be exact, with the fresh trained weights as well as at engineering.
        context=observed[-8:][None];actions=torch.cat([executed[-7:],torch.zeros(1,7,device=a.device)],0)[None]
        with torch.no_grad():
            original=model(context,actions);changed_context=context.clone();changed_actions=actions.clone();changed_context[:,4:]+=3;changed_actions[:,4:]+=1
            changed=model(changed_context,changed_actions)
        torch.testing.assert_close(original[:,:4],changed[:,:4],rtol=0,atol=0)
        rows.append({'source':source,'early_success':False,'all_32_candidates_reverse_order_exact':True,'trained_predictor_temporal_causality_exact':True,'features_sha256':sha256(a.fit/'features'/f'{source}.npz')})
    atomic_json(dest,{'passed':True,'sources':rows,'predictor_sha256':identity,'protocol_sha256':sha256(a.config),'created_unix':time.time(),'test_outcomes_seen':False,'device':a.device})
    print(dest)
if __name__=='__main__':main()
