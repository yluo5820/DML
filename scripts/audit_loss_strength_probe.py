#!/usr/bin/env python3
"""Independent NumPy metrics using the original detector implementation."""
import json,hashlib
from pathlib import Path
import numpy as np
import torch
from presentation_detector import Detector
root=Path(__file__).resolve().parents[1];run=root/'runs/loss-strength-2026-10-30-local';folder=run/'fit';inp=root/'runs/loss-strength-2026-10-30-inputs';target=root/'reports/loss-strength-2026-10-30'
torch.set_num_threads(1)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
manifest=json.loads((inp/'manifest.json').read_text());result=json.loads((folder/'results.json').read_text());launch=json.loads((target/'launch.json').read_text())
assert launch['source_sha256']==sha(run/'source/loss_strength_probe.py')==result['identity']['script_sha256']
assert launch['input_manifest_sha256']==sha(inp/'manifest.json')==result['identity']['manifest_sha256']
for p,d in manifest['files'].items():assert sha(inp/p)==d
with np.load(inp/'development.npz') as v:
 assert not any('test' in k for k in v.files)
 x=torch.from_numpy(v['selection_x'].copy());y=v['selection_y'].copy();assert v['selection_seeds'].tolist()==list(range(28200,28232));assert v['train_seeds'].tolist()==list(range(28000,28128))
rows={};old={};ens={}
for arm in ['bce','weight1','weight32','difference_only']:
 predictions=[]
 for seed in [11,22,33]:
  k=f'{arm}-{seed}';r=json.loads((folder/f'{k}.json').read_text());assert r['identity']==result['identity'];assert r['checkpoint_sha256']==sha(folder/f'{k}.pt')
  c=torch.load(folder/f'{k}.pt',map_location='cpu',weights_only=False);m=Detector('action_gru',c['hidden'],*c['norm']);m.load_state_dict(c['state']);m.eval()
  with torch.inference_mode():l=-m(x.reshape(-1,6,127))[0][:,-1].reshape(32,5).numpy()
  predictions.append(l);assert r['best_epoch']==min(r['history'],key=lambda h:h['selection']['difference_mse'])['epoch']
  p=1/(1+np.exp(-l.astype(np.float64)));q=y.mean(-1);mse=float(np.mean(((p[:,1:]-p[:,:1])-(q[:,1:]-q[:,:1]))**2))
  selected=next(h for h in r['history'] if h['epoch']==r['best_epoch']);assert np.isclose(mse,selected['selection']['difference_mse'],atol=2e-7,rtol=0)
  parent=torch.load(inp/f'parent-{seed}.pt',map_location='cpu',weights_only=False)
  for name in ['mean','scale','delta_scale']:assert torch.equal(c['state'][name],parent['state'][name])
  rows[k]={'selected_epoch':r['best_epoch'],'checkpoint_sha256':sha(folder/f'{k}.pt'),'independent_selection_delta_mse':mse}
  if arm in ['bce','weight1']:
   original='B' if arm=='bce' else 'P';oldroot=root/'runs/paired-supervision-2026-10-29-cluster/models';prev=torch.load(oldroot/f'{original}-{seed}.pt',map_location='cpu',weights_only=False);meta=json.loads((oldroot/f'{original}-{seed}.json').read_text())
   error=max(float((c['state'][k]-prev['state'][k]).abs().max()) for k in c['state']);assert error<1e-4 and meta['best_epoch']==r['best_epoch'];old[k]={'same_selected_epoch':True,'max_parameter_difference':error}
 l=np.stack(predictions).mean(0);p=1/(1+np.exp(-l.astype(np.float64)));q=y.mean(-1);mse=float(np.mean(((p[:,1:]-p[:,:1])-(q[:,1:]-q[:,:1]))**2));choice=l.argmax(1);counts=np.bincount(choice,minlength=5).tolist();reported=result['variants'][arm]['ensemble_selection'];assert counts==reported['choices'];assert abs(mse-reported['difference_mse'])<2e-7
 ens[arm]={'selection_difference_mse':mse,'choices':counts,'success_descriptive':float(q[np.arange(32),choice].mean())}
for seed in [11,22,33]:
 schedules=[json.loads((folder/f'{a}-{seed}.json').read_text())['batch_orders'] for a in ens];n=min(map(len,schedules));assert all(s[:n]==schedules[0][:n] for s in schedules)
audit={'passed':True,'test_data_loaded':False,'sources':{'train':128,'selection':32},'identity':result['identity'],'all_12_fits':rows,'original_control_reproduction':old,'ensembles':ens,'primary_development_difference':ens['weight32']['selection_difference_mse']-ens['weight1']['selection_difference_mse']}
(target/'independent-verification.json').write_text(json.dumps(audit,indent=2)+'\n');print(json.dumps({'passed':True,'primary_development_difference':audit['primary_development_difference'],'max_control_parameter_error':max(v['max_parameter_difference'] for v in old.values())}))
