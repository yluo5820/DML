#!/usr/bin/env python3
"""Independent feature reconstruction and NumPy head/metric evaluation."""
import hashlib,json,subprocess
from pathlib import Path
import numpy as np
import torch
from presentation_detector import Detector

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'runs/action-representation-2026-10-30'
OUT=RUN/'fit'; REPORT=ROOT/'reports/action-representation-2026-10-30'
INP=ROOT/'runs/loss-strength-2026-10-30-inputs'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def state_hash(s):
 h=hashlib.sha256()
 for k,t in sorted(s.items()):h.update(k.encode());h.update(t.detach().cpu().numpy().tobytes())
 return h.hexdigest()
def forward(state,x):
 z=x.astype(np.float64)
 for layer in [0,2,4]:
  z=z@state[f'net.{layer}.weight'].numpy().astype(np.float64).T+state[f'net.{layer}.bias'].numpy()
  if layer!=4:z=np.maximum(z,0)
 return z[...,0]
def metrics(l,y):
 p=np.exp(-np.logaddexp(0,-l));q=y.mean(-1).astype(np.float64);dp=p[:,1:]-p[:,:1];dq=q[:,1:]-q[:,:1]
 choices=l.argmax(1);agree=[];pairs=ties=0
 for i in range(len(l)):
  terms=[]
  for a in range(5):
   for b in range(a+1,5):
    if q[i,a]==q[i,b]:continue
    pairs+=1;ties+=int(l[i,a]==l[i,b]);terms.append(.5 if l[i,a]==l[i,b] else float(np.sign(l[i,a]-l[i,b])==np.sign(q[i,a]-q[i,b])))
  if terms:agree.append(np.mean(terms))
 return {'difference_mse':float(np.mean((dp-dq)**2)),'effect_rms':float(np.sqrt(np.mean(dp**2))),
         'bce':float(np.mean(np.logaddexp(0,l)-q*l)),'choices':np.bincount(choices,minlength=5).tolist(),
         'selected_success_descriptive':float(q[np.arange(len(q)),choices].mean()),'nominal_success':float(q[:,0].mean()),
         'concordance':float(np.mean(agree)) if agree else None,'concordance_sources':len(agree),'unequal_mean_pairs':pairs,'score_ties':ties}
def compare(expected,observed):
 for k,v in expected.items():
  if isinstance(v,list) or v is None or isinstance(v,int):assert v==observed[k],(k,v,observed[k])
  else:assert abs(v-observed[k])<2e-6,(k,v,observed[k])

def main():
 torch.set_num_threads(1)
 result=read(OUT/'results.json');launch=read(REPORT/'launch.json');config=read(RUN/'source/config.json');manifest=read(INP/'manifest.json')
 for file,digest in launch['source_hashes'].items():assert sha(RUN/'source'/file)==digest
 for name,repository_path in [('action_representation_study.py','scripts/action_representation_study.py'),('loss_strength_probe.py','scripts/loss_strength_probe.py'),('config.json','configs/action_representation_2026-10-30.json'),('PROTOCOL.md','reports/action-representation-2026-10-30/PROTOCOL.md')]:
  assert hashlib.sha256(subprocess.check_output(['git','show',f"{launch['revision']}:{repository_path}"],cwd=ROOT)).hexdigest()==sha(RUN/'source'/name)
 identity=result['identity'];assert identity['config_sha256']==sha(RUN/'source/config.json');assert identity['source_sha256']==sha(RUN/'source/action_representation_study.py');assert identity['context_module_sha256']==sha(RUN/'source/loss_strength_probe.py')
 assert identity['input_manifest_sha256']==launch['input_manifest_sha256']==sha(INP/'manifest.json')
 for name,digest in manifest['files'].items():assert sha(INP/name)==digest
 with np.load(INP/'development.npz',allow_pickle=False) as f:
  assert not any('test' in k for k in f.files)
  assert f['train_seeds'].tolist()==list(range(28000,28128));assert f['selection_seeds'].tolist()==list(range(28200,28232))
  data={k:f[k].copy() for k in ['train_x','train_y','selection_x','selection_y']}
 expected={f'{phase}-{rep}-{seed}' for phase in ['fit16','development'] for rep in ['absolute','relative'] for seed in [11,22,33]}
 assert set(result['members'])==expected and result['complete']
 verification={'passed':True,'test_data_loaded':False,'source_counts':{'train':128,'selection':32,'fit16':16},'members':{},'initialization':{},'ensembles':{},'source_revision':launch['revision']}
 all_l={r:{role:[] for role in ['train','selection']} for r in ['absolute','relative']}
 for seed in [11,22,33]:
  parent=torch.load(INP/f'parent-{seed}.pt',map_location='cpu',weights_only=False);m=Detector(parent['method'],parent['hidden'],*parent['norm']);m.load_state_dict(parent['state']);m.eval()
  context={};xyz={}
  for role in ['train','selection']:
   raw=data[role+'_x'];x=torch.from_numpy(raw[:,0])
   with torch.inference_mode():
    enc=m.encoder((x-m.mean)/m.scale);hist,_=m.recurrent(torch.cat([enc,m.future(enc)],dim=-1));context[role]=hist[:,-1].numpy()
   xyz[role]=np.stack([raw[:,:,-1,46+10*j+k] for j in range(8) for k in range(3)],axis=-1).astype(np.float64)
  cm=context['train'].mean(0,dtype=np.float64);cs=np.maximum(context['train'].std(0,dtype=np.float64),.01);am=xyz['train'][:,0].mean(0)
  features={}
  for role in ['train','selection']:
   ctx=((context[role]-cm)/cs).astype(np.float32);nom=((xyz[role][:,0]-am)/.01).astype(np.float32);shared=np.repeat(np.concatenate([ctx,nom],-1)[:,None],5,axis=1)
   features[role]={'absolute':np.concatenate([shared,((xyz[role]-am)/.01).astype(np.float32)],-1),'relative':np.concatenate([shared,((xyz[role]-xyz[role][:,:1])/.01).astype(np.float32)],-1)}
  with np.load(OUT/f'features-{seed}.npz') as saved:
   for key,value in [('context_mean',cm),('context_scale',cs),('nominal_mean',am)]:np.testing.assert_array_equal(saved[key],value)
   for role in features:
    for rep in features[role]:np.testing.assert_array_equal(saved[role+'_'+rep],features[role][rep])
  init={rep:torch.load(OUT/f'initial-{rep}-{seed}.pt',map_location='cpu',weights_only=False) for rep in ['absolute','relative']}
  for rep,state in init.items():assert sum(t.numel() for t in state.values())==11457
  a=init['absolute']['net.0.weight'];r=init['relative']['net.0.weight'];torch.testing.assert_close(r[:,64:88],a[:,64:88]+a[:,88:112],rtol=0,atol=0)
  for name in init['absolute']:
   if name!='net.0.weight':assert torch.equal(init['absolute'][name],init['relative'][name])
  assert torch.equal(r[:,:64],a[:,:64]) and torch.equal(r[:,88:],a[:,88:])
  initialization_error=max(float(np.abs(forward(init['absolute'],features[role]['absolute'])-forward(init['relative'],features[role]['relative'])).max()) for role in features)
  assert initialization_error<2e-5
  verification['initialization'][str(seed)]={'parameter_count_each':11457,'max_initial_prediction_difference':initialization_error}
  for rep in ['absolute','relative']:
   for phase in ['fit16','development']:
    key=f'{phase}-{rep}-{seed}';receipt=read(OUT/f'{key}.json');assert receipt['identity']==identity
    assert receipt['checkpoint_sha256']==sha(OUT/f'{key}.pt');assert receipt['initial_state_sha256']==state_hash(init[rep])
    state=torch.load(OUT/f'{key}.pt',map_location='cpu',weights_only=False);assert sum(t.numel() for t in state.values())==11457
    row=next(h for h in receipt['history'] if h['step']==receipt['selected_step'])
    if phase=='fit16':
     assert receipt['updates']==receipt['selected_step']==2000
     assert [h['step'] for h in receipt['history']]==config['fit16']['record_updates']
     assert all('selection' not in h for h in receipt['history'])
     computed={'train':metrics(forward(state,features['train'][rep][:16]),data['train_y'][:16])}
    else:
     assert receipt['selected_step']==min(receipt['history'],key=lambda h:h['selection']['difference_mse'])['step']
     computed={}
     for role in ['train','selection']:
      l=forward(state,features[role][rep]);computed[role]=metrics(l,data[role+'_y']);all_l[rep][role].append(l)
    for role,value in computed.items():compare(value,row[role])
    verification['members'][key]={'checkpoint_sha256':receipt['checkpoint_sha256'],'selected_step':receipt['selected_step'],**computed}
  ra=read(OUT/f'development-absolute-{seed}.json');rr=read(OUT/f'development-relative-{seed}.json');n=min(len(ra['batch_orders']),len(rr['batch_orders']));assert ra['batch_orders'][:n]==rr['batch_orders'][:n]
 for rep in all_l:
  verification['ensembles'][rep]={}
  for role in ['train','selection']:
   raw=np.stack(all_l[rep][role]);saved=np.load(OUT/f'predictions-{role}-{rep}.npy');assert np.max(np.abs(raw-saved))<2e-5
   calculated=metrics(raw.mean(0),data[role+'_y']);compare(calculated,result['ensembles'][rep][role]);verification['ensembles'][rep][role]=calculated
 primary=verification['ensembles']['relative']['selection']['difference_mse']-verification['ensembles']['absolute']['selection']['difference_mse'];assert abs(primary-result['primary_development_difference'])<2e-6
 verification['primary_development_difference']=primary
 (REPORT/'independent-verification.json').write_text(json.dumps(verification,indent=2)+'\n')
 print(json.dumps({'passed':True,'fits_verified':len(verification['members']),'primary_development_difference':primary}))
if __name__=='__main__':main()
