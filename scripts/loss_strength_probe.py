#!/usr/bin/env python3
"""Development-only matched loss-strength probe; standalone NumPy/PyTorch."""
import argparse,copy,hashlib,json,os,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
class Detector(nn.Module):
 def __init__(self,hidden,norm):
  super().__init__();self.register_buffer('mean',torch.tensor(norm[0]));self.register_buffer('scale',torch.tensor(norm[1]));self.register_buffer('delta_scale',torch.tensor(norm[2]))
  self.encoder=nn.Sequential(nn.Linear(127,hidden),nn.ReLU(),nn.Linear(hidden,hidden),nn.ReLU());self.future=nn.Linear(hidden,23);self.recurrent=nn.GRU(hidden+23,hidden,batch_first=True);self.risk=nn.Linear(hidden,1)
 def forward(self,x):
  n,a,t,f=x.shape;z=(x.reshape(n*a,t,f)-self.mean)/self.scale;h=self.encoder(z);future=self.future(h);h,_=self.recurrent(torch.cat((h,future),-1));return -self.risk(h).squeeze(-1)[:,-1].reshape(n,a)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):
 tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def components(l,y):
 q=y.mean(-1);p=l.sigmoid();return F.binary_cross_entropy_with_logits(l,q,reduction='none').mean(1).mean(),((p[:,1:]-p[:,:1])-(q[:,1:]-q[:,:1])).square().mean(1).mean()
def metrics(l,y):
 p=l.sigmoid();q=y.mean(-1);b,d=components(l,y);choice=l.argmax(1);dp=p[:,1:]-p[:,:1]
 return {'bce':float(b),'difference_mse':float(d),'effect_rms':float(dp.square().mean().sqrt()),'choices':torch.bincount(choice,minlength=5).tolist(),'selected_success_descriptive':float(q[torch.arange(len(q)),choice].mean())}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--inputs',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
 manifest=json.loads((args.inputs/'manifest.json').read_text());cfg=manifest['config'];identity={'manifest_sha256':sha(args.inputs/'manifest.json'),'script_sha256':sha(__file__)}
 for name,digest in manifest['files'].items():assert sha(args.inputs/name)==digest,name
 with np.load(args.inputs/'development.npz',allow_pickle=False) as f:
  assert not any('test' in k for k in f.files)
  assert f['train_seeds'].tolist()==list(range(28000,28128));assert f['selection_seeds'].tolist()==list(range(28200,28232))
  tx,ty,vx,vy=[torch.from_numpy(f[k].copy()) for k in ['train_x','train_y','selection_x','selection_y']];gold=f['parent_selection_logits'].copy()
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);start=time.time();all_scores={};report={'identity':identity,'scope':'development only, no test evaluation','variants':{}}
 for variant in cfg['variants']:
  name=variant['name'];all_scores[name]=[];rows=[]
  for member,seed in enumerate(cfg['seeds']):
   key=f'{name}-{seed}';dest=out/f'{key}.json';ck=out/f'{key}.pt'
   if dest.exists():
    saved=json.loads(dest.read_text());assert saved['identity']==identity and sha(ck)==saved['checkpoint_sha256'];c=torch.load(ck,map_location='cpu',weights_only=False);m=Detector(c['hidden'],c['norm']);m.load_state_dict(c['state'])
   else:
    torch.manual_seed(seed);c=torch.load(args.inputs/f'parent-{seed}.pt',map_location='cpu',weights_only=False);m=Detector(c['hidden'],c['norm']);m.load_state_dict(c['state']);m.eval()
    with torch.inference_mode():assert np.allclose(m(vx).numpy(),gold[member],atol=2e-5,rtol=2e-5),'Parent inference mismatch'
    before={k:v.clone() for k,v in m.named_buffers()};optim=torch.optim.AdamW(m.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay']);generator=torch.Generator().manual_seed(seed+10000)
    best=float('inf');best_state=None;stale=0;hist=[];orders=[]
    for epoch in range(cfg['maximum_epochs']+1):
     if epoch:
      order=torch.randperm(len(tx),generator=generator);orders.append(hashlib.sha256(order.numpy().tobytes()).hexdigest())
      for ids in order.split(cfg['batch_sources']):
       b,d=components(m(tx[ids]),ty[ids]);loss=variant['bce_weight']*b+variant['difference_weight']*d;assert torch.isfinite(loss);optim.zero_grad(set_to_none=True);loss.backward();assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters());torch.nn.utils.clip_grad_norm_(m.parameters(),cfg['gradient_clip']);optim.step()
     with torch.inference_mode():tr=metrics(m(tx),ty);va=metrics(m(vx),vy)
     hist.append({'epoch':epoch,'train':tr,'selection':va})
     if va['difference_mse']<best:best=va['difference_mse'];best_epoch=epoch;best_state=copy.deepcopy(m.state_dict());stale=0
     else:stale+=1
     if stale>=cfg['patience']:break
    m.load_state_dict(best_state);assert all(torch.equal(v,before[k]) for k,v in m.named_buffers())
    torch.save({'hidden':c['hidden'],'norm':c['norm'],'state':m.state_dict()},ck)
    saved={'identity':identity,'variant':variant,'seed':seed,'best_epoch':best_epoch,'completed_epoch':epoch,'history':hist,'batch_orders':orders,'checkpoint_sha256':sha(ck)};write(dest,saved)
   with torch.inference_mode():all_scores[name].append(m(vx))
   rows.append({'seed':seed,'best_epoch':saved['best_epoch'],'completed_epoch':saved['completed_epoch'],'selected':next(h for h in saved['history'] if h['epoch']==saved['best_epoch'])})
   write(out/'status.json',{'phase':'training','last_completed':key,'elapsed_seconds':time.time()-start});print(key,'complete',flush=True)
  report['variants'][name]={'members':rows,'ensemble_selection':metrics(torch.stack(all_scores[name]).mean(0),vy)}
 # Original source ordering must remain identical over common prefixes.
 for seed in cfg['seeds']:
  schedules=[json.loads((out/f"{v['name']}-{seed}.json").read_text())['batch_orders'] for v in cfg['variants']];n=min(map(len,schedules));assert all(s[:n]==schedules[0][:n] for s in schedules)
 report['elapsed_seconds']=time.time()-start;report['complete']=True;report['primary_development_difference']=report['variants']['weight32']['ensemble_selection']['difference_mse']-report['variants']['weight1']['ensemble_selection']['difference_mse'];write(out/'results.json',report);write(out/'status.json',{'phase':'complete','elapsed_seconds':report['elapsed_seconds']});print('COMPLETE',report['elapsed_seconds'],flush=True)
if __name__=='__main__':main()
