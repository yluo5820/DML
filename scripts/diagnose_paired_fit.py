#!/usr/bin/env python3
"""Read-only training/selection diagnosis; deliberately no test loader or fitting."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import argparse, copy, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from presentation_detector import Detector
import paired_supervision as original

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text())
def logits(model,x):
    n,a,t,f=x.shape
    return -model(x.reshape(n*a,t,f))[0][:,-1].reshape(n,a)
def losses(l,y):
    q=y.mean(-1);p=l.sigmoid()
    return F.binary_cross_entropy_with_logits(l,q),((p[:,1:]-p[:,:1])-(q[:,1:]-q[:,:1])).square().mean()
def gradvec(loss,params,retain=False):
    gs=torch.autograd.grad(loss,params,retain_graph=retain,allow_unused=True)
    return torch.cat([(torch.zeros_like(p) if g is None else g).flatten() for p,g in zip(params,gs)])
def gradient(model,x,y):
    b,d=losses(logits(model,x),y);params=list(model.parameters())
    gb=gradvec(b,params,True);gd=gradvec(d,params)
    nb,nd=gb.norm().item(),gd.norm().item()
    return {'bce':b.item(),'difference_mse':d.item(),'bce_gradient_norm':nb,'difference_gradient_norm':nd,
            'norm_ratio_difference_over_bce':nd/nb if nb else None,
            'gradient_cosine':(torch.dot(gb,gd)/(gb.norm()*gd.norm())).item() if nb and nd else None}
def finite_difference(model,x,y):
    m=copy.deepcopy(model).double();xx=x.double();yy=y.double();ps=list(m.parameters())
    _,d=losses(logits(m,xx),yy);g=gradvec(d,ps);index=int(g.abs().argmax());offset=index
    for p in ps:
        if offset<p.numel():break
        offset-=p.numel()
    analytical=float(g[index]);checks=[]
    for eps in [1e-4,1e-5,1e-6,1e-7,1e-8]:
      with torch.no_grad():
        flat=p.view(-1);old=flat[offset].item();flat[offset]=old+eps
        high=float(losses(logits(m,xx),yy)[1]);flat[offset]=old-eps
        low=float(losses(logits(m,xx),yy)[1]);flat[offset]=old
      numerical=(high-low)/(2*eps)
      checks.append({'epsilon':eps,'central_difference':numerical,'passed':bool(np.isclose(analytical,numerical,rtol=.005,atol=1e-8))})
    assert all(c['passed'] for c in checks[-2:]),(analytical,checks)
    return {'analytic':analytical,'convergence_checks':checks,'passed':True}

def metrics(l,y):
    p=torch.sigmoid(torch.tensor(l)).numpy();q=y.mean(-1)
    dp=p[:,1:]-p[:,:1];dq=q[:,1:]-q[:,:1];choice=np.argmax(l,axis=1)
    return {'difference_mse':float(np.mean((dp-dq)**2)),
            'predicted_effect_rms':float(np.sqrt(np.mean(dp**2))),
            'mean_predicted_action_range':float(np.mean(np.ptp(p,axis=1))),
            'choices':np.bincount(choice,minlength=5).tolist(),
            'selected_success':float(q[np.arange(len(y)),choice].mean()),
            'nominal_success':float(q[:,0].mean())}
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    assert not args.output.exists(),'Use a new output file; do not overwrite prior analyses'
    started=time.time();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    root=Path(__file__).resolve().parents[1];run=args.run.resolve();cfg=read(run/'protocol.json')
    expected={**read(run/'inputs.json')['files'],**read(run/'frozen_models.json')['files']}
    hashes={};data={};out={'schema':'dml-paired-fit-diagnosis-v1','scope':'train and selection only; no test loading or model fitting','splits':{},'models':{},'gradients':{},'ensemble':{},'curves':{}}
    def verified(path,digest):
        h=sha(path);assert h==digest,str(path);hashes[str(path)]=h
    for role,ids in [('train',list(range(28000,28128))),('selection',list(range(28200,28232)))]:
        assert cfg[role+'_seeds']==ids
        xx=[];yy=[]
        for seed in ids:
            folder=run/role/f'episode-{seed}';receipt=read(folder/'complete.json');hashes[str(folder/'complete.json')]=sha(folder/'complete.json')
            assert receipt['seed']==seed and receipt['phase']==role and receipt['eligible']
            for name in ['bank_inputs.npz']+[f'branch-{s}-{c}.json' for c in cfg['candidate_order'] for s in cfg['evaluation_streams']]:verified(folder/name,receipt['files'][name])
            with np.load(folder/'bank_inputs.npz',allow_pickle=False) as v:xx.append(v['x'].copy())
            outcomes=[[float(read(folder/f'branch-{s}-{c}.json')['success']) for s in cfg['evaluation_streams']] for c in cfg['candidate_order']]
            assert outcomes==receipt['outcomes'];yy.append(outcomes)
        x=np.asarray(xx,np.float32);y=np.asarray(yy,np.float32);assert x.shape==(len(ids),5,6,127) and y.shape==(len(ids),5,8)
        assert np.array_equal(x[:,:,0:5],np.repeat(x[:,0:1,0:5],5,axis=1))
        assert np.isfinite(x).all();data[role]=(torch.from_numpy(x),torch.from_numpy(y))
        differences=y[:,1:]-y[:,:1];dq=differences.mean(-1);noise=differences.var(-1,ddof=1)/8
        h1=differences[...,:4].mean(-1);h2=differences[...,4:].mean(-1)
        out['splits'][role]={'seeds':ids,'sources':len(ids),'zero_effect_mse':float(np.mean(dq*dq)),
          'measured_effect_rms':float(np.sqrt(np.mean(dq*dq))),
          'estimated_mean_target_measurement_variance':float(noise.mean()),
          'estimated_signal_second_moment':float(np.mean(dq*dq-noise)),
          'half_target_correlation':float(np.corrcoef(h1.ravel(),h2.ravel())[0,1]),
          'half_sign_agreement_on_nonzero_both':float((np.sign(h1)==np.sign(h2))[(h1!=0)&(h2!=0)].mean()),
          'half_sign_denominator':int(((h1!=0)&(h2!=0)).sum()),'mean_effect_by_correction':dq.mean(0).tolist()}
    scores={}
    for arm in ['F','N','B','P']:
      scores[arm]={r:[] for r in data}
      for seed in [11,22,33]:
        path=root/f'runs/presentation-detector-2026-10-29/models/action_gru-{seed}.pt' if arm=='F' else run/f'models/{arm}-{seed}.pt'
        suffix=f'/models/{path.name}';digests={v for k,v in expected.items() if k.endswith(suffix)};assert len(digests)==1;verified(path,digests.pop())
        c=torch.load(path,map_location='cpu',weights_only=False);model=Detector(c['method'],c['hidden'],*c['norm']);model.load_state_dict(c['state']);model.eval();key=f'{arm}-{seed}';out['models'][key]={}
        for role,(x,y) in data.items():
          with torch.inference_mode():l=logits(model,x).numpy()
          scores[arm][role].append(l);out['models'][key][role]=metrics(l,y.numpy())
        if arm in ['F','B','P']:
          x,y=data['train'];l=logits(model,x);b,d=losses(l,y)
          reference=original.objective(l,y,'P');assert torch.allclose(reference[0],b+d) and torch.allclose(reference[1],b) and torch.allclose(reference[2],d)
          order=torch.randperm(len(x),generator=torch.Generator().manual_seed(seed+10000))
          out['gradients'][key]={'full_train':gradient(model,x,y),'first_epoch_batches':[gradient(model,x[i],y[i]) for i in order.split(16)],'finite_difference':finite_difference(model,x[:16],y[:16])}
        if arm!='F':
          cp=run/f'models/{arm}-{seed}.json';r=read(cp);hashes[str(cp)]=sha(cp);history=r['history'];out['curves'][key]={'best_epoch':r['best_epoch'],'completed_epoch':r['completed_epoch'],'initial':history[0],'selected':next(h for h in history if h['epoch']==r['best_epoch']),'last':history[-1]}
        print(key,'complete',flush=True)
      out['ensemble'][arm]={}
      for role,ls in scores[arm].items():
        arr=np.stack(ls);avg=arr.mean(0);dl=arr[:,:,1:]-arr[:,:,:1];den=np.linalg.norm(dl.reshape(3,-1),axis=1).mean()
        row=metrics(avg,data[role][1].numpy());row['logit_effect_cancellation_ratio']=float(np.linalg.norm(dl.mean(0))/den) if den else None
        row['member_sign_disagreement_fraction']=float(((dl.min(0)<0)&(dl.max(0)>0)).mean())
        row['sources_with_member_choice_disagreement']=int((arr.argmax(2).max(0)!=arr.argmax(2).min(0)).sum());out['ensemble'][arm][role]=row
    out['elapsed_seconds']=time.time()-started;out['read_input_hashes']=hashes;out['diagnostic_script_sha256']=sha(__file__)
    out['limitations']=['Exploratory diagnosis motivated by published test findings, but no test outcomes are loaded.','Small gradients and compressed responses do not uniquely identify representation or optimization as cause.','Raw gradient norms do not equal adaptive optimizer update contributions.','Eight stochastic futures give noisy empirical action effects, not exact Q.','Ensemble analysis does not authorize post-hoc member selection.']
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print('DONE',out['elapsed_seconds'],flush=True)
if __name__=='__main__':main()
