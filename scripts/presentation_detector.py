"""Natural-rollout failure detectors, with causal predictive supervision.

Future observations are auxiliary training targets only, never inference inputs.
Every split is episode-disjoint. Evaluation refuses unfrozen or incomplete runs.
"""
import argparse
import copy
import gc
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score, average_precision_score

from dml_pilot.engine import atomic_json
from evaluate_can_baselines import successful_threshold


def read(path): return json.loads(Path(path).read_text())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_split(run, role, config):
    allocation=config['splits'][role]
    paths=sorted((run/'data'/role).glob('shard-*/episode-*/episode.json'))
    expected=set(range(allocation['seed'],allocation['seed']+allocation['episodes']))
    rows=[(read(p),p) for p in paths]
    assert len(rows)==len(expected) and {r['seed'] for r,p in rows}==expected, 'Incomplete cohort'
    rows.sort(key=lambda pair:pair[0]['seed'])
    length=max(config['evaluation_steps'])//8+1
    n=len(rows)
    data={'x':np.zeros((n,length,127),np.float32),'delta':np.zeros((n,length,23),np.float32),
          'valid':np.zeros((n,length),bool),'future_valid':np.zeros((n,length),bool),
          'milestone':np.zeros((n,length),bool),'full':np.zeros((n,length,10,10),np.float32),
          'y':np.zeros(n,np.float32),'seeds':np.zeros(n,np.int64)}
    hashes={}
    for i,(row,path) in enumerate(rows):
        file=path.with_name('natural.npz');hashes[str(file)]=sha(file);hashes[str(path)]=sha(path)
        with np.load(file,allow_pickle=False) as d:
            assert bool(d['success'])==row['success'] and len(d['actions'])==row['steps']
            for q,step in enumerate(d['query_steps']):
                step=int(step)
                if step>max(config['evaluation_steps']): break
                assert step==q*8
                history=d['observation_history'][q].astype(np.float32)
                full=d['full_prediction'][q].astype(np.float32)
                assert history.shape==(2,23) and full.shape==(10,10)
                data['x'][i,q]=np.r_[history.ravel(),full[1:9].ravel(),step/400.]
                data['full'][i,q]=full;data['valid'][i,q]=True
                data['milestone'][i,q]=step in config['evaluation_steps']
                if step+8<len(d['observations']):
                    data['delta'][i,q]=d['observations'][step+8]-history[-1]
                    data['future_valid'][i,q]=True
        data['y'][i]=not row['success'];data['seeds'][i]=row['seed']
    assert all(np.isfinite(data[k]).all() for k in ['x','delta','y','full'])
    data['hashes']=hashes
    return data


def normalizers(data,floor):
    raw=data['x'][data['valid']]
    mean=raw.mean(0,dtype=np.float64).astype(np.float32)
    scale=np.maximum(raw.std(0,dtype=np.float64),floor).astype(np.float32)
    mean[-1]=0;scale[-1]=1
    delta=data['delta'][data['future_valid']]
    ds=np.maximum(delta.std(0,dtype=np.float64),floor).astype(np.float32)
    return mean,scale,ds


class Detector(nn.Module):
    def __init__(self,method,hidden,mean,scale,delta_scale):
        super().__init__();self.method=method
        self.register_buffer('mean',torch.tensor(mean));self.register_buffer('scale',torch.tensor(scale))
        self.register_buffer('delta_scale',torch.tensor(delta_scale))
        self.encoder=nn.Sequential(nn.Linear(127,hidden),nn.ReLU(),nn.Linear(hidden,hidden),nn.ReLU())
        self.future=nn.Linear(hidden,23)
        self.recurrent=nn.GRU(hidden+23,hidden,batch_first=True)
        self.risk=nn.Linear(hidden,1)

    def forward(self,x):
        z=(x-self.mean)/self.scale
        if self.method=='state_mlp':
            z=z.clone();z[...,46:126]=0
        h=self.encoder(z);future=self.future(h)
        if self.method in {'action_gru','predictive_gru'}:
            h,_=self.recurrent(torch.cat((h,future),dim=-1))
        return self.risk(h).squeeze(-1),future


def episode_mean(values,mask):
    counts=mask.sum(1);eligible=counts>0
    if not eligible.any(): return values.sum()*0
    return ((values*mask).sum(1)/counts.clamp_min(1))[eligible].mean()


def losses(model,tensors,ids,auxiliary):
    x,y,mask,target,fmask=tensors
    logits,pred=model(x[ids])
    bce=episode_mean(F.binary_cross_entropy_with_logits(logits,y[ids,None].expand_as(logits),reduction='none'),mask[ids])
    aux=episode_mean(F.smooth_l1_loss(pred,target[ids]/model.delta_scale,reduction='none').mean(-1),fmask[ids])
    return bce+auxiliary*aux,bce,aux


def tensors(data):
    return tuple(torch.from_numpy(data[k]) for k in ['x','y','milestone','delta','future_valid'])


def predict(model,data):
    model.eval();out=[]
    with torch.inference_mode():
        for start in range(0,len(data['x']),64):
            out.append(model(torch.from_numpy(data['x'][start:start+64]))[0].numpy())
    return np.concatenate(out)


def fit(method,seed,train,selection,config,norm):
    m=config['models'];torch.manual_seed(seed)
    model=Detector(method,m['hidden'],*norm)
    optimizer=torch.optim.AdamW(model.parameters(),lr=m['lr'],weight_decay=m['weight_decay'])
    generator=torch.Generator().manual_seed(seed+10000)
    tr,va=tensors(train),tensors(selection)
    best=float('inf');best_state=None;best_epoch=None;stale=0;history=[]
    weight=m['auxiliary_prediction_weight'] if method=='predictive_gru' else 0.
    for epoch in range(m['maximum_epochs']+1):
        if epoch:
            model.train();order=torch.randperm(len(train['x']),generator=generator)
            for ids in order.split(m['batch_episodes']):
                loss,_,_=losses(model,tr,ids,weight)
                if not torch.isfinite(loss): raise ValueError('Nonfinite training loss')
                optimizer.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),5.)
                optimizer.step()
        model.eval()
        with torch.inference_mode():
            _,vl,aux=losses(model,va,torch.arange(len(selection['x'])),0)
            _,tl,_=losses(model,tr,torch.arange(len(train['x'])),0)
        value=float(vl);history.append({'epoch':epoch,'train_bce':float(tl),'selection_bce':value,'selection_aux':float(aux)})
        if value<best-1e-6:
            best=value;best_state=copy.deepcopy(model.state_dict());best_epoch=epoch;stale=0
        else: stale+=1
        if stale>=m['patience']: break
    model.load_state_dict(best_state)
    return model,{'method':method,'seed':seed,'best_epoch':best_epoch,'best_selection_bce':best,
                  'completed_epoch':epoch,'history':history,'parameters':sum(p.numel() for p in model.parameters())}


def train_models(run,config):
    if (run/'data/test').exists(): raise RuntimeError('Test collection must follow freezing')
    train=load_split(run,'train',config);selection=load_split(run,'selection',config)
    cal=load_split(run,'calibration',config)
    assert not (set(train['seeds'])&set(selection['seeds']) or set(train['seeds'])&set(cal['seeds']) or set(selection['seeds'])&set(cal['seeds']))
    norm=normalizers(train,config['models']['feature_std_floor'])
    output=run/'models';output.mkdir(exist_ok=True)
    receipts=[];files={};started=time.time()
    identity=sha(run/'protocol.json')
    for method in config['models']['methods']:
        for seed in config['models']['seeds']:
            path=output/f'{method}-{seed}.pt';receipt=output/f'{method}-{seed}.json'
            if path.exists() and receipt.exists():
                saved=read(receipt)
                assert saved['protocol_sha256']==identity and saved['checkpoint_sha256']==sha(path)
            else:
                model,saved=fit(method,seed,train,selection,config,norm)
                torch.save({'method':method,'hidden':config['models']['hidden'],'norm':norm,
                            'state':model.state_dict(),'protocol_sha256':identity},path)
                saved.update(protocol_sha256=identity,checkpoint_sha256=sha(path))
                atomic_json(receipt,saved)
            receipts.append(saved);files[str(path)]=sha(path);files[str(receipt)]=sha(receipt)
            print(json.dumps({'method':method,'seed':seed,'best_epoch':saved['best_epoch'],
                              'selection_bce':saved['best_selection_bce']}),flush=True)
    baseline=Path(config['baseline_directory']).resolve()
    summary=read(baseline/'summary.json')
    for row in summary:
        path=baseline/f"{row['method']}-{row['seed']}.pt"
        assert sha(path)==row['checkpoint_sha256'];files[str(path)]=sha(path)
    for name in ['manifest.json','summary.json','normalizer.npz']: files[str(baseline/name)]=sha(baseline/name)
    for name in ['train','selection','calibration']:
        for path in (run/'data'/name).glob('shard-*/manifest.json'): files[str(path)]=sha(path)
    data_hashes={**train['hashes'],**selection['hashes'],**cal['hashes']}
    atomic_json(run/'training.json',{'complete':True,'fits':receipts,'elapsed_seconds':time.time()-started,
                                   'runtime':{'python':platform.python_version(),'torch':torch.__version__}})
    files[str(run/'training.json')]=sha(run/'training.json');files[str(run/'protocol.json')]=identity
    files[str(Path(__file__).resolve())]=sha(__file__)
    atomic_json(run/'frozen_models.json',{'complete':True,'frozen_unix':time.time(),'files_sha256':files,
                                        'development_inputs_sha256':data_hashes,'test_seen':False})


def load_model(path):
    saved=torch.load(path,map_location='cpu',weights_only=False)
    model=Detector(saved['method'],saved['hidden'],*saved['norm']);model.load_state_dict(saved['state']);return model.eval()


def baseline_scores(cal,test,config,output):
    from train_can_baselines import released_modules,make_model,normalize
    from dml_pilot.diffusion_backend import load_policy
    from dml_pilot.baseline_scores import diffusion_loss_samples
    coords=[(role,i,q) for role,data in [('calibration',cal),('test',test)] for i,q in zip(*np.where(data['milestone']))]
    histories=[];full=[];seeds=[]
    for role,i,q in coords:
        data=cal if role=='calibration' else test
        histories.append(data['x'][i,q,:46].reshape(2,23));full.append(data['full'][i,q]);seeds.append(int(data['seeds'][i])+q)
    directory=Path(config['baseline_directory'])
    with np.load(directory/'normalizer.npz') as src: norm=dict(src)
    x,a=normalize(histories,full,norm);x,a=map(torch.from_numpy,(x,a))
    policy,_=load_policy(config['collection']['checkpoint'],config['collection']['upstream'])
    rnd,flow,score=released_modules();risks={};members={}
    for method in ['RND','logpZO']:
        arrays=[]
        for seed in config['models']['seeds']:
            saved=torch.load(directory/f'{method}-{seed}.pt',map_location='cpu',weights_only=False)
            model=make_model(method,rnd,flow);model.load_state_dict(saved['model']);model.eval();vals=[]
            with torch.inference_mode():
                for start in range(0,len(x),16):
                    values=score.RND_UQ(model,a[start:start+16],x[start:start+16]) if method=='RND' else score.logpZO_UQ(model,x[start:start+16],task_name='can')
                    vals.extend(values.reshape(-1).tolist())
            arrays.append(vals);del model,saved;gc.collect()
        members[method]=np.asarray(arrays);risks[method]=members[method].mean(0)
        print('scored',method,flush=True)
    vals=[]
    for i,(obs,actions,seed) in enumerate(zip(histories,full,seeds)):
        generator=torch.Generator().manual_seed(int(seed+197))
        noise=torch.randn((100,10,10),generator=generator)
        vals.append(float(diffusion_loss_samples(policy,np.asarray(obs),np.asarray(actions)[None],noise,torch.arange(100)).mean()))
        if i%200==0: print('diffusion loss',i,len(full),flush=True)
    risks['diffusion_loss']=np.asarray(vals)
    result={}
    for method,values in risks.items():
        result[method]={role:np.full(data['valid'].shape,np.nan) for role,data in [('calibration',cal),('test',test)]}
        for value,(role,i,q) in zip(values,coords): result[method][role][i,q]=value
    np.savez_compressed(output/'baseline_raw.npz',**{name:arr for name,arr in risks.items()},coordinates=np.asarray([(0 if role=='calibration' else 1,i,q) for role,i,q in coords]),**{name+'_members':arr for name,arr in members.items()})
    return result


def metrics(y,s,threshold,probability=False):
    both=len(np.unique(y))==2
    alarm=s>threshold if threshold is not None else np.zeros(len(s),bool)
    return {'episodes':len(y),'failures':int(y.sum()),'successes':int((y==0).sum()),
            'AUROC':float(roc_auc_score(y,s)) if both else None,
            'average_precision':float(average_precision_score(y,s)) if y.sum() else None,
            'false_alarm_rate':float(alarm[y==0].mean()) if (y==0).any() else None,
            'failure_recall':float(alarm[y==1].mean()) if (y==1).any() else None,
            'threshold':threshold,'false_alarms':int(alarm[y==0].sum()),'detected_failures':int(alarm[y==1].sum()),
            'Brier':float(((torch.sigmoid(torch.tensor(s)).numpy()-y)**2).mean()) if probability else None}


def evaluate(run,config):
    frozen=read(run/'frozen_models.json')
    for path,value in {**frozen['files_sha256'],**frozen['development_inputs_sha256']}.items(): assert sha(path)==value,'Frozen input changed'
    cal=load_split(run,'calibration',config);test=load_split(run,'test',config)
    out=run/'evaluation';out.mkdir(exist_ok=True)
    risks={};raw={'test_seeds':test['seeds'],'test_y':test['y'],'test_milestone':test['milestone'],
                 'calibration_seeds':cal['seeds'],'calibration_y':cal['y'],'calibration_milestone':cal['milestone']}
    for method in config['models']['methods']:
        models=[load_model(run/'models'/f'{method}-{seed}.pt') for seed in config['models']['seeds']]
        risks[method]={}
        for role,data in [('calibration',cal),('test',test)]:
            scores=np.stack([predict(model,data) for model in models]);risks[method][role]=scores.mean(0)
            raw[method+'_'+role+'_members']=scores
    risks.update(baseline_scores(cal,test,config,out))
    results={};pairs={};rng=np.random.default_rng(config['bootstrap_seed'])
    for step in config['evaluation_steps']:
        q=step//8;valid=test['milestone'][:,q];cv=cal['milestone'][:,q];y=test['y'][valid]
        draws=rng.integers(0,len(y),size=(config['bootstrap_repetitions'],len(y))) if len(y) else []
        sm={};boot={}
        for name,scores in risks.items():
            cs=scores['calibration'][cv,q];s=scores['test'][valid,q]
            assert np.isfinite(cs).all() and np.isfinite(s).all()
            threshold=successful_threshold(cs[cal['y'][cv]==0])
            m=metrics(y,s,threshold,name in config['models']['methods'])
            boot[name]=[float(roc_auc_score(y[idx],s[idx])) if len(np.unique(y[idx]))==2 else np.nan for idx in draws]
            vals=np.asarray(boot[name]);vals=vals[np.isfinite(vals)]
            m['AUROC_95pct']=np.quantile(vals,[.025,.975]).tolist() if len(vals) else None
            m['successful_calibration_episodes']=int((cal['y'][cv]==0).sum());sm[name]=m
            raw[name+'_test']=scores['test'];raw[name+'_calibration']=scores['calibration']
        delta=np.asarray(boot['predictive_gru'])-np.asarray(boot['action_gru']);delta=delta[np.isfinite(delta)]
        pairs[str(step)]={'AUROC_difference':None if sm['predictive_gru']['AUROC'] is None else sm['predictive_gru']['AUROC']-sm['action_gru']['AUROC'],
                          'paired_episode_bootstrap_95pct':np.quantile(delta,[.025,.975]).tolist() if len(delta) else None}
        results[str(step)]={'eligible_test_episodes':int(valid.sum()),'early_completed_test_seeds':test['seeds'][~valid].tolist(),
                            'early_completed_calibration_seeds':cal['seeds'][~cv].tolist(),'methods':sm}
    np.savez_compressed(out/'raw_predictions.npz',**raw)
    result={'complete':True,'test_episodes':len(test['seeds']),'test_seed_range':[int(test['seeds'].min()),int(test['seeds'].max())],
            'primary_step':config['primary_step'],'primary_comparison':config['primary_comparison'],
            'metrics':results,'predictive_minus_temporal':pairs,'protocol_sha256':sha(run/'protocol.json'),
            'frozen_models_sha256':sha(run/'frozen_models.json'),
            'limitations':['Natural failure detection only; no policy-improvement or action-ranking claim.',
                           'Predictive GRU is a low-dimensional component adaptation, not official FIERCE/Foresight reproduction.',
                           'RND/logpZO use released architectures but a 600-update adaptation trained on 59 successful nominal-friction rollouts; supervised models receive new success/failure labels.',
                           'Milestone evaluation conditions on not already having completed; excluded seeds and coverage are reported.',
                           'Ensemble probability Brier scores use uncalibrated sigmoid logits; thresholds use the separate calibration cohort.',
                           'Bootstrap measures test-episode uncertainty conditional on the trained three-member ensembles.']}
    atomic_json(out/'results.json',result)
    atomic_json(out/'test_inputs.json',test['hashes'])
    for path,value in frozen['files_sha256'].items(): assert sha(path)==value
    print(json.dumps({'status':'complete','primary':pairs[str(config['primary_step'])],'metrics':results[str(config['primary_step'])]}),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['train','evaluate']);p.add_argument('--run',required=True)
    args=p.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    run=Path(args.run).resolve();config=read(run/'protocol.json')
    (train_models if args.mode=='train' else evaluate)(run,config)


if __name__=='__main__': main()
