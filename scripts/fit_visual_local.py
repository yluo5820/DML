"""Bounded, resumable-by-stage local fitting for the frozen visual diagnostic.

No test continuation outcomes are read. Models/choices are locked before the
separate execution command may create any test outcome bank.
"""
from __future__ import annotations
import argparse
import gc
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
import numpy as np
import torch
from dml_pilot.paper_baselines.visual_world_model import load_encoder,build_predictor,sha256
from dml_pilot.paper_baselines.visual_features import decision_prefix,readout_features,past_risk_features
from dml_pilot.paper_baselines.foresight import CausalFailureTransformer
from dml_pilot.paper_baselines.fierce_adaptation import ProgressRiskEvaluator,masked_progress_loss
from dml_pilot.paper_baselines.fierce import episode_failure_loss
from dml_pilot.paper_baselines.calibration import fit_functional_band,fit_positive_affine,sigmoid,calibrated_probabilities
from mulligan_runtime import atomic_json,seed_for,digest


def sync(device):
    if device=='mps':torch.mps.synchronize()


def seed(value):
    random.seed(value);np.random.seed(value%(2**32));torch.manual_seed(value)


def save_model(path,value):
    temporary=path.with_suffix(path.suffix+'.tmp')
    torch.save(value,temporary);temporary.replace(path)


def status(a,stage,**values):
    atomic_json(a.output/'status.json',{'stage':stage,'updated_unix':time.time(),**values})
    print(json.dumps({'stage':stage,**values}),flush=True)


def source_rows(a):
    rows=json.loads((a.data/'collection.json').read_text())
    if not rows['passed'] or rows['engineering_only']:raise ValueError('Need completed scientific data')
    if rows['protocol_sha256']!=sha256(a.config):raise ValueError('Protocol mismatch')
    expected={s:role for role,ids in a.protocol['sources'].items() for s in ids}
    if {r['source']:r['role'] for r in rows['sources']}!=expected:raise ValueError('Allocated cohort mismatch')
    for row in rows['sources']:
        directory=a.data/'sources'/str(row['source'])
        for name,h in row['files'].items():
            if sha256(directory/name)!=h:raise ValueError(f'Changed data: {directory/name}')
        if row['role']=='test' and row.get('post_decision_outcomes_collected') is not False:
            raise ValueError('Test outcome contamination')
    return rows['sources']


def encode(a):
    destination=a.output/'encoded';destination.mkdir(exist_ok=False)
    rows=source_rows(a)
    if sha256(a.checkpoint)!='0b5e3c4bf77a473cd8c61d32fbd87b28cdbba043fb3b8267f3b8bcfb1d5b9e6b':raise ValueError('Backbone hash mismatch')
    model=load_encoder(a.source,a.checkpoint,microbatch=1).to(a.device).eval()
    records=[]
    for row in rows:
        path=a.data/'sources'/str(row['source'])/('prefix.npz' if row['role']=='test' else 'episode.npz')
        data=np.load(path,allow_pickle=False)
        # Keep cached inference inputs strictly pre-decision even though natural
        # records contain additional RGB for independent alignment checks.
        take=data['rgb_steps']<=a.protocol['decision_step']
        images=data['rgb'][take];steps=data['rgb_steps'][take]
        t=time.monotonic()
        with torch.no_grad():
            z=model(torch.from_numpy(images)[None].to(a.device))[0].cpu().numpy() if len(images) else np.empty((0,256,1408),dtype=np.float32)
        dest=destination/f"{row['source']}.npz"
        np.savez_compressed(dest,encoded=z,steps=steps)
        record={'source':row['source'],'role':row['role'],'eligible':row['eligible'],
                'input_sha256':sha256(path),'cache_sha256':sha256(dest),'frames':len(images),'seconds':time.monotonic()-t}
        records.append(record);status(a,'encoding',completed=len(records),source=row['source'],frames=len(images))
    atomic_json(destination/'manifest.json',{'passed':True,'backbone_sha256':sha256(a.checkpoint),'protocol_sha256':sha256(a.config),'sources':records})
    del model;gc.collect()
    if a.device=='mps':torch.mps.empty_cache()


def cache(a,source):
    manifest=json.loads((a.output/'encoded/manifest.json').read_text());row=next(x for x in manifest['sources'] if x['source']==source)
    path=a.output/'encoded'/f'{source}.npz'
    if sha256(path)!=row['cache_sha256']:raise ValueError('Encoded cache changed')
    return np.load(path,allow_pickle=False)


def training_data(a,role):
    frames=[];actions=[];ids=[]
    for row in source_rows(a):
        if row['role']!=role or not row['eligible']:continue
        source=row['source'];z=cache(a,source);data=np.load(a.data/'sources'/str(source)/'episode.npz',allow_pickle=False)
        start=a.protocol['prediction_training']['window_start'];length=a.protocol['prediction_training']['transitions']
        indices=np.searchsorted(z['steps'],np.arange(start,start+length+1))
        if (indices>=len(z['steps'])).any() or not np.array_equal(z['steps'][indices],np.arange(start,start+length+1)):
            raise ValueError('Eligible source missing full predictor window')
        frames.append(z['encoded'][indices]);actions.append(data['commands'][start:start+length]);ids.append(source)
    if not ids:raise ValueError(f'No eligible {role} sources; do not substitute')
    return torch.from_numpy(np.stack(frames)),torch.from_numpy(np.stack(actions)),ids


def predictor_lr(epoch,settings):
    if epoch<settings['warmup_epochs']:
        return settings['start_lr']+(settings['peak_lr']-settings['start_lr'])*epoch/max(1,settings['warmup_epochs']-1)
    progress=(epoch-settings['warmup_epochs'])/max(1,settings['epochs']-settings['warmup_epochs']-1)
    return settings['peak_lr']*.5*(1+math.cos(math.pi*progress))


def train_predictor(a):
    dest=a.output/'predictor';dest.mkdir(exist_ok=False)
    seed(a.protocol['random_seeds']['predictor']);settings=a.protocol['prediction_training']
    train_z,train_a,train_ids=training_data(a,'train');val_z,val_a,val_ids=training_data(a,'validation')
    model=build_predictor(a.source).to(a.device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=settings['peak_lr'],betas=(.9,.999),weight_decay=settings['weight_decay'])
    batch=settings['physical_microbatch'];started=time.monotonic()
    for epoch in range(settings['epochs']):
        model.train();optimizer.zero_grad(set_to_none=True);total=0.;teacher=0.;ar=0.
        lr=predictor_lr(epoch,settings)
        for group in optimizer.param_groups:group['lr']=lr
        for start in range(0,len(train_ids),batch):
            z=train_z[start:start+batch].to(a.device);commands=train_a[start:start+batch].to(a.device)
            loss,parts=model.teacher_and_autoregressive_loss(z,commands)
            if not torch.isfinite(loss):raise ValueError('Nonfinite predictor loss')
            weight=len(z)/len(train_ids);(weight*loss).backward()
            total+=float(loss.detach())*weight;teacher+=float(parts['teacher'].detach())*weight;ar+=float(parts['autoregressive'].detach())*weight
        optimizer.step();model.eval();validation=0.
        with torch.no_grad():
            for start in range(0,len(val_ids),batch):
                z=val_z[start:start+batch].to(a.device);commands=val_a[start:start+batch].to(a.device)
                loss,_=model.teacher_and_autoregressive_loss(z,commands);validation+=float(loss)*len(z)/len(val_ids)
        sync(a.device)
        row={'epoch':epoch+1,'lr':lr,'train':total,'teacher':teacher,'autoregressive':ar,'validation':validation,'elapsed_seconds':time.monotonic()-started}
        with (dest/'training.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        status(a,'predictor_training',**row)
        if (epoch+1)%10==0:
            save_model(dest/'recovery-latest.pt',{'epoch':epoch+1,'model':model.state_dict(),'optimizer':optimizer.state_dict(),'seed':a.protocol['random_seeds']['predictor'],'protocol_sha256':sha256(a.config)})
    save_model(dest/'predictor.pt',{'model':model.state_dict(),'protocol_sha256':sha256(a.config),'epochs':settings['epochs'],'train_sources':train_ids})
    atomic_json(dest/'complete.json',{'passed':True,'selection':'final epoch, validation not used for selection','model_sha256':sha256(dest/'predictor.pt'),'train_sources':train_ids,'validation_sources':val_ids,'epochs':settings['epochs'],'elapsed_seconds':time.monotonic()-started})
    del optimizer,model;gc.collect()
    if a.device=='mps':torch.mps.empty_cache()


def features(a):
    dest=a.output/'features';dest.mkdir(exist_ok=False)
    reuse={}
    if getattr(a,'reuse_features',None):
        prior=json.loads(a.reuse_features.read_text())
        if prior['protocol_sha256']!=sha256(a.config):raise ValueError('Reuse protocol mismatch')
        reuse={r['source']:r for r in prior['files']}
        if len(reuse)!=len(prior['files']):raise ValueError('Duplicate preserved feature source')
    receipt=json.loads((a.output/'predictor/complete.json').read_text());path=a.output/'predictor/predictor.pt'
    if sha256(path)!=receipt['model_sha256']:raise ValueError('Predictor checkpoint changed')
    if reuse and prior['predictor_sha256']!=receipt['model_sha256']:raise ValueError('Reuse predictor mismatch')
    model=build_predictor(a.source).to(a.device);model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model'],strict=True);model.eval()
    rows=[]
    for row in source_rows(a):
        if not row['eligible']:continue
        source=row['source'];directory=a.data/'sources'/str(source);stored=np.load(directory/'prefix.npz',allow_pickle=False);z=cache(a,source)
        observed,executed=decision_prefix(z['encoded'],z['steps'],stored['commands'])
        bank=np.load(directory/'bank.npz',allow_pickle=False);commands=bank['commands'][0];nominal=int(bank['choices'][0])
        slots=list(range(len(commands))) if row['role']=='test' else [nominal]
        if source in reuse:
            from dml_pilot.paper_baselines.feature_resume import validate_feature
            previous=reuse[source];old=Path(previous['path'])
            if sha256(old)!=previous['sha256']:raise ValueError('Preserved feature changed')
            if previous['prefix_sha256']!=sha256(directory/'prefix.npz') or previous['bank_sha256']!=sha256(directory/'bank.npz'):
                raise ValueError('Preserved feature inputs changed')
            validate_feature(old,observed=observed,progress=stored['progress'],slots=slots,nominal=nominal)
            out=dest/f'{source}.npz';shutil.copy2(old,out)
            if sha256(out)!=previous['sha256']:raise ValueError('Feature copy changed')
            rows.append({'source':source,'role':row['role'],'sha256':sha256(out),'prefix_sha256':sha256(directory/'prefix.npz'),'bank_sha256':sha256(directory/'bank.npz')})
            status(a,'readout_features',source=source,completed=len(rows),reused_exact_file=True)
            continue
        outputs=[]
        observed_t=torch.from_numpy(observed).to(a.device);executed_t=torch.from_numpy(executed).to(a.device)
        past=past_risk_features(model,observed_t,executed_t)
        for slot in slots:
            f=readout_features(model,observed_t,executed_t,torch.from_numpy(commands[slot:slot+1]).to(a.device),past=past)
            outputs.append(f['predicted'].cpu().numpy())
        out=dest/f'{source}.npz';np.savez_compressed(out,predicted=np.concatenate(outputs),observed=f['observed'].cpu().numpy(),remaining=f['remaining'][0].cpu().numpy(),progress=stored['progress'],slots=np.array(slots),nominal=nominal)
        rows.append({'source':source,'role':row['role'],'sha256':sha256(out),'prefix_sha256':sha256(directory/'prefix.npz'),'bank_sha256':sha256(directory/'bank.npz')})
        status(a,'readout_features',source=source,completed=len(rows))
    if set(reuse)-{r['source'] for r in rows}:raise ValueError('Preserved feature outside the allocated cohort')
    atomic_json(dest/'manifest.json',{'passed':True,'predictor_sha256':receipt['model_sha256'],'sources':rows})
    del model;gc.collect()
    if a.device=='mps':torch.mps.empty_cache()


def readout_data(a,role):
    records=[r for r in source_rows(a) if r['role']==role and r['eligible']]
    if not records:raise ValueError(f'No eligible {role} sources')
    arrays={k:[] for k in ('predicted','observed','remaining','progress')};success=[]
    for row in records:
        path=a.output/'features'/f"{row['source']}.npz"
        manifest=json.loads((a.output/'features/manifest.json').read_text())
        expected=next(r['sha256'] for r in manifest['sources'] if r['source']==row['source'])
        if sha256(path)!=expected:raise ValueError('Readout features changed')
        data=np.load(path,allow_pickle=False)
        for k in arrays:arrays[k].append(data[k][0] if k=='predicted' else data[k])
        success.append(row['success'])
    result={k:torch.from_numpy(np.stack(v)).to(a.device) for k,v in arrays.items()}
    result['success']=torch.tensor(success,device=a.device,dtype=torch.float32)
    result['valid']=torch.ones(result['predicted'].shape[:2],device=a.device,dtype=torch.bool)
    result['observed_valid']=torch.ones(result['observed'].shape[:2],device=a.device,dtype=torch.bool)
    result['sources']=[r['source'] for r in records]
    return result


def head_loss(model,name,data):
    if name=='foresight':return episode_failure_loss(model(data['predicted'],data['valid']),data['success'],data['valid'])
    risk=model.predicted_risk(data['predicted'],data['remaining'],data['valid'])
    progress=model.observed_progress(data['observed'],data['observed_valid'])
    return episode_failure_loss(risk,data['success'],data['valid'])+masked_progress_loss(progress,data['progress'],data['observed_valid'])


def logits(model,name,data):
    return model(data['predicted'],data['valid']) if name=='foresight' else model.predicted_risk(data['predicted'],data['remaining'],data['valid'])


def decision_logits(model,name,data):
    values=[]
    with torch.no_grad():
        for i in range(len(data['predicted'])):
            single={k:data[k][i:i+1] for k in ('predicted','remaining','valid')}
            values.append(float(logits(model,name,single)[0,-1]))
    return np.asarray(values,dtype=np.float32)


def train_heads(a):
    destination=a.output/'heads';destination.mkdir(exist_ok=False)
    train=readout_data(a,'train');validation=readout_data(a,'validation');settings=a.protocol['head_training']
    for name in ('foresight','fierce_inspired'):
        head_device=(getattr(a,'fierce_training_device',None) or a.device) if name=='fierce_inspired' else a.device
        head_train={k:v.to(head_device) if isinstance(v,torch.Tensor) else v for k,v in train.items()}
        head_validation={k:v.to(head_device) if isinstance(v,torch.Tensor) else v for k,v in validation.items()}
        seed(a.protocol['random_seeds'][name]);model=(CausalFailureTransformer(activation='gelu') if name=='foresight' else ProgressRiskEvaluator()).to(head_device)
        optimizer=torch.optim.Adam(model.parameters(),lr=settings['lr'],weight_decay=settings['weight_decay']);best=float('inf');selected=None
        for epoch in range(settings['epochs']):
            model.train();optimizer.zero_grad(set_to_none=True);loss=head_loss(model,name,head_train)
            if not torch.isfinite(loss):raise ValueError('Nonfinite readout loss')
            loss.backward()
            for key,parameter in model.named_parameters():
                if parameter.grad is not None and not torch.isfinite(parameter.grad).all():raise ValueError('Nonfinite readout gradient: '+key)
            optimizer.step();model.eval()
            with torch.no_grad():value=float(episode_failure_loss(logits(model,name,head_validation),head_validation['success'],head_validation['valid']))
            if value<best:
                best=value;selected=epoch+1;save_model(destination/f'{name}.pt',{'model':model.state_dict(),'epoch':selected,'validation_bce':best,'protocol_sha256':sha256(a.config)})
            row={'epoch':epoch+1,'training_objective':float(loss.detach()),'validation_bce':value,'selected_epoch':selected}
            with (destination/f'{name}-training.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
            if (epoch+1)%25==0:status(a,'head_training',method=name,**row)
        atomic_json(destination/f'{name}-complete.json',{'passed':True,'selected_epoch':selected,'validation_bce':best,'model_sha256':sha256(destination/f'{name}.pt'),'train_sources':train['sources'],'validation_sources':validation['sources'],'explicit_training_device':head_device,'all_gradients_finite':True})
        del model,optimizer;gc.collect()
        if a.device=='mps':torch.mps.empty_cache()


def loaded_heads(a):
    models={};hashes={}
    for name in ('foresight','fierce_inspired'):
        path=a.output/'heads'/f'{name}.pt';receipt=json.loads((a.output/'heads'/f'{name}-complete.json').read_text())
        hashes[name]=sha256(path)
        if hashes[name]!=receipt['model_sha256']:raise ValueError('Readout checkpoint changed')
        model=CausalFailureTransformer(activation='gelu') if name=='foresight' else ProgressRiskEvaluator()
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model'],strict=True)
        models[name]=model.to(a.device).eval()
    return models,hashes


def calibrate(a):
    destination=a.output/'calibration';destination.mkdir(exist_ok=False)
    models,hashes=loaded_heads(a);train=readout_data(a,'train');cal=readout_data(a,'calibration');settings=a.protocol['calibration']
    reference=decision_logits(models['foresight'],'foresight',train)
    foresight=decision_logits(models['foresight'],'foresight',cal)
    fierce=decision_logits(models['fierce_inspired'],'fierce_inspired',cal)
    train_success=train['success'].cpu().numpy().astype(bool);cal_success=cal['success'].cpu().numpy().astype(bool)
    if train_success.sum()<2:
        band={'status':'unfitted_insufficient_reference_successes','threshold':None,'reference_count':int(train_success.sum()),'calibration_count':int(cal_success.sum())}
    else:
        band=fit_functional_band(sigmoid(reference[train_success,None]),sigmoid(foresight[cal_success,None]),alpha=settings['alpha'],scale_floor=settings['scale_floor'])
    affine=fit_positive_affine(fierce,1-cal_success.astype(float))
    np.savez_compressed(destination/'raw_scores.npz',reference_sources=train['sources'],reference_logits=reference,reference_success=train_success,calibration_sources=cal['sources'],calibration_success=cal_success,foresight_logits=foresight,fierce_logits=fierce)
    atomic_json(destination/'calibration.json',{'foresight_band':band,'fierce_affine':affine,'model_sha256':hashes,'raw_scores_sha256':sha256(destination/'raw_scores.npz'),'protocol_sha256':sha256(a.config),'selection_rank_unchanged_by_calibration':True,'fixed_query':'last imagined token of nominal known six-command prefix','test_outcomes_seen':False})
    status(a,'calibration_complete',band_status=band['status'],fierce_fitted=affine['fitted'])


def lock_choices(a):
    destination=a.output/'choices';destination.mkdir(exist_ok=False)
    models,hashes=loaded_heads(a);calpath=a.output/'calibration/calibration.json';cal=json.loads(calpath.read_text())
    if hashes!=cal['model_sha256']:raise ValueError('Calibrated models changed')
    feature_manifest=json.loads((a.output/'features/manifest.json').read_text());rows=[]
    for row in source_rows(a):
        if row['role']!='test':continue
        source=row['source'];directory=a.data/'sources'/str(source)
        base={'source':source,'eligible':row['eligible'],'early_success':row['early_success'],'allocated':True,'model_sha256':hashes,'calibration_sha256':sha256(calpath),'protocol_sha256':sha256(a.config),'created_unix':time.time(),'test_outcomes_seen':False}
        if row['eligible']:
            file=a.output/'features'/f'{source}.npz';expected=next(r for r in feature_manifest['sources'] if r['source']==source)
            if sha256(file)!=expected['sha256']:raise ValueError('Test features changed')
            data=np.load(file,allow_pickle=False);bank=np.load(directory/'bank.npz',allow_pickle=False)
            if not np.array_equal(data['slots'],np.arange(a.protocol['candidates'])):raise ValueError('Incomplete scored candidate bank')
            tensors={'predicted':torch.from_numpy(data['predicted']).to(a.device),'remaining':torch.from_numpy(data['remaining'][None].repeat(len(data['slots']),axis=0)).to(a.device)}
            tensors['valid']=torch.ones(tensors['predicted'].shape[:2],device=a.device,dtype=torch.bool)
            scores={}
            with torch.no_grad():
                for name,model in models.items():
                    # Canonical batch-one scoring avoids batch-shape-dependent
                    # MPS roundoff. Reverse order must reproduce exact scores.
                    single=[];reverse={}
                    for slot in range(len(data['slots'])):
                        sliced={k:v[slot:slot+1] for k,v in tensors.items()}
                        single.append(float(logits(model,name,sliced)[0,-1]))
                    for slot in reversed(range(len(data['slots']))):
                        sliced={k:v[slot:slot+1] for k,v in tensors.items()}
                        reverse[slot]=float(logits(model,name,sliced)[0,-1])
                    scores[name]=np.asarray(single,dtype=np.float32)
                    if not np.isfinite(scores[name]).all():raise ValueError('Nonfinite candidate score')
                    np.testing.assert_array_equal(scores[name],np.asarray([reverse[i] for i in range(len(single))],dtype=np.float32))
            choices={'mulligan_min_q32':int(np.argmax(bank['scores'][0])),
                     'foresight_full_prefix_min_risk':int(np.argmin(scores['foresight'])),
                     'fierce_inspired_full_prefix_min_risk':int(np.argmin(scores['fierce_inspired'])),
                     'uniform_one_frozen_random_slot':int(np.random.default_rng(seed_for('visual-local-uniform-v1',source)).integers(32)),'first_proposal':0}
            if choices['mulligan_min_q32']!=int(bank['choices'][0]):raise ValueError('Native min-Q mismatch')
            representatives={};unique={}
            for name,slot in choices.items():
                key=digest(bank['commands'][0,slot]);representatives[name]=unique.setdefault(key,slot)
            base.update(choices=choices,representatives=representatives,selected_command_sha256={name:digest(bank['commands'][0,slot]) for name,slot in choices.items()},
                        logits={k:v.tolist() for k,v in scores.items()},fierce_calibrated_probabilities=calibrated_probabilities(scores['fierce_inspired'],cal['fierce_affine']).tolist(),
                        input_hashes={name:sha256(directory/name) for name in ('prefix.npz','snapshot.pkl','bank.npz','pre_action_lock.json')},features_sha256=sha256(file),exact_readout_candidate_isolation=True)
        else:base['prefix_sha256']=sha256(directory/'prefix.npz')
        path=destination/f'{source}.json';atomic_json(path,base);rows.append({'source':source,'sha256':sha256(path)})
    atomic_json(destination/'manifest.json',{'passed':True,'source_ids':a.protocol['sources']['test'],'locks':rows,'created_unix':time.time(),'test_outcomes_seen':False})
    status(a,'all_test_choices_locked',count=len(rows),test_outcomes_seen=False)


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--device',choices=['cpu','mps','cuda'],required=True)
    p.add_argument('--stage',choices=['encode','predictor','features','heads','calibrate','lock','all'],required=True)
    p.add_argument('--reuse-features',type=Path,help='Verified preserved-attempt receipt; features stage only')
    p.add_argument('--fierce-training-device',choices=['cpu','mps'],help='Explicit FIERCE-inspired head training device; inference still uses --device. Use cpu on the verified local PyTorch/MPS setup.')
    a=p.parse_args();a.protocol=json.loads(a.config.read_text());a.output.mkdir(parents=True,exist_ok=True)
    if a.reuse_features and a.stage!='features':raise ValueError('Feature reuse is limited to the explicit features stage')
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    if a.device=='mps' and not torch.backends.mps.is_available():raise RuntimeError('MPS requested but unavailable; no silent fallback')
    root=Path(__file__).resolve().parents[1]
    identity={'protocol_sha256':sha256(a.config),'collection_sha256':sha256(a.data/'collection.json'),
              'device':a.device,'fierce_training_device':a.fierce_training_device or a.device,'torch':torch.__version__,'implicit_cpu_fallback':os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK','0')!='0',
              'code':{str(p.relative_to(root)):sha256(p) for p in list((root/'src/dml_pilot/paper_baselines').glob('*.py'))+[Path(__file__).resolve(),root/'scripts/mulligan_runtime.py']}}
    if identity['implicit_cpu_fallback']:raise ValueError('Implicit MPS fallback is not permitted')
    atomic_json(a.output/f'invocation-{a.stage}-{time.time_ns()}.json',identity)
    try:
        for name,fn in [('encode',encode),('predictor',train_predictor),('features',features),('heads',train_heads),('calibrate',calibrate),('lock',lock_choices)]:
            if a.stage in ('all',name):fn(a)
        status(a,'requested_stages_complete',requested=a.stage,test_outcomes_seen=False)
    except BaseException as error:
        atomic_json(a.output/f'failure-{a.stage}-{int(time.time())}.json',{'type':type(error).__name__,'error':str(error)})
        raise
if __name__=='__main__':main()
