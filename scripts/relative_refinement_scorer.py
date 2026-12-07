"""Source-balanced paired improvement ridge on frozen imagined consequences.

The original inspected 40-source cohort is retrospective development. Runtime
accepts only the frozen pre-action score feature bank, never continuation labels.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.linalg import eigh

PARENT_AUDIT_SHA256 = '0c0669eb528c34ed69c7bde1fc11b6238e4ac15e6b66e24a9506ff8a35b21876'
DEVELOPMENT_IDS = list(range(69000,69008)) + list(range(69100,69132))
EVALUATION_IDS = list(range(69200,69264))
LAMBDAS = (1e-6,1e-4,1e-2,1.0)
CV_SEED, CV_FOLDS, SCALE_FLOOR = 2026120603, 8, 1e-6
DIM = 1408


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''): h.update(block)
    return h.hexdigest()


def read(path): return json.loads(Path(path).read_text())
def write(path,value):
    with Path(path).open('x') as f: json.dump(value,f,indent=2,allow_nan=False); f.write('\n')


def array_sha(a):
    a=np.ascontiguousarray(a)
    return hashlib.sha256(json.dumps([a.dtype.str,list(a.shape)]).encode()+b'\0'+a.tobytes()).hexdigest()


def features_from_scores(scored):
    """Use only six imagined consequences (61..66), excluding the causal past."""
    x=np.asarray(scored['predicted_features'])
    steps=np.asarray(scored['predicted_steps'])
    if x.shape!=(18,26,DIM) or not np.array_equal(steps,np.arange(41,67)):
        raise ValueError('Require fixed18x26x1408 pre-action imagination and steps41..66')
    if not np.isfinite(x).all(): raise ValueError('Nonfinite pre-action imagined features')
    return x[:,-6:,:].astype(np.float64).mean(axis=1)


def source_weights(representatives):
    reps=np.asarray(representatives)
    if reps.ndim!=2 or reps.shape[1]!=18 or not np.issubdtype(reps.dtype,np.integer):
        raise ValueError('Require18-slot representative maps')
    n=len(reps)
    if n==0: raise ValueError('No training sources')
    weights=np.zeros(reps.shape,np.float64)
    for i,row in enumerate(reps):
        if np.any(row<0) or np.any(row>np.arange(18)) or not np.array_equal(row[row],row):
            raise ValueError('Invalid executable representative mapping')
        unique=np.flatnonzero(row==np.arange(18))
        weights[i,unique]=1.0/(n*len(unique))
    return weights


def fit_scaler(phi,representatives,scale_floor=SCALE_FLOOR):
    """Fit to this training split only, with equal mass for each source."""
    x=np.asarray(phi,np.float64); w=source_weights(representatives)
    if x.ndim!=3 or x.shape[:2]!=w.shape or not np.isfinite(x).all():
        raise ValueError('Invalid training feature bank')
    w=w/w.sum()
    mean=np.einsum('nk,nkd->d',w,x)
    variance=np.einsum('nk,nkd->d',w,(x-mean)**2)
    scale=np.maximum(np.sqrt(np.maximum(variance,0)),scale_floor)
    return mean,scale,w


def ridge_path(x,y,weights,lambdas=LAMBDAS,intercept=False):
    """Minimize sum_i w_i(y_i-b-x_i w)^2 + lambda*||w||^2."""
    x,y,weights=np.asarray(x,np.float64),np.asarray(y,np.float64),np.asarray(weights,np.float64)
    if x.ndim!=2 or y.shape!=(len(x),) or weights.shape!=y.shape or np.any(weights<=0):
        raise ValueError('Invalid ridge rows or positive weights')
    if not all(np.isfinite(a).all() for a in (x,y,weights)): raise ValueError('Nonfinite ridge input')
    weights=weights/weights.sum()
    xm=np.einsum('n,nd->d',weights,x) if intercept else np.zeros(x.shape[1])
    ym=float(np.einsum('n,n->',weights,y)) if intercept else 0.0
    root=np.sqrt(weights); a=(x-xm)*root[:,None]; b=(y-ym)*root
    gram=np.einsum('nd,md->nm',a,a,optimize=False)
    eigenvectors=None
    values,eigenvectors=eigh(gram,check_finite=True,driver='evr')
    if values.min() < -1e-9*max(1.0,float(values.max())): raise ValueError('Ridge Gram matrix is not PSD')
    values=np.maximum(values,0)
    projected=np.einsum('ni,n->i',eigenvectors,b,optimize=False)
    output={}
    for lam in lambdas:
        if not np.isfinite(lam) or lam<=0: raise ValueError('Positive fixed ridge lambda required')
        dual=np.einsum('ni,i->n',eigenvectors,projected/(values+lam),optimize=False)
        coef=np.einsum('nd,n->d',a,dual,optimize=False)
        bias=ym-float(np.einsum('d,d->',xm,coef)) if intercept else 0.0
        if not np.isfinite(coef).all() or not np.isfinite(bias): raise ValueError('Nonfinite ridge fit')
        output[float(lam)]=(coef,bias)
    return output


def fit_models(phi,success_mean,representatives,lambdas=LAMBDAS):
    mean,scale,weights=fit_scaler(phi,representatives)
    valid=weights>0
    relative=(phi-phi[:,0:1])/scale
    absolute=(phi-mean)/scale
    relative_target=success_mean-success_mean[:,0:1]
    rel=ridge_path(relative[valid],relative_target[valid],weights[valid],lambdas,False)
    absolute_models=ridge_path(absolute[valid],success_mean[valid],weights[valid],lambdas,True)
    return {'mean':mean,'scale':scale,'row_weights':weights,'relative':rel,'absolute':absolute_models}


def predict(phi,mean,scale,weight_relative,weight_absolute,bias_absolute):
    x=np.asarray(phi,np.float64)
    if x.ndim not in (2,3) or x.shape[-2]!=18 or x.shape[-1]!=len(mean): raise ValueError('Invalid inference features')
    # Center features first, preventing cancellation of two large fitted values.
    relative=np.einsum('...d,d->...',(x-x[...,0:1,:])/scale,weight_relative,optimize=False)
    relative[...,0]=0.0
    absolute=np.einsum('...d,d->...',(x-mean)/scale,weight_absolute,optimize=False)+float(bias_absolute)
    if not np.isfinite(relative).all() or not np.isfinite(absolute).all(): raise ValueError('Nonfinite inference')
    return relative,absolute


def folds(source_ids):
    ids=np.asarray(source_ids)
    if len(ids)!=40 or len(set(ids.tolist()))!=40: raise ValueError('Require all40 distinct development sources')
    order=np.random.default_rng(CV_SEED).permutation(len(ids))
    return [np.sort(x) for x in np.array_split(order,CV_FOLDS)]


def select_lambdas(phi,success_mean,representatives,source_ids):
    records=[]; losses={target:{float(lam):[] for lam in LAMBDAS} for target in ('relative','absolute')}
    for number,heldout in enumerate(folds(source_ids)):
        train=np.setdiff1d(np.arange(len(source_ids)),heldout)
        fitted=fit_models(phi[train],success_mean[train],representatives[train])
        normal=(phi[heldout]-fitted['mean'])/fitted['scale']
        diff=(phi[heldout]-phi[heldout,0:1])/fitted['scale']
        ys={'absolute':success_mean[heldout],
            'relative':success_mean[heldout]-success_mean[heldout,0:1]}
        fold_losses={}
        for target,features in [('relative',diff),('absolute',normal)]:
            fold_losses[target]={}
            for lam,(coef,bias) in fitted[target].items():
                predictions=np.einsum('nkd,d->nk',features,coef,optimize=False)+bias
                per_source=[]
                for row,index in enumerate(heldout):
                    unique=np.flatnonzero(representatives[index]==np.arange(18))
                    per_source.append(float(np.mean((predictions[row,unique]-ys[target][row,unique])**2)))
                losses[target][lam].extend(per_source)
                fold_losses[target][str(lam)]={'source_mse':per_source,'mean_mse':float(np.mean(per_source))}
        records.append({'fold':number,'training_source_ids':np.asarray(source_ids)[train].tolist(),
            'heldout_source_ids':np.asarray(source_ids)[heldout].tolist(),
            'scaler_mean_sha256':array_sha(fitted['mean']),'scaler_scale_sha256':array_sha(fitted['scale']),
            'model_hashes':{target:{str(lam):{'weight_sha256':array_sha(v[0]),'bias':v[1]}
                                   for lam,v in fitted[target].items()} for target in ('relative','absolute')},
            'losses':fold_losses})
    summary={target:{str(lam):float(np.mean(v)) for lam,v in by_lambda.items()} for target,by_lambda in losses.items()}
    selected={target:min(LAMBDAS,key=lambda lam:(summary[target][str(lam)],-lam)) for target in losses}
    return selected,{'folds':records,'mean_source_mse':summary,'selected_lambdas':selected,
        'seed':CV_SEED,'fold_count':CV_FOLDS,'lambdas':list(LAMBDAS),
        'tie_rule':'Strict equal mean source MSE chooses larger lambda',
        'interpretation':'Retrospective development selection; not fresh performance.'}


def validate_training_protocol(protocol):
    p=protocol['relative_scorer_training']
    expected={'development_source_ids':DEVELOPMENT_IDS,'evaluation_source_ids':EVALUATION_IDS,
        'cv_folds':CV_FOLDS,'cv_seed':CV_SEED,'ridge_lambdas':list(LAMBDAS),'scale_floor':SCALE_FLOOR,
        'source_balanced':True,'unique_executables_only':True,
        'feature_definition':'mean_predicted_features_steps_61_66','parent_audit_sha256':PARENT_AUDIT_SHA256}
    for key,value in expected.items():
        if p.get(key)!=value: raise ValueError('Frozen training recipe mismatch: '+key)
    return p


def load_development(run,parent_audit):
    if sha(parent_audit)!=PARENT_AUDIT_SHA256: raise ValueError('Wrong passed parent audit')
    parent=read(parent_audit)
    if not(parent['passed'] and parent['scientific_verification_complete']): raise ValueError('Parent verification incomplete')
    rows={k:[] for k in ('phi','success_mean','successes','outcomes','representatives','source_ids','future_count','early_success')}
    hashes={}
    for source in DEVELOPMENT_IDS:
        role='dev' if source<69100 else 'fresh'; expected_futures=4 if role=='dev' else 8
        folder=Path(run)/role/str(source)
        for name in ('scores.npz','outcomes.npz','executable-bank.npz','complete.json','choice-lock.json'):
            path=folder/name; key=path.relative_to(run).as_posix(); hashes[key]=sha(path)
            if hashes[key]!=parent['raw_inventory'][key]: raise ValueError('Changed audited development input: '+key)
        complete=read(folder/'complete.json')
        if not complete['complete'] or complete['source']!=source or complete['role']!=role:
            raise ValueError('Development receipt identity')
        if complete['futures']!=list(range(100,100+expected_futures)): raise ValueError('Development futures changed')
        if complete['early_success']:
            raise ValueError('Known audited training cohort has no early successes; unexpected missing pre-action source')
        with np.load(folder/'scores.npz',allow_pickle=False) as z: phi=features_from_scores(z)
        with np.load(folder/'outcomes.npz',allow_pickle=False) as z: y=z['success'].copy()
        with np.load(folder/'executable-bank.npz',allow_pickle=False) as z:
            reps=z['representatives'].copy();commands=z['commands'].copy()
        if y.shape!=(18,expected_futures) or not np.isin(y,[0,1]).all(): raise ValueError('Incomplete development outcome bank')
        source_weights(reps[None])
        if not np.array_equal(y,y[reps]) or not np.array_equal(phi,phi[reps]) or not np.array_equal(commands,commands[reps]):
            raise ValueError('Duplicate executable consistency')
        exact=[min(j for j in range(i+1) if commands[i].tobytes()==commands[j].tobytes()) for i in range(18)]
        if reps.tolist()!=exact: raise ValueError('Incorrect executable deduplication')
        padded=np.zeros((18,8),bool);padded[:,:expected_futures]=y
        values={'phi':phi,'success_mean':y.mean(1),'successes':y.sum(1),'outcomes':padded,
                'representatives':reps,'source_ids':source,'future_count':expected_futures,'early_success':False}
        for key,value in values.items(): rows[key].append(value)
    arrays={k:np.asarray(v) for k,v in rows.items()}
    arrays['row_weights']=source_weights(arrays['representatives'])
    return arrays,hashes


class FrozenRelativeScorer:
    def __init__(self,model_dir,expected_manifest_sha256):
        self.directory=Path(model_dir); self.manifest_sha256=sha(self.directory/'manifest.json')
        if self.manifest_sha256!=expected_manifest_sha256: raise ValueError('Relative scorer manifest hash changed')
        self.manifest=read(self.directory/'manifest.json')
        if self.manifest.get('schema')!='dml-relative-refinement-model-v1' or not self.manifest.get('training_complete'):
            raise ValueError('Relative scorer is not frozen and complete')
        if (self.manifest['development_source_ids']!=DEVELOPMENT_IDS or self.manifest['evaluation_source_ids']!=EVALUATION_IDS
                or not self.manifest['source_role_reclassification']): raise ValueError('Training/evaluation identities changed')
        self.model_sha256=sha(self.directory/'model.npz')
        if self.model_sha256!=self.manifest['files']['model.npz']: raise ValueError('Relative model bytes changed')
        if self.manifest['source_hashes']['relative_refinement_scorer.py']!=sha(__file__): raise ValueError('Scorer implementation changed')
        with np.load(self.directory/'model.npz',allow_pickle=False) as z: self.model={k:z[k].copy() for k in z.files}
        for k in ('mean','scale','weight_relative','weight_absolute'):
            if self.model[k].shape!=(DIM,) or not np.isfinite(self.model[k]).all(): raise ValueError('Invalid model vector '+k)
        if np.any(self.model['scale']<SCALE_FLOOR) or not np.isfinite(self.model['bias_absolute']).all(): raise ValueError('Invalid scaler/intercept')
    def score(self,scored):
        phi=features_from_scores(scored)
        relative,absolute=predict(phi,self.model['mean'],self.model['scale'],self.model['weight_relative'],
                                  self.model['weight_absolute'],self.model['bias_absolute'])
        return {'scores_relative':relative,'scores_absolute':absolute,'receipt':{
            'manifest_sha256':self.manifest_sha256,'model_sha256':self.model_sha256,
            'training_performed':False,'continuation_outcomes_are_inputs':False,'nominal_reference_slot':0,
            'scorer_source_sha256':sha(__file__),'feature_definition':'mean_predicted_features_steps_61_66',
            'feature_sha256':array_sha(phi),'unconstrained_regression_scores':True}}


def check_model(directory,expected):
    frozen=FrozenRelativeScorer(directory,expected)
    for name,value in frozen.manifest['files'].items():
        if sha(Path(directory)/name)!=value: raise ValueError('Frozen payload changed: '+name)
    with np.load(Path(directory)/'prediction-fixtures.npz',allow_pickle=False) as z:
        relative,absolute=predict(z['phi'],frozen.model['mean'],frozen.model['scale'],frozen.model['weight_relative'],
                                  frozen.model['weight_absolute'],frozen.model['bias_absolute'])
        if not np.allclose(relative,z['scores_relative'],atol=1e-10,rtol=1e-10): raise ValueError('Relative portable fixture mismatch')
        if not np.allclose(absolute,z['scores_absolute'],atol=1e-10,rtol=1e-10): raise ValueError('Absolute portable fixture mismatch')
        if not np.array_equal(relative[:,0],np.zeros(len(relative))): raise ValueError('Nominal must be exactlyzero')
    return {'passed':True,'source_banks':len(relative),'manifest_sha256':expected,'model_sha256':frozen.model_sha256}


def train(run,parent_audit,protocol_path,output):
    output=Path(output)
    if output.exists(): raise FileExistsError('Preserve prior training: '+str(output))
    protocol=read(protocol_path);recipe=validate_training_protocol(protocol)
    arrays,hashes=load_development(Path(run),Path(parent_audit))
    selected,cv=select_lambdas(arrays['phi'],arrays['success_mean'],arrays['representatives'],arrays['source_ids'])
    fitted=fit_models(arrays['phi'],arrays['success_mean'],arrays['representatives'],sorted(set(selected.values())))
    wr,_=fitted['relative'][selected['relative']];wa,bias=fitted['absolute'][selected['absolute']]
    rel,ab=predict(arrays['phi'],fitted['mean'],fitted['scale'],wr,wa,bias)
    for i,reps in enumerate(arrays['representatives']):
        if not np.array_equal(rel[i],rel[i,reps]) or not np.array_equal(ab[i],ab[i,reps]): raise ValueError('Duplicate inference differs')
    for name,value in hashes.items():
        if sha(Path(run)/name)!=value: raise ValueError('Training input changed')
    output.mkdir(parents=True)
    np.savez_compressed(output/'model.npz',mean=fitted['mean'],scale=fitted['scale'],weight_relative=wr,
        weight_absolute=wa,bias_absolute=np.asarray(bias),lambda_relative=selected['relative'],
        lambda_absolute=selected['absolute'],scale_floor=SCALE_FLOOR)
    np.savez_compressed(output/'training-arrays.npz',**arrays)
    np.savez_compressed(output/'prediction-fixtures.npz',phi=arrays['phi'],scores_relative=rel,scores_absolute=ab,
        source_ids=arrays['source_ids'],representatives=arrays['representatives'])
    write(output/'cv-results.json',cv)
    manifest={'schema':'dml-relative-refinement-model-v1','created_unix':time.time(),'training_complete':True,
        'development_source_ids':DEVELOPMENT_IDS,'evaluation_source_ids':EVALUATION_IDS,
        'source_role_reclassification':True,'prior_fresh_cohort_is_now_retrospective_development':True,
        'original_pilot_results_unchanged':True,'fresh_evaluation_observed':False,
        'excluded_training_early_success_ids':[],'training_sources':len(DEVELOPMENT_IDS),
        'feature_definition':recipe['feature_definition'],'feature_dimension':DIM,
        'relative_target':'mean over paired futures of success(candidate)-success(nominal)',
        'absolute_target':'mean over same paired futures of success(candidate)',
        'loss':'source-balanced unique-executable weighted MSE + lambda * squared_weight_norm',
        'absolute_intercept':'unpenalized weighted centering','relative_intercept':0.0,
        'selected_lambdas':selected,'training_protocol':recipe,'parent_audit_sha256':sha(parent_audit),
        'protocol_sha256':sha(protocol_path),'source_hashes':{'relative_refinement_scorer.py':sha(__file__)},
        'input_hashes':hashes,'source_role_note':'The 8 former dev + 32 formerly fresh inspected pilot states are development only for this new study.',
        'files':{name:sha(output/name) for name in ('model.npz','training-arrays.npz','prediction-fixtures.npz','cv-results.json')}}
    write(output/'manifest.json',manifest)
    return check_model(output,sha(output/'manifest.json'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('run','parent-audit','protocol','output','check-model'): p.add_argument('--'+name,type=Path)
    p.add_argument('--expected-manifest-sha256')
    a=p.parse_args()
    if a.check_model:
        if not a.expected_manifest_sha256: p.error('--expected-manifest-sha256 required')
        result=check_model(a.check_model,a.expected_manifest_sha256)
    else:
        if any(getattr(a,name) is None for name in ('run','parent_audit','protocol','output')): p.error('Training requires --run --parent-audit --protocol --output')
        result=train(a.run,a.parent_audit,a.protocol,a.output)
    print(json.dumps(result,allow_nan=False))


if __name__=='__main__': main()
