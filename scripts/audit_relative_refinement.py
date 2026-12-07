"""Independent inference and whole-source statistics for relative refinement.

This module imports no training or production scorer implementation. Existing
frozen visual/native heads, physical construction and replay are verified by
audit_policy_refinement_pilot; this adds the explicitly new learned readouts.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import types

import numpy as np
from audit_policy_refinement import (BANKS, bootstrap_summary, conditional_concordance,
                                     summarize, validate_arrays)

SCHEMA = 'dml-relative-refinement-v1'
ALLOCATIONS = {'engineering': [66990, 66991], 'dev': [], 'fresh': list(range(69200, 69264))}
DEVELOPMENT = list(range(69000, 69008)) + list(range(69100, 69132))
BOOTSTRAP_SEED = 2026120604
BOOTSTRAP_DRAWS = 10000
MODEL_ATOL = MODEL_RTOL = 1e-10


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024**2), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def validate_protocol(config):
    require(config['schema']==SCHEMA and config['sources']==ALLOCATIONS, 'Exact new 64-source allocation')
    require(config['futures']=={'dev':list(range(100,104)), 'fresh':list(range(100,108))}, 'Fixed paired streams')
    require(config['bootstrap_draws']==BOOTSTRAP_DRAWS and config['bootstrap_seed']==BOOTSTRAP_SEED
            and config['primary']=='relative_minus_nominal' and config['order_check_sources']==[69200,69232],
            'Frozen new estimand/bootstrap/replay checks')
    require(config['paths']['relative_model_bundle']=='relative-model', 'Declared new frozen-model location')
    digest=config['relative_model_manifest_sha256']
    require(isinstance(digest,str) and len(digest)==64 and all(c in '0123456789abcdef' for c in digest),
            'New frozen model manifest hash required')
    require(config['visual_transformer_backend']=='torch_2_11_cuda_tanh_ffn', 'Declared CUDA Transformer reference')


def additional_choices(scores):
    result={}
    for name in ('relative','absolute'):
        x=np.asarray(scores['scores_'+name])
        require(x.shape==(18,) and x.dtype==np.float64 and np.isfinite(x).all(), 'Finite float64 new scores')
        if name=='relative': require(x[0]==0., 'Nominal relative improvement must be exactly zero')
        for family, slots in [('union',range(18)),('endpoint',[0,1,*range(2,10)]),('bend',[0,1,*range(10,18)])]:
            # Global logical-slot tie order, independent of proposal enumeration.
            selected=sorted(slots, key=lambda i:(-float(x[i]),i))[0]
            result[name if family=='union' else family+'_'+name]=selected
    return result


def independent_predictions(predicted, model):
    p=np.asarray(predicted)
    require(p.shape==(18,26,1408) and np.isfinite(p).all(), 'All causal imagined features required')
    # Explicit scalar-time sum is independent from the producer's mean/reduction.
    feature=np.zeros((18,1408),dtype=np.float64)
    for step in range(20,26): feature += p[:,step].astype(np.float64)
    feature /= 6.
    relative=np.empty(18,dtype=np.float64);absolute=np.empty(18,dtype=np.float64)
    for slot in range(18):
        relative[slot]=np.sum(((feature[slot]-feature[0])/model['scale'])*model['weight_relative'],dtype=np.float64)
        absolute[slot]=np.sum(((feature[slot]-model['mean'])/model['scale'])*model['weight_absolute'],dtype=np.float64)+float(model['bias_absolute'])
    relative[0]=0.
    return {'scores_relative':relative,'scores_absolute':absolute}


def audit_training_model(directory, development_run=None, parent_audit=None):
    """Independently verify cached targets, scaling and the fitted ridge equations.

    Optional raw binding is the local pre-submission check. The node repeats the
    compact cached-data/parameter check on the same immutable model files.
    """
    directory=Path(directory);manifest=read(directory/'manifest.json')
    require(manifest['development_source_ids']==DEVELOPMENT and
            manifest['evaluation_source_ids']==ALLOCATIONS['fresh'], 'Exact disjoint training identity')
    for name in ('model.npz','training-arrays.npz','cv-results.json'):
        require(sha(directory/name)==manifest['files'][name], 'Training asset hash: '+name)
    with np.load(directory/'model.npz',allow_pickle=False) as z:model={k:z[k].copy() for k in z.files}
    with np.load(directory/'training-arrays.npz',allow_pickle=False) as z:data={k:z[k].copy() for k in z.files}
    require(data['source_ids'].tolist()==DEVELOPMENT and data['phi'].shape==(40,18,1408), 'Complete feature source bank')
    phi=np.asarray(data['phi'],dtype=np.float64);y=np.asarray(data['success_mean'],dtype=np.float64)
    count=np.asarray(data['future_count']);reps=np.asarray(data['representatives']);early=np.asarray(data['early_success'])
    require(np.isfinite(phi).all() and y.shape==(40,18) and np.isfinite(y).all() and early.dtype==bool and early.shape==(40,),
            'Finite training features and source accounting')
    require(count.tolist()==[4]*8+[8]*32 and data['outcomes'].shape==(40,18,8)
            and data['outcomes'].dtype==bool, 'Recorded development future counts')
    require(reps.shape==(40,18) and reps.dtype.kind in 'iu' and np.all(reps>=0) and np.all(reps<=np.arange(18)),
            'Canonical training representatives')
    expected_weights=np.zeros((40,18),dtype=np.float64);eligible=int((~early).sum())
    require(eligible>0,'Nonempty eligible training cohort')
    for i in range(40):
        require(np.array_equal(reps[i,reps[i]],reps[i]),'Direct canonical training representatives')
        observed=data['outcomes'][i,:,:count[i]]
        require(not data['outcomes'][i,:,count[i]:].any(), 'No labels beyond allocated futures')
        require(np.array_equal(data['successes'][i],observed.sum(1)) and
                np.array_equal(y[i],observed.sum(1)/count[i]), 'Exact development mean-success labels')
        require(np.array_equal(observed,observed[reps[i]]) and np.array_equal(phi[i],phi[i,reps[i]]),
                'Duplicate development commands have identical features and labels')
        require(not early[i] or observed.all(), 'Early training successes accounted')
        if not early[i]:
            unique=sorted(set(reps[i].tolist()))
            expected_weights[i,unique]=1/(eligible*len(unique))
    weights=np.asarray(data['row_weights'],dtype=np.float64)
    require(weights.shape==(40,18) and np.allclose(weights,expected_weights,atol=1e-15,rtol=0),
            'Equal source weight and unique-executable candidate weight')
    weights=weights/weights.sum()
    mean=np.einsum('nkd,nk->d',phi,weights,optimize=False)
    variance=np.einsum('nkd,nk->d',(phi-mean)**2,weights,optimize=False)
    floor=float(model['scale_floor']);require(floor==1e-6, 'Frozen training scale floor')
    scale=np.maximum(np.sqrt(variance),floor)
    require(np.allclose(model['mean'],mean,atol=1e-10,rtol=1e-10) and
            np.allclose(model['scale'],scale,atol=1e-10,rtol=1e-10), 'Development-only weighted scaler')
    diagnostics={}
    cv=read(directory/'cv-results.json')
    require(cv['seed']==2026120603 and cv['fold_count']==8 and cv['lambdas']==[1e-6,1e-4,1e-2,1.],
            'Frozen source-heldout CV specification')
    folds=cv['folds'];require(len(folds)==8,'All fixed source-heldout folds')
    groups=np.array_split(np.random.default_rng(2026120603).permutation(40),8)
    accumulated={target:{value:[] for value in cv['lambdas']} for target in ('relative','absolute')}
    for number,(fold,group) in enumerate(zip(folds,groups)):
        held=sorted(DEVELOPMENT[int(i)] for i in group)
        train=sorted(set(DEVELOPMENT)-set(held))
        require(fold['fold']==number and fold['heldout_source_ids']==held and fold['training_source_ids']==train,
                'Exact source-isolated CV allocation')
        for target in accumulated:
            for value in cv['lambdas']:
                record=fold['losses'][target][str(value)]
                losses=np.asarray(record['source_mse'],dtype=np.float64)
                require(losses.shape==(len(held),) and np.isfinite(losses).all() and (losses>=0).all(),
                        'One finite heldout MSE per source')
                require(np.isclose(record['mean_mse'],losses.mean(),atol=1e-14,rtol=1e-14),'Fold source-loss aggregation')
                accumulated[target][value].extend(losses.tolist())
    for target in accumulated:
        for value,values in accumulated[target].items():
            require(np.isclose(cv['mean_source_mse'][target][str(value)],np.mean(values),atol=1e-14,rtol=1e-14),
                    'Whole-source CV loss aggregation')
    selected=cv['selected_lambdas']
    require(selected==manifest['selected_lambdas'], 'Selected lambdas bound in manifest')
    for target in ('relative','absolute'):
        ridge=float(model['lambda_'+target]);require(ridge==selected[target], 'Selected model regularization')
        losses={float(k):float(v) for k,v in cv['mean_source_mse'][target].items()}
        require(set(losses)=={1e-6,1e-4,1e-2,1.} and np.isfinite(list(losses.values())).all(), 'All CV losses retained')
        require(ridge==min(losses,key=lambda value:(losses[value],-value)), 'CV MSE choice with stronger-ridge tie')
        x=(phi-phi[:,0:1])/scale if target=='relative' else (phi-mean)/scale
        label=y-y[:,0:1] if target=='relative' else y
        w=np.asarray(model['weight_'+target],dtype=np.float64)
        bias=0. if target=='relative' else float(model['bias_absolute'])
        prediction=np.einsum('nkd,d->nk',x,w,optimize=False)+bias
        residual=prediction-label
        gradient=np.einsum('nkd,nk->d',x,weights*residual,optimize=False)+ridge*w
        grad_max=float(np.max(np.abs(gradient)))
        require(np.isfinite(prediction).all() and grad_max<=1e-8, 'Independent ridge normal equations: '+target)
        intercept_gradient=float(np.sum(weights*residual))
        if target=='absolute':require(abs(intercept_gradient)<=1e-10,'Independent absolute intercept equation')
        diagnostics[target]={'lambda':ridge,'normal_equation_max_absolute_error':grad_max,
            'intercept_gradient':intercept_gradient,'weighted_training_mse':float(np.sum(weights*residual**2))}
    raw_count=0
    if development_run is not None or parent_audit is not None:
        require(development_run is not None and parent_audit is not None,'Both raw data and parent audit required')
        development_run=Path(development_run);parent_audit=Path(parent_audit)
        require(sha(parent_audit)=='0c0669eb528c34ed69c7bde1fc11b6238e4ac15e6b66e24a9506ff8a35b21876',
                'Verified original audit identity')
        parent=read(parent_audit);require(parent['passed'] and parent['scientific_verification_complete'],'Parent fully verified')
        for i,source in enumerate(DEVELOPMENT):
            role='dev' if source<69100 else 'fresh';folder=development_run/role/str(source)
            for filename in ('scores.npz','outcomes.npz','executable-bank.npz','complete.json'):
                relative=str((folder/filename).relative_to(development_run))
                require(sha(folder/filename)==parent['raw_inventory'][relative],'Parent training input hash: '+relative)
                raw_count+=1
            record=read(folder/'complete.json');require(bool(record['early_success'])==bool(early[i]),'Early label binding')
            with np.load(folder/'outcomes.npz',allow_pickle=False) as z:
                require(np.array_equal(z['success'],data['outcomes'][i,:,:count[i]]),'Raw paired target binding')
            with np.load(folder/'scores.npz',allow_pickle=False) as z:
                values=np.zeros((18,1408),dtype=np.float64)
                for step in range(20,26):values+=z['predicted_features'][:,step].astype(np.float64)
                values/=6
                require(np.array_equal(values,phi[i]),'Raw six-imagined-token feature binding')
            with np.load(folder/'executable-bank.npz',allow_pickle=False) as z:
                require(np.array_equal(z['representatives'],reps[i]),'Raw exact-dedup binding')
    return {'passed':True,'development_sources':40,'fresh_source_overlap':False,'independent_raw_files_checked':raw_count,
            'model_sha256':sha(directory/'model.npz'),'manifest_sha256':sha(directory/'manifest.json'),
            'normal_equations':diagnostics,'training_arrays_sha256':sha(directory/'training-arrays.npz'),
            'cv_results_sha256':sha(directory/'cv-results.json'),'auditor_sha256':sha(__file__),
            'cv_check_scope':'Exact heldout source allocation, recorded-loss aggregation and regularization selection; individual CV fits are not independently refit here.'}


class IndependentRelativeScorer:
    def __init__(self,bundle,config,run_lock):
        self.directory=Path(bundle)/config['paths']['relative_model_bundle']
        self.manifest_sha256=sha(self.directory/'manifest.json')
        require(self.manifest_sha256==config['relative_model_manifest_sha256'], 'Frozen new-model manifest identity')
        self.manifest=read(self.directory/'manifest.json')
        require(self.manifest['schema']=='dml-relative-refinement-model-v1' and self.manifest['training_complete'] is True
                and self.manifest['source_role_reclassification'] is True, 'Explicit completed development training')
        require(self.manifest['development_source_ids']==DEVELOPMENT and
                self.manifest['evaluation_source_ids']==ALLOCATIONS['fresh'], 'Disjoint exact development/fresh identities')
        require(set(DEVELOPMENT).isdisjoint(ALLOCATIONS['fresh']), 'No fresh outcome leakage into training')
        require(np.isfinite(self.manifest['created_unix']) and
                self.manifest['created_unix']<=run_lock['created_unix'], 'Model frozen before run lock')
        require('model.npz' in self.manifest['files'], 'Model file manifest binding')
        for name,digest in self.manifest['files'].items():
            path=(self.directory/name).resolve()
            require(path.is_relative_to(self.directory.resolve()) and path.is_file(), 'Model manifest path containment')
            require(sha(path)==digest, 'New-model asset identity: '+name)
            relative=str(path.relative_to(Path(bundle).resolve()))
            require(run_lock['staging_asset_hashes'].get(relative)==digest, 'Run lock binds new model asset: '+name)
        require(run_lock['staging_asset_hashes'].get(str((self.directory/'manifest.json').relative_to(bundle)))==self.manifest_sha256,
                'Run lock binds new model manifest')
        with np.load(self.directory/'model.npz',allow_pickle=False) as z:
            self.model={k:z[k].copy() for k in z.files}
        required={'mean','scale','weight_relative','weight_absolute','bias_absolute'}
        require(required<=set(self.model), 'New ridge parameter fields')
        for name in required-{'bias_absolute'}:
            require(self.model[name].shape==(1408,) and self.model[name].dtype==np.float64
                    and np.isfinite(self.model[name]).all(), 'Finite float64 parameter: '+name)
        require(np.asarray(self.model['bias_absolute']).size==1 and np.isfinite(self.model['bias_absolute']).all(), 'Absolute intercept')
        require((self.model['scale']>0).all(), 'Strictly positive development-only scaling')
        self.model_sha256=self.manifest['files']['model.npz']
        self.scorer_sha256=run_lock['source_hashes']['scripts/relative_refinement_scorer.py']
        require(self.manifest['source_hashes']['relative_refinement_scorer.py']==self.scorer_sha256,
                'Training and runtime new-scorer source identity')
        require(self.manifest['training_protocol']==config['relative_scorer_training'], 'Frozen full training recipe')
        self.training_audit=audit_training_model(self.directory)

    def verify(self,scores,receipt,reps):
        info=receipt['relative_scorer']
        require(info['manifest_sha256']==self.manifest_sha256 and info['model_sha256']==self.model_sha256
                and info['scorer_source_sha256']==self.scorer_sha256, 'Pre-action new-scorer identity')
        require(info['training_performed'] is False and info['continuation_outcomes_are_inputs'] is False
                and info['nominal_reference_slot']==0, 'Frozen causal relative scorer')
        expected=independent_predictions(scores['predicted_features'],self.model)
        errors={}
        for key,value in expected.items():
            actual=np.asarray(scores[key])
            require(actual.shape==(18,) and actual.dtype==np.float64 and np.isfinite(actual).all()
                    and np.allclose(actual,value,atol=MODEL_ATOL,rtol=MODEL_RTOL),'Independent relative/absolute readout: '+key)
            require(np.array_equal(actual,actual[np.asarray(reps)]), 'Exact duplicate new scores')
            errors[key]=float(np.max(np.abs(actual-value)))
        require(scores['scores_relative'][0]==0., 'Exact nominal improvement anchor')
        additional_choices(scores)
        return errors


def cuda_references(run):
    """Separate namespaces preserve the standalone FIERCE erf adapter."""
    import dml_pilot.paper_baselines.numpy_visual_heads as heads
    packages=(Path(run)/'receipts/packages.txt').read_text().splitlines()
    hardware=read(Path(run)/'receipts/backbone.json')
    require('torch==2.11.0+cu128' in packages and isinstance(hardware['cuda_device'],str)
            and hardware['cuda_device'].startswith('NVIDIA '), 'Pinned recorded CUDA numerical backend')
    def gelu(x): return .5*x*(1+np.tanh(np.sqrt(2/np.pi)*(x+.044715*x**3)))
    namespace=dict(heads.causal_head.__globals__);namespace['gelu']=gelu
    causal=types.FunctionType(heads.causal_head.__code__,namespace,heads.causal_head.__name__,
                              heads.causal_head.__defaults__,heads.causal_head.__closure__)
    namespace=dict(heads.fierce_risk.__globals__);namespace['causal_head']=causal
    fierce=types.FunctionType(heads.fierce_risk.__code__,namespace,heads.fierce_risk.__name__,
                              heads.fierce_risk.__defaults__,heads.fierce_risk.__closure__)
    return causal,fierce


def summarize_relative(ids,outcomes,scores,early,representatives,*,draws=BOOTSTRAP_DRAWS,seed=BOOTSTRAP_SEED):
    require(list(ids)==ALLOCATIONS['fresh'], 'All 64 fresh states required')
    y,old,ids,_,early=validate_arrays(outcomes,scores['scores_native'],scores['scores_foresight'],scores['scores_fierce'],
        np.asarray(ids),np.asarray(ALLOCATIONS['fresh']),np.asarray(early),np.asarray(representatives),np.arange(100,108))
    n,_,f=y.shape;row=np.arange(n);reps=np.asarray(representatives)
    for name in ('relative','absolute'):
        a=np.asarray(scores['scores_'+name])
        require(a.shape==(n,18) and np.isfinite(a).all(), 'All new-model scores required')
        require(all(np.array_equal(a[i],a[i,reps[i]]) for i in range(n)), 'New-score duplicate consistency')
        old[name]=a
    require((old['relative'][:,0]==0).all(), 'Relative nominal anchor')
    result=summarize(y,old['native'],old['foresight'],old['fierce'],ids,ids,early,
                     representatives=reps,future_ids=np.arange(100,108),draws=draws,seed=seed)
    result['original_foresight_minus_uniform_secondary']=result['primary']
    index=np.random.default_rng(seed).integers(0,n,(draws,n))
    binary={}
    def contrast(a,b):
        a=np.asarray(a);b=np.asarray(b);d=(a.astype(int)-b.astype(int)).sum(1)
        return {**bootstrap_summary(d/f,index),'rescues':int(((a==1)&(b==0)).sum()),
            'lost_successes':int(((a==0)&(b==1)).sum()),'sources_improved':int((d>0).sum()),
            'sources_worsened':int((d<0).sum()),'sources_tied':int((d==0).sum()),'paired_source_future_positions':n*f}
    for bi,(family,slots) in enumerate(BANKS.items()):
        slots=np.asarray(slots);bank=result['banks'][family]
        for name in ('relative','absolute'):
            pick=slots[np.argmax(old[name][:,slots],axis=1)];pick[early]=0
            value=y[row,pick];binary[(family,name)]=value
            nominal=y[:,0];uniform=y[:,slots].mean((1,2))
            delta=value.sum(1)*len(slots)-y[:,slots].sum((1,2))
            vsuniform=bootstrap_summary(delta/(len(slots)*f),index)
            vsuniform.update(sources_improved=int((delta>0).sum()),sources_worsened=int((delta<0).sum()),sources_tied=int((delta==0).sum()))
            bank['methods'][name]={'success':bootstrap_summary(value.mean(1),index),
                'versus_nominal':contrast(value,nominal),'versus_uniform':vsuniform,
                'logical_choices':pick.tolist(),'privileged':False,'realized_binary_rule':True}
            bank['diagnostics'][name]=conditional_concordance(old[name][:,slots],y[:,slots].sum(2),ids,~early,draws,seed+200+10*bi+(name=='absolute'))
        bank['relative_minus_absolute']=contrast(binary[(family,'relative')],binary[(family,'absolute')])
    primary=contrast(binary[('union','relative')],y[:,0]);primary['comparison']='relative_selection_minus_nominal_union_bank'
    result['primary']=primary
    comparisons={'relative_minus_absolute':(binary[('union','relative')],binary[('union','absolute')])}
    for name in ('native','foresight','fierce'):
        choose=result['banks']['union']['methods'][name]['logical_choices']
        comparisons['relative_minus_'+name]=(binary[('union','relative')],y[row,choose])
    bend=result['banks']['path_bend']['methods']['native']['logical_choices']
    union=result['banks']['union']['methods']['native']['logical_choices']
    comparisons['native_bend_minus_native_union']=(y[row,bend],y[row,union])
    comparisons['native_bend_minus_nominal']=(y[row,bend],y[:,0])
    result['secondary_paired_selectors']={k:contrast(a,b) for k,(a,b) in comparisons.items()}
    result['cohort_role']='fresh';result['pooled_with_other_cohort']=False
    result['training_scope']='All 40 previously inspected pilot sources are development only; no source is pooled into this fresh comparison.'
    return result
