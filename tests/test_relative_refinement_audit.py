"""Checks for new scorer inference, allocations and paired scientific accounting."""
import copy
import json
import hashlib
from pathlib import Path

import numpy as np
import pytest

from audit_relative_refinement import (ALLOCATIONS, additional_choices, cuda_references,
    independent_predictions, summarize_relative)
from audit_policy_refinement_pilot import validate_protocol, choices_from_scores


def config():
    p=Path(__file__).resolve().parents[1]/'configs/policy_refinement_pilot_2026-12-01.json'
    d=json.loads(p.read_text())
    d.update(schema='dml-relative-refinement-v1',sources=copy.deepcopy(ALLOCATIONS),
             bootstrap_seed=2026120604,primary='relative_minus_nominal',order_check_sources=[69200,69232],
             relative_model_manifest_sha256='a'*64,visual_transformer_backend='torch_2_11_cuda_tanh_ffn')
    d['paths']['relative_model_bundle']='relative-model'
    return d


def fixture():
    y=np.zeros((64,18,8),bool)
    scores={k:np.zeros((64,18),np.float64) for k in
            ('scores_native','scores_foresight','scores_fierce','scores_relative','scores_absolute')}
    return y,scores,np.zeros(64,bool),np.tile(np.arange(18),(64,1))


def summary(y,scores,early,reps):
    return summarize_relative(ALLOCATIONS['fresh'],y,scores,early,reps,draws=512)


def test_legacy_protocol_remains_strict_and_new_ids_are_exact():
    d=config();validate_protocol(d)
    d['sources']['fresh'][-1]=69300
    with pytest.raises(ValueError,match='allocations'):validate_protocol(d)
    p=Path(__file__).resolve().parents[1]/'configs/policy_refinement_pilot_2026-12-01.json'
    old=json.loads(p.read_text());validate_protocol(old)
    old['sources']['fresh']=list(range(69200,69264))
    with pytest.raises(ValueError,match='allocations'):validate_protocol(old)


def test_earliest_ties_and_nominal_retention_when_all_improvements_negative():
    s={k:np.zeros(18,np.float64) for k in ('scores_relative','scores_absolute')}
    s['scores_relative'][1:]=-1
    s['scores_absolute'][[2,10]]=1
    c=additional_choices(s)
    assert c=={'relative':0,'endpoint_relative':0,'bend_relative':0,
               'absolute':2,'endpoint_absolute':2,'bend_absolute':10}
    s['scores_relative'][0]=.1
    with pytest.raises(ValueError,match='exactly zero'):additional_choices(s)


def test_independent_relative_readout_uses_only_six_imagined_tokens():
    p=np.zeros((18,26,1408),np.float32);p[2,20:,0]=2
    model={'mean':np.zeros(1408),'scale':np.ones(1408),
           'weight_relative':np.zeros(1408),'weight_absolute':np.zeros(1408),'bias_absolute':np.array(.3)}
    model['weight_relative'][0]=.5;model['weight_absolute'][0]=1.
    result=independent_predictions(p,model)
    assert result['scores_relative'][0]==0 and result['scores_relative'][2]==1
    assert result['scores_absolute'][2]==2.3
    p[:,:20]=500
    changed=independent_predictions(p,model)
    for k in result:assert np.array_equal(result[k],changed[k])
    p[1]=p[2]
    changed=independent_predictions(p,model)
    assert changed['scores_relative'][1]==changed['scores_relative'][2]


def test_new_summary_keeps_early_successes_and_source_bootstrap():
    y,s,e,r=fixture();e[0]=True;y[0]=True
    s['scores_relative'][1:,2]=1;s['scores_absolute'][1:,3]=1
    y[1,2]=True
    result=summary(y,s,e,r);primary=result['primary']
    assert result['allocated_sources']==64 and result['early_successes']==1
    assert primary['mean']==1/64 and primary['rescues']==8 and primary['lost_successes']==0
    assert (primary['sources_improved'],primary['sources_worsened'],primary['sources_tied'])==(1,0,63)
    assert result['banks']['union']['methods']['relative']['success']['mean']==2/64
    assert result['banks']['union']['methods']['relative']['logical_choices'][0]==0
    values=np.zeros(64);values[1]=1
    indices=np.random.default_rng(2026120604).integers(0,64,(512,64))
    assert primary['interval_95']==np.quantile(values[indices].mean(1),[.025,.975]).tolist()
    assert result['secondary_paired_selectors']['relative_minus_absolute']['mean']==1/64
    assert 'original_foresight_minus_uniform_secondary' in result


def test_family_restriction_and_rescues_losses_are_not_source_counts():
    y,s,e,r=fixture()
    s['scores_native'][:,2]=2;s['scores_native'][:,10]=1
    s['scores_relative'][:,2]=1;s['scores_absolute'][:,10]=1
    y[0,0]=[1,0,1,0,1,0,1,0];y[0,2]=[0,1,1,1,0,1,1,1]
    y[1,2]=True;y[1,10]=True
    result=summary(y,s,e,r);p=result['primary']
    assert (p['rescues'],p['lost_successes'])==(12,2)
    assert (p['sources_improved'],p['sources_worsened'],p['sources_tied'])==(2,0,62)
    assert result['banks']['path_bend']['methods']['native']['logical_choices']==[10]*64
    assert result['banks']['endpoint']['methods']['relative']['logical_choices']==[2]*64


def test_missing_source_nonfinite_score_and_inconsistent_duplicates_fail():
    y,s,e,r=fixture()
    with pytest.raises(ValueError,match='All 64'):
        summarize_relative(ALLOCATIONS['fresh'][:-1],y[:-1],{k:v[:-1] for k,v in s.items()},e[:-1],r[:-1])
    s['scores_relative'][0,2]=np.nan
    with pytest.raises(ValueError,match='new-model scores'):summary(y,s,e,r)
    s['scores_relative'][0,2]=1;r[:,2]=0
    with pytest.raises(ValueError,match='duplicate'):summary(y,s,e,r)


def test_cuda_reference_is_scoped_and_fierce_adapter_keeps_erf(tmp_path):
    from dml_pilot.paper_baselines import numpy_visual_heads as h
    (tmp_path/'receipts').mkdir()
    (tmp_path/'receipts/packages.txt').write_text('torch==2.11.0+cu128\n')
    (tmp_path/'receipts/backbone.json').write_text(json.dumps({'cuda_device':'NVIDIA L40S'}))
    originals=(h.causal_head,h.fierce_risk,h.gelu)
    causal,fierce=cuda_references(tmp_path)
    assert (h.causal_head,h.fierce_risk,h.gelu)==originals
    assert causal.__globals__['gelu'] is not h.gelu
    assert fierce.__globals__['causal_head'] is causal
    assert fierce.__globals__['gelu'] is h.gelu
    (tmp_path/'receipts/packages.txt').write_text('torch==2.11.0\n')
    with pytest.raises(ValueError,match='backend'):cuda_references(tmp_path)


def test_independent_training_equations_reject_changed_fitted_weights(tmp_path):
    from audit_relative_refinement import audit_training_model, DEVELOPMENT
    phi=np.zeros((40,18,1408),np.float64);phi[:,:,0]=np.linspace(-1,1,18)[None]
    counts=np.array([4]*8+[8]*32);outcomes=np.zeros((40,18,8),bool)
    for i,f in enumerate(counts):outcomes[i,9:,:f]=True
    successes=outcomes.sum(2);y=successes/counts[:,None]
    weights=np.ones((40,18))/(40*18);mean=np.einsum('nkd,nk->d',phi,weights)
    scale=np.maximum(np.sqrt(np.einsum('nkd,nk->d',(phi-mean)**2,weights)),1e-6)
    xr=(phi[:,:,0]-phi[:,0:1,0])/scale[0];xa=(phi[:,:,0]-mean[0])/scale[0]
    wr=np.zeros(1408);wa=np.zeros(1408)
    wr[0]=np.sum(weights*xr*y)/(np.sum(weights*xr*xr)+1)
    wa[0]=np.sum(weights*xa*(y-.5))/(np.sum(weights*xa*xa)+1)
    model=dict(mean=mean,scale=scale,weight_relative=wr,weight_absolute=wa,bias_absolute=np.array(.5),
               lambda_relative=np.array(1.),lambda_absolute=np.array(1.),scale_floor=np.array(1e-6))
    np.savez(tmp_path/'model.npz',**model)
    np.savez(tmp_path/'training-arrays.npz',phi=phi,success_mean=y,successes=successes,outcomes=outcomes,
             representatives=np.tile(np.arange(18),(40,1)),source_ids=DEVELOPMENT,future_count=counts,
             early_success=np.zeros(40,bool),row_weights=weights)
    cv=dict(seed=2026120603,fold_count=8,lambdas=[1e-6,1e-4,1e-2,1.],selected_lambdas={'relative':1.,'absolute':1.},
            mean_source_mse={k:{str(v):1. for v in [1e-6,1e-4,1e-2,1.]} for k in ['relative','absolute']})
    cv['folds']=[]
    for number,group in enumerate(np.array_split(np.random.default_rng(2026120603).permutation(40),8)):
        held=sorted(DEVELOPMENT[int(i)] for i in group)
        cv['folds'].append({'fold':number,'heldout_source_ids':held,'training_source_ids':sorted(set(DEVELOPMENT)-set(held)),
            'losses':{target:{str(value):{'source_mse':[1.]*len(held),'mean_mse':1.} for value in cv['lambdas']}
                      for target in ('relative','absolute')}})
    (tmp_path/'cv-results.json').write_text(json.dumps(cv))
    manifest=dict(development_source_ids=DEVELOPMENT,evaluation_source_ids=ALLOCATIONS['fresh'],
                  selected_lambdas=cv['selected_lambdas'],files={})
    def bind():
        manifest['files']={n:hashlib.sha256((tmp_path/n).read_bytes()).hexdigest()
                           for n in ['model.npz','training-arrays.npz','cv-results.json']}
        (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    bind();assert audit_training_model(tmp_path)['passed']
    model['weight_relative'][0]+=1
    np.savez(tmp_path/'model.npz',**model);bind()
    with pytest.raises(ValueError,match='normal equations'):
        audit_training_model(tmp_path)
