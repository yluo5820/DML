import json
from pathlib import Path

import numpy as np
import pytest

import relative_refinement_scorer as r


def reps(n): return np.tile(np.arange(18),(n,1))


def test_feature_prefix_excludes_past_and_observed_outcomes():
    x=np.zeros((18,26,r.DIM),np.float32);x[:,-6:]=3
    scored={'predicted_features':x,'predicted_steps':np.arange(41,67),'outcomes':'must not access'}
    assert np.array_equal(r.features_from_scores(scored),np.full((18,r.DIM),3.0))
    x[:,:20]=999
    assert np.array_equal(r.features_from_scores(scored),np.full((18,r.DIM),3.0))
    scored['predicted_steps'][-1]=67
    with pytest.raises(ValueError):r.features_from_scores(scored)


def test_source_weights_share_mass_across_unique_executables_only():
    m=np.zeros((2,18),int);m[0,1]=1;m[1,1:3]=[1,2]
    w=r.source_weights(m)
    np.testing.assert_allclose(w.sum(1),[.5,.5])
    np.testing.assert_allclose(w[0,:2],[.25,.25])
    np.testing.assert_allclose(w[1,:3],[1/6]*3)
    assert np.count_nonzero(w)==5
    m[0,0]=1
    with pytest.raises(ValueError):r.source_weights(m)


def test_ridge_matches_weighted_normal_equations_with_unpenalized_intercept():
    rng=np.random.default_rng(91);x=rng.normal(size=(12,5));y=rng.normal(size=12)
    weights=np.arange(1,13,dtype=float);weights/=weights.sum();lam=.2
    coef,bias=r.ridge_path(x,y,weights,[lam],True)[lam]
    xm=weights@x;ym=weights@y
    xc=x-xm
    expected=np.linalg.solve(xc.T@(weights[:,None]*xc)+lam*np.eye(5),xc.T@(weights*(y-ym)))
    np.testing.assert_allclose(coef,expected,atol=1e-12,rtol=1e-12)
    assert abs(bias-(ym-xm@expected))<1e-12
    rel,relbias=r.ridge_path(x,y,weights,[lam],False)[lam]
    expected=np.linalg.solve(x.T@(weights[:,None]*x)+lam*np.eye(5),x.T@(weights*y))
    np.testing.assert_allclose(rel,expected,atol=1e-12,rtol=1e-12)
    assert relbias==0


def test_paired_training_changes_ranking_instead_of_merely_subtracting_oldscore():
    phi=np.empty((2,18,1));phi[0]=-10;phi[1]=10;phi[:,1]+=1
    m=np.zeros((2,18),int);m[:,1]=1
    y=np.empty((2,18));y[0]=1;y[1]=0;y[1,1]=1
    fitted=r.fit_models(phi,y,m,[1e-6])
    wr,_=fitted['relative'][1e-6];wa,b=fitted['absolute'][1e-6]
    relative,absolute=r.predict(phi,fitted['mean'],fitted['scale'],wr,wa,b)
    assert (relative[:,1]>relative[:,0]).all()
    assert (absolute[:,1]<absolute[:,0]).all()
    assert np.array_equal(relative[:,0],[0.,0.])
    assert np.array_equal(relative,relative[np.arange(2)[:,None],m])
    assert np.array_equal(absolute,absolute[np.arange(2)[:,None],m])


def test_training_scaler_is_source_balanced_and_does_not_use_heldout_inputs():
    phi=np.zeros((3,18,2));phi[1]=10;phi[2]=1e9
    mean,scale,w=r.fit_scaler(phi[:2],reps(2))
    np.testing.assert_allclose(mean,[5,5]);np.testing.assert_allclose(scale,[5,5])
    phi[2]=-1e20
    changed=r.fit_scaler(phi[:2],reps(2))
    assert np.array_equal(mean,changed[0]) and np.array_equal(scale,changed[1])
    assert abs(w.sum()-1)<1e-15


def test_source_group_cv_uses_all_sources_once_and_refits_scaler(monkeypatch):
    ids=np.asarray(r.DEVELOPMENT_IDS);phi=np.empty((40,18,2))
    for i in range(40):phi[i]=[i,i*i]
    y=np.zeros((40,18));records=[]
    def cheap_path(x,y,weights,lambdas=r.LAMBDAS,intercept=False):
        return {float(l):(np.zeros(x.shape[1]),0.) for l in lambdas}
    monkeypatch.setattr(r,'ridge_path',cheap_path)
    selected,cv=r.select_lambdas(phi,y,reps(40),ids)
    heldout=[]
    for fold in cv['folds']:
        a=fold['training_source_ids'];b=fold['heldout_source_ids']
        assert not set(a)&set(b) and set(a)|set(b)==set(ids.tolist())
        indices=[r.DEVELOPMENT_IDS.index(i) for i in a]
        mean,scale,_=r.fit_scaler(phi[indices],reps(len(indices)))
        assert fold['scaler_mean_sha256']==r.array_sha(mean)
        assert fold['scaler_scale_sha256']==r.array_sha(scale)
        heldout.extend(b)
    assert sorted(heldout)==sorted(ids.tolist())
    assert selected=={'relative':1.0,'absolute':1.0}


def model_dir(tmp_path):
    directory=tmp_path/'model';directory.mkdir()
    np.savez(directory/'model.npz',mean=np.zeros(r.DIM),scale=np.ones(r.DIM),
             weight_relative=np.ones(r.DIM),weight_absolute=np.ones(r.DIM),bias_absolute=0.25)
    manifest={'schema':'dml-relative-refinement-model-v1','training_complete':True,
              'source_role_reclassification':True,'development_source_ids':r.DEVELOPMENT_IDS,
              'evaluation_source_ids':r.EVALUATION_IDS,'files':{'model.npz':r.sha(directory/'model.npz')},
              'source_hashes':{'relative_refinement_scorer.py':r.sha(r.__file__)}}
    (directory/'manifest.json').write_text(json.dumps(manifest))
    return directory,r.sha(directory/'manifest.json')


def test_frozen_runtime_requires_hashes_and_has_no_label_or_training_api(tmp_path):
    directory,digest=model_dir(tmp_path)
    with pytest.raises(ValueError,match='manifest hash'):r.FrozenRelativeScorer(directory,'wrong')
    frozen=r.FrozenRelativeScorer(directory,digest)
    class Scores(dict):
        def __getitem__(self,key):
            assert key in {'predicted_features','predicted_steps'}
            return super().__getitem__(key)
    x=np.ones((18,26,r.DIM),np.float32);x[1,-6:]+=0.001
    scored=Scores(predicted_features=x,predicted_steps=np.arange(41,67))
    result=frozen.score(scored)
    assert result['scores_relative'][0]==0
    assert result['scores_relative'][1]>0
    assert not result['receipt']['training_performed']
    assert not result['receipt']['continuation_outcomes_are_inputs']
    assert len(result['scores_relative'])==18
    with (directory/'model.npz').open('ab') as f:f.write(b'changed')
    with pytest.raises(ValueError,match='model bytes'):r.FrozenRelativeScorer(directory,digest)


def test_cv_source_fold_allocation_rejects_duplicates():
    with pytest.raises(ValueError):r.folds(np.zeros(40,int))


def test_frozen_training_recipe_rejects_changed_lambda_or_test_ids():
    protocol={'relative_scorer_training':{'development_source_ids':r.DEVELOPMENT_IDS,
      'evaluation_source_ids':r.EVALUATION_IDS,'cv_folds':8,'cv_seed':r.CV_SEED,
      'ridge_lambdas':list(r.LAMBDAS),'scale_floor':1e-6,'source_balanced':True,
      'unique_executables_only':True,'feature_definition':'mean_predicted_features_steps_61_66',
      'parent_audit_sha256':r.PARENT_AUDIT_SHA256}}
    r.validate_training_protocol(protocol)
    protocol['relative_scorer_training']['ridge_lambdas']=[.5]
    with pytest.raises(ValueError):r.validate_training_protocol(protocol)
