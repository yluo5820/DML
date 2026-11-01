"""Statistical edge cases for the frozen-artifact diagnostic."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from diagnose_existing_mechanisms import auc, concordance, decomposition, mean_interval, split_future


def test_auc_matches_pair_enumeration_with_ties():
    s=np.array([[-1.,0.],[0.,2.]])
    y=np.array([[[0,1],[1,0]],[[0,0],[1,1]]])
    expanded=np.broadcast_to(s[...,None],y.shape).ravel()
    pos=expanded[y.ravel()==1]; neg=expanded[y.ravel()==0]
    expected=np.mean([float(a>b)+.5*float(a==b) for a in pos for b in neg])
    assert abs(auc(s,y)-expected)<1e-15


def test_state_offset_can_change_global_auc_without_changing_actions():
    s=np.array([[0.,1.],[0.,1.]])
    y=np.array([[[1],[1]],[[0],[0]]])
    shifted=s+np.array([[10.],[0.]])
    assert auc(s,y)==.5 and auc(shifted,y)==1.
    np.testing.assert_array_equal(np.argmax(s,1),np.argmax(shifted,1))


def test_concordance_preserves_target_ties_and_prediction_ties():
    q=np.array([[0.,.5,1.],[.25,.25,.25],[0.,.5,1.],[0.,.5,1.]])
    s=np.array([[0.,1.,2.],[0.,1.,2.],[2.,1.,0.],[0.,0.,0.]])
    c,d=concordance(s,q)
    np.testing.assert_allclose(c[[0,2,3]],[1,0,.5])
    assert np.isnan(c[1]) and d['informative_sources']==3
    assert d['unequal_outcome_pairs']==9 and d['score_ties']==3 and d['outcome_tied_pairs']==3


def test_orthogonal_decomposition_and_constant_case():
    source=np.array([-2.,0.,2.])[:,None]
    action=np.array([-1.,1.])[None,:]
    fractions,residual=decomposition(8+source+action)
    np.testing.assert_allclose(residual,0,atol=1e-15)
    assert abs(fractions['source']-8/11)<1e-15
    assert abs(fractions['action_main']-3/11)<1e-15
    f,r=decomposition(np.ones((3,2)))
    assert sum(f.values())==0 and np.all(r==0)


def test_cross_future_selector_uses_other_half():
    y=np.zeros((2,2,8));y[0,1,:]=1;y[1,0,:]=1
    r=split_future(y)
    assert r['opposite_half_gain']['mean']==.5
    assert r['same_half_apparent_gain']['mean']==.5
    assert r['directed_partitions']==70


def test_constant_paired_difference_has_exact_zero_interval():
    r=mean_interval(np.zeros(8))
    assert r['mean']==0 and r['interval_95']==[0,0] and r['sources']==8


def test_uninformative_future_bank_has_undefined_correlation():
    r=split_future(np.zeros((3,5,8)))
    assert r['mean_interaction_repeatability'] is None
    assert r['defined_interaction_partitions']==0
    assert r['opposite_half_gain']['mean']==0


if __name__=='__main__':
    tests=[(name,fn) for name,fn in list(globals().items()) if name.startswith('test_')]
    for name,fn in tests:
        fn()
        print('PASS',name)
    print(f'{len(tests)} statistical checks passed')
