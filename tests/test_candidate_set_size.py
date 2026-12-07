import itertools
import json
from pathlib import Path
import numpy as np
import pytest
from analyze_candidate_set_size import BLOCKS,SIZES,subsets,evaluate_subset,summary,difference,analyze,validate_protocol

def test_balanced_subsets_equal_all_nested_paths():
    for k in SIZES:
        m=(k-2)//4;actual=[]
        for order in itertools.permutations(range(4)):
            actual.append(tuple(sorted([0,1]+[s for b in order[:m] for s in BLOCKS[b]])))
        expected=subsets(k)
        assert set(actual)=={tuple(x) for x in expected}
        assert {actual.count(tuple(x)) for x in expected}=={24//len(expected)}
        for slots in expected:
            assert len(slots)==k and slots[:2]==[0,1]
            assert sum(2<=x<10 for x in slots)==sum(x>=10 for x in slots)

def test_cross_evaluation_does_not_peek_at_heldout_half():
    y=np.zeros((18,8),int);y[2,:4]=1;y[3,4:]=1
    scores={k:np.zeros(18) for k in ('native','foresight','fierce')}
    row=evaluate_subset(y,scores,np.arange(18),[0,1,2,3])
    assert row['choices']['opposite_half_selector']==[2,3]
    assert row['success_numerators']['opposite_half_selector']==0
    assert max(y.sum(1))==4

def test_global_ties_and_minimum_risk_direction():
    y=np.zeros((18,8),int);x=np.ones(18);x[4]=-2
    r=evaluate_subset(y,{'native':np.zeros(18),'foresight':x,'fierce':x},np.arange(18),[4,1,0])
    assert r['choices']['native']==0
    assert r['choices']['foresight']==4==r['choices']['fierce']

def test_uniform_counts_duplicate_slots_and_rescues():
    y=np.zeros((18,8),int);y[2]=1;reps=np.arange(18);reps[1]=0
    r=evaluate_subset(y,{k:np.zeros(18) for k in ('native','foresight','fierce')},reps,[0,1,2])
    assert r['unique_executables']==2
    assert r['success_numerators']['uniform_expected']==8
    assert r['denominators']['uniform_expected']==24
    assert r['rescues']['uniform_expected']==8 and r['losses']['uniform_expected']==0

def test_early_success_retained_and_no_intervention():
    y=np.ones((18,8),int)
    r=evaluate_subset(y,{k:np.arange(18) for k in ('native','foresight','fierce')},np.arange(18),list(range(18)),True)
    assert all(r['choices'][k]==0 for k in ('native','foresight','fierce'))
    assert r['choices']['opposite_half_selector']==[0,0]
    assert all(r['success_numerators'][k]==d for k,d in r['denominators'].items())

def test_paired_bootstrap_uses_whole_sources_and_integer_denominators():
    idx=np.array([[0,0],[1,1],[0,1]])
    a=summary([192,0],192,idx);b=summary([96,96],192,idx)
    assert a['mean']==.5
    assert a['interval_95']==pytest.approx([.025,.975])
    d=difference(a,b,idx)
    assert d['source_values']==[.5,-.5] and d['mean']==0
    assert d['sources_improved']==d['sources_worsened']==1

def test_curve_averages_subsets_before_source_statistics():
    rows=[]
    for i in range(2):
        y=np.zeros((18,8),int);y[2:]=i
        scores={'native':np.arange(18),'foresight':-np.arange(18),'fierce':-np.arange(18)}
        rows.append({'source':100+i,'early':False,'y':y,'scores':scores,'reps':np.arange(18)})
    r=analyze(rows,draws=20)
    assert len(r['source_records'])==2
    for k in SIZES[1:]:
        x=r['sizes'][str(k)]['methods']['native']
        assert x['success']['source_values']==[0,1]
        assert x['success']['source_denominator']==192
        assert x['expected_rescues_vs_nominal']==8
    assert r['contrasts']['full18_minus_small6']['native']['mean']==0

def test_protocol_rejects_changed_futures_and_subsets():
    p=json.loads((Path(__file__).parents[1]/'reports/candidate-set-size-2026-12-07/protocol.json').read_text())
    validate_protocol(p);p['future_ids'].pop()
    with pytest.raises(ValueError):validate_protocol(p)
