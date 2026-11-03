"""Additional independent checks of the completed pilot's secondary summaries."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np


def concordance(scores, utility):
    correct=0.; unequal=ties=score_ties=0
    for a in range(len(scores)):
        for b in range(a):
            dy=utility[a]-utility[b]
            if dy==0:
                ties+=1
                continue
            unequal+=1
            ds=scores[a]-scores[b]
            if ds==0:
                correct+=.5;score_ties+=1
            elif ds*dy>0:
                correct+=1
    return {'value':correct/unequal if unequal else None,
            'unequal_outcome_pairs':unequal,'outcome_ties':ties,
            'score_ties_on_unequal_pairs':score_ties}


def audit(run, report):
    result=json.loads((run/'evaluation/results.json').read_text())
    raw=json.loads((run/'evaluation/raw_predictions.json').read_text())
    assert [r['source'] for r in raw]==list(range(31000,31032))
    all_y=[];all_q=[];all_reward=[];rows=[];disagree=0
    for r,reported in zip(raw,result['diagnostics']['per_source']):
        source=r['source'];folder=run/'test'/str(source)
        assert r['eligible'] and reported['source']==source
        with np.load(folder/'bank.npz') as bank:
            q=bank['scores'].copy();members=bank['q_members'].copy()
        values=[json.loads((folder/f'candidate-{c:02}.json').read_text()) for c in range(32)]
        y=np.array([x['success'] for x in values],dtype=float)
        reward=np.array([x['discounted_reward'] for x in values])
        np.testing.assert_array_equal(y,r['outcomes'])
        np.testing.assert_array_equal(reward,r['discounted_reward'])
        np.testing.assert_array_equal(members,r['q_members'])
        diagnostics={'q_concordance':concordance(q,y.mean(1)),
            'split_repeatability_a_predicts_b':concordance(y[:,:8].mean(1),y[:,8:].mean(1)),
            'split_repeatability_b_predicts_a':concordance(y[:,8:].mean(1),y[:,:8].mean(1))}
        for name,record in diagnostics.items():
            for key,value in record.items():
                if value is None:assert reported[name][key] is None
                else:np.testing.assert_allclose(value,reported[name][key],atol=1e-12,rtol=0)
        choices=members.argmax(0).tolist()
        assert choices==reported['member_choices']
        differs=len(set(choices))>1;assert differs==reported['members_disagree'];disagree+=differs
        np.testing.assert_array_equal(y.mean(1)-y[q.argmax()].mean(),reported['action_advantages_over_q32'])
        np.testing.assert_array_equal([q[:k].max() for k in [1,2,4,8,16,32]],reported['selected_q_by_k'])
        rows.append({'source':source,**diagnostics,'members_disagree':differs})
        all_y.append(y);all_q.append(q);all_reward.append(reward)
    y=np.array(all_y);q=np.array(all_q);reward=np.array(all_reward)
    ca=y[:,:,:8].sum(2).argmax(1);cb=y[:,:,8:].sum(2).argmax(1);ids=np.arange(32)
    cross=np.concatenate([y[ids,cb,:8],y[ids,ca,8:]],axis=1)
    cq=y[ids,q.argmax(1)]
    gains=(cross-cq).mean(1)
    reward_arms={f'q_k{k}':reward[ids,q[:,:k].argmax(1)] for k in [1,2,4,8,16,32]}
    reward_arms['uniform_expected']=reward.mean(1)
    reward_arms['cross_evaluated_success_selector']=np.concatenate([reward[ids,cb,:8],reward[ids,ca,8:]],axis=1)
    for name,v in reward_arms.items():
        np.testing.assert_allclose(v.mean(),result['discounted_reward_eligible'][name],atol=1e-12,rtol=0)
    assert disagree==result['diagnostics']['member_disagreement_sources']
    summaries={}
    for name in ['q_concordance','split_repeatability_a_predicts_b','split_repeatability_b_predicts_a']:
        vals=np.array([r[name]['value'] for r in rows if r[name]['value'] is not None])
        draws=np.random.default_rng(2026110121).integers(0,len(vals),(10000,len(vals)))
        summaries[name]={'defined_sources':len(vals),'source_mean':float(vals.mean()),
            'conditional_source_bootstrap_interval_95':np.percentile(vals[draws].mean(1),[2.5,97.5]).tolist(),
            **{key:sum(r[name][key] for r in rows) for key in ['unequal_outcome_pairs','outcome_ties','score_ties_on_unequal_pairs']}}
    np.testing.assert_allclose(summaries['q_concordance']['source_mean'],result['diagnostics']['q_concordance_source_mean'],atol=1e-12,rtol=0)
    out={'passed':True,'source_sampling_unit':32,'nested_futures_per_source':16,'full_candidate_banks':32,
         'per_source':rows,'conditional_diagnostics':summaries,'member_disagreement_sources':disagree,
         'split_choice_agreement_sources':int((ca==cb).sum()),
         'sources_with_different_action_means':[31000+i for i in range(32) if np.ptp(y[i].mean(1))>0],
         'all_success_sources':[31000+i for i in range(32) if y[i].min()==1],
         'all_failure_sources':[31000+i for i in range(32) if y[i].max()==0],
         'primary_source_gains':dict(zip(map(str,range(31000,31032)),gains.tolist())),
         'discounted_reward_verified':result['discounted_reward_eligible'],
         'selection_counts':{'native_q32_successes':int(cq.sum()),'cross_evaluated_successes':int(cross.sum())},
         'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         'scope':'Secondary descriptive checks; conditional concordance intervals resample only sources with defined concordance. No additional simulation or scientific variants.'}
    report.mkdir(exist_ok=True,parents=True)
    (report/'secondary-verification.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items() if k!='per_source'},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True);parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args();audit(args.run,args.report)
