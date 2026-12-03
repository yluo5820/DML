"""Source-level, paired evaluation of the prespecified frozen proposal bank."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def summarize(y,scores,seed=2026110121,draws=10000):
    y=np.asarray(y,float);scores=np.asarray(scores,float)
    assert y.shape==(32,32,16) and scores.shape==(32,32)
    assert np.isin(y,[0,1]).all() and np.isfinite(scores).all()
    rng=np.random.default_rng(seed);indices=rng.integers(0,32,(draws,32))
    def stat(x):
        a=np.asarray(x).mean(-1) if np.asarray(x).ndim==2 else np.asarray(x)
        return {'mean':float(a.mean()),'interval_95':np.quantile(a[indices].mean(1),[.025,.975]).tolist()}
    index=np.arange(32);arms={'first_proposal':y[:,0],'uniform_expected':y.mean(1)};choices={}
    for k in [1,2,4,8,16,32]:
        choice=np.argmax(scores[:,:k],1);choices[str(k)]=choice.tolist();arms[f'q_k{k}']=y[index,choice]
    empirical_a=np.argmax(y[:,:,:8].mean(2),1);empirical_b=np.argmax(y[:,:,8:].mean(2),1)
    cross=np.concatenate([y[index,empirical_b,:8],y[index,empirical_a,8:]],1)
    arms['cross_evaluated_selector']=cross
    arms['same_bank_hindsight']=y[index,np.argmax(y.mean(2),1)]
    reference=arms['q_k32'];primary=stat(cross-reference)
    primary.update({'rescues':int(((cross==1)&(reference==0)).sum()),'lost_successes':int(((cross==0)&(reference==1)).sum()),
        'sources_improved':int((cross.mean(1)>reference.mean(1)).sum()),'sources_worsened':int((cross.mean(1)<reference.mean(1)).sum()),
        'sources_tied':int((cross.mean(1)==reference.mean(1)).sum())})
    return {'sources':32,'candidates':32,'futures':16,'primary':primary,
            'methods':{name:{'success':stat(a),'versus_uniform':stat(a-arms['uniform_expected']),
                            'versus_first_proposal':stat(a-arms['first_proposal'])} for name,a in arms.items()},
            'critic_choices':choices,'split_a_choices':empirical_a.tolist(),'split_b_choices':empirical_b.tolist(),
            'bootstrap_seed':seed,'bootstrap_draws':draws,'all_intervals_conditional_on_frozen_checkpoint':True}



def diagnostics(y,scores,members,eligible):
    rows=[];left,right=np.triu_indices(32,1)
    for i in np.flatnonzero(eligible):
        truth=y[i].mean(1);a=y[i,:,:8].mean(1);b=y[i,:,8:].mean(1)
        def concordance(x,z):
            dx=x[left]-x[right];dz=z[left]-z[right];mask=dz!=0
            credits=np.where(dx[mask]*dz[mask]>0,1.,np.where(dx[mask]==0,.5,0.))
            return {'value':float(credits.mean()) if len(credits) else None,
                    'unequal_outcome_pairs':int(mask.sum()),'outcome_ties':int((~mask).sum()),
                    'score_ties_on_unequal_pairs':int((dx[mask]==0).sum())}
        choices=members[i].argmax(0);qchoice=int(scores[i].argmax())
        rows.append({'source':31000+int(i),'q_concordance':concordance(scores[i],truth),
                     'split_repeatability_a_predicts_b':concordance(a,b),
                     'split_repeatability_b_predicts_a':concordance(b,a),
                     'member_choices':choices.tolist(),'members_disagree':bool(choices[0]!=choices[1]),
                     'action_advantages_over_q32':(truth-truth[qchoice]).tolist(),
                     'selected_q_by_k':[float(scores[i,:k].max()) for k in [1,2,4,8,16,32]]})
    return {'per_source':rows,'eligible_sources':len(rows),
            'member_disagreement_sources':sum(r['members_disagree'] for r in rows),
            'q_concordance_source_mean':float(np.mean([r['q_concordance']['value'] for r in rows if r['q_concordance']['value'] is not None])) if any(r['q_concordance']['value'] is not None for r in rows) else None,
            'tie_policy':'Half credit for score ties on unequal measured outcomes; equal-outcome pairs excluded with counts. Source means exclude undefined all-tied banks.'}


def render(result,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=['first_proposal','uniform_expected','q_k2','q_k4','q_k8','q_k16','q_k32','cross_evaluated_selector','same_bank_hindsight']
    values=[result['methods'][n]['success'] for n in names]
    means=np.array([v['mean'] for v in values]);ci=np.array([v['interval_95'] for v in values])
    fig,ax=plt.subplots(figsize=(10,6));ax.errorbar(100*means,np.arange(len(names)),xerr=100*np.vstack([means-ci[:,0],ci[:,1]-means]),fmt='o',capsize=4)
    ax.set_yticks(np.arange(len(names)),names);ax.invert_yaxis();ax.set_xlabel('Terminal success (%) — pointwise 95% source bootstrap intervals')
    ax.set_title('Mulligan native proposal-bank mechanism pilot (32 sources)');ax.grid(axis='x',alpha=.25)
    fig.text(.02,.01,'Outcome selector uses opposite-half futures. Same-bank hindsight is optimistic. One frozen model/task; no training-seed replication.',fontsize=8)
    fig.tight_layout(rect=[0,.04,1,1]);fig.savefig(path,dpi=180);plt.close(fig)


def report(run):
    cfg=json.loads((run/'protocol.json').read_text());ys=[];ss=[];raw=[];early=[];files={};member_scores=[];discounted=[]
    assert cfg['source_ids']==list(range(31000,31032))
    for source in cfg['source_ids']:
        folder=run/'test'/str(source);complete=json.loads((folder/'complete.json').read_text())
        for name,h in complete['sha256'].items():assert sha(folder/name)==h
        for name,h in complete['sha256'].items():files[str((folder/name).relative_to(run))]=h
        if not complete['eligible']:
            assert complete['early_success'] and complete['source']==source
            y=np.ones((32,16));score=np.zeros(32);early.append(source);member=np.zeros((32,2));reward=np.zeros((32,16))
        else:
            lock=json.loads((folder/'choices.json').read_text());bank=np.load(folder/'bank.npz',allow_pickle=False)
            score=bank['scores'];member=bank['q_members'];reward=np.zeros((32,16));np.testing.assert_array_equal(score,member.min(1))
            assert lock['primary_choice']==int(np.argmax(score))
            y=np.zeros((32,16))
            for candidate in range(32):
                representative=complete['representatives'][candidate]
                b=json.loads((folder/f'candidate-{representative:02}.json').read_text())
                assert b['source']==source and b['futures']==list(range(100,116))
                assert b['choice_lock_sha256']==sha(folder/'choices.json') and b['started_unix']>=lock['locked_unix']
                assert sha(folder/b['trace_file'])==b['trace_sha256']
                traces=np.load(folder/b['trace_file'],allow_pickle=False)
                for j in range(16):
                    success=traces[f'lane{j}_success'];steps=traces[f'lane{j}_steps'];actions=traces[f'lane{j}_actions']
                    assert np.array_equal(steps,np.arange(61,61+len(steps))) and steps[-1]<=400
                    assert bool(success.any())==b['success'][j]
                    assert b['success'][j] or steps[-1]==400
                    count=min(6,len(actions));np.testing.assert_array_equal(actions[:count],bank['commands'][candidate,:count])
                    y[candidate,j]=b['success'][j];reward[candidate,j]=b['discounted_reward'][j]
        ys.append(y);ss.append(score);member_scores.append(member);discounted.append(reward);raw.append({'source':source,'eligible':complete['eligible'],'outcomes':y.tolist(),'scores':score.tolist(),'q_members':member.tolist(),'discounted_reward':reward.tolist()})
    result=summarize(np.asarray(ys),np.asarray(ss),cfg['bootstrap_seed'],cfg['bootstrap_draws'])
    result['early_success_ids']=early;result['eligible_sources']=32-len(early)
    eligible=np.array([r['eligible'] for r in raw]);y=np.asarray(ys);q=np.asarray(ss)
    result['diagnostics']=diagnostics(y,q,np.asarray(member_scores),eligible)
    rewards=np.asarray(discounted);idx=np.arange(32)
    # This autonomous reward diagnostic is conditional on eligible sources; an
    # excluded early-success source has no post-decision continuation reward.
    result['discounted_reward_eligible']={}
    if eligible.any():
        for k,choice in result['critic_choices'].items():
            result['discounted_reward_eligible']['q_k'+k]=float(rewards[idx,np.array(choice)][eligible].mean())
        result['discounted_reward_eligible']['uniform_expected']=float(rewards[eligible].mean())
        ca=np.array(result['split_a_choices']);cb=np.array(result['split_b_choices'])
        cross_reward=np.concatenate([rewards[idx,cb,:8],rewards[idx,ca,8:]],1)
        result['discounted_reward_eligible']['cross_evaluated_success_selector']=float(cross_reward[eligible].mean())
    fidelity={}
    for n in [1,32]:
        records=[json.loads((run/'native-fidelity'/f'n{n}-batch{o}.json').read_text()) for o in [0,16]]
        assert sum([r['sources'] for r in records],[])==cfg['source_ids']
        outcomes=np.array(sum([r['success'] for r in records],[]),float);fidelity[str(n)]={'success':float(outcomes.mean()),'outcomes':outcomes.tolist()}
    result['native_fidelity']=fidelity
    result['native_fidelity']['scope']='One native episode per source/controller; separate endpoint, small fidelity check, not reproduction of the published five-seed mean.'
    out=run/'evaluation';out.mkdir(exist_ok=True)
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n');(out/'raw_predictions.json').write_text(json.dumps(raw,indent=2)+'\n')
    lines=['# Frozen Mulligan candidate-bank pilot','',f'All 32 allocated sources included; {len(early)} verified early successes. Futures are nested within source.','',
           'Primary: cross-evaluated outcome selector minus native min-Q, K=32.','',
           f"Difference: {100*result['primary']['mean']:+.2f} pp; 95% source interval {[round(100*v,2) for v in result['primary']['interval_95']]}. Rescues/lost successes: {result['primary']['rescues']}/{result['primary']['lost_successes']}.",'',
           '| Method | Success | Gain versus uniform expected [95% interval] |','|---|---:|---:|']
    for name,values in result['methods'].items():
        g=values['versus_uniform'];lines.append(f"| {name} | {100*values['success']['mean']:.2f}% | {100*g['mean']:+.2f} pp [{100*g['interval_95'][0]:+.2f}, {100*g['interval_95'][1]:+.2f}] |")
    lines+=['','The outcome selector uses privileged disjoint-future labels. Same-bank hindsight is optimistically selected on evaluation outcomes. Neither is deployable or a known true optimum. This one-decision diagnostic is distinct from full native policy evaluation. Independent delivery audit still required.']
    lines+=['',f"Within-state concordance (source mean): {result['diagnostics']['q_concordance_source_mean']}; Q-member disagreement: {result['diagnostics']['member_disagreement_sources']}/{result['eligible_sources']} eligible sources. Pair/tie denominators and half-split repeatability are in results.json.",'',f"Separate native whole-episode fidelity: N1={100*fidelity['1']['success']:.2f}%, N32={100*fidelity['32']['success']:.2f}%, 32 fresh resets each.",'', 'Discounted autonomous continuation reward is reported for eligible sources only. It does not reproduce human-intervention penalties or the full IQL/DIVL training target.']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    render(result,out/'comparison.png')
    (out/'verification.json').write_text(json.dumps({'passed':True,'allocated_sources':32,'eligible_sources':32-len(early),'input_sha256':files,
        'protocol_sha256':sha(run/'protocol.json'),'output_sha256':{p.name:sha(p) for p in out.iterdir() if p.name!='verification.json'}},indent=2)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();report(a.run)
