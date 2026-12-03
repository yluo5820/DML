"""Source-cluster statistics; no model fitting or outcome-dependent filtering."""
import numpy as np


def concordance(score,truth):
    a,b=np.triu_indices(len(score),1);ds=score[a]-score[b];dy=truth[a]-truth[b]
    take=dy!=0;credit=np.where(ds[take]*dy[take]>0,1.,np.where(ds[take]==0,.5,0.))
    return {'value':float(credit.mean()) if len(credit) else None,'unequal_outcome_pairs':int(take.sum()),
            'outcome_ties':int((~take).sum()),'score_ties_on_unequal_pairs':int((ds[take]==0).sum())}


def summarize(y,locks,cfg):
    y=np.asarray(y,dtype=float);n=len(cfg['source_ids']);index=np.arange(n)
    assert y.shape==(n,32,16) and np.isin(y,[0,1]).all()
    draws=np.random.default_rng(cfg['bootstrap_seed']).integers(n,size=(cfg['bootstrap_draws'],n))
    def stat(a):
        x=np.asarray(a,dtype=float).mean(1)
        return {'mean':float(x.mean()),'interval_95':np.quantile(x[draws].mean(1),[.025,.975]).tolist()}
    arms={name:y[index,[l['choices'].get(name,0) for l in locks]] for name in cfg['arms']}
    arms['uniform_expected']=y.mean(1)
    ca=np.argmax(y[:,:,:8].sum(2),1);cb=np.argmax(y[:,:,8:].sum(2),1)
    arms['cross_evaluated_selector']=np.concatenate([y[index,cb,:8],y[index,ca,8:]],1)
    arms['same_bank_hindsight']=y[index,np.argmax(y.sum(2),1)]
    nominal=arms['mulligan_min_q32']
    def contrast(a,b):
        d=a-b;x=d.mean(1)
        result=stat(d)
        result.update(sources_improved=int((x>0).sum()),sources_worsened=int((x<0).sum()),sources_tied=int((x==0).sum()))
        if np.isin(a,[0,1]).all() and np.isin(b,[0,1]).all():
            result.update(rescues=int(((a==1)&(b==0)).sum()),lost_successes=int(((a==0)&(b==1)).sum()))
        return result
    result={'sources':n,'candidates':32,'futures':16,'sampling_unit':'source; futures nested',
        'scope':cfg['scope'],'primary':contrast(arms['cross_evaluated_selector'],nominal),
        'methods':{name:{'success':stat(a),'versus_native':contrast(a,nominal),
                         'versus_uniform':stat(a-arms['uniform_expected'])} for name,a in arms.items()},
        'outcome_selector_minus_learned':{name:contrast(arms['cross_evaluated_selector'],arms[name]) for name in cfg['arms'][:3]},
        'split_a_choices':ca.tolist(),'split_b_choices':cb.tolist(),
        'bootstrap_seed':cfg['bootstrap_seed'],'bootstrap_draws':cfg['bootstrap_draws'],
        'all_intervals_conditional_on_frozen_models':True,'same_bank_hindsight_is_optimistic':True}
    rows=[]
    for i,(source,lock) in enumerate(zip(cfg['source_ids'],locks)):
        if not lock['eligible']:continue
        scores={'native':np.asarray(lock['native_min_q']),
                'foresight':-np.asarray(lock['logits']['foresight']),
                'fierce_inspired':-np.asarray(lock['logits']['fierce_inspired'])}
        truth=y[i].mean(1);a=y[i,:,:8].mean(1);b=y[i,:,8:].mean(1)
        rows.append({'source':source,'concordance':{name:concordance(s,truth) for name,s in scores.items()},
          'repeatability_a_predicts_b':concordance(a,b),'repeatability_b_predicts_a':concordance(b,a),
          'action_mean_min':float(truth.min()),'action_mean_max':float(truth.max()),
          'action_advantages_over_native':(truth-truth[lock['choices']['mulligan_min_q32']]).tolist(),
          'all_candidate_futures_succeed':bool(y[i].all()),'all_candidate_futures_fail':bool(not y[i].any())})
    diagnostics={}
    for name in ('native','foresight','fierce_inspired','repeatability_a_predicts_b','repeatability_b_predicts_a'):
        metrics=[r['concordance'][name] if name in r['concordance'] else r[name] for r in rows]
        values=np.array([m['value'] for m in metrics if m['value'] is not None])
        interval=None
        if len(values):
            picks=np.random.default_rng(cfg['bootstrap_seed']+1).integers(len(values),size=(cfg['bootstrap_draws'],len(values)))
            interval=np.quantile(values[picks].mean(1),[.025,.975]).tolist()
        diagnostics[name]={'conditional_source_mean':float(values.mean()) if len(values) else None,
                          'conditional_source_interval_95':interval,'informative_sources':len(values),
                          'unequal_outcome_pairs':sum(m['unequal_outcome_pairs'] for m in metrics),
                          'outcome_ties':sum(m['outcome_ties'] for m in metrics),
                          'score_ties_on_unequal_pairs':sum(m['score_ties_on_unequal_pairs'] for m in metrics)}
    result['diagnostics']={'per_source':rows,'summary':diagnostics,'eligible_sources':len(rows),
                          'tie_policy':'Half credit for score ties; exclude outcome ties only in conditional concordance'}
    return result
