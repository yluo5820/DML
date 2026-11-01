"""Audit and evaluate the full frozen fresh geometry cohort, without test selection."""
import argparse
import itertools
from pathlib import Path
import time

import numpy as np
from scipy.special import expit

import geometry_fresh as geometry
import paired_supervision as learning
import run_mechanism_pilot as base
from report_paired_supervision import paired


def exhaustive_split_half(y):
    """Each future is scored using the action chosen on the opposite four."""
    result = np.zeros((len(y),8)); ids = np.arange(len(y))
    for rest in itertools.combinations(range(1,8),3):
        first = np.array((0,*rest)); second = np.array([i for i in range(8) if i not in first])
        a = y[:,:,first].mean(-1).argmax(1); b = y[:,:,second].mean(-1).argmax(1)
        result[:,first] += y[ids,b][:,first]/35
        result[:,second] += y[ids,a][:,second]/35
    return np.clip(result,0,1)


def ranking(logits,y):
    means = y.mean(-1); rows = []; pairs = ties = 0
    for s,q in zip(logits,means):
        values = []
        for i,j in itertools.combinations(range(5),2):
            if q[i] == q[j]: continue
            v = (s[i]-s[j])*(q[i]-q[j]); ties += int(v == 0); pairs += 1
            values.append(1. if v>0 else .5 if v==0 else 0.)
        if values: rows.append(float(np.mean(values)))
    return {'mean':float(np.mean(rows)) if rows else None,'informative_sources':len(rows),
            'unequal_mean_pairs':pairs,'score_ties':ties,'all_action_tie_sources':len(y)-len(rows)}


def effect_mse(logits,y):
    p = expit(logits); q = y.mean(-1)
    return ((p[:,1:]-p[:,:1])-(q[:,1:]-q[:,:1]))**2


def analyze(raw,cfg,selected):
    allocated = cfg['test_seeds']; rows = raw['sources']; early = raw['early_success_exclusions']
    assert len(set(allocated)) == len(allocated) == 128
    assert [r['seed'] for r in rows] == sorted(set(allocated)-set(early))
    assert len(set(early)) == len(early) and set(early).issubset(allocated)
    y = np.asarray([r['outcomes'] for r in rows],float).reshape(-1,5,8)
    assert np.all((y==0)|(y==1))
    ids = np.arange(len(y)); mapping = {r['seed']:i for i,r in enumerate(rows)}
    def all_sources(values):
        return np.asarray([values[mapping[s]] if s in mapping else np.ones(8) for s in allocated])
    members = {a:np.asarray([r['scores'][a]['member_success_logits'] for r in rows]).reshape(-1,3,5) for a in geometry.ARMS}
    choices = {a:v.mean(1).argmax(1) for a,v in members.items()}
    for a in geometry.ARMS:
        assert choices[a].tolist() == [r['scores'][a]['choice'] for r in rows]
    outcomes = {a:all_sources(y[ids,c]) for a,c in choices.items()}
    outcomes.update(nominal=all_sources(y[:,0]),uniform_expected=all_sources(y.mean(1)),
                    always_minus_full=all_sources(y[:,1]),development_constant=all_sources(y[:,selected['constant_choice']]),
                    same_bank_hindsight=all_sources(y[ids,y.mean(-1).argmax(1)]),
                    per_future_hindsight=all_sources(y.max(1)),split_half_simulator=all_sources(exhaustive_split_half(y)))
    draws = np.random.default_rng(cfg['bootstrap_seed']).integers(0,128,(cfg['bootstrap_repetitions'],128))
    methods = {}
    for arm,v in outcomes.items():
        rates = v.mean(1)
        record = {'success_rate':float(rates.mean()),'successes_or_expectation_over_1024_futures':float(v.sum()),
                  'success_interval_95':np.quantile(rates[draws].mean(1),[.025,.975]).tolist(),
                  'versus_nominal':paired(v,outcomes['nominal'],draws)}
        if arm in members:
            scores = members[arm].mean(1); errors = effect_mse(scores,y)
            record.update(choices=choices[arm].tolist(),choice_counts=np.bincount(choices[arm],minlength=5).tolist(),
                          delta_mse=float(errors.mean()) if len(y) else None,
                          per_source_delta_mse=errors.mean(1).tolist(),concordance=ranking(scores,y),
                          members=[])
            for k,seed in enumerate(geometry.SEEDS):
                c = members[arm][:,k].argmax(1); values = all_sources(y[ids,c]); error = effect_mse(members[arm][:,k],y)
                record['members'].append({'seed':seed,'choices':c.tolist(),'success_rate':float(values.mean()),
                    'versus_nominal':paired(values,outcomes['nominal'],draws),'delta_mse':float(error.mean()) if len(y) else None,
                    'concordance':ranking(members[arm][:,k],y)})
        methods[arm] = record
    primary = paired(outcomes['object_centered'],outcomes['absolute'],draws)
    difference = np.asarray(methods['object_centered']['per_source_delta_mse'])-methods['absolute']['per_source_delta_mse']
    ed = np.random.default_rng(cfg['bootstrap_seed']+1).integers(0,len(y),(cfg['bootstrap_repetitions'],len(y))) if len(y) else None
    summary = {'complete':True,'allocated_test_seeds':allocated,'eligible_test_seeds':[r['seed'] for r in rows],
        'early_success_exclusions':early,'source_count':128,'futures_per_source':8,'selected_updates':selected['updates'],
        'primary':primary,'methods':methods,'development_constant':selected['constant_choice'],
        'zero_effect_mse':float(np.mean((y[:,1:].mean(-1)-y[:,:1].mean(-1))**2)) if len(y) else None,
        'delta_mse_object_centered_minus_absolute':{'difference':float(difference.mean()) if len(y) else None,
            'interval_95':np.quantile(difference[ed].mean(1),[.025,.975]).tolist() if len(y) else None},
        'uncertainty':'Paired source-cluster percentile bootstrap (10,000 draws), conditional on frozen fitted ensembles. Eight futures remain nested. No retraining uncertainty.',
        'limitations':['One task, policy, decision step and correction family; no continuous-search or task-generalization claim.',
            'Rule developed after viewing reused development data, frozen before this fresh cohort.',
            'Same training budget and selection criterion; selected updates differ between arms.',
            'Empirical action values use eight futures and are noisy; ranking metrics condition on unequal empirical means.',
            'Split-half simulator uses privileged branch outcomes; hindsight controls are optimistic, not deployed methods.',
            'Secondary intervals are not multiplicity-adjusted; the primary comparison is fixed.']}
    return summary,{k:v.tolist() for k,v in outcomes.items()}


def render(output,result):
    lines=['# Fresh paired geometry evaluation','',
           f"Complete allocation: 128 sources, {len(result['eligible_test_seeds'])} eligible, {len(result['early_success_exclusions'])} early successes. Five corrections × eight paired futures per eligible source.",'',
           f"Frozen development-selected updates: {result['selected_updates']}. Both retain all three members and use the same selection rule; no new fitting or test selection.",'',
           '| Method | Success | Difference vs nominal | 95% source interval | Rescued / lost futures |',
           '|---|---:|---:|---|---:|']
    for arm,row in result['methods'].items():
        c=row['versus_nominal'];lo,hi=c['interval_95']
        lines.append(f"| {arm} | {row['success_rate']:.2%} | {100*c['difference']:+.2f} pp | [{100*lo:+.2f}, {100*hi:+.2f}] | {c['rescued_futures']:.2f} / {c['lost_futures']:.2f} |")
    p=result['primary'];lo,hi=p['interval_95']
    lines += ['',f"**Primary object-centered minus absolute: {100*p['difference']:+.2f} pp [{100*lo:+.2f}, {100*hi:+.2f}].** Rescues: {p['rescued_futures']:g}; lost successes: {p['lost_futures']:g}.",'',
              'Uniform and split-half counts are expectations. Split-half averages every balanced 4/4 partition with actions evaluated only on the opposite half. Same-bank hindsight chooses a single action using the same eight futures; per-future hindsight can choose separately after each outcome. Both are optimistic controls.', '',
              'Action-effect errors, concordance/tie denominators and all three members are in results.json. Intervals treat sources, not the 1,024 nested futures, as independent units.','',*result['limitations']]
    (output/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=['nominal','absolute','object_centered','uniform_expected','always_minus_full','development_constant','split_half_simulator','same_bank_hindsight','per_future_hindsight']
    means=np.array([result['methods'][a]['success_rate'] for a in names])*100
    ci=np.array([result['methods'][a]['success_interval_95'] for a in names])*100
    fig,ax=plt.subplots(figsize=(10,5),constrained_layout=True)
    ax.errorbar(means,np.arange(len(names)),xerr=np.maximum(0,np.stack([means-ci[:,0],ci[:,1]-means])),fmt='o',capsize=3)
    ax.set_yticks(np.arange(len(names)),names);ax.invert_yaxis();ax.set_xlabel('Success percentage; 95% source-cluster interval')
    ax.set_title('Fresh paired evaluation: 128 source episodes, eight futures each')
    fig.savefig(output/'comparison.png',dpi=180);plt.close(fig)


def report(run):
    from run_geometry_fresh import validate
    from run_paired_supervision import verify_complete
    cfg=base.read(run/'protocol.json');validate(cfg);base.verify_inputs(run)
    frozen=learning.verify_frozen(run);selected=base.read(run/'selection.json')
    raw={'sources':[],'early_success_exclusions':[]};hashes={}
    assert sorted(int(p.name.split('-')[1]) for p in (run/'test').glob('episode-*'))==cfg['test_seeds']
    for seed in cfg['preflight_seeds']:
        base.verify_completed(run/'preflight'/f'episode-{seed}',cfg,'preflight')
    for seed in cfg['test_seeds']:
        folder=run/'test'/f'episode-{seed}';verify_complete(folder,cfg)
        row=base.read(folder/'complete.json');hashes[str(folder/'complete.json')]=base.sha(folder/'complete.json')
        if not row['eligible']:
            raw['early_success_exclusions'].append(seed);continue
        choice=base.read(folder/'choices.json')
        assert choice['locked_unix']>=frozen['frozen_unix']
        payload=choice['payload']
        assert payload['selection_sha256']==base.sha(run/'selection.json')
        assert payload['source_sha256']==base.sha(folder/'source.json') and payload['bank_sha256']==base.sha(folder/'bank_inputs.npz')
        assert payload['model_sha256']=={p:base.sha(p) for paths in selected['paths'].values() for p in paths}
        with np.load(folder/'bank_inputs.npz') as f:scores=geometry.scores(selected['paths'],f['x'])
        assert scores==payload['scores'],'Locked scores do not reproduce on the collection platform'
        raw['sources'].append({'seed':seed,'outcomes':row['outcomes'],'scores':scores})
    results,outcomes=analyze(raw,cfg,selected);raw['outcomes_all_allocated']=outcomes
    output=run/'evaluation';output.mkdir(exist_ok=True)
    base.atomic_json(output/'results.json',results);base.atomic_json(output/'raw_predictions.json',raw);render(output,results)
    base.atomic_json(output/'verification.json',{'passed':True,'verified_unix':time.time(),'cohort_complete_sha256':hashes,
        'frozen_models_sha256':base.sha(run/'frozen_models.json'),'artifact_sha256':{p.name:base.sha(p) for p in output.iterdir() if p.name!='verification.json'},
        'checks':['Full allocated cohort','All source/trajectory/choice/model hashes','Five-by-eight banks','Exact reversed-order checks',
                  'Pre-action choices locked before outcomes','Reproduced model predictions','Source-cluster paired estimates']})
    print({'complete':True,'primary':results['primary']['difference']},flush=True)
    return results


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True)
    report(parser.parse_args().run.resolve())
