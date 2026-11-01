"""Fixed full-cohort endpoints for the continuous-search pilot."""
import argparse
from pathlib import Path
import time
import numpy as np
from continuous_geometry import METHODS, FrozenScore, choices, without_timing
from run_continuous_geometry import validate, verify_complete
import run_mechanism_pilot as base
from paired_supervision import verify_frozen
from report_paired_supervision import paired


def analyze(raw,cfg):
    assert [r['seed'] for r in raw]==cfg['test_seeds']==list(range(30000,30064))
    ys={m:np.asarray([r['outcomes'][m] if r['eligible'] else [1.]*8 for r in raw]) for m in METHODS}
    draws=np.random.default_rng(cfg['bootstrap_seed']).integers(0,64,(10000,64))
    eligible=[r for r in raw if r['eligible']]
    methods={}
    for m,y in ys.items():
        rates=y.mean(1);record={'success_rate':float(y.mean()),'successes':int(y.sum()),
            'success_interval_95':np.quantile(rates[draws].mean(1),[.025,.975]).tolist(),
            'versus_nominal':paired(y,ys['nominal'],draws)}
        if eligible:
            ch=[r['search'][m]['choice'] for r in eligible]
            pred=np.asarray([c['probability']-r['search']['grid5']['choice']['probability'] for c,r in zip(ch,eligible)])
            measured=np.asarray([np.mean(r['outcomes'][m])-np.mean(r['outcomes']['grid5']) for r in eligible])
            disagreements=0
            for r in eligible:
                query=r['search'][m]['queries'];scores=np.asarray([q['member_success_logits'] for q in query])
                winners=[query[int(i)]['action_sha256'] for i in scores.argmax(0)]
                disagreements+=len(set(winners))>1
            record.update(eligible_sources=len(eligible),amplitudes=[c['z'] for c in ch],
                changed_actions_vs_grid5=sum(c['action_sha256']!=r['search']['grid5']['choice']['action_sha256'] for c,r in zip(ch,eligible)),
                off_original_amplitudes=sum(c['z'] not in (0.,-1.,-.5,.5,1.) for c in ch),boundary_choices=sum(abs(c['z'])==1 for c in ch),
                predicted_logit_gain_vs_grid5=[c['score']-r['search']['grid5']['choice']['score'] for c,r in zip(ch,eligible)],
                predicted_probability_gain_vs_grid5=pred.tolist(),measured_gain_vs_grid5=measured.tolist(),
                effect_prediction_mse_descriptive=float(np.mean((pred-measured)**2)),
                dense_minus_selected_score=[r['dense_best']['score']-c['score'] for c,r in zip(ch,eligible)],
                member_disagreement_sources=disagreements,
                selected_member_logit_std=[float(np.std(c['member_success_logits'])) for c in ch],
                total_score_slots=sum(r['search'][m]['score_slots'] for r in eligible),
                total_unique_head_evaluations=sum(r['search'][m]['unique_head_evaluations'] for r in eligible))
        methods[m]=record
    contrasts={f'cem37_minus_{m}':paired(ys['cem37'],ys[m],draws) for m in ('grid5','uniform37','nominal')}
    for c in contrasts.values():
        d=np.asarray(c['per_source_difference']);c.update(improved_sources=int((d>0).sum()),worsened_sources=int((d<0).sum()),tied_sources=int((d==0).sum()))
    return {'complete':True,'allocated_sources':cfg['test_seeds'],'eligible_sources':[r['seed'] for r in eligible],
        'early_success_exclusions':[r['seed'] for r in raw if not r['eligible']],
        'methods':methods,'primary':contrasts['cem37_minus_grid5'],'contrasts':contrasts,
        'uncertainty':'64 source-cluster units with eight nested futures; fixed models and one prespecified optimizer RNG per source. Secondary intervals unadjusted.',
        'limitations':['Exploratory one-task, one-policy, one-dimensional correction study.',
            'More optimized score is not evidence of better execution; no simulator feedback entered search.',
            'Dense score sweep is approximate and not a privileged action-value oracle.',
            'No per-member or intermediate-round execution claims: only final method choices were simulated.',
            'A 64-source pilot may not resolve small gains; absence of a clear difference is not equivalence.']}


def report(run):
    cfg=base.read(run/'protocol.json');validate(cfg);base.verify_inputs(run);frozen=verify_frozen(run)
    assert sorted(int(p.name.split('-')[1]) for p in (run/'test').glob('episode-*'))==cfg['test_seeds']
    for seed in cfg['preflight_seeds']:
        base.verify_completed(run/'preflight'/f'episode-{seed}',cfg,'preflight')
        assert base.read(run/'preflight'/f'episode-{seed}'/'complete.json')['replay']['passed']
    raw=[];hashes={};selected=base.read(run/'selection.json')
    for seed in cfg['test_seeds']:
        folder=run/'test'/f'episode-{seed}';verify_complete(folder,cfg);row=base.read(folder/'complete.json')
        hashes[str(folder/'complete.json')]=base.sha(folder/'complete.json')
        if not row['eligible']:raw.append({'seed':seed,'eligible':False});continue
        choice=base.read(folder/'choices.json');p=choice['payload']
        assert choice['locked_unix']>=frozen['frozen_unix']
        assert p['selection_sha256']==base.sha(run/'selection.json') and p['protocol_sha256']==base.sha(run/'protocol.json')
        assert p['model_sha256']=={path:base.sha(path) for path in selected['paths']}
        with np.load(folder/'source_inputs.npz') as f:score=FrozenScore(cfg['model_bundle'],f['x'],f['full'])
        assert without_timing(choices(score,seed))==p['search'],'Same-platform optimization replay differs'
        diagnostic=base.read(folder/'score_sweep.json')
        # Every diagnostic score is reproduced; it is never used to replace choices.
        for point in diagnostic['points']:assert score.query(point['z'])=={k:v for k,v in point.items() if k!='slot'}
        assert len(diagnostic['points'])==1001
        raw.append({'seed':seed,'eligible':True,'outcomes':row['outcomes'],'search':p['search'],
                    'method_to_action':p['method_to_action'],'dense_best':diagnostic['best']})
    result=analyze(raw,cfg);out=run/'evaluation';out.mkdir(exist_ok=True)
    base.atomic_json(out/'raw_predictions.json',raw);base.atomic_json(out/'results.json',result)
    lines=['# Continuous geometry-score pilot','',f"All 64 sources included; {len(result['eligible_sources'])} eligible; {len(result['early_success_exclusions'])} early successes.",'',
        '| Method | Success | Difference vs nominal | Paired 95% interval | Rescues / losses |','|---|---:|---:|---|---:|']
    for m,r in result['methods'].items():
        c=r['versus_nominal'];lo,hi=c['interval_95']
        lines.append(f"| {m} | {r['success_rate']:.2%} | {100*c['difference']:+.2f} pp | [{100*lo:+.2f}, {100*hi:+.2f}] | {c['rescued_futures']:.0f} / {c['lost_futures']:.0f} |")
    lines+=['','Primary and secondary comparisons:']
    for name,c in result['contrasts'].items():
        lo,hi=c['interval_95'];lines.append(f"- {name}: {100*c['difference']:+.2f} pp [{100*lo:+.2f}, {100*hi:+.2f}]; rescues/losses {c['rescued_futures']:.0f}/{c['lost_futures']:.0f}.")
    lines+=['',result['uncertainty'],'',*result['limitations'],'','Full amplitude, score-gap, disagreement and effect-error diagnostics are in results.json; all source predictions and outcomes are retained.']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=list(METHODS);means=np.asarray([result['methods'][m]['success_rate'] for m in names])*100
    ci=np.asarray([result['methods'][m]['success_interval_95'] for m in names])*100
    fig,ax=plt.subplots(figsize=(8,4),constrained_layout=True)
    ax.errorbar(means,np.arange(4),xerr=np.maximum(0,np.stack([means-ci[:,0],ci[:,1]-means])),fmt='o',capsize=4)
    ax.set_yticks(np.arange(4),['Nominal','Five-point selector','Uniform coverage (37)','Adaptive CEM (37)']);ax.invert_yaxis()
    ax.set_xlabel('Success percentage; 95% source-cluster interval');ax.set_title('Continuous correction search: 64 fresh sources')
    fig.savefig(out/'comparison.png',dpi=180);plt.close(fig)
    base.atomic_json(out/'verification.json',{'passed':True,'verified_unix':time.time(),'cohort_complete_sha256':hashes,
        'frozen_models_sha256':base.sha(run/'frozen_models.json'),
        'artifact_sha256':{p.name:base.sha(p) for p in out.iterdir() if p.name!='verification.json'}})
    print({'complete':True,'primary':result['primary']['difference']},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);report(p.parse_args().run.resolve())
