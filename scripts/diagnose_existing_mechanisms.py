"""Exploratory diagnostics of frozen DML artifacts; no training or simulation."""
from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'reports/reference-mechanism-check-2026-11-01'
RUN = ROOT / 'runs/reference-mechanism-check-2026-11-01'
BOOT = 2026110109
INPUTS = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    path = Path(path)
    INPUTS[str(path.relative_to(ROOT))] = sha(path)
    return json.loads(path.read_text())


def array(path):
    path = Path(path)
    INPUTS[str(path.relative_to(ROOT))] = sha(path)
    return np.load(path, allow_pickle=False)


def correlation(a, b):
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    if np.std(a) < 1e-14 or np.std(b) < 1e-14:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def auc(scores, outcomes):
    s = np.broadcast_to(scores[..., None], outcomes.shape).ravel()
    y = outcomes.ravel().astype(bool)
    if y.all() or (~y).all():
        return None
    ranks = rankdata(s, method='average')
    n = int(y.sum())
    return float((ranks[y].sum() - n * (n + 1) / 2) / (n * (~y).sum()))


def mean_interval(per_source, seed=BOOT):
    d = np.asarray(per_source, dtype=float)
    d = d[np.isfinite(d)]
    if not len(d):
        return {'mean': None, 'interval_95': None, 'sources': 0}
    draws = np.random.default_rng(seed).integers(0, len(d), (10000, len(d)))
    return {'mean': float(d.mean()),
            'interval_95': np.quantile(d[draws].mean(1), [.025, .975]).tolist(),
            'sources': len(d)}


def decomposition(values):
    """Balanced two-way ANOVA decomposition; no fitted deployment model."""
    x = np.asarray(values, dtype=float)
    grand = x.mean()
    source = x.mean(1, keepdims=True) - grand
    action = x.mean(0, keepdims=True) - grand
    interaction = x - grand - source - action
    terms = np.array([np.mean(source ** 2), np.mean(action ** 2),
                      np.mean(interaction ** 2)])
    np.testing.assert_allclose(terms.sum(), np.var(x), atol=1e-14)
    fractions = terms / terms.sum() if terms.sum() > 0 else np.zeros(3)
    return dict(zip(['source', 'action_main', 'source_action'], map(float, fractions))), interaction


def concordance(scores, q):
    nums = np.zeros(len(q)); dens = np.zeros(len(q), dtype=int)
    score_ties = 0
    for a, b in itertools.combinations(range(q.shape[1]), 2):
        delta = q[:, a] - q[:, b]
        valid = delta != 0
        sd = scores[:, a] - scores[:, b]
        nums += valid * ((delta * sd > 0) + .5 * (sd == 0))
        dens += valid
        score_ties += int(np.sum(valid & (sd == 0)))
    per = np.divide(nums, dens, out=np.full(len(q), np.nan), where=dens > 0)
    return per, {'informative_sources': int((dens > 0).sum()),
                 'unequal_outcome_pairs': int(dens.sum()), 'score_ties': score_ties,
                 'outcome_tied_pairs': int(len(q) * q.shape[1] * (q.shape[1]-1)//2 - dens.sum())}


def statistics(logits, y):
    p = expit(logits); q = y.mean(-1)
    effect = q[:, 1:] - q[:, :1]
    pred = p[:, 1:] - p[:, :1]
    mse = ((pred-effect)**2).mean(1)
    c, denom = concordance(logits, q)
    components, interaction = decomposition(logits)
    _, qi = decomposition(q)
    chosen = np.argmax(logits, axis=1)
    selected = y[np.arange(len(y)), chosen]
    per_future_delta = y[:, 1:] - y[:, :1]
    noise = per_future_delta.var(-1, ddof=1) / y.shape[-1]
    return {
        'branch_outcome_auc_descriptive': auc(logits, y),
        'source_mean_pearson': correlation(p.mean(1), q.mean(1)),
        'within_source_pearson': correlation(p-p.mean(1, keepdims=True), q-q.mean(1, keepdims=True)),
        'source_action_residual_pearson': correlation(interaction, qi),
        'score_variation_fractions': components,
        'concordance': mean_interval(c), 'concordance_denominators': denom,
        'effect_mse': mean_interval(mse),
        'estimated_effect_noise_mse': float(noise.mean()),
        'noise_subtracted_effect_mse_descriptive': float(mse.mean()-noise.mean()),
        'success_rate': float(selected.mean()), 'gain_vs_nominal': mean_interval((selected-y[:, 0]).mean(1)),
        'choices': np.bincount(chosen, minlength=y.shape[1]).tolist(),
        'per_source_effect_mse': mse.tolist(),
        'per_source_concordance': [None if not np.isfinite(v) else float(v) for v in c],
    }


def split_future(y):
    values, same = [], []
    repeat_corr = []
    index = np.arange(len(y))
    for a in itertools.combinations(range(8), 4):
        b = [i for i in range(8) if i not in a]
        qa, qb = y[:, :, list(a)].mean(2), y[:, :, b].mean(2)
        choice = np.argmax(qa, 1)
        values.append(qb[index, choice] - qb[:, 0])
        same.append(qa[index, choice] - qa[:, 0])
        _, ia = decomposition(qa); _, ib = decomposition(qb)
        repeat_corr.append(correlation(ia, ib))
    values = np.mean(values, 0); same = np.mean(same, 0)
    valid_corr = [v for v in repeat_corr if v is not None]
    return {'opposite_half_gain': mean_interval(values),
            'same_half_apparent_gain': mean_interval(same),
            'mean_interaction_repeatability': float(np.mean(valid_corr)) if valid_corr else None,
            'defined_interaction_partitions': len(valid_corr),
            'directed_partitions': 70,
            'per_source_opposite_half_gain': values.tolist()}


def geometry():
    folder = ROOT/'runs/geometry-fresh-2026-11-01-cluster/evaluation'
    verified = read(folder/'verification.json')
    assert verified['passed']
    for name in ['raw_predictions.json', 'results.json']:
        assert sha(folder/name) == verified['artifact_sha256'][name]
    original = read(folder/'results.json'); raw = read(folder/'raw_predictions.json')
    assert not raw['early_success_exclusions']
    rows = sorted(raw['sources'], key=lambda r:r['seed'])
    assert [r['seed'] for r in rows] == list(range(29000, 29128))
    y = np.asarray([r['outcomes'] for r in rows])
    assert y.shape == (128,5,8) and np.isin(y,[0,1]).all()
    stats = {}; logits = {}; selected = {}
    for arm in ['absolute','object_centered']:
        members = np.asarray([r['scores'][arm]['member_success_logits'] for r in rows])
        logits[arm] = members.mean(1)
        choice = np.argmax(logits[arm],1)
        assert choice.tolist() == [r['scores'][arm]['choice'] for r in rows]
        selected[arm] = y[np.arange(128),choice]
        stats[arm] = statistics(logits[arm],y)
        np.testing.assert_allclose(stats[arm]['success_rate'], original['methods'][arm]['success_rate'])
        np.testing.assert_allclose(stats[arm]['effect_mse']['mean'], original['methods'][arm]['delta_mse'],atol=2e-8)
        np.testing.assert_allclose(stats[arm]['concordance']['mean'],original['methods'][arm]['concordance']['mean'])
    q = y.mean(2)
    result = {'sources':128,'futures_per_action':8,'actions':[0,-1,-.5,.5,1], 'models':stats,
              'observed_outcome_variation_fractions':decomposition(q)[0],
              'zero_effect_mse':float(np.mean((q[:,1:]-q[:,:1])**2)),
              'split_future':split_future(y),
              'same_bank_hindsight_gain_descriptive':mean_interval(q.max(1)-q[:,0]),
              'geometry_minus_absolute_success':mean_interval((selected['object_centered']-selected['absolute']).mean(1)),
              'geometry_minus_absolute_effect_mse':mean_interval(np.array(stats['object_centered']['per_source_effect_mse'])-stats['absolute']['per_source_effect_mse'])}
    np.testing.assert_allclose(result['geometry_minus_absolute_success']['mean'],original['primary']['difference'])
    np.testing.assert_allclose(result['split_future']['opposite_half_gain']['mean'],original['methods']['split_half_simulator']['versus_nominal']['difference'])
    np.savez_compressed(RUN/'geometry-arrays.npz',outcomes=y,absolute=logits['absolute'],object_centered=logits['object_centered'])
    return result


def continuous():
    folder=ROOT/'reports/continuous-geometry-2026-11-01'
    receipt=read(folder/'delivery-manifest.json')
    for name in ['raw_predictions.json','results.json']:
        assert sha(folder/name)==receipt['sha256'][name]
    raw=read(folder/'raw_predictions.json'); original=read(folder/'results.json')
    rows=sorted(raw,key=lambda r:r['seed'])
    assert [r['seed'] for r in rows]==list(range(30000,30064))
    assert all(r['eligible'] for r in rows)
    y={m:np.asarray([r['outcomes'][m] for r in rows]) for m in ['nominal','grid5','uniform37','cem37']}
    records={}
    for method in y:
        choices=[r['search'][method]['choice'] for r in rows]
        probabilities=np.array([c['probability'] for c in choices])
        scores=np.array([c['score'] for c in choices])
        assert all(abs(c['score']-np.mean(c['member_success_logits']))<1e-12 for c in choices)
        np.testing.assert_allclose(expit(scores),probabilities,atol=1e-14)
        expected=np.array([max(q['score'] for q in r['search'][method]['queries']) for r in rows])
        np.testing.assert_allclose(scores,expected,atol=1e-14)
        pg=np.array([r['search']['grid5']['choice']['probability'] for r in rows])
        sg=np.array([r['search']['grid5']['choice']['score'] for r in rows])
        gain=(y[method]-y['grid5']).mean(1)
        changed=np.array([c['action_sha256']!=r['search']['grid5']['choice']['action_sha256'] for c,r in zip(choices,rows)])
        np.testing.assert_allclose(y[method].mean(),original['methods'][method]['success_rate'])
        records[method]={
            'success_rate':float(y[method].mean()),
            'versus_grid5':mean_interval(gain),
            'versus_nominal':mean_interval((y[method]-y['nominal']).mean(1)),
            'rescues_vs_grid5':int(np.sum(y[method]*(1-y['grid5']))),
            'losses_vs_grid5':int(np.sum((1-y[method])*y['grid5'])),
            'mean_logit_gain_vs_grid5':float(np.mean(scores-sg)),
            'mean_output_gain_vs_grid5':float(np.mean(probabilities-pg)),
            'output_minus_measured_increment':mean_interval(probabilities-pg-gain),
            'score_output_bias_descriptive':float(np.mean(probabilities-y[method].mean(1))),
            'mean_gap_to_score_sweep':float(np.mean([r['dense_best']['score']-c['score'] for r,c in zip(rows,choices)])),
            'changed_vs_grid5':int(changed.sum()),
            'gain_on_changed_sources':mean_interval(gain[changed]),
            'boundary_choices':int(sum(abs(c['z'])==1 for c in choices)),
            'off_anchor_choices':int(sum(c['z'] not in [0,-1,-.5,.5,1] for c in choices)),
        }
    return {'sources':64,'models':records,
            'cem_minus_uniform':mean_interval((y['cem37']-y['uniform37']).mean(1)),
            'warning':'Only final selected actions have measured outcomes; score outputs are not calibrated causal probabilities.'}


def trajectories():
    folder=ROOT/'runs/geometry-aware-2026-11-01/fit'
    original=read(folder/'results.json')
    manifest=read(ROOT/'runs/geometry-aware-2026-11-01/input-manifest.json')
    data_path=Path(manifest['data'])
    assert sha(data_path)==manifest['files'][str(data_path)]
    data=array(data_path)
    assert data['train_seeds'].tolist()==list(range(28000,28128))
    assert data['selection_seeds'].tolist()==list(range(28200,28232))
    curves={}; initial={}; snapshots=0
    for arm in ['absolute','object_centered']:
        for seed in [11,22,33]:
            receipt=read(folder/f'{arm}-{seed}/receipt.json')
            for step,h in receipt['snapshots'].items():
                assert sha(folder/f'{arm}-{seed}/update-{step}.pt')==h
                snapshots+=1
        curves[arm]=[]
        for row in original['ensembles'][arm]['history']:
            step=row['update']; result={'update':step}
            for role in ['train','selection']:
                members=array(folder/f'predictions-{arm}-{role}-{step}.npy')
                assert members.shape==(3,len(data[f'{role}_seeds']),5)
                p=expit(members.astype(float).mean(0)); y=data[f'{role}_y']; q=y.mean(2)
                delta=p[:,1:]-p[:,:1]-(q[:,1:]-q[:,:1])
                mse=float(np.mean(delta**2)); chosen=np.argmax(members.mean(0),1)
                success=float(y[np.arange(len(y)),chosen].mean())
                con,_=concordance(members.mean(0),q)
                np.testing.assert_allclose(mse,row[role]['difference_mse'],atol=2e-7)
                np.testing.assert_allclose(success,row[role]['selected_success_descriptive'])
                result[role]={'effect_mse':mse,'success_descriptive':success,'concordance':float(np.nanmean(con))}
                if step==0:initial[(arm,role)]=members.copy()
            curves[arm].append(result)
    equality={r:float(np.max(np.abs(initial[('absolute',r)]-initial[('object_centered',r)]))) for r in ['train','selection']}
    assert max(equality.values())<1e-6
    return {'curves':curves,'initial_prediction_max_discrepancy':equality,
            'verified_snapshot_hashes':snapshots,'reused_development_data':True,
            'selected_updates_unchanged':{'absolute':250,'object_centered':100}}


def figure(result):
    fig,axes=plt.subplots(1,3,figsize=(15,4.4),layout='constrained')
    colors={'absolute':'#a96039','object_centered':'#176b88'}
    for arm in colors:
        a=result['geometry']['models'][arm]
        ci=a['concordance']['interval_95'];m=a['concordance']['mean'];x=list(colors).index(arm)
        axes[0].errorbar(x,m,yerr=[[m-ci[0]],[ci[1]-m]],fmt='o',color=colors[arm],capsize=5)
    axes[0].axhline(.5,color='gray',ls=':');axes[0].set_xticks([0,1],['Absolute','Object-centered'])
    axes[0].set_ylim(.4,.9);axes[0].set_ylabel('Within-state concordance')
    axes[0].set_title('Action ranking: 128 existing sources')
    for arm,rows in result['trajectories']['curves'].items():
        for role,ls in [('train','--'),('selection','-')]:
            axes[1].plot([r['update'] for r in rows],[r[role]['effect_mse'] for r in rows],ls,color=colors[arm],label=f'{arm.replace("_"," ")} / {role}')
    axes[1].set_xscale('symlog',linthresh=10);axes[1].set_yscale('log')
    axes[1].set_title('Existing fitting trajectories');axes[1].set_xlabel('Saved update');axes[1].set_ylabel('Action-effect MSE')
    axes[1].legend(fontsize=7)
    for i,method in enumerate(['uniform37','cem37']):
        a=result['continuous']['models'][method]['versus_grid5'];m=a['mean']*100;ci=np.asarray(a['interval_95'])*100
        axes[2].errorbar(i,m,yerr=[[m-ci[0]],[ci[1]-m]],fmt='o',color='#176b88',capsize=5)
    axes[2].axhline(0,color='gray',ls=':');axes[2].set_xticks([0,1],['Uniform-37','CEM-37'])
    axes[2].set_title('Extra search: separate 64-source cohort');axes[2].set_ylabel('Success gain over Grid-5 (pp)')
    fig.suptitle('Exploratory existing-data diagnostics • frozen models • source-bootstrap intervals',fontsize=12)
    fig.savefig(REPORT/'diagnostics.png',dpi=180);fig.savefig(REPORT/'diagnostics.pdf');plt.close(fig)


def main():
    REPORT.mkdir(exist_ok=True,parents=True);RUN.mkdir(exist_ok=True,parents=True)
    result={'status':'complete','exploratory':True,'new_training':False,'new_simulation':False,
            'bootstrap_seed':BOOT,'bootstrap_repetitions':10000,
            'geometry':geometry(),'continuous':continuous(),'trajectories':trajectories()}
    result['input_sha256']=INPUTS;result['script_sha256']=sha(__file__)
    (REPORT/'diagnostics.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    figure(result)
    print(json.dumps({'status':'complete','input_files':len(INPUTS),
                      'geometry':{a:{k:v for k,v in d.items() if not k.startswith('per_source')} for a,d in result['geometry']['models'].items()},
                      'split_future':{k:v for k,v in result['geometry']['split_future'].items() if not k.startswith('per_source')},
                      'continuous':result['continuous']},indent=2))


if __name__=='__main__':main()
