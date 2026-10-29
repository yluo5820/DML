"""Independently audit the frozen presentation run and make its report/figure.

Uses rank-statistic AUROC, not the evaluator's sklearn metric implementation.
Reads complete outputs only; does not train, select, or change any model.
"""
import argparse
import hashlib
import io
import json
import math
import subprocess
import tarfile
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

LABELS={'state_mlp':'Current state MLP','action_mlp':'State + action MLP',
        'action_gru':'Temporal GRU','predictive_gru':'Predictive GRU',
        'diffusion_loss':'Diffusion loss','RND':'RND','logpZO':'logpZO'}
ORDER=['diffusion_loss','RND','logpZO','state_mlp','action_mlp','action_gru','predictive_gru']


def read(path): return json.loads(Path(path).read_text())


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''): digest.update(block)
    return digest.hexdigest()


def rank_auc(y,score):
    """Mann–Whitney AUROC with half credit for ties, optionally batched."""
    y=np.asarray(y);score=np.asarray(score)
    positive=y.sum(axis=-1);negative=y.shape[-1]-positive
    numerator=(rankdata(score,axis=-1)*y).sum(axis=-1)-positive*(positive+1)/2
    with np.errstate(divide='ignore',invalid='ignore'):
        return numerator/(positive*negative)


def check_equal(actual,expected):
    np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-12)


def audit(run):
    cfg=read(run/'protocol.json');results=read(run/'evaluation/results.json')
    frozen=read(run/'frozen_models.json');source=read(run/'source-receipt.json')
    workflow=read(run/'workflow_status.json')
    assert results['complete'] and workflow['stage']=='complete'
    assert results['protocol_sha256']==sha(run/'protocol.json')
    assert results['frozen_models_sha256']==sha(run/'frozen_models.json')
    assert frozen['test_seen'] is False
    checked={**frozen['files_sha256'],**frozen['development_inputs_sha256'],
             **read(run/'evaluation/test_inputs.json'),**source['added_scripts_sha256']}
    for path,value in checked.items(): assert sha(path)==value,path
    recovery_audit=None
    if workflow.get('recovery_receipt'):
        receipt_path=Path(workflow['recovery_receipt']);repair=read(receipt_path)
        original=run/'collector-source/scripts/presentation_detector.py'
        repaired=receipt_path.parent/'presentation_detector.py'
        assert sha(original)==repair['original_evaluator_sha256']
        assert sha(repaired)==repair['repaired_evaluator_sha256']
        assert sha(receipt_path.parent/'recover.py')==repair['recovery_driver_sha256']
        assert sha(receipt_path.parent/'smoke/receipt.json')==repair['smoke_receipt_sha256']
        before=original.read_text()
        assert before.count('manual_seed(seed+197)')==1
        assert repaired.read_text()==before.replace('manual_seed(seed+197)','manual_seed(int(seed+197))')
        assert sha(run/'frozen_models.json')==repair['frozen_models_sha256']
        assert sha(run/'protocol.json')==repair['protocol_sha256']
        for name,value in repair['archived_failed_files_sha256'].items():
            assert sha(receipt_path.parent/name)==value
        completed=read(receipt_path.parent/'completion.json');assert completed['complete']
        assert completed['receipt_sha256']==sha(receipt_path)
        assert completed['results_sha256']==sha(run/'evaluation/results.json')
        recovery_audit={'verified':True,'receipt':str(receipt_path),'receipt_sha256':sha(receipt_path),
                        'change':'Python int conversion of unchanged diffusion-loss seed only',
                        'original_source_models_data_and_failed_logs_preserved':True}
    # Verify the archived collection source against its committed base as well.
    archive=subprocess.run(['git','archive',source['base_revision']],check=True,capture_output=True).stdout
    source_files=0
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        for member in tar:
            if not member.isfile(): continue
            path=run/'collector-source'/member.name
            if str(path.resolve()) in source['added_scripts_sha256']: continue
            expected=hashlib.sha256(tar.extractfile(member).read()).hexdigest()
            assert sha(path)==expected,str(path)
            source_files+=1
    cohort={};roles={};all_seeds=set()
    for role,allocation in cfg['splits'].items():
        rows={}
        for path in sorted((run/'data'/role).glob('shard-*/episode-*/episode.json')):
            row=read(path);assert row['seed'] not in rows
            rows[row['seed']]=(row,path)
        expected=set(range(allocation['seed'],allocation['seed']+allocation['episodes']))
        assert set(rows)==expected and not (expected&all_seeds)
        all_seeds.update(expected);roles[role]=rows
        cohort[role]={'episodes':len(rows),'successes':sum(r['success'] for r,p in rows.values()),
                      'failures':sum(not r['success'] for r,p in rows.values()),
                      'minimum_seed':min(rows),'maximum_seed':max(rows)}
    assert set(roles['test'])==set(range(24000,24256))
    # These local file times corroborate the ordering enforced by the workflow.
    test_manifests=list((run/'data/test').glob('shard-*/manifest.json'))
    assert test_manifests
    assert min(p.stat().st_mtime for p in test_manifests)>=frozen['frozen_unix']
    rng=np.random.default_rng(cfg['bootstrap_seed']);independent={}
    with np.load(run/'evaluation/raw_predictions.npz',allow_pickle=False) as raw:
        for role in ['calibration','test']:
            seeds=raw[f'{role}_seeds'];assert seeds.tolist()==sorted(roles[role])
            for i,seed in enumerate(seeds):
                row,path=roles[role][int(seed)]
                assert raw[f'{role}_y'][i]==int(not row['success'])
                with np.load(path.with_name('natural.npz'),allow_pickle=False) as episode:
                    assert bool(episode['success'])==row['success']
                    assert len(episode['actions'])==row['steps']
                    queries=set(episode['query_steps'].tolist())
                    for step in cfg['evaluation_steps']:
                        assert raw[f'{role}_milestone'][i,step//8]==(step in queries)
                        if step not in queries: assert row['success'] and row['steps']<=step
            for method in cfg['models']['methods']:
                check_equal(raw[f'{method}_{role}'],raw[f'{method}_{role}_members'].mean(0))
        with np.load(run/'evaluation/baseline_raw.npz',allow_pickle=False) as baseline:
            for method in ['RND','logpZO']:
                check_equal(baseline[method],baseline[method+'_members'].mean(0))
            for index,(role,i,q) in enumerate(baseline['coordinates']):
                role='test' if role else 'calibration'
                for method in ['RND','logpZO','diffusion_loss']:
                    check_equal(baseline[method][index],raw[f'{method}_{role}'][i,q])
        for step in cfg['evaluation_steps']:
            q=step//8;valid=raw['test_milestone'][:,q];cv=raw['calibration_milestone'][:,q]
            y=raw['test_y'][valid];cy=raw['calibration_y'][cv]
            declared=results['metrics'][str(step)]
            assert declared['eligible_test_episodes']==int(valid.sum())
            assert declared['early_completed_test_seeds']==raw['test_seeds'][~valid].tolist()
            assert declared['early_completed_calibration_seeds']==raw['calibration_seeds'][~cv].tolist()
            draws=rng.integers(0,len(y),size=(cfg['bootstrap_repetitions'],len(y)))
            boot={};values={}
            for name in ORDER:
                s=raw[f'{name}_test'][valid,q];cs=raw[f'{name}_calibration'][cv,q]
                assert np.isfinite(s).all() and np.isfinite(cs).all()
                score=float(rank_auc(y,s));boot[name]=rank_auc(y[draws],s[draws])
                interval=np.nanquantile(boot[name],[.025,.975]);m=declared['methods'][name]
                check_equal(score,m['AUROC']);check_equal(interval,m['AUROC_95pct'])
                assert m['episodes']==len(y) and m['failures']==int(y.sum())
                successful=np.sort(cs[cy==0]);rank=math.ceil((len(successful)+1)*.9)
                if rank<=len(successful): check_equal(successful[rank-1],m['threshold'])
                else: assert m['threshold'] is None
                alarm=s>m['threshold'] if m['threshold'] is not None else np.zeros(len(s),bool)
                assert m['false_alarms']==int(alarm[y==0].sum())
                assert m['detected_failures']==int(alarm[y==1].sum())
                assert m['successful_calibration_episodes']==int((cy==0).sum())
                values[name]={'AUROC':score,'AUROC_95pct':interval.tolist()}
            difference=values['predictive_gru']['AUROC']-values['action_gru']['AUROC']
            interval=np.nanquantile(boot['predictive_gru']-boot['action_gru'],[.025,.975])
            pair=results['predictive_minus_temporal'][str(step)]
            check_equal(difference,pair['AUROC_difference'])
            check_equal(interval,pair['paired_episode_bootstrap_95pct'])
            independent[str(step)]={'methods':values,'predictive_minus_temporal':difference,
                                     'paired_interval':interval.tolist()}
    return cfg,results,{'status':'passed','complete_test_cohort':True,'test_seed_range':[24000,24255],
                       'cohort':cohort,'frozen_files_checked':len(checked),'archived_source_files_checked':source_files,
                       'test_created_after_freeze':True,'evaluation_recovery':recovery_audit,
                       'independent_rank_statistic_AUROC_and_paired_bootstrap':independent,
                       'evaluation_files_sha256':{p.name:sha(p) for p in sorted((run/'evaluation').glob('*')) if p.is_file()}}


def write_report(run,out,cfg,results,verification):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out.mkdir(parents=True,exist_ok=True)
    primary=results['metrics'][str(cfg['primary_step'])]
    fig,(ax,ax2)=plt.subplots(1,2,figsize=(12,5.8),gridspec_kw={'width_ratios':[1.35,1]})
    for i,name in enumerate(ORDER):
        m=primary['methods'][name];value=m['AUROC'];low,high=m['AUROC_95pct']
        color='#165eab' if name=='predictive_gru' else '#b76520' if name in cfg['models']['methods'] else '#697783'
        ax.hlines(i,low,high,color=color,lw=2);ax.plot(value,i,'o',color=color,markersize=7)
    ax.set_yticks(range(len(ORDER)),[LABELS[k] for k in ORDER]);ax.invert_yaxis()
    ax.axvline(.5,color='#999999',ls=':',lw=1);ax.set_xlim(0,1)
    ax.set_xlabel('Failure AUROC at 2 s (95% episode bootstrap interval)')
    ax.set_title('Seven fixed comparisons',loc='left',fontweight='bold');ax.grid(axis='x',alpha=.15)
    for i,step in enumerate(cfg['evaluation_steps']):
        pair=results['predictive_minus_temporal'][str(step)];value=100*pair['AUROC_difference']
        low,high=100*np.asarray(pair['paired_episode_bootstrap_95pct'])
        ax2.hlines(i,low,high,color='#165eab',lw=2);ax2.plot(value,i,'o',color='#165eab',markersize=7)
    ax2.set_yticks(range(3),[f'{step/20:.0f} s, n={results["metrics"][str(step)]["eligible_test_episodes"]}' for step in cfg['evaluation_steps']]);ax2.invert_yaxis()
    ax2.axvline(0,color='#999999',ls=':',lw=1);ax2.grid(axis='x',alpha=.15)
    ax2.set_xlabel('Predictive minus temporal AUROC (percentage points)')
    ax2.set_title('Matched test of predictive supervision',loc='left',fontweight='bold')
    for axis in [ax,ax2]: axis.spines[['top','right']].set_visible(False)
    fig.suptitle('Can: predicting natural policy failure before the action',x=.03,ha='left',fontweight='bold',fontsize=16)
    fig.text(.03,.035,'Four supervised methods: 1,024 labeled hard-condition episodes. RND/logpZO: 59 successful nominal-condition rollouts.\nIntervals condition on the trained three-seed ensembles. Later times exclude episodes that already succeeded.',fontsize=9,color='#53616c')
    fig.tight_layout(rect=[0,.10,1,.92]);fig.savefig(out/'detector-comparison.png',dpi=180);fig.savefig(out/'detector-comparison.pdf');plt.close(fig)
    pair=results['predictive_minus_temporal'][str(cfg['primary_step'])]
    lo,hi=pair['paired_episode_bootstrap_95pct']
    conclusion=('The paired interval includes zero; this run does not establish an improvement from predictive supervision.' if lo<=0<=hi else
                'The paired interval is above zero, supporting improved early discrimination in this fixed setting.' if lo>0 else
                'The paired interval is below zero; predictive supervision reduced early discrimination in this fixed setting.')
    lines=['# Presentation experiment: natural failure detection','',
           f'**Complete:** all 256 fresh test seeds 24000–24255. {primary["eligible_test_episodes"]} are eligible at the primary 2 s milestone.',
           '',f'**Primary comparison:** predictive GRU minus matched temporal GRU AUROC = {100*pair["AUROC_difference"]:+.2f} percentage points (paired 95% interval [{100*lo:+.2f}, {100*hi:+.2f}]). {conclusion}',
           '', 'This is a detector evaluation on natural rollouts of the same frozen Diffusion Policy. It does not demonstrate better action selection or higher task success.',
           '', '## Complete cohorts','', '| Split | Episodes | Successes | Failures | Seeds |','|---|---:|---:|---:|---|']
    for role,m in verification['cohort'].items():
        lines.append(f'| {role} | {m["episodes"]} | {m["successes"]} | {m["failures"]} | {m["minimum_seed"]}–{m["maximum_seed"]} |')
    lines+=['','## Primary results at 2 seconds','',
            '| Method | AUROC (95% interval) | Failure AP | Observed false alarms | Failure recall |',
            '|---|---|---:|---:|---:|']
    for name in ORDER:
        m=primary['methods'][name];lo,hi=m['AUROC_95pct']
        lines.append(f'| {LABELS[name]} | {m["AUROC"]:.3f} [{lo:.3f}, {hi:.3f}] | {m["average_precision"]:.3f} | {m["false_alarms"]}/{m["successes"]} ({100*m["false_alarm_rate"]:.1f}%) | {m["detected_failures"]}/{m["failures"]} ({100*m["failure_recall"]:.1f}%) |')
    lines+=['','Thresholds target 10% false alarms using a separate calibration cohort, individually at each milestone. This is not a guarantee on the chance of any alarm over a full episode.',
            '', '## Later milestones and exclusions','', '| Time | Eligible / all test episodes | Early successes excluded | Predictive − temporal AUROC (95% paired interval), pp |', '|---|---:|---:|---|']
    for step in cfg['evaluation_steps']:
        m=results['metrics'][str(step)];p=results['predictive_minus_temporal'][str(step)];lo,hi=p['paired_episode_bootstrap_95pct']
        lines.append(f'| {step/20:.0f} s | {m["eligible_test_episodes"]}/256 | {len(m["early_completed_test_seeds"])} | {100*p["AUROC_difference"]:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}] |')
    lines+=['','Every excluded episode was collected completely and had already succeeded. Exact excluded seeds are in `results.json`; these are not missing data.',
            '', '## What is being compared','',
            '- **State MLP:** current two-frame state history and time. **Action MLP:** adds the pending eight-action chunk.',
            '- **Temporal GRU:** causal state/action history. **Predictive GRU:** the same network, initialization seeds, data, optimizer, and selection rule, with an extra future-state prediction objective. Only predicted future features are available at inference.',
            '- The four supervised methods use 1,024 labeled episodes at reduced grip friction, 128 separate selection episodes, and the same three-seed mean-logit ensemble. Selection minimizes validation BCE; no test outcomes select checkpoints.',
            '- **Diffusion loss:** a Diff-DAgger scoring-component adaptation with 100 denoising draws, without detector fitting.',
            '- **RND and logpZO:** released FAIL-Detect networks with the existing local b8 weights: 600-update budget, 59 successful nominal-friction training rollouts, 20 successful selection episodes, three training seeds. These are success-only novelty controls with different data and supervision, not matched-data competitors.',
            '- Foresight motivates predictive supervision; FIERCE motivates how evaluation can guide later policy improvement. Neither is reproduced here. No Sentinel/STAC method is included in this seven-method comparison.',
            '', '## Interpretation and evidence','',
            'The matched GRU comparison isolates the added predictive training objective. Differences from the novelty methods also reflect data size, training condition, and access to failure labels. AUROC is discrimination, not probability calibration or causal action utility. Confidence intervals measure test-episode sampling uncertainty conditional on the fixed trained ensembles.',
            '',f'Audit passed: {verification["frozen_files_checked"]} frozen input/output references, {verification["archived_source_files_checked"]} archived source files, exact seed inclusion and labels, and independently recomputed rank-based AUROCs and paired bootstrap intervals at all three milestones.',
            '', 'The earlier Can branching images are outcome-selected illustrations from an existing pilot. They explain the intervention framework but do not add a new performance result.',
            '', 'See [reading guide](README.md) for paper links and adaptation limits, [comparison figure](detector-comparison.png), and `verification.json` for the audit receipt.']
    if verification['evaluation_recovery']:
        lines+=['','## Evaluation recovery','',
                'The initial scorer stopped because PyTorch rejected a NumPy integer as a random seed. Evaluation resumed using a separately saved copy with only a Python integer conversion; the seed value and generated noise were checked unchanged on a calibration example. All original source, models, data, and failure logs were preserved. No models were retrained or reselected. The audit verifies both source hashes, the exact one-line difference, and the recovery receipts.']
        path=Path(verification['evaluation_recovery']['receipt'])
        (out/'evaluation-recovery.json').write_bytes(path.read_bytes())
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    for name,value in [('verification.json',verification),('results.json',results)]:
        (out/name).write_text(json.dumps(value,indent=2)+'\n')
    for name in ['training.json','frozen_models.json']:
        (out/name).write_bytes((run/name).read_bytes())


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',default='runs/presentation-detector-2026-10-29')
    parser.add_argument('--output',default='reports/presentation-detector-2026-10-29');args=parser.parse_args()
    run=Path(args.run).resolve();cfg,results,verification=audit(run)
    write_report(run,Path(args.output),cfg,results,verification)
    print(json.dumps({'verification':'passed','output':args.output,'primary':results['predictive_minus_temporal'][str(cfg['primary_step'])]}))


if __name__=='__main__': main()
