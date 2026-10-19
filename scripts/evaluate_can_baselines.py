"""Episode-disjoint early failure detection and matched-state action selection.

Primary natural-rollout score is at a fixed step, never a maximum over an
outcome-dependent trajectory length. STAC remains a distribution monitor, and
observation-only logpZO is not misrepresented as a candidate-action critic.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from dml_pilot.baseline_scores import diffusion_loss_samples, temporal_mmd
from dml_pilot.diffusion_backend import load_policy
from dml_pilot.engine import atomic_json, load_records
from dml_pilot.metrics import summarize
from train_can_baselines import make_model, normalize, released_modules


def successful_threshold(values, alpha=.1):
    """Finite-sample upper order statistic, strict > alarm; ties are conservative."""
    a=np.sort(np.asarray(values,dtype=float))
    if not len(a) or not np.isfinite(a).all() or not 0 < alpha < 1:
        raise ValueError('Finite nonempty successful calibration scores required')
    rank=math.ceil((len(a)+1)*(1-alpha))
    return float(a[rank-1]) if rank<=len(a) else None


def monitoring_metrics(labels, scores, threshold, seed=2026):
    y=np.asarray(labels,dtype=bool); s=np.asarray(scores,dtype=float)
    if y.shape!=s.shape or y.ndim!=1 or not len(y) or not np.isfinite(s).all():
        raise ValueError('Invalid episode labels or scores')
    both=len(np.unique(y))==2
    rng=np.random.default_rng(seed); auc=[]
    if both:
        for _ in range(2000):
            idx=rng.integers(0,len(y),len(y))
            if len(np.unique(y[idx]))==2:
                auc.append(roc_auc_score(y[idx],s[idx]))
    alarm=s>threshold if threshold is not None else np.zeros(len(s),dtype=bool)
    return {'episodes':len(y),'failures':int(y.sum()),'successes':int((~y).sum()),
            'failure_AUROC':float(roc_auc_score(y,s)) if both else None,
            'failure_AUROC_episode_bootstrap_95pct':np.quantile(auc,[.025,.975]).tolist() if auc else None,
            'failure_average_precision':float(average_precision_score(y,s)) if y.any() else None,
            'threshold':threshold,'threshold_null_means':'infinite threshold when calibration size is too small',
            'false_alarms':int(alarm[~y].sum()),'detected_failures':int(alarm[y].sum()),
            'false_alarm_rate':float(alarm[~y].mean()) if (~y).any() else None,
            'failure_recall':float(alarm[y].mean()) if y.any() else None}


def query_rows(run, step, branch=False):
    root=Path(run)/'episodes' if branch else Path(run)
    rows=[]; omitted=[]
    for path in sorted(root.glob('episode-*')):
        meta=json.loads((path/'episode.json').read_text())
        with np.load(path/('proposals.npz' if branch else 'natural.npz')) as d:
            steps=d['steps' if branch else 'query_steps']
            now=np.flatnonzero(steps==step); prev=np.flatnonzero(steps==step-8)
            if len(now)!=1 or len(prev)!=1:
                omitted.append(meta['seed']); continue
            rows.append({'seed':meta['seed'],'failure':not meta['natural_success' if branch else 'success'],
                         'history':d['observation_history'][now[0]],'previous_history':d['observation_history'][prev[0]],
                         'full':d['full_prediction'][now[0]],'episode_id':path.name})
    return rows,omitted


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--training',default='runs/can-baselines-b8')
    p.add_argument('--calibration',default='runs/can-friction-calibration')
    p.add_argument('--test',default='runs/can-friction-test')
    p.add_argument('--output',default='reports/can-friction-baselines-2026-10-16')
    p.add_argument('--step',type=int,default=40)
    p.add_argument('--expected-split', choices=['heldout_test','model_selection_validation'],default='heldout_test')
    args=p.parse_args()
    torch.set_num_threads(1)
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    tm=json.loads((Path(args.training)/'manifest.json').read_text())
    trained_summary=json.loads((Path(args.training)/'summary.json').read_text())
    expected={(method,seed) for method in ['RND','logpZO'] for seed in tm['seeds']}
    if {(r['method'],r['seed']) for r in trained_summary}!=expected or any(r['updates']!=tm['steps'] for r in trained_summary):
        raise ValueError('All preregistered detector fits must finish before evaluation')
    cm=json.loads((Path(args.calibration)/'manifest.json').read_text())
    bm=json.loads((Path(args.test)/'manifest.json').read_text())
    if cm['split']!='calibration' or bm['config']['split']!=args.expected_split:
        raise ValueError('Explicit frozen calibration and held-out test splits required')
    if cm['provenance']['difficulty']!=bm['provenance']['difficulty']:
        raise ValueError('Calibration and evaluation physics must match')
    cal,omitted_cal=query_rows(args.calibration,args.step)
    test,omitted_test=query_rows(args.test,args.step,True)
    cseeds={r['seed'] for r in cal}; tseeds={r['seed'] for r in test}
    trained=set(tm['train_episode_seeds']+tm['validation_episode_seeds'])
    if cseeds & tseeds or trained & (cseeds|tseeds) or any(2000<=s<2100 for s in cseeds|tseeds):
        raise ValueError('Episode leakage across training, difficulty development, calibration or test')
    if len(test)!=bm['config']['target_states'] or not json.loads((Path(args.test)/'summary.json').read_text())['complete']:
        raise ValueError('Expected complete one-source-per-episode held-out cohort')
    config=bm['config']; policy,_=load_policy(config['checkpoint'],config['upstream'])
    rnd,flow,score_module=released_modules()
    with np.load(Path(args.training)/'normalizer.npz') as d:
        norm=dict(d)
    bank_rows,_=load_records(args.test)
    grouped={}
    for row in bank_rows:
        grouped.setdefault(row['state_id'],[]).append(row)
    obs=[]; full=[]; state_slices={}; cursor=0
    for sid,bank in grouped.items():
        source=json.loads((Path(args.test)/'episodes'/bank[0]['source_episode_id']/sid/'source.json').read_text())
        obs.extend([source['observation_history']]*len(bank)); full.extend([r['full_prediction'] for r in bank])
        state_slices[sid]=slice(cursor,cursor+len(bank)); cursor+=len(bank)
    natural=cal+test
    nx,na=normalize([r['history'] for r in natural],[r['full'] for r in natural],norm)
    bx,ba=normalize(obs,full,norm)
    nx,na,bx,ba=map(torch.tensor,(nx,na,bx,ba))
    risks={}; bank_risks={}; timings={}
    model_hashes={}
    for method in ['RND','logpZO']:
        for seed in tm['seeds']:
            name=f'{method}_{seed}'
            path=Path(args.training)/f'{method}-{seed}.pt'
            model_hashes[name]=hashlib.sha256(path.read_bytes()).hexdigest()
            expected_hash=next(r['checkpoint_sha256'] for r in trained_summary if r['method']==method and r['seed']==seed)
            if model_hashes[name]!=expected_hash:
                raise ValueError('Trained checkpoint changed after completion')
            saved=torch.load(path,map_location='cpu',weights_only=False)
            model=make_model(method,rnd,flow); model.load_state_dict(saved['model']); model.eval()
            start=time.perf_counter()
            with torch.inference_mode():
                vals=[]
                for i in range(0,len(nx),16):
                    vals.extend((score_module.RND_UQ(model,na[i:i+16],nx[i:i+16]) if method=='RND' else
                                 score_module.logpZO_UQ(model,nx[i:i+16],task_name='can')).tolist())
                risks[name]=vals
                timings[name]={'natural_batch_seconds':time.perf_counter()-start,'natural_queries':len(nx)}
                if method=='RND':
                    start=time.perf_counter(); vals=[]
                    for i in range(0,len(bx),16):
                        vals.extend(score_module.RND_UQ(model,ba[i:i+16],bx[i:i+16]).tolist())
                    bank_risks[name]=vals
                    timings[name].update(candidate_batch_seconds=time.perf_counter()-start,candidates=len(bx))
            del model
    risks['diffusion_loss']=[]; risks['STAC_MMD']=[]; bank_risks['diffusion_loss']=[None]*len(bx)
    score_seconds=0.; stac_seconds=0.
    for r in natural:
        generator=torch.Generator().manual_seed(r['seed']+197)
        noise=torch.randn((100,10,10),generator=generator)
        start=time.perf_counter()
        risks['diffusion_loss'].append(float(diffusion_loss_samples(policy,r['history'],r['full'][None],noise,torch.arange(100)).mean()))
        score_seconds+=time.perf_counter()-start
        start=time.perf_counter()
        with torch.random.fork_rng(devices=[]),torch.inference_mode():
            torch.manual_seed(r['seed']+7717)
            h=torch.tensor(np.stack([r['previous_history']]*8+[r['history']]*8),dtype=torch.float32)
            pred=policy.predict_action({'obs':h})['action_pred'].numpy()
        risks['STAC_MMD'].append(temporal_mmd(pred[8:],pred[:8],position_scale=norm['action_scale'][:3]))
        stac_seconds+=time.perf_counter()-start
    for sid,bank in grouped.items():
        sl=state_slices[sid]
        source=json.loads((Path(args.test)/'episodes'/bank[0]['source_episode_id']/sid/'source.json').read_text())
        generator=torch.Generator().manual_seed(source['source_seed']+197)
        noise=torch.randn((100,10,10),generator=generator)
        start=time.perf_counter()
        value=diffusion_loss_samples(policy,source['observation_history'],np.asarray(full)[sl],noise,torch.arange(100)).mean(axis=1)
        bank_risks['diffusion_loss'][sl]=value.tolist()
        score_seconds+=time.perf_counter()-start
    timings['diffusion_loss']={'total_seconds':score_seconds,'natural_queries':len(nx),'candidates':len(bx),'draws':100}
    timings['STAC_MMD']={'total_seconds_including_policy_sampling':stac_seconds,'queries':len(nx),'draws_per_time':8,'future_overlap_slots':1}
    scored=[]
    for sid,bank in grouped.items():
        for i,row in zip(range(state_slices[sid].start,state_slices[sid].stop),bank):
            scored.append({**row,'scores':{name:-float(values[i]) for name,values in bank_risks.items()}})
    decisions=summarize(scored,bootstrap_repetitions=2000,seed=2026)
    # Expose both sides of the net improvement: rescued failures and lost successes.
    for name in bank_risks:
        rescues=regressions=0
        for sid,bank in grouped.items():
            nominal=next(r for r in bank if r['family']=='nominal')
            offset=state_slices[sid].start
            chosen=min(enumerate(bank),key=lambda ir:(bank_risks[name][offset+ir[0]],
                       ir[1]['family']!='nominal',ir[1]['candidate_id']))[1]
            rescues+=int(not nominal['success'] and chosen['success'])
            regressions+=int(nominal['success'] and not chosen['success'])
        decisions['scorers'][name].update(rescued_nominal_failures=rescues,lost_nominal_successes=regressions)
    monitors={}
    for name,values in risks.items():
        successful=[v for r,v in zip(cal,values[:len(cal)]) if not r['failure']]
        threshold=successful_threshold(successful)
        monitors[name]=monitoring_metrics([r['failure'] for r in test],values[len(cal):],threshold)
        monitors[name]['successful_calibration_episodes']=len(successful)
        monitors[name]['calibration_false_alarms']=sum(v>threshold for v in successful) if threshold is not None else 0
    recovery=[]
    for sid,bank in grouped.items():
        nominal=next(r for r in bank if r['family']=='nominal')
        if not nominal['success'] and any(r['success'] for r in bank):
            selected={name:min(bank,key=lambda r:(bank_risks[name][state_slices[sid].start+bank.index(r)],r['family']!='nominal',r['candidate_id']))['candidate_id'] for name in bank_risks}
            recovery.append({'state_id':sid,'source_episode_id':nominal['source_episode_id'],
                             'successful_alternatives':[r['candidate_id'] for r in bank if r['success']],
                             'selected_candidate':selected})
    report={'evidence_kind':'frozen_protocol_'+args.expected_split,'evaluation_split':args.expected_split,'query_step':args.step,
            'training':tm,'training_results':trained_summary,'calibration_episode_seeds':sorted(cseeds),'test_episode_seeds':sorted(tseeds),
            'omitted_calibration_episodes':omitted_cal,'omitted_test_episodes':omitted_test,
            'difficulty':bm['provenance']['difficulty'],'monitoring':monitors,'decisions':decisions,
            'recoverable_nominal_failure_states':len(recovery),'recovery_cases':recovery,'timings':timings,
            'checkpoint_sha256':model_hashes,'driver_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'limitations':['One frozen policy, task, friction shift and candidate bank; small number of independent episodes.',
                           'RND/logpZO are explicitly adapted low-dimensional models with a modest CPU training budget.',
                           'STAC has only one future overlap slot; it is a distribution monitor, not a candidate ranker.',
                           'logpZO has observation-only inputs and cannot rank alternatives at the same state.',
                           'Thresholds use successful calibration episodes, strict greater-than alarms, target false-alarm rate 10%.',
                           'Fixed-step early prediction only; no sequential alarm or detection-latency claim.',
                           'Single realized continuation per candidate; no expected-success or repeated closed-loop intervention claim.',
                           'Diffusion loss uses the full ten-slot prediction; policy samples can also differ in the two unexecuted slots.',
                           'CPU batch timings are workload measurements, not real-time end-to-end controller latency.']}
    atomic_json(out/'comparison.json',report)
    atomic_json(out/'raw_scores.json',{'natural':[{'seed':r['seed'],'failure':r['failure'],'split':'calibration' if i<len(cal) else args.expected_split,
                       'risks':{name:float(v[i]) for name,v in risks.items()}} for i,r in enumerate(natural)],'branch_records':scored})
    print(json.dumps({'monitoring':monitors,'decisions':decisions,'recoveries':len(recovery)},indent=2))


if __name__=='__main__':
    main()
