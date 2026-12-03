"""Independent artifact/choice/trace/NumPy-head and source-level result audit."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from dml_pilot.paper_baselines.numpy_visual_heads import export_state,causal_head,fierce_risk


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda:f.read(1024*1024),b''):h.update(part)
    return h.hexdigest()


def array_sha(value):return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def write(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--data',type=Path,required=True)
    p.add_argument('--fit',type=Path,required=True);p.add_argument('--outcomes',type=Path,required=True);p.add_argument('--report',type=Path,required=True)
    a=p.parse_args();cfg=json.loads(a.config.read_text());a.report.mkdir(parents=True,exist_ok=True)
    if (a.report/'verification.json').exists():raise ValueError('Preserve prior audit; use a new report directory')
    collection=json.loads((a.data/'collection.json').read_text());outcomes=json.loads((a.outcomes/'collection.json').read_text())
    manifest=json.loads((a.fit/'choices/manifest.json').read_text());features=json.loads((a.fit/'features/manifest.json').read_text())
    expected={s:role for role,ids in cfg['sources'].items() for s in ids}
    assert {r['source']:r['role'] for r in collection['sources']}==expected
    assert [r['source'] for r in outcomes['sources']]==cfg['sources']['test']==manifest['source_ids']
    assert collection['protocol_sha256']==outcomes['protocol_sha256']==sha(a.config)
    assert not manifest['test_outcomes_seen']
    for row in collection['sources']:
        for name,h in row['files'].items():assert sha(a.data/'sources'/str(row['source'])/name)==h
    eligible_ids={role:[r['source'] for r in collection['sources'] if r['role']==role and r['eligible']] for role in cfg['sources']}
    model_hash={};states={}
    for name in ('foresight','fierce_inspired'):
        path=a.fit/'heads'/f'{name}.pt';model_hash[name]=sha(path);receipt=json.loads((a.fit/'heads'/f'{name}-complete.json').read_text())
        assert model_hash[name]==receipt['model_sha256']
        training=[json.loads(line) for line in (a.fit/'heads'/f'{name}-training.jsonl').read_text().splitlines()]
        assert [r['epoch'] for r in training]==list(range(1,cfg['head_training']['epochs']+1))
        assert receipt['selected_epoch']==min(training,key=lambda r:(r['validation_bce'],r['epoch']))['epoch']
        assert receipt['train_sources']==eligible_ids['train'] and receipt['validation_sources']==eligible_ids['validation']
        states[name]=export_state(torch.load(path,map_location='cpu',weights_only=True)['model'])
    pred=json.loads((a.fit/'predictor/complete.json').read_text());assert sha(a.fit/'predictor/predictor.pt')==pred['model_sha256']==features['predictor_sha256']
    predictor_log=[json.loads(line) for line in (a.fit/'predictor/training.jsonl').read_text().splitlines()]
    assert [r['epoch'] for r in predictor_log]==list(range(1,cfg['prediction_training']['epochs']+1))
    assert pred['selection']=='final epoch, validation not used for selection' and pred['train_sources']==eligible_ids['train']
    calpath=a.fit/'calibration/calibration.json';cal=json.loads(calpath.read_text());calraw=np.load(a.fit/'calibration/raw_scores.npz',allow_pickle=False)
    assert cal['raw_scores_sha256']==sha(a.fit/'calibration/raw_scores.npz') and cal['model_sha256']==model_hash
    assert calraw['reference_sources'].tolist()==eligible_ids['train'] and calraw['calibration_sources'].tolist()==eligible_ids['calibration']
    successes={r['source']:r['success'] for r in collection['sources'] if r['role']!='test'}
    np.testing.assert_array_equal(calraw['reference_success'],[successes[s] for s in eligible_ids['train']])
    np.testing.assert_array_equal(calraw['calibration_success'],[successes[s] for s in eligible_ids['calibration']])
    probability=lambda x:np.exp(-np.logaddexp(0.,-np.asarray(x,dtype=np.float64)))
    reference=probability(calraw['reference_logits'][calraw['reference_success']]);cs=probability(calraw['foresight_logits'][calraw['calibration_success']]);band=cal['foresight_band']
    if len(reference)>=2:
        mean=reference.mean();scale=max(reference.std(ddof=1),cfg['calibration']['scale_floor']);order=int(np.ceil((len(cs)+1)*(1-cfg['calibration']['alpha'])))
        np.testing.assert_array_equal(band['mean'],[mean]);np.testing.assert_array_equal(band['scale'],[scale])
        if order>len(cs):assert band['threshold'] is None and band['status']=='unbounded_insufficient_calibration'
        else:np.testing.assert_array_equal(band['threshold'],[mean+np.sort((cs-mean)/scale)[order-1]*scale])
    else:assert band['status']=='unfitted_insufficient_reference_successes'
    affine=cal['fierce_affine'];failure=1-calraw['calibration_success'].astype(float);x=calraw['fierce_logits'].astype(float)
    if len(np.unique(failure))==1:assert not affine['fitted'] and affine['slope']==1 and affine['bias']==0
    else:
        assert affine['fitted'] and .05<=affine['slope']<=20 and -10<=affine['bias']<=10
        z=affine['slope']*x+affine['bias'];reg=affine['regularization'];error=probability(z)-failure
        gradient=np.array([(error*x).mean()+2*reg*(affine['slope']-1),error.mean()+2*reg*affine['bias']])
        for i,(value,lo,hi) in enumerate([(affine['slope'],.05,20),(affine['bias'],-10,10)]):
            if value==lo and gradient[i]>=0 or value==hi and gradient[i]<=0:gradient[i]=0
        assert np.max(np.abs(gradient))<1e-4
        objective=np.mean(np.logaddexp(0,z)-failure*z)+reg*((affine['slope']-1)**2+affine['bias']**2)
        np.testing.assert_allclose(objective,affine['objective'],rtol=1e-12,atol=1e-12)
    lock_hash={r['source']:r['sha256'] for r in manifest['locks']};feature_hash={r['source']:r['sha256'] for r in features['sources']}
    start=json.loads((a.outcomes/'start.json').read_text());assert start['choice_manifest_sha256']==sha(a.fit/'choices/manifest.json')
    assert manifest['created_unix']<start['started_unix']
    gatepath=a.fit/'features/causal_verification.json';gate=json.loads(gatepath.read_text())
    assert sha(gatepath)==start['predictor_gate_sha256'] and gate['passed'] and not gate['test_outcomes_seen']
    assert gate['predictor_sha256']==pred['model_sha256'] and gate['created_unix']<start['started_unix']
    assert [r['source'] for r in gate['sources']]==cfg['order_checks']
    arm_names=cfg['selection_arms'];values={name:[] for name in arm_names};raw=[];errors={name:0. for name in states};near_tie_sources={name:[] for name in states}
    checked_traces=0;checked_states=0;order_sources=[]
    for result in outcomes['sources']:
        source=result['source'];directory=a.outcomes/'sources'/str(source);lockpath=a.fit/'choices'/f'{source}.json';assert sha(lockpath)==lock_hash[source]
        lock=json.loads(lockpath.read_text());assert lock['model_sha256']==model_hash and lock['created_unix']<start['started_unix']
        assert lock['calibration_sha256']==sha(calpath)
        assert lock['protocol_sha256']==sha(a.config) and result['allocated']
        for name,h in result.get('files',{}).items():assert sha(directory/name)==h
        if not result['eligible']:
            assert lock['early_success'] and result['early_success']
            observed={name:np.ones(len(cfg['futures']),bool) for name in arm_names}
        else:
            for name,h in lock['input_hashes'].items():assert sha(a.data/'sources'/str(source)/name)==h
            bank=np.load(a.data/'sources'/str(source)/'bank.npz',allow_pickle=False);commands=bank['commands'][0]
            assert all(np.isfinite(bank[key]).all() for key in ('commands','normalized','q_members','scores'))
            np.testing.assert_array_equal(bank['scores'],bank['q_members'].min(-1))
            assert int(np.argmax(bank['q_members'][0].min(-1)))==lock['choices']['mulligan_min_q32']
            random_seed=int.from_bytes(hashlib.sha256(json.dumps(['visual-local-uniform-v1',source],separators=(',',':')).encode()).digest()[:8],'little')%(2**63-1)
            assert lock['choices']['uniform_one_frozen_random_slot']==int(np.random.default_rng(random_seed).integers(32)) and lock['choices']['first_proposal']==0
            fpath=a.fit/'features'/f'{source}.npz';assert sha(fpath)==feature_hash[source]==lock['features_sha256'];feature=np.load(fpath,allow_pickle=False)
            assert feature['predicted'].shape==(32,26,1408) and feature['observed'].shape==(21,1408)
            assert np.array_equal(feature['slots'],np.arange(32))
            for name in states:
                stored=np.asarray(lock['logits'][name]);recreated=[]
                for slot in range(32):
                    x=feature['predicted'][slot:slot+1].astype(np.float64)
                    output=causal_head(states[name],x) if name=='foresight' else fierce_risk(states[name],x,feature['remaining'][None].astype(np.float64))
                    recreated.append(float(output[0,-1]))
                recreated=np.array(recreated);np.testing.assert_allclose(stored,recreated,atol=5e-5,rtol=2e-5)
                errors[name]=max(errors[name],float(np.max(np.abs(stored-recreated))))
                arm='foresight_full_prefix_min_risk' if name=='foresight' else 'fierce_inspired_full_prefix_min_risk'
                assert lock['choices'][arm]==int(np.argmin(stored))
                gap=float(np.sort(stored)[1]-np.sort(stored)[0])
                if gap<=2*(5e-5+2e-5*np.max(np.abs(stored))):near_tie_sources[name].append({'source':source,'score_gap':gap,'independent_float64_choice':int(np.argmin(recreated)),'executed_float32_choice':int(np.argmin(stored))})
            # Derive exact deduplication from selected commands, without reusing the collector map.
            representatives={};seen={}
            for name in arm_names:
                selected=lock['choices'][name];h=array_sha(commands[selected]);representatives[name]=seen.setdefault(h,selected)
                assert h==lock['selected_command_sha256'][name]
            assert representatives==lock['representatives']==result['representatives']
            outcomes_by_slot={}
            for slot in sorted(set(representatives.values())):
                path=directory/f'candidate-{slot:02d}.npz';record=json.loads((directory/f'candidate-{slot:02d}.json').read_text());assert sha(path)==record['trace_sha256']
                assert record['started_unix']>lock['created_unix'] and record['command_sha256']==array_sha(commands[slot])
                data=np.load(path,allow_pickle=False);ends=[]
                for lane,future in enumerate(cfg['futures']):
                    prefix=f'lane{lane}_';steps=data[prefix+'steps'];actions=data[prefix+'actions'];success=data[prefix+'success'];integration=data[prefix+'integration']
                    assert len(steps)>0 and np.array_equal(steps,np.arange(61,61+len(steps))) and steps[-1]<=400
                    assert len(actions)==len(success)==len(integration)==len(steps)
                    np.testing.assert_array_equal(actions[:min(6,len(actions))],commands[slot,:min(6,len(actions))])
                    assert not success[:-1].any();assert bool(success[-1])==record['success'][lane];assert int(steps[-1])==record['terminal_steps'][lane]
                    assert success[-1] or steps[-1]==400
                    for index,state in enumerate(integration):
                        h=array_sha(state);assert bytes(data[prefix+'integration_hashes'][index]).hex()==h;checked_states+=1
                    assert array_sha(integration[-1])==record['final_state_sha256'][lane]
                    ends.append(bool(success[-1]));checked_traces+=1
                outcomes_by_slot[slot]=np.array(ends)
            observed={name:outcomes_by_slot[representatives[name]] for name in arm_names}
            if source in cfg['order_checks']:
                checks=result['exact_order_checks'];assert {r['slot'] for r in checks}==set(representatives.values())
                for check in checks:
                    original=np.load(directory/f"candidate-{check['slot']:02d}.npz",allow_pickle=False);repeat_path=directory/f"order-repeat-{check['slot']:02d}.npz"
                    assert sha(repeat_path)==check['trace_sha256'] and check['exact'];repeat=np.load(repeat_path,allow_pickle=False)
                    assert set(original.files)==set(repeat.files)
                    for name in original.files:np.testing.assert_array_equal(original[name],repeat[name])
                order_sources.append(source)
        for name in arm_names:
            np.testing.assert_array_equal(observed[name],result['arms'][name]);values[name].append(observed[name])
        source_record={'source':source,'eligible':result['eligible'],'success':{k:v.tolist() for k,v in observed.items()}}
        if result['eligible']:
            source_record.update(choices=lock['choices'],representatives=lock['representatives'],
                                 raw_failure_logits=lock['logits'],native_min_q=bank['scores'][0].tolist(),
                                 native_q_members=bank['q_members'][0].tolist(),
                                 selected_command_sha256=lock['selected_command_sha256'],
                                 features_sha256=lock['features_sha256'],choice_lock_sha256=lock_hash[source])
        raw.append(source_record)
    values={k:np.asarray(v,dtype=float) for k,v in values.items()};n=len(cfg['sources']['test']);nominal=values['mulligan_min_q32']
    draws=np.random.default_rng(cfg['random_seeds']['bootstrap']).integers(n,size=(10000,n));results={}
    for name,matrix in values.items():
        source_mean=matrix.mean(1);difference=(matrix-nominal).mean(1)
        results[name]={'success_rate':float(source_mean.mean()),'source_success_ci95':np.quantile(source_mean[draws].mean(1),[.025,.975]).tolist(),
                       'difference_vs_nominal':float(difference.mean()),'paired_source_ci95':np.quantile(difference[draws].mean(1),[.025,.975]).tolist(),
                       'rescued_nested_futures':int(((matrix==1)&(nominal==0)).sum()),'lost_nested_futures':int(((matrix==0)&(nominal==1)).sum()),
                       'sources_with_changed_executable_choice':sum(r['eligible'] and r['selected_command_sha256'][name]!=r['selected_command_sha256']['mulligan_min_q32'] for r in raw),
                       'improved_sources':int((difference>0).sum()),'worsened_sources':int((difference<0).sum()),'tied_sources':int((difference==0).sum())}
    verification={'passed':True,'created_unix':time.time(),'allocated_sources':n,'eligible_sources':sum(r['eligible'] for r in raw),'futures_per_source':len(cfg['futures']),
                  'checked_selected_traces':checked_traces,'checked_integration_states':checked_states,'exact_order_sources':order_sources,
                  'numpy_head_max_abs_error':errors,'numpy_tolerances':{'atol':5e-5,'rtol':2e-5},'numerically_close_choice_sources':near_tie_sources,
                  'choice_rule':'exact argmin of frozen canonical float32 scores; float64 audit is a numerical reproduction check, not a replacement selector',
                  'protocol_sha256':sha(a.config),'model_sha256':model_hash,'outcome_collection_sha256':sha(a.outcomes/'collection.json')}
    write(a.report/'raw_predictions.json',{'sources':raw});write(a.report/'results.json',{'scope':cfg['scope'],'sampling_unit':'source; four futures nested','sources':n,'arms':results});write(a.report/'verification.json',verification)
    lines=['# Local baseline implementation diagnostic','',f'All {n} allocated sources; four paired futures per selected executable prefix. Independent audit passed.','',
           '| Arm | Success | Difference vs native nominal | Rescues / losses |','|---|---:|---:|---:|']
    for name,r in results.items():lines.append(f"| {name} | {100*r['success_rate']:.2f}% | {100*r['difference_vs_nominal']:+.2f} pp | {r['rescued_nested_futures']} / {r['lost_nested_futures']} |")
    lines+=['','This is a small implementation diagnostic, not a paper-scale reproduction or a superiority claim. The uniform arm is one fixed random proposal per source; no full-bank hindsight is estimated. Native min-Q is also the nominal controller. Input modalities and training supervision differ.','',
            'Paired source-bootstrap intervals and all source counts are retained in results.json. Repeated futures are nested within sources. Near-tied score choices, if any, are listed in verification.json; numerical fragility is not hidden.']
    (a.report/'RESULTS.md').write_text('\n'.join(lines)+'\n');print(json.dumps(verification,indent=2))
if __name__=='__main__':main()
