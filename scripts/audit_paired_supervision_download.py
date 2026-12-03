"""Independent local hash, cohort, chronology, geometry and statistical audit.

Does not import the original reporter/statistics helpers or alter downloaded data.
The frozen detector class is reused solely for a second-platform inference check.
"""
from pathlib import Path
import argparse, collections, datetime, hashlib, io, itertools, json, subprocess, sys, tarfile
import numpy as np
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
REV = 'ef6f20d8b87c1ed04202ee6d1e1d95f9b18db564'
REMOTE_RUN = '/home/hice1/yluo432/dml-runs/paired-supervision-2026-10-29/'
REMOTE_PROJECT = '/storage/ice1/9/8/yluo432/dml-paired-supervision-2026-10-29/'
REMOTE_ASSETS = '/storage/ice1/9/8/yluo432/dml-pilot/artifacts/'
ARMS = ('F', 'N', 'B', 'P')

def read(p): return json.loads(Path(p).read_text())
def digest(b): return hashlib.sha256(b).hexdigest()

def main(run, output):
    cache = {}
    def local(path):
        s = str(path)
        for prefix, dest in [(REMOTE_RUN, run), (REMOTE_PROJECT, ROOT), (REMOTE_ASSETS, ROOT/'artifacts')]:
            if s.startswith(prefix): return dest/s[len(prefix):]
        p=Path(s)
        return p if p.is_absolute() else ROOT/p
    def sha(path):
        p=local(path).resolve()
        if p not in cache: cache[p]=digest(p.read_bytes())
        return cache[p]
    def check_hashes(mapping):
        for path, expected in mapping.items(): assert sha(path)==expected, str(path)
    def near(a,b): np.testing.assert_allclose(a,b,rtol=0,atol=1e-12)
    config=read(run/'protocol.json'); original=read(run/'evaluation/results.json')
    raw=read(run/'evaluation/raw_predictions.json'); audit=read(run/'evaluation/verification.json')
    frozen=read(run/'frozen_models.json'); selected=read(run/'selection.json'); inputs=read(run/'inputs.json')
    assert inputs['git_revision']==REV and audit['passed'] and original['complete']
    assert frozen['test_seen'] is False
    check_hashes(inputs['files']);check_hashes(frozen['files']);check_hashes(frozen['development_hashes'])
    assert sha(run/'protocol.json')==inputs['protocol_sha256']==frozen['identity']['protocol_sha256']
    assert digest(json.dumps(frozen['development_hashes'],sort_keys=True).encode())==frozen['identity']['data_sha256']
    check_hashes(audit['cohort_complete_sha256'])
    for name, h in audit['artifact_sha256'].items(): assert sha(run/'evaluation'/name)==h
    assert sha(run/'frozen_models.json')==audit['frozen_models_sha256']
    backup=ROOT/'reports/paired-supervision-2026-10-29/freeze-during-test'
    for name in ['frozen_models.json','selection.json']: assert (backup/name).read_bytes()==(run/name).read_bytes()
    # Compare every byte in the compute archive with the immutable Git revision.
    with tarfile.open(run/'receipts/source-6667825.tar') as tar:
        archived={m.name:tar.extractfile(m).read() for m in tar if m.isfile()}
    source=subprocess.check_output(['git','archive',REV,'scripts','src','configs','requirements','cluster','tests','pyproject.toml'],cwd=ROOT)
    with tarfile.open(fileobj=io.BytesIO(source)) as tar:
        expected={m.name:tar.extractfile(m).read() for m in tar if m.isfile()}
    assert archived==expected
    assert digest(archived['scripts/report_paired_supervision.py'])==audit['reporter_sha256']
    assert digest(archived['scripts/paired_supervision.py'])==frozen['identity']['trainer_sha256']
    print('Frozen input, data, model, artifact and source archive hashes passed',flush=True)
    all_y={}; all_scores={}; excluded={}; attempts=0; reverse_checks=0; causal_checks=0
    for phase, target in [('train',range(28000,28128)),('selection',range(28200,28232)),('test',range(28300,28364))]:
        assert config[phase+'_seeds']==list(target)
        dirs=sorted((run/phase).glob('episode-*'))
        assert [int(p.name.split('-')[-1]) for p in dirs]==list(target)
        all_y[phase]=[];all_scores[phase]=[];excluded[phase]=[]
        for folder in dirs:
            seed=int(folder.name.split('-')[-1]);done=read(folder/'complete.json')
            assert done['seed']==seed and done['phase']==phase
            check_hashes({folder/n:h for n,h in done['files'].items()})
            if not done['eligible']:
                assert done['terminal_success'] is True and not list(folder.glob('attempt-*.json'))
                excluded[phase].append(seed);all_y[phase].append(np.ones((5,8)));all_scores[phase].append(None);continue
            src=read(folder/'source.json');check_hashes({folder/n:h for n,h in src['files'].items()})
            assert src['source_step']==src['source_prefix_steps']==40
            choice=read(folder/'choices.json');payload=choice['payload']
            assert payload['source_sha256']==sha(folder/'source.json') and payload['bank_sha256']==sha(folder/'bank_inputs.npz')
            assert payload['candidate_order']==config['candidate_order']
            events=[json.loads(line) for line in (folder/'execution-events.jsonl').read_text().splitlines()]
            attempt_files=list(folder.glob('attempt-*.json'));attempts+=len(attempt_files)
            assert len(events)==len(attempt_files)<=48
            assert all(e['started_unix']>=choice['locked_unix'] and e['choices_sha256']==sha(folder/'choices.json') for e in events)
            for p in attempt_files:
                a=read(p);assert a.get('started_unix',a.get('completed_unix'))>=choice['locked_unix']
            if phase=='test':
                assert choice['locked_unix']>=frozen['frozen_unix']
                assert payload['selection_sha256']==sha(run/'selection.json');check_hashes(payload['model_sha256'])
            with np.load(folder/'source_inputs.npz') as a:
                x=a['x'];full=a['full'];nominal=a['nominal'];history=a['query_history']
            assert x.shape==(6,127) and full.shape==(10,10)
            np.testing.assert_array_equal(x[-1,:46],history.astype(np.float32).reshape(-1))
            np.testing.assert_array_equal(x[-1,46:126],full[1:9].reshape(-1))
            with np.load(folder/'bank_inputs.npz') as a: bx=a['x'];bf=a['full']
            envelope=np.sin(np.pi*np.arange(1,9)/9)**2
            for j,z in enumerate([0.,-1.,-.5,.5,1.]):
                expected_full=full.copy();expected_full[1:9,0]=(full[1:9,0].astype(np.float64)+z*.01*envelope).astype(np.float32)
                np.testing.assert_array_equal(bf[j],expected_full)
                expected_x=x.copy();expected_x[-1,46:126]=expected_full[1:9].reshape(-1)
                np.testing.assert_array_equal(bx[j],expected_x)
            y=np.empty((5,8));expected_names=set()
            for j,candidate in enumerate(config['candidate_order']):
                action=nominal.copy();action[:,:3]=bf[j,1:9,:3]
                for k,stream in enumerate(config['evaluation_streams']):
                    name=f'branch-{stream}-{candidate}';expected_names.add(name)
                    rec=read(folder/(name+'.json'));y[j,k]=int(rec['success'])
                    assert rec['stream']==stream and rec['maximum_controller_position_error']<=1e-12 and rec['elapsed_steps']<=360
                    assert sha(folder/rec['trace_file'])==rec['trace_sha256']
                    assert all(q['step']>=48 for q in rec['queries'])
                    with np.load(folder/rec['trace_file']) as a:
                        n=min(8,len(a['actions']));np.testing.assert_array_equal(a['actions'][:n],action[:n])
                if seed in config['order_check_seeds']:
                    a=read(folder/f'branch-100-{candidate}.json');b=read(folder/f'reversed-100-{candidate}.json')
                    for key in ['success','elapsed_steps','queries']: assert a[key]==b[key]
                    with np.load(folder/a['trace_file']) as aa,np.load(folder/b['trace_file']) as bb:
                        assert aa.files==bb.files
                        for key in aa.files:np.testing.assert_array_equal(aa[key],bb[key])
                    reverse_checks+=1
            assert {p.stem for p in folder.glob('branch-*.json')}==expected_names
            np.testing.assert_array_equal(y,done['outcomes']);all_y[phase].append(y)
            all_scores[phase].append(payload.get('scores'));causal_checks+=1
        all_y[phase]=np.asarray(all_y[phase])
        print(phase,'cohort, hashes, pre-action inputs and action execution passed',flush=True)
    # Exact natural/replayed nominal continuations on both preflight sources.
    for seed in config['preflight_seeds']:
        folder=run/'preflight'/f'episode-{seed}';c=read(folder/'complete.json')
        assert c['replay']['passed'] and c['same_seed_policy_draw_equal'] and c['different_seed_policy_draw_differs']
        check_hashes({folder/n:h for n,h in read(folder/'source.json')['files'].items()})
        for name in ['natural','replay','future-200','future-201']:
            rec=read(folder/(name+'.json'));assert sha(folder/rec['trace_file'])==rec['trace_sha256']
        with np.load(folder/'natural.npz') as a,np.load(folder/'replay.npz') as b:
            assert a.files==b.files
            for key in a.files:np.testing.assert_array_equal(a[key],b[key])
        attempts+=len(list(folder.glob('attempt-*.json')))
    assert attempts==8983 and reverse_checks==15
    assert attempts+53<=config['max_terminal_executions']
    assert not any(excluded.values()) # Complete current cohort; fail rather than silently change handling.
    assert original['allocated_test_seeds']==config['test_seeds'] and original['early_success_exclusions']==[]
    # Audit the selection rule, common schedules and persistent normalization.
    import torch
    torch.set_num_threads(1)
    from presentation_detector import load_model
    models={a:[load_model(local(p)) for p in selected['paths'][a]] for a in ARMS}
    receipts={}
    for arm in ['N','B','P']:
        receipts[arm]=[]
        for k,seed in enumerate(config['training']['seeds']):
            rec=read(run/'models'/f'{arm}-{seed}.json');receipts[arm].append(rec)
            assert rec['identity']==frozen['identity'] and rec['parent_sha256']==sha(config['score_models'][k])
            assert rec['checkpoint_sha256']==sha(run/'models'/f'{arm}-{seed}.pt')
            winner=min(rec['history'],key=lambda r:(r['selection_delta_mse'],r['epoch']))
            assert winner['epoch']==rec['best_epoch'] and winner['selection_delta_mse']==rec['best_selection_delta_mse']
            for n,b in models[arm][k].named_buffers():assert torch.equal(b,dict(models['F'][k].named_buffers())[n])
    for k in range(3):
        schedules=[receipts[a][k]['batch_order_sha256'] for a in ['N','B','P']];n=min(map(len,schedules))
        assert schedules[0][:n]==schedules[1][:n]==schedules[2][:n]
    near(all_y['selection'].mean((0,2)), selected['constant_selection_rates'])
    assert selected['constant_choice']==int(all_y['selection'].mean((0,2)).argmax())
    # Second-platform inference, independently selecting from the saved member logits.
    members={a:np.array([s[a]['member_success_logits'] for s in all_scores['test']]) for a in ARMS}
    choices={a:members[a].mean(1).argmax(1) for a in ARMS}
    max_inference_error=0.
    for i,seed in enumerate(config['test_seeds']):
        with np.load(run/'test'/f'episode-{seed}'/'bank_inputs.npz') as a:x=torch.from_numpy(a['x'])
        for arm in ARMS:
            values=[]
            for model in models[arm]:
                with torch.inference_mode():values.append(-model(x)[0][:,-1].numpy())
            values=np.asarray(values);max_inference_error=max(max_inference_error,float(abs(values-members[arm][i]).max()))
            np.testing.assert_allclose(values,members[arm][i],rtol=0,atol=5e-6)
            assert int(values.mean(0).argmax())==int(choices[arm][i])==all_scores['test'][i][arm]['choice']
    print('Frozen model selection, normalization and second-platform choices passed',flush=True)
    y=all_y['test'];ids=np.arange(64);q=y.mean(2)
    outcomes={a:y[ids,choices[a]] for a in ARMS}
    outcomes.update(nominal=y[:,0],uniform_expected=y.mean(1),always_minus_full=y[:,1],development_constant=y[:,selected['constant_choice']],realized_hindsight=y.max(1))
    first=y[:,:,:4].mean(2).argmax(1);second=y[:,:,4:].mean(2).argmax(1)
    outcomes['split_half_simulator']=np.array([np.r_[y[i,second[i],:4],y[i,first[i],4:]] for i in ids])
    indices=np.random.default_rng(config['bootstrap_seed']).integers(64,size=(10000,64))
    def stats(a,b):
        d=(a-b).mean(1)
        return {'difference':float(d.mean()),'interval_95':np.percentile(d[indices].mean(1),[2.5,97.5]).tolist(),'rescued_futures':float((a*(1-b)).sum()),'lost_futures':float(((1-a)*b).sum())}
    methods={};diagnostics={}
    for name,arr in outcomes.items():
        near(arr,raw['outcomes_all_allocated'][name]);old=original['methods'][name]
        near(arr.mean(),old['success_rate']);near(arr.sum(),old['successes_or_expectation_over_512_futures'])
        ci=np.percentile(arr.mean(1)[indices].mean(1),[2.5,97.5]);near(ci,old['success_interval_95'])
        contrast=stats(arr,outcomes['nominal'])
        for k,v in contrast.items():near(v,old['versus_nominal'][k])
        methods[name]={'success_rate':float(arr.mean()),'success_interval_95':ci.tolist(),'versus_nominal':contrast}
        if name in ARMS:
            pred=expit(members[name]).mean(1);error=((pred[:,1:]-pred[:,:1])-(q[:,1:]-q[:,:1]))**2
            near(error.mean(),old['delta_mse']);near(error.mean(1),old['per_source_delta_mse'])
            concordances=[];pair_count=0;score_ties=0
            for si in ids:
                pairs=[];sc=members[name][si].mean(0)
                for a,b in itertools.combinations(range(5),2):
                    if q[si,a]==q[si,b]:continue
                    score_ties+=int(sc[a]==sc[b]);pairs.append(.5 if sc[a]==sc[b] else float((sc[a]>sc[b])==(q[si,a]>q[si,b])))
                if pairs:concordances.append(np.mean(pairs));pair_count+=len(pairs)
            near(np.mean(concordances),old['concordance']['mean'])
            assert len(concordances)==old['concordance']['informative_sources'] and pair_count==old['concordance']['discordant_pairs']
            fail=(1-y[:,0]).ravel().astype(bool);risk=np.repeat(-members[name][:,:,0].mean(1),8)
            comparisons=risk[fail][:,None]-risk[~fail][None,:]
            auc=float((np.sum(comparisons>0)+.5*np.sum(comparisons==0))/comparisons.size)
            near(auc,old['nominal_failure_auroc_pooled_futures'])
            for k,member in enumerate(old['members']):
                mc=members[name][:,k].argmax(1);mo=y[ids,mc];near(mc,member['choices']);near(mo.mean(),member['success_rate'])
                for key,val in stats(mo,outcomes['nominal']).items():near(val,member['versus_nominal'][key])
            diagnostics[name]={'delta_mse':float(error.mean()),'concordance':float(np.mean(concordances)),'informative_sources':len(concordances),'unequal_empirical_mean_pairs':pair_count,'score_ties_on_those_pairs':score_ties,'nominal_failure_auroc':auc,'choice_counts':dict(collections.Counter(map(int,choices[name]))),'member_success_rates':[m['success_rate'] for m in old['members']]}
    for name,old in original['comparisons'].items():
        contrast=stats(outcomes['P'],outcomes[name.removeprefix('P_minus_')])
        for k,v in contrast.items():near(v,old[k])
    primary=stats(outcomes['P'],outcomes['B'])
    delta=np.asarray(original['methods']['P']['per_source_delta_mse'])-np.asarray(original['methods']['B']['per_source_delta_mse'])
    ddraw=np.random.default_rng(config['bootstrap_seed']+1).integers(64,size=(10000,64))
    near(delta.mean(),original['delta_mse_P_minus_B']['difference']);near(np.percentile(delta[ddraw].mean(1),[2.5,97.5]),original['delta_mse_P_minus_B']['interval_95'])
    result={'passed':True,'verified_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'script_sha256':digest(Path(__file__).read_bytes()),'fixed_revision':REV,'unique_files_hashed':len(cache),'archived_source_files':len(archived),'cohorts':{k:len(v) for k,v in all_y.items()},'early_success_exclusions':excluded,'terminal_executions':attempts,'exact_reverse_checks':reverse_checks,'causal_sources':causal_checks,'maximum_cross_platform_logit_error':max_inference_error,'identical_B_P_choices':bool(np.array_equal(choices['B'],choices['P'])),'identical_B_P_parameters':[all(torch.equal(x,z) for x,z in zip(models['B'][k].parameters(),models['P'][k].parameters())) for k in range(3)],'primary':primary,'methods':methods,'diagnostics':diagnostics,'checks':['Raw data and all frozen hashes','Frozen receipts unchanged since live test collection','Archived code equals fixed Git revision','All fixed source IDs and complete 5x8 banks','Causal feature preservation and correction execution','Choices precede every execution event','Both exact natural replays and 15 reverse-order comparisons','Selected minima, shared schedules and normalization','Second-platform model predictions and selected choices','All outcome totals, paired source intervals, losses, rescues and controls','Independent empirical ranking and pairwise AUROC calculation'],'limitations':['Intervals condition on trained models and one training cohort.','Zero P-minus-B interval reflects identical sampled choices, not population equivalence.','Eight repeated futures do not create additional independent sources.']}
    output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'passed':True,'primary':primary,'diagnostics':diagnostics,'max_logit_error':max_inference_error}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();main(a.run.resolve(),a.output.resolve())
