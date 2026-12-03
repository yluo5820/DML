"""Independent post-download feature, prediction and paired-estimate audit."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import tarfile

import numpy as np
import torch

from presentation_detector import Detector


def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def close(a,b):np.testing.assert_allclose(a,b,atol=2e-10,rtol=2e-9)


def independent_logits(saved,x):
    """Use original parent class and independently assemble coordinates/NumPy head."""
    p=saved['parent'];model=Detector(p['method'],p['hidden'],*p['norm'])
    model.load_state_dict(p['state']);model.eval()
    with torch.inference_mode():
        v=torch.from_numpy(x[:1]);h=model.encoder((v-model.mean)/model.scale)
        h,_=model.recurrent(torch.cat([h,model.future(h)],-1));h=h[0,-1].numpy()
    n=saved['context_normalization'];context=((h-n['mean'])/n['scale']).astype(np.float32).astype(float)
    o=x[0,-1,23:26].astype(float);e=x[0,-1,37:40].astype(float)
    plans=np.array([[row[-1,46+10*j+k] for j in range(8) for k in range(3)] for row in x],float)
    m=saved['position_means'];features=[]
    for plan in plans:
        if saved['representation']=='absolute':
            epart=(e-m['eef'])/.01;npart=(plans[0]-m['nominal'])/.01
        else:
            epart=((e-o)-(m['eef']-m['object']))/.01
            npart=((plans[0]-np.tile(o,8))-(m['nominal']-np.tile(m['object'],8)))/.01
        features.append(np.concatenate([context,(o-m['object'])/.01,epart,npart,(plan-plans[0])/.01]))
    z=np.asarray(features).astype(np.float32).astype(float)
    for i in [0,2,4]:
        w=saved['head'][f'net.{i}.weight'].numpy().astype(float)
        b=saved['head'][f'net.{i}.bias'].numpy().astype(float)
        z=z@w.T+b
        if i<4:z=np.maximum(0,z)
    return z[:,0]


def audit_statistics(raw,result,cfg,selected):
    ids=cfg['test_seeds'];source={r['seed']:r for r in raw['sources']};early=set(raw['early_success_exclusions'])
    assert set(source)|early==set(ids) and not(set(source)&early) and len(ids)==128
    methods={a:[] for a in ['nominal','absolute','object_centered','uniform_expected','always_minus_full','development_constant','split_half_simulator','same_bank_hindsight','per_future_hindsight']}
    mse={a:[] for a in ['absolute','object_centered']};rank={a:[] for a in mse}
    pair_count=tie_sources=0;score_ties={a:0 for a in mse}
    for seed in ids:
        if seed in early:
            for a in methods:methods[a].append(np.ones(8))
            continue
        row=source[seed];y=np.asarray(row['outcomes'],float);q=y.mean(1)
        scores={a:np.asarray(row['scores'][a]['member_success_logits'],float).mean(0) for a in mse}
        for a,s in scores.items():
            choice=int(np.argmax(s));assert choice==row['scores'][a]['choice']
            methods[a].append(y[choice]);p=1/(1+np.exp(-s))
            mse[a].append(sum(((p[j]-p[0])-(q[j]-q[0]))**2 for j in range(1,5))/4)
            rr=[]
            for i,j in itertools.combinations(range(5),2):
                if q[i]==q[j]:continue
                v=np.sign(s[i]-s[j])*np.sign(q[i]-q[j]);score_ties[a]+=int(v==0)
                rr.append((v+1)/2)
            if rr:rank[a].append(np.mean(rr))
        pairs=sum(q[i]!=q[j] for i,j in itertools.combinations(range(5),2));pair_count+=pairs;tie_sources+=int(pairs==0)
        methods['nominal'].append(y[0]);methods['always_minus_full'].append(y[1])
        methods['development_constant'].append(y[selected['constant_choice']]);methods['uniform_expected'].append(sum(y)/5)
        methods['same_bank_hindsight'].append(y[int(q.argmax())]);methods['per_future_hindsight'].append([max(y[:,j]) for j in range(8)])
        half=np.zeros(8)
        # Enumerate 70 directed partitions instead of the reporter's 35 pairs.
        for train in itertools.combinations(range(8),4):
            held=[j for j in range(8) if j not in train];a=int(np.asarray([sum(v[j] for j in train) for v in y]).argmax())
            for j in held:half[j]+=y[a,j]/35
        methods['split_half_simulator'].append(np.clip(half,0,1))
    methods={a:np.asarray(v) for a,v in methods.items()};nom=methods['nominal']
    draws=np.random.default_rng(cfg['bootstrap_seed']).integers(0,128,(cfg['bootstrap_repetitions'],128))
    counts=np.asarray([np.bincount(d,minlength=128) for d in draws])
    def verify_pair(a,b,saved):
        delta=np.asarray([sum(v-w)/8 for v,w in zip(a,b)])
        close(delta,saved['per_source_difference']);close(delta.mean(),saved['difference'])
        close(np.quantile(counts@delta/128,[.025,.975]),saved['interval_95'])
        close(sum((1-b.flatten())*a.flatten()),saved['rescued_futures'])
        close(sum(b.flatten()*(1-a.flatten())),saved['lost_futures'])
    for a,v in methods.items():
        r=result['methods'][a];close(v,raw['outcomes_all_allocated'][a]);close(v.mean(),r['success_rate'])
        close(v.sum(),r['successes_or_expectation_over_1024_futures'])
        close(np.quantile(counts@v.mean(1)/128,[.025,.975]),r['success_interval_95'])
        verify_pair(v,nom,r['versus_nominal'])
    verify_pair(methods['object_centered'],methods['absolute'],result['primary'])
    for a,values in mse.items():
        r=result['methods'][a];close(values,r['per_source_delta_mse'])
        if values:close(np.mean(values),r['delta_mse'])
        rc=r['concordance'];assert rc['informative_sources']==len(rank[a]) and rc['unequal_mean_pairs']==pair_count
        assert rc['score_ties']==score_ties[a] and rc['all_action_tie_sources']==tie_sources
        if rank[a]:close(np.mean(rank[a]),rc['mean'])
        for k,member in enumerate(r['members']):
            assert member['seed']==[11,22,33][k]
            choices=[int(np.argmax(source[s]['scores'][a]['member_success_logits'][k])) for s in ids if s not in early]
            assert member['choices']==choices
            vals=np.asarray([np.ones(8) if s in early else np.asarray(source[s]['outcomes'])[int(np.argmax(source[s]['scores'][a]['member_success_logits'][k]))] for s in ids])
            close(vals.mean(),member['success_rate']);verify_pair(vals,nom,member['versus_nominal'])
    if mse['absolute']:
        delta=np.asarray(mse['object_centered'])-mse['absolute'];n=len(delta)
        ds=np.random.default_rng(cfg['bootstrap_seed']+1).integers(0,n,(cfg['bootstrap_repetitions'],n))
        values=[np.bincount(d,minlength=n)@delta/n for d in ds]
        close(delta.mean(),result['delta_mse_object_centered_minus_absolute']['difference'])
        close(np.quantile(values,[.025,.975]),result['delta_mse_object_centered_minus_absolute']['interval_95'])
    return {'passed':True,'sources':128,'eligible_sources':len(source),'methods':len(methods),'primary':result['primary']}


def main(run,report,remote_assets=None,remote_bundle=None,portable_actions=False):
    from run_paired_supervision import verify_complete
    from run_mechanism_pilot import verify_completed
    torch.set_num_threads(1)
    root=Path(__file__).resolve().parents[1];launch=read(report/'launch.json')
    remote_project=Path(launch['project']);remote_run=Path(launch['output'])
    def local(path):
        p=Path(path)
        if not p.is_absolute():return root/p
        if p.is_relative_to(remote_run):return run/p.relative_to(remote_run)
        if p.is_relative_to(remote_project):return root/p.relative_to(remote_project)
        # inputs.json records resolved paths, including the cluster's shared symlinks.
        # Explicit aliases only locate bytes; every file still must match its frozen hash.
        if remote_assets is not None and p.is_relative_to(remote_assets):
            return root/'artifacts'/p.relative_to(remote_assets)
        if remote_bundle is not None and p.is_relative_to(remote_bundle):
            return root/cfg['model_bundle']/p.relative_to(remote_bundle)
        raise AssertionError(f'Unmapped recorded path {path}')
    cfg=read(run/'protocol.json');inputs=read(run/'inputs.json');frozen=read(run/'frozen_models.json');selected=read(run/'selection.json')
    assert inputs['git_revision']==launch['revision'] and not frozen['test_seen']
    assert inputs['protocol_sha256']==sha(run/'protocol.json')==sha(root/'configs/geometry_fresh_2026-11-01.json')
    archive=run/'receipts'/f"source-{launch['job_id']}.tar"
    with tarfile.open(archive) as tf:
        for path,digest in inputs['files'].items():
            p=Path(path);relative=p.relative_to(remote_project) if p.is_relative_to(remote_project) else None
            if relative is not None and relative.parts[0] in ['scripts','src','requirements','cluster','configs']:
                contents=tf.extractfile(str(relative)).read()
                assert hashlib.sha256(contents).hexdigest()==digest
                committed=subprocess.check_output(['git','show',f"{launch['revision']}:{relative}"],cwd=root)
                assert committed==contents
            else:assert sha(local(path))==digest
    for p,digest in frozen['files'].items():assert sha(local(p))==digest
    bundle=root/cfg['model_bundle'];manifest=read(bundle/'manifest.json')
    assert sha(bundle/'manifest.json')==cfg['model_bundle_manifest_sha256']==selected['bundle_manifest_sha256']
    for name,digest in manifest['files'].items():assert sha(bundle/name)==digest
    original=read(report/'frozen-selection.json')
    for arm in ['absolute','object_centered']:
        curve=original['development_curves'][arm]
        expected=sorted(curve,key=lambda r:(r['selection']['difference_mse'],r['update']))[0]['update']
        assert selected['updates'][arm]==original['updates'][arm]==expected
    assert cfg['test_seeds']==list(range(29000,29128))
    assert sorted(int(p.name.split('-')[1]) for p in (run/'test').glob('episode-*'))==cfg['test_seeds']
    for s in cfg['preflight_seeds']:verify_completed(run/'preflight'/f'episode-{s}',cfg,'preflight')
    raw=read(run/'evaluation/raw_predictions.json');rows={r['seed']:r for r in raw['sources']};errors=[]
    rotation_errors=[]
    for seed in cfg['test_seeds']:
        folder=run/'test'/f'episode-{seed}';complete=read(folder/'complete.json')
        if portable_actions and complete['eligible']:
            from unittest.mock import patch
            from dml_pilot.diffusion_backend import to_sim_actions
            with np.load(folder/'source_inputs.npz',allow_pickle=False) as f:
                original_full=f['full'].copy();recorded_nominal=f['nominal'].copy()
            local_nominal=to_sim_actions(original_full[1:9])
            # x86 and ARM libm may differ by an ULP in axis-angle conversion.
            # Only that independent reconstruction is tolerant. Recorded branch
            # commands and simulator replay/order checks remain bit-for-bit exact.
            np.testing.assert_array_equal(local_nominal[:,[0,1,2,6]],recorded_nominal[:,[0,1,2,6]])
            np.testing.assert_allclose(local_nominal[:,3:6],recorded_nominal[:,3:6],atol=1e-14,rtol=0)
            rotation_errors.append(float(np.max(np.abs(local_nominal[:,3:6]-recorded_nominal[:,3:6]))))
            def recorded_rotation_conversion(actions):
                np.testing.assert_array_equal(actions[:,3:9],original_full[1:9,3:9])
                np.testing.assert_array_equal(actions[:,-1],original_full[1:9,-1])
                converted=to_sim_actions(actions)
                converted[:,3:6]=recorded_nominal[:,3:6]
                return converted
            with patch('dml_pilot.diffusion_backend.to_sim_actions',recorded_rotation_conversion):
                verify_complete(folder,cfg)
        else:
            verify_complete(folder,cfg)
        if not complete['eligible']:
            assert seed in raw['early_success_exclusions'] and complete['terminal_success'];continue
        choice=read(folder/'choices.json');payload=choice['payload']
        assert choice['locked_unix']>=frozen['frozen_unix'] and payload['selection_sha256']==sha(run/'selection.json')
        assert payload['source_sha256']==sha(folder/'source.json') and payload['bank_sha256']==sha(folder/'bank_inputs.npz')
        for path,digest in payload['model_sha256'].items():assert sha(local(path))==digest
        assert rows[seed]['outcomes']==complete['outcomes'] and rows[seed]['scores']==payload['scores']
        with np.load(folder/'bank_inputs.npz') as f:x=f['x'].copy()
        for arm in ['absolute','object_centered']:
            predicted=[]
            for path in selected['paths'][arm]:
                saved=torch.load(local(path),map_location='cpu',weights_only=False)
                assert saved['update']==selected['updates'][arm]
                predicted.append(independent_logits(saved,x))
            archived=np.asarray(payload['scores'][arm]['member_success_logits'])
            np.testing.assert_allclose(predicted,archived,atol=5e-5,rtol=2e-5)
            assert int(np.mean(predicted,0).argmax())==payload['scores'][arm]['choice']
            errors.append(float(np.max(np.abs(np.asarray(predicted)-archived))))
    result=read(run/'evaluation/results.json');verification=read(run/'evaluation/verification.json')
    assert verification['passed'] and verification['frozen_models_sha256']==sha(run/'frozen_models.json')
    for p,digest in verification['cohort_complete_sha256'].items():assert sha(local(p))==digest
    for name,digest in verification['artifact_sha256'].items():assert sha(run/'evaluation'/name)==digest
    summary=audit_statistics(raw,result,cfg,selected)
    summary.update(source_revision=launch['revision'],maximum_independent_logit_error=max(errors,default=0),
                   selected_updates=selected['updates'],exact_order_check_ids=cfg['order_check_seeds'],
                   remote_asset_alias=str(remote_assets) if remote_assets is not None else None,
                   remote_bundle_alias=str(remote_bundle) if remote_bundle is not None else None,
                   portable_action_reconstruction=portable_actions,
                   maximum_cross_platform_rotation_error=max(rotation_errors,default=0),
                   recorded_branch_commands_and_replays_exact=True,
                   reused_verifiers='Established collection hash, causal-bank, trajectory and exact replay checks; separately reconstructed geometry, logits and statistics.')
    (report/'independent-verification.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({'passed':True,'primary':summary['primary']['difference'],'sources':128}))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--report',type=Path,default=Path('reports/geometry-fresh-2026-11-01'))
    parser.add_argument('--remote-assets',type=Path);parser.add_argument('--remote-bundle',type=Path)
    parser.add_argument('--portable-actions',action='store_true');args=parser.parse_args()
    main(args.run.resolve(),args.report.resolve(),args.remote_assets,args.remote_bundle,args.portable_actions)
