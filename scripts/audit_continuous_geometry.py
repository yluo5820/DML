"""Independent numerical, algorithm-trace and full-cohort audit after download."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile

import numpy as np
from scipy.special import ndtr, ndtri
import torch

from audit_geometry_fresh import independent_logits
from continuous_geometry import METHODS
from run_continuous_geometry import validate, verify_complete
import run_mechanism_pilot as base


def verify_search_trace(record, source):
    method=record['method'];q=record['queries'];n={'nominal':1,'grid5':5,'uniform37':37,'cem37':37}[method]
    assert len(q)==record['score_slots']==n and [r['slot'] for r in q]==list(range(n))
    anchors=[0.,-1.,-.5,.5,1.]
    assert [r['z'] for r in q[:min(5,n)]]==anchors[:min(5,n)]
    for row in q:
        assert -1<=row['z']<=1 and np.isfinite(row['score'])
        np.testing.assert_allclose(row['score'],sum(row['member_success_logits'])/3,rtol=0,atol=1e-14)
        np.testing.assert_allclose(row['probability'],1/(1+np.exp(-row['score'])),rtol=0,atol=1e-14)
    assert record['unique_head_evaluations']==len({r['action_sha256'] for r in q})
    assert record['duplicate_slots']==n-record['unique_head_evaluations']
    winner=lambda rows: sorted(rows,key=lambda r:(-r['score'],r['slot']))[0]
    assert record['choice']==winner(q)
    if method=='uniform37':
        assert [r['z'] for r in q]==anchors+[-1+k/18 for k in range(37) if k not in (0,9,18,27,36)]
    if method!='cem37':assert record['rounds']==[] and record['seed'] is None;return
    seed=int.from_bytes(hashlib.sha256(json.dumps([2026110102,'continuous-search',int(source)]).encode()).digest()[:8],'little')
    assert seed==record['seed'];rng=np.random.default_rng(seed);mu,sigma=0.,.5;inc=winner(q[:5])
    assert len(record['rounds'])==4
    for k,step in enumerate(record['rounds']):
        assert step['iteration']==k
        np.testing.assert_allclose(step['distribution_before'],[mu,sigma],atol=1e-14,rtol=0)
        low,high=ndtr((-1-mu)/sigma),ndtr((1-mu)/sigma)
        u=rng.uniform(low,high,8);u=np.clip(u,np.nextafter(0.,1.),np.nextafter(1.,0.))
        np.testing.assert_allclose(u,np.asarray(step['uniform_cdf_draws']),atol=2e-14,rtol=0)
        zs=np.clip(mu+sigma*ndtri(u),-1,1);slots=list(range(5+8*k,13+8*k));assert step['proposal_slots']==slots
        np.testing.assert_allclose(zs,[q[i]['z'] for i in slots],atol=2e-12,rtol=0)
        unique={}
        for row in sorted([inc,*[q[i] for i in slots]],key=lambda r:(-r['score'],r['slot'])):
            unique.setdefault(row['action_sha256'],row)
        elites=list(unique.values())[:2];assert step['elite_slots']==[e['slot'] for e in elites]
        if len(elites)==2:
            a,b=[e['z'] for e in elites];mu=.5*mu+.5*((a+b)/2);sigma=max(.05,.5*sigma+.5*(abs(a-b)/2))
        np.testing.assert_allclose(step['distribution_after'],[mu,sigma],atol=1e-14,rtol=0)
        inc=winner(q[:13+8*k]);assert step['incumbent_slot']==inc['slot']


def audit_stats(raw,result,cfg):
    assert [r['seed'] for r in raw]==list(range(30000,30064))
    values={m:np.asarray([r['outcomes'][m] if r['eligible'] else np.ones(8) for r in raw]) for m in METHODS}
    draws=np.random.default_rng(2026110102).integers(0,64,(10000,64))
    counts=np.asarray([np.bincount(d,minlength=64) for d in draws])
    def compare(a,b,saved):
        d=(a-b).sum(1)/8
        np.testing.assert_allclose(d,saved['per_source_difference'],atol=1e-14,rtol=0)
        np.testing.assert_allclose([d.mean(),*np.quantile(counts@d/64,[.025,.975])],[saved['difference'],*saved['interval_95']],atol=1e-14,rtol=0)
        assert int(np.sum((1-b)*a))==saved['rescued_futures'] and int(np.sum(b*(1-a)))==saved['lost_futures']
    for m,y in values.items():
        saved=result['methods'][m];assert saved['successes']==y.sum()
        np.testing.assert_allclose([y.mean(),*np.quantile(counts@y.mean(1)/64,[.025,.975])],[saved['success_rate'],*saved['success_interval_95']],atol=1e-14,rtol=0)
        compare(y,values['nominal'],saved['versus_nominal'])
    for m in ('grid5','uniform37','nominal'):
        saved=result['contrasts'][f'cem37_minus_{m}'];compare(values['cem37'],values[m],saved)
        d=(values['cem37']-values[m]).mean(1)
        assert [saved[k] for k in ('improved_sources','worsened_sources','tied_sources')]==[int((d>0).sum()),int((d<0).sum()),int((d==0).sum())]
    assert result['primary']==result['contrasts']['cem37_minus_grid5']
    assert result['early_success_exclusions']==[r['seed'] for r in raw if not r['eligible']]
    return {'passed':True,'sources':64,'eligible_sources':sum(r['eligible'] for r in raw),'primary':result['primary']}


def main(run,report,remote_assets,remote_bundle):
    torch.set_num_threads(1);root=Path(__file__).resolve().parents[1];launch=base.read(report/'launch.json')
    remote_project=Path(launch['project']);remote_run=Path(launch['output']);cfg=base.read(run/'protocol.json');validate(cfg)
    def local(path):
        p=Path(path)
        if not p.is_absolute():return root/p
        if p.is_relative_to(remote_run):return run/p.relative_to(remote_run)
        if p.is_relative_to(remote_project):return root/p.relative_to(remote_project)
        if p.is_relative_to(remote_assets):return root/'artifacts'/p.relative_to(remote_assets)
        if p.is_relative_to(remote_bundle):return root/cfg['model_bundle']/p.relative_to(remote_bundle)
        raise AssertionError(f'Unknown path {p}')
    inputs=base.read(run/'inputs.json');frozen=base.read(run/'frozen_models.json');selected=base.read(run/'selection.json')
    assert inputs['git_revision']==launch['revision'] and not frozen['test_seen']
    assert base.sha(run/'protocol.json')==inputs['protocol_sha256']==base.sha(root/'configs/continuous_geometry_2026-11-01.json')
    with tarfile.open(run/'receipts'/f"source-{launch['job_id']}.tar") as archive:
        for path,digest in inputs['files'].items():
            p=Path(path);rel=p.relative_to(remote_project) if p.is_relative_to(remote_project) else None
            if rel is not None and rel.parts[0] in ('scripts','src','configs','requirements','cluster'):
                content=archive.extractfile(str(rel)).read();assert hashlib.sha256(content).hexdigest()==digest
                assert content==subprocess.check_output(['git','show',f"{launch['revision']}:{rel}"],cwd=root)
            else:assert base.sha(local(path))==digest
    for path,digest in frozen['files'].items():assert base.sha(local(path))==digest
    assert selected['update']==100 and selected['members']==[11,22,33] and selected['no_new_selection']
    assert sorted(int(p.name.split('-')[1]) for p in (run/'test').glob('episode-*'))==cfg['test_seeds']
    for seed in cfg['preflight_seeds']:
        folder=run/'preflight'/f'episode-{seed}';base.verify_completed(folder,cfg,'preflight')
        assert base.read(folder/'complete.json')['replay']['passed']
    raw=base.read(run/'evaluation/raw_predictions.json');by_id={r['seed']:r for r in raw};maximum_error=0.
    models=[torch.load(local(p),map_location='cpu',weights_only=False) for p in selected['paths']]
    for seed in cfg['test_seeds']:
        folder=run/'test'/f'episode-{seed}';verify_complete(folder,cfg,portable=True);complete=base.read(folder/'complete.json')
        if not complete['eligible']:assert not by_id[seed]['eligible'];continue
        lock=base.read(folder/'choices.json');p=lock['payload']
        assert lock['locked_unix']>=frozen['frozen_unix']
        assert p['selection_sha256']==base.sha(run/'selection.json') and p['protocol_sha256']==base.sha(run/'protocol.json')
        for path,digest in p['model_sha256'].items():assert base.sha(local(path))==digest
        assert by_id[seed]['outcomes']==complete['outcomes'] and by_id[seed]['search']==p['search']
        with np.load(folder/'source_inputs.npz') as f:x=f['x'].copy();full=f['full'].copy()
        queries=[]
        for m in METHODS:verify_search_trace(p['search'][m],seed);queries+=p['search'][m]['queries']
        diagnostic=base.read(folder/'score_sweep.json');assert len(diagnostic['points'])==1001
        np.testing.assert_array_equal([q['z'] for q in diagnostic['points']],np.linspace(-1,1,1001))
        assert diagnostic['best']==min(diagnostic['points'],key=lambda q:(-q['score'],q['slot']))==by_id[seed]['dense_best']
        queries+=diagnostic['points']
        # Leading nominal anchors the frozen original history. Construct each
        # candidate independently, without the production correction helper.
        bank=np.repeat(x[None],len(queries)+1,axis=0)
        for i,q in enumerate(queries,1):
            f=full.copy()
            if q['z']!=0:f[1:9,0]=(full[1:9,0].astype(float)+(.01*q['z'])*np.sin(np.pi*np.arange(1,9)/9.)**2).astype(np.float32)
            assert hashlib.sha256(f.tobytes()).hexdigest()==q['action_sha256']
            bank[i,-1,46:126]=f[1:9].ravel()
        predicted=np.asarray([independent_logits(m,bank)[1:] for m in models]).T
        recorded=np.asarray([q['member_success_logits'] for q in queries])
        np.testing.assert_allclose(predicted,recorded,atol=5e-5,rtol=2e-5)
        maximum_error=max(maximum_error,float(np.max(np.abs(predicted-recorded))))
    verification=base.read(run/'evaluation/verification.json');assert verification['passed'] and verification['frozen_models_sha256']==base.sha(run/'frozen_models.json')
    for p,d in verification['cohort_complete_sha256'].items():assert base.sha(local(p))==d
    for n,d in verification['artifact_sha256'].items():assert base.sha(run/'evaluation'/n)==d
    summary=audit_stats(raw,base.read(run/'evaluation/results.json'),cfg)
    summary.update(source_revision=launch['revision'],maximum_independent_logit_error=maximum_error,
                   checks=['Source archive and frozen files','All 64 allocated IDs','Complete deduplicated outcome banks',
                           'Pre-action locks','Exact recorded command and replay checks; independent rotation reconstruction tolerance 1e-14',
                           'Independent encoding and NumPy logits for every search and diagnostic query','CEM RNG, elite updates and budgets','Paired source-cluster intervals'])
    base.atomic_json(report/'independent-verification.json',summary);print(json.dumps({'passed':True,'primary':summary['primary']['difference']}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--report',type=Path,required=True)
    p.add_argument('--remote-assets',type=Path,required=True);p.add_argument('--remote-bundle',type=Path,required=True)
    a=p.parse_args();main(a.run.resolve(),a.report.resolve(),a.remote_assets,a.remote_bundle)
