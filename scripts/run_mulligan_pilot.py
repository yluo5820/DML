"""Frozen 32-source native-proposal pilot, gated by full engineering checks."""
from pathlib import Path
import argparse
import fcntl
import getpass
import hashlib
import json
import pickle
import subprocess
import time
import numpy as np
from mulligan_runtime import ReferencePolicy,Farm,seed_for,placement,atomic_json,trace_arrays,digest
from preflight_mulligan import prefix,rollout,compare,save_rollout
from report_mulligan_pilot import report,sha


def home_free():
    p=subprocess.run(['quota','-w','-p'],text=True,capture_output=True,timeout=30)
    rows=[line.split() for line in p.stdout.splitlines() if ':/ice/ice_home/' in line]
    assert len(rows)==1,'Cannot establish quota headroom'
    used,_,limit=[int(v.rstrip('*')) for v in rows[0][1:4]]
    assert limit>0
    return (limit-used)*1024


def project_free():
    p=subprocess.run(['lfs','quota','-u',getpass.getuser(),'/storage/ice1'],text=True,capture_output=True,timeout=30)
    rows=[line.split() for line in p.stdout.splitlines() if line.strip().startswith('/storage/ice1 ')]
    assert len(rows)==1,'Cannot establish project storage quota'
    used,_,limit=[int(v.rstrip('*')) for v in rows[0][1:4]]
    assert limit>0
    return (limit-used)*1024


def gate(run,cutoff,cfg):
    pre=json.loads((run/'engineering/verification.json').read_text())
    assert pre['passed'] and pre['full_horizon'] and pre['lanes']==16
    assert pre['device']=='cuda' and [s['source'] for s in pre['sources']]==[30990,30991]
    assert all(s['live_vs_restored_exact'] and s['exact_replay_and_order'] for s in pre['sources'])
    # Each lane batch executes all 16 paired futures. Normalize to worst horizon.
    costs=[]
    for source in pre['sources']:
        for r in source['timings']:
            assert r['queries']>=4,'Insufficient long continuation timing for conservative projection'
            costs.append(r['elapsed']/(r['queries']+1))
    projection=max(costs)*57*32*32*1.2+2400
    # Exact uncompressed trace-array bound (159 bytes per recorded step), plus
    # fidelity traces, snapshots, ZIP headers/metadata and final audit reserve.
    required=8192*340*159+64*400*159+96*1024**2
    project_required=8192*340*159+64*1024**2
    available=home_free();project_available=project_free();remaining=cutoff-time.time()
    r={'conservative_seconds':projection,'remaining_seconds':remaining,'required_output_bytes':required,
       'free_bytes':available,'reserve_bytes':cfg['reserve_storage_bytes'],
       'project_required_bytes':project_required,'project_free_bytes':project_available,
       'fits_time':projection<remaining,'fits_storage':required+cfg['reserve_storage_bytes']<available and project_required+cfg['project_reserve_storage_bytes']<project_available,
       'scientific_collection_started':False,'measured_engineering':pre,'created_unix':time.time()}
    atomic_json(run/'throughput.json',r)
    assert r['fits_time'],'Full frozen cohort does not fit the original eight-hour allocation'
    assert r['fits_storage'],'Insufficient quota for full raw cohort and reserve; no scientific collection started'
    return r


def fidelity(policy,farm,cfg,run):
    folder=run/'native-fidelity';folder.mkdir(exist_ok=True)
    for n in [1,32]:
        for offset in [0,16]:
            target=folder/f'n{n}-batch{offset}.json'
            if target.exists():
                old=json.loads(target.read_text());assert sha(folder/old['trace_file'])==old['trace_sha256'];continue
            sources=cfg['source_ids'][offset:offset+16]
            obs=farm.call('reset',[(s,placement(s)) for s in sources]);records=[[] for _ in sources]
            for chunk in range(67):
                bank=policy.bank(obs,[seed_for('native-fidelity',s,n,chunk) for s in sources],n=n)
                commands=bank['commands'][np.arange(16),bank['choices']]
                rows=farm.call('commands',[(v[:min(6,400-6*chunk)],False) for v in commands]);obs=[r['obs'] for r in rows]
                for j,r in enumerate(rows):records[j].extend(r['trace'])
                if all(r['success'] or r['step']>=400 for r in rows):break
            path=folder/f'n{n}-batch{offset}.npz'
            arrays={f'lane{i}_{k}':v for i,recs in enumerate(records) for k,v in trace_arrays(recs).items()}
            np.savez_compressed(path,**arrays)
            atomic_json(target,{'sources':sources,'n':n,'success':[r['success'] for r in rows],
                'steps':[r['step'] for r in rows],'trace_file':path.name,'trace_sha256':sha(path),
                'interpretation':'One new native episode per reset/controller; separate from paired intervention endpoint.'})


def collect_source(policy,farm,cfg,source,run,cutoff,banks):
    folder=run/'test'/str(source);folder.parent.mkdir(parents=True,exist_ok=True)
    if source>=31016:
        actual=banks/str(source);actual.mkdir(parents=True,exist_ok=True)
        if folder.exists():assert folder.is_symlink() and folder.resolve()==actual.resolve()
        else:folder.symlink_to(actual.resolve(),target_is_directory=True)
    else:folder.mkdir(exist_ok=True)
    if (folder/'complete.json').exists():
        done=json.loads((folder/'complete.json').read_text())
        for name,h in done['sha256'].items():assert sha(folder/name)==h
        return
    assert time.time()<cutoff-1200
    free=project_free if source>=31016 else home_free
    reserve=cfg['project_reserve_storage_bytes'] if source>=31016 else cfg['reserve_storage_bytes']
    assert free()>reserve+40*1024**2
    if (folder/'choices.json').exists():
        lock=json.loads((folder/'choices.json').read_text())
        assert lock['protocol_sha256']==sha(run/'protocol.json') and lock['model_manifest_sha256']==sha(run/'receipts/model-manifest.json')
        for name,h in lock['files'].items():assert sha(folder/name)==h
        with (folder/'snapshot.pkl').open('rb') as f:snapshot=pickle.load(f)
        farm.call('reset',[(source,placement(source))]*16);bank=dict(np.load(folder/'bank.npz',allow_pickle=False))
    else:
        # Preserve any files from an interrupted pre-lock attempt before replaying
        # the same deterministic prefix. Never replace scientific outcome records.
        existing=[p for p in folder.iterdir() if p.is_file()]
        if existing:
            archive=folder/f'incomplete-prefix-{time.time_ns()}';archive.mkdir()
            for p in existing:p.rename(archive/p.name)
        snapshot,obs=prefix(policy,farm,source)
        with (folder/'snapshot.pkl').open('wb') as f:pickle.dump(snapshot,f)
        if snapshot['env']['timestep']<60 or bool(snapshot['env']['objects_on_pegs'][0]):
            assert snapshot['env']['timestep']<=60
            # Native success is checked by workers, rather than inferred from time.
            rows=farm.call('commands',[(np.empty((0,7)),False)]*16);assert all(r['success'] for r in rows)
            atomic_json(folder/'complete.json',{'source':source,'eligible':False,'early_success':True,'sha256':{'snapshot.pkl':sha(folder/'snapshot.pkl')}});return
        raw=policy.bank([obs],[seed_for('proposal',source)])
        order=np.random.default_rng(seed_for('slot-order',source)).permutation(32)
        bank={k:raw[k][0,order] for k in ['commands','normalized','q_members','scores']};bank['source_obs']=obs;bank['original_slots']=order
        np.savez_compressed(folder/'bank.npz',**bank)
        # Native API equivalence is checked at this causal input before outcomes.
        native_check=policy.check_native(obs)
        lock={'source':source,'locked_unix':time.time(),'protocol_sha256':sha(run/'protocol.json'),
              'model_manifest_sha256':sha(run/'receipts/model-manifest.json'),
              'primary_choice':int(np.argmax(bank['scores'])),'native_check':native_check,
              'files':{name:sha(folder/name) for name in ['snapshot.pkl','bank.npz']}}
        atomic_json(folder/'choices.json',lock)
    representatives=[];seen={}
    for candidate,commands in enumerate(bank['commands']):
        h=digest(commands);representatives.append(seen.setdefault(h,candidate))
    for candidate in sorted(set(representatives)):
        target=folder/f'candidate-{candidate:02}.json'
        if target.exists():
            old=json.loads(target.read_text());assert old['choice_lock_sha256']==sha(folder/'choices.json');assert sha(folder/old['trace_file'])==old['trace_sha256'];continue
        assert time.time()<cutoff-1200 and free()>reserve+4*1024**2
        path=folder/f'candidate-{candidate:02}.npz'
        if path.exists():
            archive=folder/'incomplete-candidates';archive.mkdir(exist_ok=True)
            path.rename(archive/f'{path.stem}-{time.time_ns()}.npz')
        started=time.time();r=rollout(policy,farm,snapshot,bank['commands'][candidate],cfg['futures'],400,False)
        save_rollout(path,r)
        atomic_json(target,{'source':source,'candidate':candidate,'futures':cfg['futures'],'started_unix':started,
            'choice_lock_sha256':sha(folder/'choices.json'),'success':[v['success'] for v in r['rows']],
            'terminal_steps':[v['step'] for v in r['rows']],
            'discounted_reward':[float(np.sum(t['rewards']*.99**(t['steps']-61))) for t in r['traces']],
            'elapsed_seconds':r['elapsed'],'trace_file':path.name,'trace_sha256':sha(path)})
        atomic_json(run/'collection_status.json',{'source':source,'candidate':candidate,'updated_unix':time.time()})
    if source in cfg['order_check_ids']:
        # Reverse two preassigned command slots after the complete bank, on every future.
        checks=[]
        for candidate in [1,0]:
            representative=representatives[candidate]
            r=rollout(policy,farm,snapshot,bank['commands'][candidate],cfg['futures'],400,False)
            save_rollout(folder/f'order-replay-{candidate}.npz',r)
            previous=np.load(folder/f'candidate-{representative:02}.npz',allow_pickle=False)
            for lane,t in enumerate(r['traces']):
                for k,v in t.items():np.testing.assert_array_equal(v,previous[f'lane{lane}_{k}'])
            checks.append({'candidate':candidate,'exact_all_trace_arrays':True})
        atomic_json(folder/'order-check.json',{'passed':True,'checks':checks})
    files={p.name:sha(p) for p in folder.iterdir() if p.is_file() and p.name!='complete.json'}
    atomic_json(folder/'complete.json',{'source':source,'eligible':True,'representatives':representatives,'sha256':files})


def main():
    p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--protocol',type=Path,required=True);p.add_argument('--deadline-unix',type=float,required=True);p.add_argument('--device',default='cuda');p.add_argument('--banks',type=Path,required=True)
    a=p.parse_args();run=a.output;run.mkdir(parents=True,exist_ok=True)
    lock=(run/'workflow.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cfg=json.loads(a.protocol.read_text());assert cfg['source_ids']==list(range(31000,31032)) and cfg['futures']==list(range(100,116))
    assert (run/'protocol.json').read_bytes()==a.protocol.read_bytes()
    def status(phase,**extra):atomic_json(run/'workflow_status.json',{'state':'running','phase':phase,'updated_unix':time.time(),'deadline_unix':a.deadline_unix,**extra})
    farm=None
    try:
        status('engineering_gate');estimate=gate(run,a.deadline_unix,cfg)
        placements={str(s):placement(s) for s in cfg['source_ids']}
        if (run/'manifest.json').exists():
            old=json.loads((run/'manifest.json').read_text());assert old['placements']==placements and old['source_ids']==cfg['source_ids']
        else:atomic_json(run/'manifest.json',{'placements':placements,'source_ids':cfg['source_ids'],'created_unix':time.time()})
        policy=ReferencePolicy(a.inputs/'divl/seed-1',a.device);farm=Farm(16)
        status('native_fidelity');fidelity(policy,farm,cfg,run)
        for source in cfg['source_ids']:
            status('scientific_collection',source=source);collect_source(policy,farm,cfg,source,run,a.deadline_unix,a.banks)
        status('verification')
        model_manifest=json.loads((run/'receipts/model-manifest.json').read_text())
        for row in model_manifest['files']:assert sha(a.inputs/row['path'])==row['sha256']
        report(run)
        atomic_json(run/'workflow_status.json',{'state':'running','phase':'independent_audit','updated_unix':time.time(),'independent_delivery_audit_pending':True})
    except BaseException as e:
        atomic_json(run/'workflow_status.json',{'state':'failed','error':repr(e),'updated_unix':time.time()});raise
    finally:
        if farm is not None:farm.close()


if __name__=='__main__':main()
