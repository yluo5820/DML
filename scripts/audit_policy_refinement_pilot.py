"""Fail-closed provenance, execution and statistics audit of the frozen pilot.

The eight development sources are reported separately from32 fresh sources.
No training, detector calibration or additional simulator trial is performed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import pickle
import sys
import xml.etree.ElementTree as ET

import numpy as np

from audit_policy_refinement import summarize, bootstrap_summary, BOOTSTRAP_DRAWS, BOOTSTRAP_SEED
from audit_refinement_controller_model import (
    controller_inputs, canonical_hash, model_functions, planner_check, verify_inverse,
)
from audit_policy_refinement_engineering import metrics as independent_tracking_metrics
from policy_refinement_platform import load_platform_static, verify_saved_static

ALLOCATIONS = {'engineering': [66990, 66991], 'dev': list(range(69000,69008)),
               'fresh': list(range(69100,69132))}
FUTURES = {'dev': list(range(100,104)), 'fresh': list(range(100,108))}
BUNDLE_SHA256 = 'c105d8ac5b329cb9ea472e40e550acab48a71a610e85636a927a01f36e5c4c49'
HEAD_ATOL, HEAD_RTOL = 5e-5, 2e-5
TRACE_FIELDS = ('inputs','actions','rewards','success','steps','integration_hashes','integration')


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024**2), b''): h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return {k:data[k].copy() for k in data.files}


def exact(a, b):
    a,b = np.asarray(a),np.asarray(b)
    return a.dtype.str == b.dtype.str and a.shape == b.shape and a.tobytes() == b.tobytes()


def array_hash(value):
    a = np.asarray(value)
    header = json.dumps([a.dtype.str,list(a.shape)],separators=(',',':')).encode()
    return hashlib.sha256(header+b'\0'+a.tobytes()).hexdigest()


def files_under(directory):
    directory = Path(directory)
    return {str(p.relative_to(directory)):sha(p) for p in sorted(directory.rglob('*'))
            if p.is_file() and p != directory/'complete.json'}


def protocol_allocations(config):
    if config.get('schema') == 'dml-relative-refinement-v1':
        from audit_relative_refinement import ALLOCATIONS as relative_allocations
        return relative_allocations
    return ALLOCATIONS


def validate_protocol(config):
    relative = config.get('schema') == 'dml-relative-refinement-v1'
    require(config['sources'] == protocol_allocations(config) and config['futures'] == FUTURES, 'Frozen full source/future allocations changed')
    for key,value in {'decision_step':60,'rgb_first_step':40,'rgb_last_step':60,
                      'horizon':400,'candidates':32,'logical_slots':18}.items():
        require(config[key] == value, 'Frozen protocol changed: '+key)
    require(config['invalid_construction_policy'] == 'nominal_keep_logical_slot', 'Declared fallback policy required')
    if relative:
        from audit_relative_refinement import validate_protocol as validate_relative
        validate_relative(config)
    else:
        require(config['bootstrap_draws']==10000 and config['bootstrap_seed']==2026120101
                and config['primary']=='foresight_minus_uniform'
                and config['order_check_sources']==[69000,69100],'Frozen estimand/bootstrap/replay checks')
    return canonical_hash(config)


def verify_bank(commands, representatives, construction):
    require(commands.shape == (18,6,7) and commands.dtype == np.dtype('float32')
            and np.isfinite(commands).all() and (abs(commands)<=1).all(), 'Full executable float32 bank required')
    require(len(construction)==18 and [r['slot'] for r in construction]==list(range(18)), 'All construction slots required')
    canonical=[];seen={}
    for slot,cmd in enumerate(commands):
        require(exact(cmd[:,3:],commands[0,:,3:]), 'Protected rotation/gripper bytes changed')
        canonical.append(seen.setdefault(cmd.tobytes(),slot))
        row=construction[slot]
        require(row['nominal_fallback'] == (not row['construction_passed']), 'Fallback flag differs from rejection')
        if row['nominal_fallback']:
            require(slot>0 and bool(row['rejection_reason']) and exact(cmd,commands[0]), 'Rejected proposal must retain explicit nominal slot')
        else:
            require(row['rejection_reason'] is None, 'Accepted proposal has rejection reason')
    require(np.asarray(representatives).dtype.kind in 'iu' and np.array_equal(representatives,canonical), 'Dedup must use earliest exact command bytes')
    return canonical


def choices_from_scores(scores, include_relative=False):
    choices={'nominal':0,'neutral_replan':1}
    for method in ('native','foresight','fierce'):
        x=np.asarray(scores['scores_'+method])
        require(x.shape==(18,) and np.isfinite(x).all(), 'All finite score slots required')
        pick=np.argmax if method=='native' else np.argmin
        choices[method]=int(pick(x))
        for family,slots in {'endpoint':[0,1,*range(2,10)],'bend':[0,1,*range(10,18)]}.items():
            choices[family+'_'+method]=slots[int(pick(x[slots]))]
    if include_relative:
        from audit_relative_refinement import additional_choices
        choices.update(additional_choices(scores))
    return choices


def verify_trace(trace, lane, commands, initial, row):
    prefix=f'lane{lane}_'
    require(all(prefix+k in trace for k in TRACE_FIELDS), 'Incomplete raw continuation trace')
    t={k:trace[prefix+k] for k in TRACE_FIELDS};n=len(t['steps'])
    require(1<=n<=340 and np.array_equal(t['steps'],np.arange(61,61+n)), 'Continuation step sequence')
    require(all(len(a)==n for a in t.values()), 'Continuation array lengths')
    require(t['inputs'].shape==(n,23) and t['actions'].shape==(n,7)
            and t['integration_hashes'].shape==(n,32) and t['success'].dtype==bool, 'Continuation shapes/dtypes')
    require(all(np.isfinite(t[k]).all() for k in ('inputs','actions','rewards','integration')), 'Nonfinite continuation')
    require(exact(t['inputs'][0],np.asarray(initial,np.float32)), 'Initial causal observation')
    require(exact(t['actions'][:min(6,n)],commands[:min(6,n)]), 'Intervention commands differ from locked bytes')
    require(not t['success'][:-1].any() and bool(t['success'][-1])==row['success'], 'Stop at first success')
    require(int(t['steps'][-1])==row['step'] and (row['success'] or row['step']==400), 'Terminal horizon/outcome')
    for state,digest in zip(t['integration'],t['integration_hashes']):
        require(hashlib.sha256(state.tobytes()).digest()==digest.tobytes(), 'Raw integration hash')
    require(t['integration_hashes'][-1].tobytes().hex()==row['final_state_sha256'], 'Terminal state hash')
    return n


def early_source_arrays(success, futures, early_flags):
    require(success.shape==(18,len(futures)) and success.dtype==bool and success.all(), 'Early successes must occupy all allocated slots/futures')
    flags=np.asarray(early_flags)
    require(flags.dtype==bool and len(flags)>=1 and flags[-1] and not flags[:-1].any(), 'Raw first early-success evidence required')
    return {name:np.zeros(18) for name in ('scores_native','scores_foresight','scores_fierce')},np.zeros(18,dtype=np.int64)


def extra_contrasts(y, scores, early):
    """Secondary paired Foresight-minus-other selectors on all allocated sources."""
    n,_,f=y.shape;row=np.arange(n)
    index=np.random.default_rng(BOOTSTRAP_SEED).integers(0,n,(BOOTSTRAP_DRAWS,n))
    picks={'nominal':np.zeros(n,dtype=int), 'native':scores['scores_native'].argmax(1),
           'foresight':scores['scores_foresight'].argmin(1),'fierce':scores['scores_fierce'].argmin(1)}
    for p in picks.values():p[early]=0
    a=y[row,picks['foresight']].astype(int);result={}
    for name in ('nominal','native','fierce'):
        b=y[row,picks[name]].astype(int);d=a.sum(1)-b.sum(1)
        result['foresight_minus_'+name]={**bootstrap_summary(d/f,index),
            'rescues':int(((a==1)&(b==0)).sum()),'lost_successes':int(((a==0)&(b==1)).sum()),
            'sources_improved':int((d>0).sum()),'sources_worsened':int((d<0).sum()),'sources_tied':int((d==0).sum())}
    return result


def summarize_cohort(ids, outcomes, scores, early, representatives, role, config=None):
    if config is not None and config.get('schema') == 'dml-relative-refinement-v1':
        from audit_relative_refinement import summarize_relative
        require(role=='fresh', 'Only the new fresh cohort receives new evaluation statistics')
        return summarize_relative(ids,outcomes,scores,early,representatives)
    require(list(ids)==ALLOCATIONS[role], 'Every allocated source is required in fixed order')
    y=np.asarray(outcomes);early=np.asarray(early,dtype=bool)
    result=summarize(y,scores['scores_native'],scores['scores_foresight'],scores['scores_fierce'],
        np.asarray(ids),np.asarray(ALLOCATIONS[role]),early,representatives=np.asarray(representatives),
        future_ids=np.asarray(FUTURES[role]),draws=BOOTSTRAP_DRAWS,seed=BOOTSTRAP_SEED)
    result['secondary_paired_selectors']=extra_contrasts(y,scores,early)
    result['cohort_role']=role
    result['pooled_with_other_cohort']=False
    return result


def seed(*parts):
    return int.from_bytes(hashlib.sha256(json.dumps(parts,separators=(',',':')).encode()).digest()[:8],'little')%(2**63-1)


def near(actual, expected, message):
    a,b=np.asarray(actual),np.asarray(expected)
    require(a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
            and np.allclose(a,b,atol=HEAD_ATOL,rtol=HEAD_RTOL), message)
    return float(np.max(np.abs(a-b))) if a.size else 0.


class IndependentHeads:
    """Load only hash-checked frozen tensors; no model training or encoder run."""
    def __init__(self,bundle):
        from dml_pilot.paper_baselines.numpy_visual_heads import export_state
        import torch
        self.bundle=Path(bundle)
        require(sha(self.bundle/'manifest.json')==BUNDLE_SHA256,'Frozen bundle manifest identity')
        self.manifest=read(self.bundle/'manifest.json')['files']
        names=['inputs/divl/seed-1/policy.pt','inputs/divl/seed-1/stats.json',
               'fit/predictor/predictor.pt','fit/predictor/complete.json',
               'fit/heads/foresight.pt','fit/heads/foresight-complete.json',
               'fit/heads/fierce_inspired.pt','fit/heads/fierce_inspired-complete.json','encoded/manifest.json']
        names+= [n for n in self.manifest if n.startswith('inputs/divl/seed-1/') and n not in names]
        self.hashes={name:self.manifest[name] for name in names}
        for name,digest in self.hashes.items():require(sha(self.bundle/name)==digest,'Frozen asset: '+name)
        # Published native checkpoint is trusted only after its pinned hash above.
        native=torch.load(self.bundle/'inputs/divl/seed-1/policy.pt',map_location='cpu',weights_only=False)
        self.native=[{k:v.detach().cpu().numpy().astype(np.float64) for k,v in d.items()} for d in native['critics_state_dicts']]
        self.stats=read(self.bundle/'inputs/divl/seed-1/stats.json')
        self.foresight=export_state(torch.load(self.bundle/'fit/heads/foresight.pt',map_location='cpu',weights_only=True)['model'])
        self.fierce=export_state(torch.load(self.bundle/'fit/heads/fierce_inspired.pt',map_location='cpu',weights_only=True)['model'])
        self.encoder_sha256=read(self.bundle/'encoded/manifest.json')['backbone_sha256']

    def native_q(self, observation, normalized):
        from audit_mulligan_pilot import numpy_q
        return numpy_q(observation,normalized,self.stats,self.native)

    def normalized(self,commands):
        lo,hi=(np.asarray(self.stats[k],np.float32) for k in ('action_min','action_max'))
        return (commands-(hi+lo)/2)/((hi-lo)/2)

    def verify(self,scores,receipt,prefix,commands,prefix_path,scorer_hash):
        from dml_pilot.paper_baselines.numpy_visual_heads import causal_head,fierce_risk
        if hasattr(self,'numerical_references'):
            causal_head,fierce_risk=self.numerical_references
        require(receipt['frozen_manifest_sha256']==BUNDLE_SHA256 and receipt['verified_frozen_assets']==self.hashes,
                'Scorer frozen asset identities')
        require(receipt['scorer_source_sha256']==scorer_hash and receipt['encoder_sha256']==self.encoder_sha256
                and receipt['prefix_sha256']==sha(prefix_path),'Scorer source/encoder/prefix binding')
        for key in ('training_performed','calibration_fitted','actor_sampling_performed','continuation_outcomes_are_inputs'):
            require(receipt[key] is False,'Forbidden scoring operation: '+key)
        for key in ('native_observation_bound_to_prefix','executable_command_bytes_preserved',
                    'native_reverse_order_exact','visual_reverse_order_exact'):
            require(receipt[key] is True,'Scoring invariant: '+key)
        require(receipt['canonical_candidate_batch_size']==1 and receipt['slots']==list(range(18)), 'Canonical scoring order')
        require(receipt['observed_steps']==[40,60] and receipt['executed_steps']==[40,59]
                and receipt['imagined_steps']==[61,66],'Causal timing')
        encoded=scores['encoded_prefix'];obs=prefix['policy_inputs'][-1]
        require(encoded.shape==(21,256,1408) and np.array_equal(scores['encoded_steps'],np.arange(40,61)), 'Encoded prefix contract')
        bindings={'command_sha256':[array_hash(c) for c in commands], 'observation_sha256':array_hash(obs),
                  'observed_context_sha256':array_hash(encoded),'executed_context_sha256':array_hash(prefix['commands'][40:60])}
        require(all(receipt[k]==v for k,v in bindings.items()),'Scorer causal byte hashes')
        pred=scores['predicted_features']
        require(pred.shape==(18,26,1408) and np.isfinite(pred).all(), 'All imagined features required')
        require(all(exact(pred[i,:20],pred[0,:20]) for i in range(18)), 'Past predictions may not depend on candidate')
        near(scores['observed_features'],encoded.mean(1),'Observed visual features')
        require(np.array_equal(scores['predicted_steps'],np.arange(41,67)), 'Predicted feature clock')
        near(scores['remaining'],(400-np.arange(41,67,dtype=np.float32))/400,'Remaining budget features')
        norm=self.normalized(commands)
        norm_error=near(scores['native_normalized_commands'],norm,'Original native action normalization')
        state=(obs-np.asarray(self.stats['state_mean'],np.float32))/np.asarray(self.stats['state_std'],np.float32)
        near(scores['native_normalized_state'],state[None],'Original native state normalization')
        nq=self.native_q(obs,norm)
        errors={'normalization':norm_error,'native_q':near(scores['native_q_members'],nq,'Independent NumPy critic')}
        require(exact(scores['scores_native'],scores['native_q_members'].min(1)), 'Native minimum-Q reduction')
        for name,expected in [('foresight',causal_head(self.foresight,pred)),
                              ('fierce',fierce_risk(self.fierce,pred,scores['remaining'][None]))]:
            errors[name]=near(scores[name+'_logits'],expected,'Independent NumPy '+name+' head')
            require(exact(scores['scores_'+name],scores[name+'_logits'][:,-1]),'Last-token risk reduction')
        return errors


def verify_prefix(directory,source,role,config,run_lock,heads):
    pd=directory/'prefix';record=read(pd/'complete.json');lock=read(pd/'pre_action_lock.json')
    early=bool(record['early_success']);step=record['step']
    for item in (record,lock):
        require(item['source']==source and item['role']==role.removeprefix('engineering_') and item['allocated']
                and item['config_sha256']==canonical_hash(config) and item['early_success']==early
                and item['eligible']==(not early),'Prefix allocated identity')
        require(item['collector_sha256']==run_lock['source_hashes']['scripts/collect_policy_refinement.py']
                and item['model_sha256']==config['mulligan_policy_sha256'],'Prefix code/model identity')
    require(not lock['outcomes_started'] and lock['post_decision_commands_executed']==0
            and record['complete'] and not record['post_decision_outcomes_collected'],'Causal prefix only')
    for mapping in (record['files'],lock['input_files']):
        for name,digest in mapping.items():require(sha(pd/name)==digest,'Locked prefix artifact: '+name)
    p=load(pd/'prefix.npz');n=len(p['commands'])
    require(n==step and 0<=n<=60 and (early or n==60),'Prefix stopping step')
    require(p['commands'].shape==(n,7) and p['commands'].dtype==np.float32
            and p['policy_inputs'].shape==(n+1,23) and p['policy_inputs'].dtype==np.float32
            and len(p['integration'])==n+1,'Prefix shape/dtype')
    require(set(p)<= {'rgb','rgb_steps','commands','policy_inputs','integration','success'},'Unexpected prefix/outcome input')
    require(p['success'].shape==(n+1,) and p['success'].dtype==bool
            and not p['success'][:-1].any() and bool(p['success'][-1])==early,'Recorded first prefix success')
    snapshot=pickle.loads((pd/'snapshot.pkl').read_bytes())
    require(snapshot['source']==source and snapshot['env']['timestep']==n
            and snapshot['model_hash']==lock['model_xml_sha256']==record['model_xml_sha256'], 'Snapshot identity')
    require(exact(snapshot['integration'],p['integration'][-1])
            and hashlib.sha256(p['integration'][-1].tobytes()).hexdigest()==record['final_integration_sha256'],'Snapshot final integration')
    expected_steps=list(range(40,n+1)) if n>=40 else []
    require(np.array_equal(p['rgb_steps'],expected_steps) and p['rgb'].shape==(len(expected_steps),256,256,3)
            and p['rgb'].dtype==np.uint8,'Only causal RGB history')
    queries=read(pd/'policy_queries.json')
    expected_queries=list(range(0,n,6))+([] if early else [60])
    require([q['step'] for q in queries]==expected_queries,'Native prefix query schedule')
    for q in queries:
        require(q['seed']==seed('visual-local-prefix-v1',source,0,q['step'])
                and q['policy_input_sha256']==hashlib.sha256(p['policy_inputs'][q['step']].tobytes()).hexdigest()
                and 0<=q['native_choice']<32,'Native prefix causal query')
    if early:
        require(not (pd/'bank.npz').exists() and not (pd/'nominal.npz').exists(),'Early source must not receive new candidates')
        return p,snapshot,None
    native=load(pd/'bank.npz');nominal=load(pd/'nominal.npz');selected=int(native['q_members'][0].min(1).argmax())
    require(native['commands'].shape==(1,32,6,7) and native['q_members'].shape==(1,32,2),'Native32 original bank')
    require(selected==lock['native_choice']==int(native['choices'][0])==queries[-1]['native_choice'], 'Original native nominal selection')
    require(exact(native['scores'],native['q_members'].min(-1)) and exact(native['commands'][0,selected],nominal['commands']), 'Native nominal bytes')
    near(native['normalized'][0],heads.normalized(native['commands'][0]),'Prefix native normalization')
    near(native['q_members'][0],heads.native_q(p['policy_inputs'][-1],native['normalized'][0]),'Prefix independent native critic')
    require(queries[-1]['commands_sha256']==hashlib.sha256(native['commands'].tobytes()).hexdigest(),'Native bank query hash')
    return p,snapshot,nominal['commands']


def verify_queries(trace,source,futures):
    keys=('inputs','seeds','choices','scores','q_members','selected_commands','actor_noise_sha256')
    q={k:trace['query_'+k] for k in keys};count=len(q['inputs']);lanes=len(futures)
    expected_queries=max((len(trace[f'lane{i}_steps'])-1)//6 for i in range(lanes))
    require(count==expected_queries and q['inputs'].shape==(count,lanes,23)
            and q['q_members'].shape==(count,lanes,32,2)
            and q['selected_commands'].shape==(count,lanes,6,7),'Full native N32 query records')
    require(exact(q['scores'],q['q_members'].min(-1))
            and np.array_equal(q['choices'],q['scores'].argmax(-1)), 'Earliest native continuation choice')
    expected=np.asarray([[seed('continuation',source,f,chunk) for f in futures] for chunk in range(1,count+1)],np.int64).reshape(count,lanes)
    require(exact(q['seeds'],expected),'Paired continuation stream identities')
    for lane in range(lanes):
        actions=trace[f'lane{lane}_actions'];inputs=trace[f'lane{lane}_inputs']
        for j in range(count):
            start=6*(j+1);end=min(start+6,len(actions))
            if start<len(actions):
                require(exact(q['inputs'][j,lane],inputs[start]),'Post-intervention native query observation')
                require(exact(q['selected_commands'][j,lane,:end-start],actions[start:end]), 'Native N32 continuation commands')
    return count


def exact_rollout(a,b):
    require(a.keys()==b.keys(),'Replay file fields differ')
    for key in a:
        if key!='receipt_json':require(exact(a[key],b[key]),'Exact replay/order changed: '+key)
    ar,br=(json.loads(x['receipt_json'].tobytes()) for x in (a,b))
    require(ar['futures']==br['futures'] and ar['rows']==br['rows'],'Replay outcomes differ')


def verify_outcomes(directory,source,futures,commands,reps,initial,order):
    success=np.zeros((18,len(futures)),bool);queries=0
    expected={f'outcome-{r:02d}.npz' for r in set(reps)}
    require({p.name for p in directory.glob('outcome-*.npz')}==expected,'Every unique command must have exactly one full outcome bank')
    for rep in sorted(set(reps)):
        trace=load(directory/f'outcome-{rep:02d}.npz');receipt=json.loads(trace['receipt_json'].tobytes())
        require(receipt['source']==source and receipt['futures']==futures and len(receipt['rows'])==len(futures),'All paired outcome lanes')
        lock=read(directory/'choice-lock.json')
        require(receipt['choice_lock_sha256']==sha(directory/'choice-lock.json')
                and lock['created_unix']<=receipt['started_unix']<=receipt['finished_unix'], 'Outcome execution bound to preceding choice lock')
        for lane,row in enumerate(receipt['rows']):verify_trace(trace,lane,commands[rep],initial,row)
        queries+=verify_queries(trace,source,futures)
        success[np.asarray(reps)==rep]=[r['success'] for r in receipt['rows']]
        if order:exact_rollout(trace,load(directory/f'reverse-{rep:02d}.npz'))
    if order:exact_rollout(load(directory/'outcome-00.npz'),load(directory/'nominal-repeat.npz'))
    recorded=load(directory/'outcomes.npz')['success']
    require(exact(recorded,success),'Logical outcome matrix must reconstruct from raw traces and exact dedup')
    return success,queries


def artifact_path(config,bundle,key):
    p=Path(config['paths'][key])
    return p if p.is_absolute() else Path(bundle)/p


def verify_construction(directory,snapshot,nominal,commands,rows,config,bundle):
    cd=directory/'construction'
    robot,workspace,layout=(read(cd/n) for n in ('robot.json','workspace.json','snapshot-layout.json'))
    require(robot['source']==snapshot['source'],'Converter current source identity')
    nq,nv=layout['nq'],layout['nv'];qpos,qvel=np.asarray(layout['current_qpos']),np.asarray(layout['current_qvel'])
    require(layout['audit_only_not_converter_input'] and exact(qpos,snapshot['integration'][1:1+nq])
            and exact(qvel,snapshot['integration'][1+nq:1+nq+nv]),'Original current q/qvel')
    for j in robot['joints']:
        require(j['q']==qpos[j['qposadr']] and j['qvel']==qvel[j['dofadr']], 'Causal current joint state')
    ctr=snapshot['robots'][0]['parts']['right']
    for key in ('kp','kd','origin_pos','origin_ori','input_min','input_max','output_min','output_max','initial_joint'):
        require(exact(np.asarray(robot['controller'][key]),np.asarray(ctr[key])),'Inherited controller: '+key)
    require((ctr['input_type'],ctr['input_ref_frame'],ctr['_goal_update_mode'])==('delta','base','achieved'), 'Original native OSC controller')
    require(exact(np.asarray(robot['gripper_current_action']['right']),snapshot['robots'][0]['grippers']['right']),'Current gripper input')
    metadata,current=controller_inputs(robot)
    require(metadata['option']['density']==1.2 and metadata['option']['viscosity']==2e-5
            and metadata['option']['wind']==[0.,0.,0.],'Native static passive parameters')
    passive=read(cd/'static-passive.json')
    platform=load_platform_static(bundle)
    identity=read(cd/'platform-identity.json')
    require(identity['source']==snapshot['source'],'Platform source identity')
    require(identity['current_xml_sha256']==snapshot['model_hash'],'Native XML snapshot binding')
    verify_saved_static(cd/'native-model.xml',identity,workspace,passive,platform)
    require(passive==platform['passive']
            and all(metadata['option'][k]==v for k,v in passive['options'].items()),'Exact audited native passive metadata')
    require(workspace==platform['workspace'],'Exact audited known static workspace')
    bodies={b['id'] for b in robot['bodies']}
    require(all(g['is_static_workspace'] or g['bodyid'] in bodies for g in workspace['geometries']), 'No dynamic object geometry')
    xml=ET.parse(cd/'controller-model.xml').getroot()
    require(all(b.attrib['name'].startswith(('robot','gripper','fixed_mount')) for b in xml.findall('.//body')),
            'No task object in predictor')
    require({g.attrib['name'] for g in xml.findall('.//geom')}=={g['name'] for g in workspace['geometries']}, 'Static geometry allowlist')
    parity=read(cd/'current-parity.json')
    require(parity['passed'] and parity['tolerance']==2e-10
            and all(0<=v<=2e-10 for v in parity['current_robot_max_abs_errors'].values()),'Current model parity')
    ihash=canonical_hash(dict(metadata=metadata,current=current,static_workspace=workspace))
    geometry,fk=model_functions(read(artifact_path(config,bundle,'geometry_receipt')))
    plans=read(cd/'planner.json');q0=np.asarray([j['q'] for j in robot['joints'] if j['name'].startswith('robot0_')])
    planrows,reconstruction=planner_check(plans,geometry,fk,q0,nominal,config,
                                         sha(artifact_path(config,bundle,'gtdynamics_binary')))
    offsets=load(cd/'planned-offsets.npz')['offsets'];proposed=load(cd/'proposed-bank.npz')
    require(offsets.shape==(18,7,3) and not offsets[0].any()
            and proposed['commands'].shape==(18,6,7) and proposed['has_commands'].shape==(18,), 'All constructed logical proposals')
    conversions=[json.loads(line) for line in (cd/'conversions.jsonl').read_text().splitlines()]
    require([r['slot'] for r in conversions]==list(range(18)),'Every conversion attempted')
    limits=np.stack([geometry['joint_lower'],geometry['joint_upper']],1);evidence=[]
    for slot,row in enumerate(rows):
        require(conversions[slot]['receipt']==row['receipt'],'Original conversion receipt preserved')
        spec=plans['proposals'][slot-1]['spec'] if slot else {
            'slot':0,'name':'nominal','family':'nominal','axis':None,'sign':0,'rms_m':0.}
        if slot:require(exact(offsets[slot],np.asarray(plans['proposals'][slot-1]['optimized_offsets'])),'Requested planned offset bytes')
        command=proposed['commands'][slot] if proposed['has_commands'][slot] else None
        checked=verify_inverse(row['receipt'],command,nominal,offsets[slot],ihash,sha(cd/'controller-model.xml'),
                               config['controller_model']['inverse_budget'],limits,fk,config,spec)
        planner_passed=slot==0 or all(planrows[slot-1]['checks'].values())
        accepted=bool(row['receipt']['passed'] and planner_passed)
        require(row['construction_passed']==accepted,'Independent construction acceptance')
        require(exact(commands[slot],command if accepted else nominal),'Accepted proposal or explicit nominal fallback bytes')
        evidence.append(dict(slot=slot,accepted=accepted,planner_passed=planner_passed,**checked))
    return {'causal_input_sha256':ihash,'planner':planrows,'nominal_reconstruction':reconstruction,'constructions':evidence}


def verify_source(directory,source,role,config,run_lock,bundle,heads,relative_scorer=None):
    directory=Path(directory);record=read(directory/'complete.json');futures=FUTURES[role.removeprefix('engineering_')]
    require(record['complete'] and record['source']==source and record['role']==role and record['allocated']
            and record['logical_slots']==18 and record['futures']==futures
            and record['config_sha256']==canonical_hash(config),'Complete source identity')
    require(record['files']==files_under(directory),'Complete recursive file inventory')
    lock=read(directory/'choice-lock.json')
    require(lock['source']==source and not lock['post_decision_outcomes_started'],'Pre-action choice lock')
    for name,digest in lock['pre_execution_hashes'].items():require(sha(directory/name)==digest,'Pre-action artifact changed: '+name)
    prefix,snapshot,nominal=verify_prefix(directory,source,role,config,run_lock,heads)
    early=bool(record['early_success']);require(early==bool(prefix['success'][-1]),'Early source accounting')
    if early:
        require(lock['early_success'] and record['unique_executable_chunks']==0 and record['construction_failures']==0
                and not list(directory.glob('outcome-*.npz')),'Early success retained without intervention')
        y=load(directory/'outcomes.npz')['success'];scores,reps=early_source_arrays(y,futures,prefix['success'])
        if relative_scorer is not None:
            scores.update(scores_relative=np.zeros(18,dtype=np.float64),scores_absolute=np.zeros(18,dtype=np.float64))
        evidence={'source':source,'early_success':True,'allocated':True,'step':len(prefix['commands'])}
        return y,scores,reps,evidence
    require(lock['role']==role and lock['futures']==futures and lock['logical_slots']==list(range(18))
            and lock['fallback_policy']==config['invalid_construction_policy'],'Locked fullbank contract')
    bank=load(directory/'executable-bank.npz');commands,reps=bank['commands'],bank['representatives']
    rows=read(directory/'construction-receipts.json');verify_bank(commands,reps,rows)
    require(exact(commands[0],nominal) and np.array_equal(lock['representatives'],reps),'Original nominal and exact dedup lock')
    require(record['unique_executable_chunks']==len(set(reps))
            and record['construction_failures']==sum(r['nominal_fallback'] for r in rows),'Fallback/dedup accounting')
    mandatory={'prefix/pre_action_lock.json','prefix/complete.json','prefix/snapshot.pkl','prefix/prefix.npz',
               'prefix/bank.npz','prefix/nominal.npz','executable-bank.npz','scores.npz',
               'score-receipt.json','construction-receipts.json','native-batch-parity.json'}
    mandatory.update('construction/'+p.name for p in (directory/'construction').iterdir() if p.is_file())
    require(mandatory<=set(lock['pre_execution_hashes']),'Mandatory evidence must be locked before outcomes')
    require(all((directory/name).stat().st_mtime<=lock['created_unix'] for name in mandatory), 'Inputs written after choice lock')
    require(all(p.stat().st_mtime>=lock['created_unix'] for p in directory.glob('outcome-*.npz')), 'Outcomes precede choice lock')
    construction=verify_construction(directory,snapshot,nominal,commands,rows,config,bundle)
    scores=load(directory/'scores.npz');receipt=read(directory/'score-receipt.json')
    head_errors=heads.verify(scores,receipt,prefix,commands,directory/'prefix/prefix.npz',run_lock['source_hashes']['scripts/policy_refinement_scoring.py'])
    new_keys=()
    if config.get('schema') == 'dml-relative-refinement-v1':
        require(relative_scorer is not None, 'Independent new-model readout verifier required')
        head_errors.update(relative_scorer.verify(scores,receipt,reps))
        new_keys=('scores_relative','scores_absolute')
    require(lock['choices']==choices_from_scores(scores,include_relative=bool(new_keys)),'All earliest pre-action choices independently recomputed')
    for slot,rep in enumerate(reps):
        for key in ('scores_native','scores_foresight','scores_fierce','native_q_members','predicted_features')+new_keys:
            require(exact(scores[key][slot],scores[key][rep]),'Identical executable command must have identical deterministic score')
    parity=read(directory/'native-batch-parity.json')
    require(parity['passed'] and parity['lanes']==len(futures) and parity['errors']
            and all(v==0 for v in parity['errors'].values()),'Exact native batched parity')
    order=role.startswith('engineering_') or source in config.get('order_check_sources',[])
    require(record['exact_replay_and_order']==order,'Required replay/order declaration')
    if role.startswith('engineering_'):require(record['construction_failures']==0,'Engineering cannot use nominal fallbacks')
    y,queries=verify_outcomes(directory,source,futures,commands,reps,prefix['policy_inputs'][-1],order)
    return y,{k:scores[k] for k in ('scores_native','scores_foresight','scores_fierce')+new_keys},reps,{
        'source':source,'early_success':False,'allocated':True,'unique_commands':len(set(reps)),
        'fallback_slots':[r['slot'] for r in rows if r['nominal_fallback']], 'head_max_absolute_errors':head_errors,
        'choices':lock['choices'],'native_continuation_queries':queries,'exact_replay_order_required_and_passed':order,
        'construction':construction,'actual_motion':describe_physical_motion(directory,snapshot,config,bundle,reps)}


def verify_resource_gate(gate,config,engineering_banks):
    """Independent arithmetic, including worst-case horizon and actual quota."""
    m=gate['measurement'];factor=float(config['conservative_runtime_factor'])
    scale=max(1.,340*m['lanes']/max(1,m['outcome_executed_steps']))
    outcome=m['outcome_seconds']*scale;setup=m['prefix_seconds']+m['construction_scoring_seconds']
    order_sources=len(config['order_check_sources'])
    count=sum(len(config['sources'][role]) for role in ('dev','fresh'))
    seconds=factor*(count*(setup+18*outcome)+order_sources*19*outcome+engineering_banks*(setup+37*outcome))+config['verification_reserve_seconds']
    source_bytes=m['prefix_construction_bytes']+18*m['outcome_bytes']*scale
    size=int(factor*(count*source_bytes+order_sources*19*m['outcome_bytes']*scale+engineering_banks*(m['prefix_construction_bytes']+37*m['outcome_bytes']*scale)))
    inodes=count*64+order_sources*19+engineering_banks*84+128;q=gate['quota']
    usable_bytes=min(q['available_bytes'],config['storage_budget_bytes']-q['run_used_bytes'])-config['storage_reserve_bytes']
    usable_inodes=min(q['available_inodes'],config['storage_budget_inodes']-q['run_used_inodes'])-config['storage_reserve_inodes']
    expected={'projected_seconds_including_reserve':seconds,'projected_retained_bytes':size,'projected_inodes':inodes,
              'usable_quota_bytes':usable_bytes,'usable_quota_inodes':usable_inodes,'full_horizon_scaling':scale,
              'engineering_banks_in_projection':engineering_banks}
    require(all(gate[k]==v for k,v in expected.items()),'Independent entire-cohort runtime/storage arithmetic')
    require(gate['passed'] and seconds<=gate['remaining_seconds'] and size<=usable_bytes and inodes<=usable_inodes,
            'Entire frozen cohort must fit declared allocation and user quota')
    require('raw_lfs_quota' in q and gate['includes_prefix_construction_scoring_outcomes'],'Actual user-quota and complete pipeline evidence')
    return expected


def describe_physical_motion(directory,snapshot,config,bundle,reps):
    """Descriptive actual FK over the first six commands; never a filter."""
    robot=read(directory/'construction/robot.json')
    joints=[j for j in robot['joints'] if j['name'].startswith('robot0_')]
    indices=np.asarray([j['qposadr'] for j in joints],int)+1
    geometry,fk=model_functions(read(artifact_path(config,bundle,'geometry_receipt')))
    limits=np.stack([geometry['joint_lower'],geometry['joint_upper']],1)
    offsets=load(directory/'construction/planned-offsets.npz')['offsets']
    def actual(rep):
        trace=load(directory/f'outcome-{rep:02d}.npz')
        states=np.concatenate([snapshot['integration'][None],trace['lane0_integration'][:6]])
        q=states[:,indices];poses=np.asarray([fk(row) for row in q])
        return {'joints':q,'positions':poses[:,:3,3],'orientations':poses[:,:3,:3]}
    reference=actual(0);cache={0:reference};rows=[]
    for slot,rep in enumerate(reps):
        if int(rep) not in cache:cache[int(rep)]=actual(int(rep))
        candidate=cache[int(rep)];full=len(reference['joints'])==len(candidate['joints'])==7
        item={'slot':slot,'representative':int(rep),'paired_future':100,
              'nominal_executed_commands':len(reference['joints'])-1,
              'candidate_executed_commands':len(candidate['joints'])-1,'full_six_command_comparison':full,
              'requested_planned_offsets_m':offsets[slot].tolist(),
              'actual_positions_m':candidate['positions'].tolist(),
              'nominal_positions_m':reference['positions'].tolist(),
              'actual_joint_positions_rad':candidate['joints'].tolist(),
              'selection_or_filtering_applied':False}
        if full:item['descriptive_tracking']=independent_tracking_metrics(candidate,reference,offsets[slot],limits)
        else:item['descriptive_tracking']=None;item['reason']='First success truncated the native six-command comparison; retained in utility.'
        rows.append(item)
    return {'scope':'Descriptive actual native physics; no scientific source/slot removed and no acceptance gate applied.',
            'full_environment_task_contacts_included':True,'paired_future':100,'rows':rows}


def verify_allocation_budget(lock, config):
    prior = lock.get('prior_allocation_seconds', 0)
    duration = lock['allocation_deadline_unix'] - lock['allocation_start_unix']
    require(np.isfinite([prior, duration]).all() and prior >= 0 and duration > 0
            and prior + duration <= config['runtime_budget_seconds'], 'Original cumulative allocation budget')
    if 'prior_allocation_seconds' not in lock:
        require(duration == config['runtime_budget_seconds'], 'Original allocation budget')


def verify(run,bundle,report):
    run,bundle,report=Path(run).resolve(),Path(bundle).resolve(),Path(report).resolve()
    if report.exists():raise FileExistsError('Preserve prior audit report: '+str(report))
    config=read(run/'protocol.json');config_hash=validate_protocol(config);run_lock=read(run/'run-lock.json')
    allocations=protocol_allocations(config)
    relative=config.get('schema') == 'dml-relative-refinement-v1'
    before=files_under(run)
    require(run_lock['config_sha256']==config_hash and not run_lock['scientific_sources_started'],'Frozen run lock')
    verify_allocation_budget(run_lock, config)
    root=Path(__file__).resolve().parents[1]
    for name,digest in run_lock['source_hashes'].items():require(sha(root/name)==digest,'Frozen runner dependency: '+name)
    required_sources={'scripts/audit_policy_refinement_pilot.py','scripts/audit_policy_refinement.py',
        'scripts/audit_refinement_controller_model.py','scripts/audit_policy_refinement_engineering.py',
        'scripts/audit_mulligan_pilot.py','src/dml_pilot/paper_baselines/numpy_visual_heads.py',
        'scripts/policy_refinement_scoring.py','scripts/collect_policy_refinement.py','scripts/run_policy_refinement_pilot.py',
        'scripts/policy_refinement_platform.py'}
    if relative:
        required_sources.update({'scripts/audit_relative_refinement.py','scripts/relative_refinement_scorer.py'})
    require(required_sources<=set(run_lock['source_hashes']),'All independent audit implementations must be frozen')
    require(run_lock['staging_asset_hashes'],'Frozen staging inventory required')
    for name,digest in run_lock['staging_asset_hashes'].items():require(sha(bundle/name)==digest,'Frozen staging asset: '+name)
    require('pilot-inputs/platform-static.json' in run_lock['staging_asset_hashes'],'Platform static receipt must be frozen')
    load_platform_static(bundle)
    submission=read(bundle/'submission-manifest.json')
    require(sha(bundle/'submission-manifest.json')==run_lock['submission_manifest_sha256']
            and submission['dml_revision']==run_lock['dml_revision']
            and submission['frozen_model_bundle_manifest_sha256']==BUNDLE_SHA256,'Submitted source/model identities')
    heads=IndependentHeads(artifact_path(config,bundle,'frozen_bundle'))
    relative_scorer=None
    if relative:
        from audit_relative_refinement import IndependentRelativeScorer,cuda_references
        heads.numerical_references=cuda_references(run)
        relative_scorer=IndependentRelativeScorer(bundle,config,run_lock)
    require(config['mulligan_policy_sha256']==heads.hashes['inputs/divl/seed-1/policy.pt'],'Frozen native checkpoint')
    require(sha(artifact_path(config,bundle,'encoder_checkpoint'))==heads.encoder_sha256,'Frozen visual encoder checkpoint')
    eng=read(run/'engineering/verification.json');gate=read(run/'runtime-gate.json')
    require(eng['passed'] and eng['config_sha256']==config_hash and eng['scientific_sources_collected']==0
            and eng['native_batch_layouts']==[4,8] and eng['exact_full_horizon_replay_order'],'Full native engineering gate')
    for prefix,mapping in [('local',run_lock['local_gates']),('node',eng['node_controller_gate_hashes'])]:
        for kind in ('gate','audit'):
            key=prefix+'_'+kind+'_receipt';path=artifact_path(config,bundle,key);value=read(path)
            require(sha(path)==mapping[key],'Controller gate/audit identity')
            if kind=='audit':
                require(value['independent_record_consistency_verified'] and value['frozen_controller_screen_passed']
                        and value['nonzero_physical_passed']==value['nonzero_required']==32,'Independent physical controller gate')
                require(value['thresholds']==config['thresholds'],'Original physical thresholds unchanged')
            else:require(value['screen_passed'] and value['nonzero_passed']==value['nonzero_required']==32,'All physical constructions required')
    require(gate['config_sha256']==config_hash and gate['engineering_receipt_sha256']==sha(run/'engineering/verification.json'),'Runtime gate engineering identity')
    profiles=[profile for row in eng['sources'] for profile in read(run/row['relative_path']/'throughput.json')['profiles']]
    require(profiles and all(p['outcome_executed_steps']>0 for p in profiles),'Full engineering profile evidence')
    measured={'prefix_seconds':max(p['prefix_seconds'] for p in profiles),
        'construction_scoring_seconds':max(p['construction_scoring_seconds'] for p in profiles),
        'outcome_seconds':max(p['outcome_seconds']*2720/p['outcome_executed_steps'] for p in profiles),
        'outcome_executed_steps':2720,'lanes':8,
        'prefix_construction_bytes':max(p['prefix_construction_bytes'] for p in profiles),
        'outcome_bytes':max(p['outcome_bytes']*2720/p['outcome_executed_steps'] for p in profiles)}
    require(measured==gate['measurement'],'Final conservative profile independently reconstructed')
    resources=verify_resource_gate(gate,config,0)
    verify_resource_gate(read(run/'engineering/initial-runtime-gate.json'),config,4)
    engineering=[]
    expected={(s,'engineering_'+r) for s in allocations['engineering'] for r in ('fresh','dev')}
    require({(r['source'],r['role']) for r in eng['sources']}==expected and len(eng['sources'])==4,'All engineering sources/layouts')
    for row in eng['sources']:
        directory=run/row['relative_path'];actual=read(directory/'complete.json')
        require({k:v for k,v in row.items() if k!='relative_path'}==actual,'Engineering source receipt identity')
        *_,ev=verify_source(directory,row['source'],row['role'],config,run_lock,bundle,heads,relative_scorer);engineering.append(ev)
    devlock=read(run/'development-lock.json')
    require(devlock['config_sha256']==config_hash and devlock['sources']==allocations['dev']
            and devlock['settings_changed'] is False and devlock['added_methods'] is False
            and devlock['constant_selector_fitted'] is False,'Development cannot retune or add selectors')
    results={};evidence={}
    for role in ('dev','fresh'):
        actual_ids=sorted(int(p.name) for p in (run/role).iterdir()) if (run/role).exists() else []
        require(actual_ids==allocations[role],'All allocated '+role+' sources, without replacements')
        if not allocations[role]:
            results[role]={'allocated_sources':0,'cohort_role':role,'evaluation_not_applicable':True,'pooled_with_other_cohort':False}
            evidence[role]=[]
            continue
        ys=[];ss=[];rs=[];es=[];evs=[]
        for source in allocations[role]:
            directory=run/role/str(source)
            if role=='dev':require(sha(directory/'complete.json')==devlock['completed_source_sha256'][str(source)],'Development results freeze')
            else:require(read(directory/'prefix/pre_action_lock.json')['created_unix']>=devlock['created_unix'],'Fresh cohort precedes development lock')
            require((directory/'prefix/pre_action_lock.json').stat().st_mtime>=(run/'runtime-gate.json').stat().st_mtime,
                    'Science began before measured resource gate')
            y,s,r,ev=verify_source(directory,source,role,config,run_lock,bundle,heads,relative_scorer)
            ys.append(y);ss.append(s);rs.append(r);es.append(ev['early_success']);evs.append(ev)
        scores={k:np.stack([s[k] for s in ss]) for k in ss[0]}
        results[role]=summarize_cohort(allocations[role],ys,scores,es,rs,role,config=config);evidence[role]=evs
    complete=read(run/'collection-complete.json')
    require(complete['collection_complete'] and complete['all_allocated_ids']==allocations
            and complete['config_sha256']==config_hash and complete['independent_audit_required'],'Whole collection completion receipt')
    require(files_under(run)==before,'Raw run changed during audit')
    result={'schema':'dml-policy-refinement-independent-audit-v1','passed':True,'scientific_verification_complete':True,
            'verified_at_utc':datetime.now(timezone.utc).isoformat(),'run':str(run),'config_sha256':config_hash,
            'allocated_sources':allocations,'paired_futures':FUTURES,'statistics':results,'source_evidence':evidence,
            'engineering_evidence':engineering,'resource_gate':resources,'raw_inventory':before,
            'frozen_model_hashes':heads.hashes,'head_atol':HEAD_ATOL,'head_rtol':HEAD_RTOL,
            'verifier_sha256':sha(__file__),'verifier_source':Path(__file__).read_text(),
            'runtime':{'python':sys.version,'numpy':np.__version__},
            'limitations':[f'A {len(allocations["fresh"])}-source fresh evaluation; paired futures are nested, not independent sources.',
                'Opposite-half empirical selection is finite-label cross-evaluation, not a true oracle.',
                'Same-bank hindsight is descriptive and optimistic; no post-hoc deployable selector is fitted.',
                'Independent NumPy checks cover native/visual readout heads; encoder and visual predictor are frozen/hash-bound, not independently reimplemented.',
                'Model-only trajectories are construction evidence; scientific outcomes come only from native full-environment traces.',
                'File locks and timestamps support recorded causal ordering, not tamper-proof attestation.',
                'Foresight is a reconstruction and FIERCE is an adaptation; native discounted critic scores are not calibrated failure probabilities.']}
    if relative:
        result['relative_model_manifest_sha256']=relative_scorer.manifest_sha256
        result['relative_training_audit']=relative_scorer.training_audit
        result['relative_model_atol']=result['relative_model_rtol']=1e-10
        result['visual_transformer_reference']='torch_2_11_cuda_tanh_ffn; standalone FIERCE adapter remains erf'
    report.parent.mkdir(parents=True,exist_ok=True)
    with report.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--bundle',type=Path,required=True)
    p.add_argument('--report',type=Path,required=True);args=p.parse_args()
    result=verify(args.run,args.bundle,args.report)
    print(json.dumps({k:result[k] for k in ('passed','scientific_verification_complete','allocated_sources')}))


if __name__=='__main__':main()
