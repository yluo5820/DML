"""Independently recompute recorded response/GTDynamics engineering screens.

This verifier reads recorded arrays and archived source; it does not run a
simulator, a learned policy, or an optimizer. Use the original pinned reference
Python environment for exact GTDynamics request serialization. A failed physical
gate remains a failed gate; successful consistency checks do not approve a job.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse,hashlib,json,pickle,sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'runs/policy-refinement-2026-12-01-engineering'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_text())
def same(a,b):return a.dtype.str==b.dtype.str and a.shape==b.shape and a.tobytes()==b.tobytes()
def load(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def inventory(p):return {str(f.relative_to(ROOT)):{'sha256':sha(f),'bytes':f.stat().st_size} for f in sorted(p.rglob('*')) if f.is_file()}
def rotation(axis,angle):
    x,y,z=axis; K=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    return np.eye(3)+np.sin(angle)*K+(1-np.cos(angle))*(K@K)
def transform(pos,quat):
    w,x,y,z=np.asarray(quat)/np.linalg.norm(quat)
    R=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
        [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
        [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
    T=np.eye(4);T[:3,:3]=R;T[:3,3]=pos;return T
def model_functions(m):
    bodies={b['id']:b for b in m['bodies']}; js={j['name']:j for j in m['joints']}
    joints=[js[n] for n in m['robot_joint_names']]
    chain=[bodies[joints[0]['bodyid']]['parent']]+[j['bodyid'] for j in joints]
    base=np.eye(4);base[:3,:3]=m['controller']['origin_ori'];base[:3,3]=m['controller']['origin_pos'];inv=np.linalg.inv(base)
    site=next(s for s in m['sites'] if s['name']=='gripper0_right_grip_site')
    def poses(q):
        cache={0:np.eye(4)}
        def body(i):
            if i not in cache:
                b=bodies[i];T=transform(b['pos'],b['quat_wxyz'])
                for index,j in enumerate(joints):
                    if j['bodyid']==i:
                        joint=np.eye(4);joint[:3,:3]=rotation(np.asarray(j['axis']),q[index]-j['qpos0']);joint[:3,3]=np.asarray(j['pos'])-joint[:3,:3]@j['pos'];T=T@joint
                cache[i]=body(b['parent'])@T
            return cache[i]
        return body,inv@body(site['bodyid'])@transform(site['pos'],site['quat_wxyz'])
    zero=np.array([j['qpos0'] for j in joints]);world,_=poses(zero)
    jointframes=[]
    for j in joints:
        T=np.eye(4);T[:3,3]=j['pos'];jointframes.append(inv@world(j['bodyid'])@T)
    geometry={'link_poses_zero':np.array([inv@world(i) for i in chain]),'joint_poses_zero':np.array(jointframes),
        'joint_axes':np.array([j['axis'] for j in joints]),
        'tool_in_last_link':np.linalg.inv(world(chain[-1]))@world(site['bodyid'])@transform(site['pos'],site['quat_wxyz']),
        'qpos_reference':zero,'joint_lower':np.array([j['range'][0] for j in joints]),'joint_upper':np.array([j['range'][1] for j in joints])}
    return geometry,lambda q:poses(q)[1]
def metrics(measured,nominal,requested,limits):
    actual=measured['positions']-nominal['positions'];a=actual[1:];r=requested[1:];e=a-r
    rms=lambda x:float(np.sqrt(np.mean(np.linalg.norm(x,axis=1)**2)))
    energy=float(np.vdot(r,r));gain=float(np.vdot(r,a)/energy) if energy else None
    orthogonal=a-gain*r if gain is not None else a
    active=r!=0;correct=int(np.sum((np.sign(a)==np.sign(r))&active));denom=int(active.sum());req=rms(r);err=rms(e)
    rel=measured['orientations']@nominal['orientations'].transpose(0,2,1)
    angles=np.arccos(np.clip((np.trace(rel,axis1=1,axis2=2)-1)/2,-1,1))
    violation=max(0.,float(np.max(limits[:,0]-measured['joints'])),float(np.max(measured['joints']-limits[:,1])))
    return {'command_knots':6,'requested_rms_m':req,'achieved_rms_m':rms(a),'error_rms_m':err,'relative_error_rms':err/req if req else None,
        'gain':gain,'orthogonal_error_rms_m':rms(orthogonal),'sign_agreements':correct,'sign_denominator':denom,
        'sign_agreement':correct/denom if denom else None,'requested_peak_m':float(np.linalg.norm(r,axis=1).max()),
        'achieved_peak_m':float(np.linalg.norm(a,axis=1).max()),'requested_endpoint_m':requested[-1].tolist(),'achieved_endpoint_m':actual[-1].tolist(),
        'endpoint_error_m':float(np.linalg.norm(e[-1])),'endpoint_residual_m':float(np.linalg.norm(actual[-1])),
        'initial_pair_discrepancy_m':float(np.linalg.norm(actual[0])),'orientation_change_max_rad':float(angles.max()),'joint_limit_violation_max_rad':violation}
def close(value,expected,tol=5e-12):
    a,b=np.asarray(value),np.asarray(expected);assert a.shape==b.shape
    error=float(np.max(np.abs(a-b)));assert error<=tol,(error,tol);return error
def requested_template(slot):
    d=np.zeros((7,3))
    if slot>=2:
        local=(slot-2)%8;s=np.arange(7)/6
        v=s*s*(3-2*s) if slot<10 else 16*s*s*(1-s)**2
        v/=np.sqrt(np.mean(v[1:]**2));d[:,local%4//2]=(-1 if local%2==0 else 1)*[.0025,.005][local//4]*v
    return d
def planner_check(plans,geometry,fk,q0,nominal,cfg,binaryhash):
    assert np.array_equal(np.asarray(plans['nominal_commands'],dtype=nominal.dtype),nominal)
    assert not plans['causal_contract']['future_observations_or_outcomes_used']
    assert plans['causal_contract']['candidate_count_including_original_nominal']==18
    assert plans['causal_contract']['objective']==cfg['planner_weights'] and not plans['causal_contract']['silent_fallback']
    desired=np.asarray(plans['desired_nominal_poses']);first=fk(q0)
    close(desired[0],first)
    close(desired[1:,:3,3]-desired[0,:3,3],np.cumsum(nominal[:,:3].astype(float)*.05,axis=0))
    for i,c in enumerate(nominal):
        v=.5*c[3:6].astype(float);angle=np.linalg.norm(v);R=np.eye(3) if angle==0 else rotation(v/angle,angle)
        close(desired[i+1,:3,:3],R@desired[i,:3,:3])
    def receipt_check(q,poses,target,reference,receipt):
        q,poses=np.asarray(q),np.asarray(poses);assert q.shape==(7,7) and poses.shape==(7,4,4)
        assert np.isfinite(q).all() and np.isfinite(poses).all()
        assert same(q[0],q0) and same(q[0],reference[0]) and receipt['q0_exact']
        independent=np.array([fk(v) for v in q]);fkerr=close(independent,poses)
        pos=np.linalg.norm(poses[:,:3,3]-target[:,:3,3],axis=1)
        rel=target[:,:3,:3].swapaxes(-1,-2)@poses[:,:3,:3]
        ori=np.arccos(np.clip((np.trace(rel,axis1=1,axis2=2)-1)/2,-1,1))
        viol=float(np.maximum(np.maximum(geometry['joint_lower']-q,q-geometry['joint_upper']),0).max())
        close(pos,receipt['position_error_m']);close(ori,receipt['orientation_error_rad']);close(viol,receipt['max_joint_limit_violation_rad'])
        assert receipt['weights']==cfg['planner_weights'] and receipt['binary_sha256']==binaryhash
        cap=receipt['iterations']>=cfg['planner_weights']['max_iterations'];assert cap==receipt['iteration_cap_reached']
        blocks=['DML_GTD_REFINEMENT_V1']
        for arr in [*geometry.values(),reference,target,list(cfg['planner_weights'].values())]:blocks.append(' '.join(format(float(v),'.17g') for v in np.asarray(arr).flat))
        blocks.append('solve');request=hashlib.sha256(('\n'.join(blocks)+'\n').encode()).hexdigest()
        assert request==receipt['request_sha256'],('request hash',request,receipt['request_sha256'])
        return {'planner_iteration_budget':not cap,'planner_joint_limits':viol<=cfg['thresholds']['joint_limit_tolerance_rad'],
            'planner_position':float(pos.max())<=cfg['planner_position_error_max_m'],'planner_orientation':float(ori.max())<=cfg['thresholds']['orientation_change_from_nominal_max_rad'],
            'planner_start_exact':True}, {'fk_matrix_max_abs_error':fkerr,'max_position_error_m':float(pos.max()),'max_orientation_error_rad':float(ori.max()),
            'joint_limit_violation_rad':viol,'iterations':receipt['iterations'],'request_sha256_reconstructed':request,'q0_bytes_exact':True}
    qref=np.asarray(plans['reconstructed_nominal_q_path']);refposes=np.asarray(plans['reconstructed_nominal_tool_poses'])
    _,reconstruction=receipt_check(qref,refposes,desired,np.tile(q0,(7,1)),plans['nominal_reconstruction_receipt'])
    rows=[]
    for slot,proposal in enumerate(plans['proposals'],1):
        assert proposal['spec']['slot']==slot
        requested=np.asarray(proposal['requested_offsets']);assert same(requested,requested_template(slot))
        target=np.tile(np.eye(4),(7,1,1));target[:,:3,3]=proposal['target_positions'];target[:,:3,:3]=proposal['target_rotations']
        assert same(target[:,:3,3],refposes[:,:3,3]+requested);assert same(target[:,:3,:3],refposes[:,:3,:3])
        assert same(np.asarray(proposal['optimized_offsets']),np.asarray(proposal['tool_poses'])[:,:3,3]-refposes[:,:3,3])
        assert not np.any(np.asarray(proposal['optimized_offsets'])[0])
        checks,evidence=receipt_check(proposal['q_path'],proposal['tool_poses'],target,qref,proposal['receipt'])
        rows.append({'slot':slot,'checks':checks,**evidence})
    assert len(rows)==17
    return rows,reconstruction

def verify(run, out):
    run=run.resolve();out=out.resolve();name=run.name;archive=run/'source'
    if out.exists():
        raise FileExistsError(f'Preserve previous verification report: {out}')
    before=inventory(run);previous={n:inventory(BASE/n) for n in ['direct-screen-01','direct-screen-02']}
    lock=read(run/'lock.json');cfg=lock['config'];t=cfg['thresholds'];overall=read(run/'verification.json');parent=ROOT/cfg['parent_run']
    gt=cfg.get('planner')=='gtdynamics';assert cfg['sources']==[66990,66991] and len(lock['specs'])==18
    assert not lock['scientific_submission_authorized_by_this_screen']
    assert cfg['bridge']=='critical_response_inverse' and cfg['response_model']['fitted']==False
    assert cfg['response_model']['stiffness']==150. and cfg['response_model']['damping_ratio']==1. and cfg['control_period_seconds']==.05
    configpath=next(archive.glob('policy_refinement_engineering*.json'))
    expected={'check_policy_refinement_controller.py':lock['script_sha256'],'policy_refinement.py':lock['core_sha256'],configpath.name:lock['config_sha256'],'protocol.json':lock['parent_protocol_sha256']}
    expected.update({Path(p).name:h for p,h in lock['runtime_hashes'].items()})
    for n,h in expected.items():assert sha(archive/n)==h,(n,'source identity')
    assert read(configpath)==cfg and sha(parent/'protocol.json')==lock['parent_protocol_sha256']
    modelpath=archive/'panda-model.json' if gt else BASE/'panda-model.json'
    model=read(modelpath);geometry,fk=model_functions(model)
    plannerhashes={}
    if gt:
        plock=read(run/'planner-lock.json');assert plock['weights']==cfg['planner_weights']
        for p,h in plock['hashes'].items():assert sha(archive/Path(p).name)==h
        plannerhashes=plock['hashes'];assert overall['gtdynamics_enabled']
    records=[];allrows=[];maxerr=0.;maxfk=0.;allplanner=[]
    for sid in cfg['sources']:
        sd=run/str(sid);inp=parent/'inputs'/str(sid)
        for n,h in lock['input_hashes'][str(sid)].items():assert sha(inp/n)==h
        snap=pickle.loads((inp/'snapshot.pkl').read_bytes());native=load(inp/'bank.npz');choice=read(inp/'choice.json')
        assert snap['source']==sid and snap['env']['timestep']==60 and choice['eligible'] and not choice['early_success']
        selected=int(np.argmax(native['q_members'][0].min(axis=1)));nominal=native['commands'][0,selected]
        assert selected==choice['choices']['mulligan_min_q32']==int(native['choices'][0])==int(np.argmax(native['scores'][0]))
        cl=read(sd/'choice-lock.json');bank=load(sd/'locked-bank.npz');stored=read(sd/'verification.json');controller=read(sd/'controller.json')
        assert sha(sd/'locked-bank.npz')==cl['bank_sha256'] and cl['nominal_native_index']==selected
        assert same(bank['commands'][0],nominal)
        ctr=snap['robots'][0]['parts']['right'];assert ctr['input_type']=='delta' and ctr['input_ref_frame']=='base' and ctr['_goal_update_mode']=='achieved'
        for k in ['kp','kd','input_min','input_max','output_min','output_max']:assert np.array_equal(controller[k],ctr[k])
        assert np.array_equal(ctr['kp'][:3],[150.]*3);close(ctr['kd'][:3],2*np.sqrt(ctr['kp'][:3]),1e-12)
        limits=np.asarray(controller['joint_limits']);assert np.array_equal(limits,np.stack([geometry['joint_lower'],geometry['joint_upper']],1))
        first=load(sd/'forward-00.npz');repeat=load(sd/'nominal-repeat.npz');assert all(same(first[k],repeat[k]) for k in first)
        q0=first['joints'][0];assert same(q0,snap['integration'][1+np.asarray(model['qpos_indexes'])])
        planrows=[];reconstruction=None
        if gt:
            plans=read(sd/'planner.json');planrows,reconstruction=planner_check(plans,geometry,fk,q0,nominal,cfg,sha(archive/'gtdynamics_refinement'))
            allplanner+=planrows
        for slot,spec in enumerate(lock['specs']):
            template=requested_template(slot);assert spec['slot']==slot
            assert same(template,bank['template_offsets' if 'template_offsets' in bank else 'requested_offsets'][slot])
            d=bank['requested_offsets'][slot]
            expected_offset=np.asarray(plans['proposals'][slot-1]['optimized_offsets']) if gt and slot else template
            assert same(d,expected_offset)
            kp=np.full(3,150.);dt=.05;w=np.sqrt(kp);decay=np.exp(-w*dt)
            A=-np.expm1(-w*dt)-w*dt*decay;B=dt*decay;C=kp*dt*decay;D=(1-w*dt)*decay
            close(A,1-(1+w*dt)*decay,1e-15)
            vel=np.zeros((7,3));goals=np.empty((6,3))
            for k in range(6):goals[k]=(d[k+1]-d[k]-B*vel[k])/A;vel[k+1]=C*goals[k]+D*vel[k]
            cmd=nominal.copy();u=nominal.astype(float)
            if np.any(d!=0):u[:,:3]+=goals/.05;cmd[:,:3]=u[:,:3].astype(nominal.dtype)
            assert same(cmd,bank['commands'][slot]) and same(cmd[:,3:],nominal[:,3:])
            rm=cl['conversion'][slot]['response_model'];assert not rm['fitted_from_tracking'] and rm['stiffness']==[150.]*3 and rm['control_period_seconds']==.05 and rm['damping_ratio']==1.
            assert same(goals,np.asarray(rm['extra_goal_displacement_m'])) and same(vel,np.asarray(rm['model_predicted_residual_velocity_m_s']))
            for key,v in zip('ABCD',[A,B,C,D]):assert same(v,np.asarray(rm['coefficients'][key]))
            bounds=bool(((cmd>=-1)&(cmd<=1)).all() and ((u>=-1)&(u<=1)).all());assert bounds==cl['conversion'][slot]['passed'] and not cl['conversion'][slot]['clipped']
            assert bounds,'This completed attempt is expected to have all finite in-bounds commands'
            f=load(sd/f'forward-{slot:02d}.npz');r=load(sd/f'reverse-{slot:02d}.npz')
            assert f.keys()==r.keys()==first.keys() and all(same(f[k],r[k]) for k in f)
            assert same(f['commands'],cmd) and same(f['integration'][0],snap['integration'])
            assert f['positions'].shape==(7,3) and f['joints'].shape==(7,7) and f['orientations'].shape==(7,3,3)
            for data in [f,r]:
                assert all(np.isfinite(v).all() for v in data.values())
                assert same(data['joints'],data['integration'][:,1+np.asarray(model['qpos_indexes'])])
            poses=np.array([fk(q) for q in f['joints']]);maxfk=max(maxfk,close(poses[:,:3,3],f['positions']),close(poses[:,:3,:3],f['orientations']))
            m=metrics(f,first,d,limits);old=stored['rows'][slot]
            for k,v in m.items():
                if v is None:assert old['metrics'][k] is None
                else:maxerr=max(maxerr,close(v,old['metrics'][k]))
            checks={'command_bounds':bounds,'rotation_gripper_bytes':True,'six_commands_executed':int(f['terminal_step'])==66,
                'joint_limits':m['joint_limit_violation_max_rad']<=t['joint_limit_tolerance_rad'],'orientation_preserved':m['orientation_change_max_rad']<=t['orientation_change_from_nominal_max_rad']}
            if slot>=2:
                allowance=t['position_numerical_allowance_m'];req=m['requested_rms_m']
                checks.update(tracking_rms=m['error_rms_m']<=t['relative_tracking_rms_error_max']*req+allowance,
                    projection_gain=t['projection_gain_min']<=m['gain']<=t['projection_gain_max'],
                    off_axis=m['orthogonal_error_rms_m']<=t['off_axis_rms_fraction_max']*req+allowance)
                if spec['family']=='endpoint':checks['endpoint_tracking']=m['endpoint_error_m']<=t['endpoint_relative_error_max']*np.linalg.norm(d[-1])+allowance
                else:checks['bend_returns']=m['endpoint_residual_m']<=t['bend_final_offset_fraction_of_peak_max']*m['requested_peak_m']+allowance
            if gt and slot:checks.update(planrows[slot-1]['checks'])
            checks={k:bool(v) for k,v in checks.items()};assert checks==old['checks'] and all(checks.values())==old['passed']
            row={'source':sid,'slot':slot,'name':spec['name'],'family':spec['family'],'checks':checks,'metrics':m,'passed':all(checks.values())};allrows.append(row)
        minmtime=min((sd/f'forward-{slot:02d}.npz').stat().st_mtime for slot in range(18));assert cl['created_unix']<minmtime
        if gt:assert (sd/'planner.json').stat().st_mtime<cl['created_unix']
        assert stored==next(s for s in overall['sources'] if s['source']==sid)
        assert stored['nominal_replay_exact'] and stored['reverse_order_exact']
        records.append({'source':sid,'nominal_native_index':selected,'exact_nominal_replay_all_array_bytes':True,
            'exact_reverse_order_all_18_slots_all_array_bytes':True,'command_bridge_bytes_reconstructed':True,'pre_action_lock_time_before_all_recorded_continuations':True,
            'source_snapshot_and_parent_inputs_hashes_verified':True,'rows':[r for r in allrows if r['source']==sid],
            'planner':planrows if gt else None,'nominal_reconstruction':reconstruction})
    passed=all(r['passed'] for r in allrows);assert passed==overall['screen_passed'] and not passed
    assert inventory(run)==before and all(inventory(BASE/n)==v for n,v in previous.items())
    summary={}
    for family in ['endpoint','bend']:
        rows=[r for r in allrows if r['family']==family];summary[family]={'passed_source_slots':sum(r['passed'] for r in rows),'source_slots':len(rows),
            'projection_gain_min_max':[min(r['metrics']['gain'] for r in rows),max(r['metrics']['gain'] for r in rows)],
            'relative_error_rms_min_max':[min(r['metrics']['relative_error_rms'] for r in rows),max(r['metrics']['relative_error_rms'] for r in rows)],
            'failed_gate_counts':{k:sum(not r['checks'][k] for r in rows) for k in rows[0]['checks']}}
    result={'schema':'dml-policy-refinement-engineering-independent-v2','run':name,'verified_at_utc':datetime.now(timezone.utc).isoformat(),
        'independent_record_consistency_verified':True,'frozen_controller_screen_passed':passed,'scientific_submission_authorized':False,'scientific_verification_complete':False,
        'gtdynamics_planning_executed':gt,'scope':'Read-only independent equations, recorded trajectory checks and serial-chain FK; no simulation, task outcomes, new optimization, or frozen-gate changes.',
        'archive_hashes_verified':expected,'planner_archive_hashes_verified':plannerhashes,'thresholds':t,
        'response_parameters_verified_from_locked_config_and_original_snapshot':{'stiffness':150.,'critical_damping':True,'control_period_seconds':.05,'initial_residual_velocity':0.,'fitted_from_tracking':False},
        'exact_checks':'dtype, shape, and C-order bytes; no tolerance for commands, source start, nominal replay, reverse order or locked-bank comparison',
        'independent_metric_comparison_atol':5e-12,'independent_metric_max_abs_error':maxerr,'independent_recorded_FK_matrix_atol':5e-12,'independent_recorded_FK_matrix_max_abs_error':maxfk,
        'planner_summary':{'proposal_count':len(allplanner),'all_proposal_gates_passed':all(all(p['checks'].values()) for p in allplanner),
            'max_fk_matrix_error':max((p['fk_matrix_max_abs_error'] for p in allplanner),default=None),
            'max_position_error_m':max((p['max_position_error_m'] for p in allplanner),default=None),
            'max_orientation_error_rad':max((p['max_orientation_error_rad'] for p in allplanner),default=None),
            'request_hashes_reconstructed':gt} if gt else None,
        'sources':records,'family_summary':summary,'raw_records_and_prior_failed_attempts_unchanged':True,'input_file_inventory':before,
        'model_export_sha256':sha(modelpath),'verifier_source_sha256':sha(__file__),
        'independent_verifier_source':Path(__file__).read_text(),
        'independent_verifier_runtime':{'executable':sys.executable,'python_version':sys.version,'numpy_version':np.__version__},
        'limitations':['Engineering states only. No detector selection or terminal task-success comparison was performed.',
            'The run purpose/warning text contains legacy direct-template wording. Locked config and gtdynamics_enabled identify whether actual GTDynamics was used.',
            'Recorded replay/order arrays are verified exactly; the verifier does not rerun physical simulation.',
            'GTDynamics request hashes, inputs, output FK, limits and residuals can be independently checked; optimizer iterations/Jacobian and revision receipt fields are archived solver reports, not an independent new optimizer run.',
            'Filesystem ordering supports pre-action locking but is not tamper-proof attestation.',
            'Response-only screen uses the separate contemporaneous robot export for independent FK; GTDynamics screen archives and hashes that geometry explicitly.',
            'The nominal reconstruction is a quasistatic causal reference, not a measured or predicted future execution. Passing a kinematic plan is distinct from passing the controller screen.']}
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({'output':str(out),'screen_passed':passed,'record_consistency_verified':True,'family_summary':summary,'max_metric_difference':maxerr,'max_fk_matrix_difference':maxfk,'planner_summary':result['planner_summary']},indent=2))
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True,help='New output JSON path; existing reports are preserved.')
    args=parser.parse_args()
    verify(args.run,args.report)

if __name__=='__main__':
    main()
