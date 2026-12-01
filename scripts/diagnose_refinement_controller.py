"""Read-only instrumentation of existing excluded-source refinement chunks.

No candidate generation, controller modification, fitting, task outcomes, or
post-chunk continuation. Wrappers call the original control method exactly
once and only copy its state after return. Archived integration states must
remain byte-identical before any mechanical interpretation is accepted.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from pathlib import Path
import pickle
import shutil
import time

import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, obj):
    def cast(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(type(value).__name__)
    Path(path).write_text(json.dumps(obj, indent=2, default=cast, allow_nan=False) + '\n')


def exact(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def causal_robot_metadata(env, source):
    """Export static robot/current state only; exclude objects and contacts."""
    import mujoco
    model, data = env.raw.sim.model._model, env.raw.sim.data._data
    robot = env.raw.robots[0]
    ctrl = robot.part_controllers['right']
    name = lambda kind, i: mujoco.mj_id2name(model, kind, int(i))
    body_ids = [i for i in range(model.nbody)
                if (name(mujoco.mjtObj.mjOBJ_BODY, i) or '').startswith(('robot0_', 'gripper0_'))]
    joint_ids = [i for i in range(model.njnt) if int(model.jnt_bodyid[i]) in body_ids]
    actuator_ids = [i for i in range(model.nu) if int(model.actuator_trnid[i, 0]) in joint_ids]
    body_fields = ['parentid', 'pos', 'quat', 'mass', 'inertia', 'ipos', 'iquat', 'gravcomp']
    joint_fields = ['bodyid', 'type', 'pos', 'axis', 'range', 'limited', 'qposadr', 'dofadr', 'stiffness', 'margin', 'solref', 'solimp']
    dof_fields = ['damping', 'armature', 'frictionloss', 'solref', 'solimp']
    actuator_fields = ['trntype', 'trnid', 'dyntype', 'gaintype', 'biastype', 'gear', 'dynprm', 'gainprm', 'biasprm', 'ctrlrange', 'forcerange', 'ctrllimited', 'forcelimited', 'actlimited', 'actrange', 'lengthrange']
    bodies = [dict(id=i, name=name(mujoco.mjtObj.mjOBJ_BODY, i),
                   **{field: np.asarray(getattr(model, 'body_' + field)[i]).copy() for field in body_fields}) for i in body_ids]
    joints = []
    for i in joint_ids:
        assert int(model.jnt_type[i]) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
        dof = int(model.jnt_dofadr[i]); qp = int(model.jnt_qposadr[i])
        joints.append(dict(id=i, name=name(mujoco.mjtObj.mjOBJ_JOINT, i),
            **{field: np.asarray(getattr(model, 'jnt_' + field)[i]).copy() for field in joint_fields},
            dof={field: np.asarray(getattr(model, 'dof_' + field)[dof]).copy() for field in dof_fields},
            q=float(data.qpos[qp]), qvel=float(data.qvel[dof]), qpos_reference=float(model.qpos0[qp]),
            qpos_spring=float(model.qpos_spring[qp])))
    actuators = [dict(id=i, name=name(mujoco.mjtObj.mjOBJ_ACTUATOR, i),
                     **{field: np.asarray(getattr(model, 'actuator_' + field)[i]).copy() for field in actuator_fields}) for i in actuator_ids]
    option_fields = ['timestep', 'gravity', 'density', 'viscosity', 'wind', 'integrator', 'solver', 'iterations', 'ls_iterations', 'tolerance', 'ls_tolerance',
                     'noslip_iterations', 'noslip_tolerance', 'disableflags', 'enableflags', 'cone', 'jacobian', 'impratio']
    sites = []
    for i in range(model.nsite):
        if int(model.site_bodyid[i]) in body_ids:
            sites.append({'id': i, 'name': name(mujoco.mjtObj.mjOBJ_SITE, i), 'bodyid': int(model.site_bodyid[i]),
                          'pos': model.site_pos[i].copy(), 'quat': model.site_quat[i].copy()})
    return {'schema': 'dml-current-robot-dynamics-v1', 'source': source,
            'scope': 'Static robot tree + current robot state/controller only. No objects, contacts, outcomes or future trajectories.',
            'bodies': bodies, 'joints': joints, 'actuators': actuators, 'sites': sites,
            'simulator_options': {field: np.asarray(getattr(model.opt, field)).copy() for field in option_fields},
            'controller': {field: np.asarray(getattr(ctrl, field)).copy() for field in
                ['kp', 'kd', 'initial_joint', 'origin_pos', 'origin_ori', 'input_min', 'input_max', 'output_min', 'output_max', 'qpos_index', 'qvel_index']},
            'controller_contract': {'input_type': ctrl.input_type, 'input_ref_frame': ctrl.input_ref_frame,
                'goal_update_mode': ctrl._goal_update_mode, 'uncoupling': ctrl.uncoupling,
                'control_frequency_hz': robot.control_freq, 'nullspace_joint_kp': 10.0,
                'interpolator_pos_is_none': ctrl.interpolator_pos is None, 'interpolator_ori_is_none': ctrl.interpolator_ori is None},
            'gripper_current_action': {key: np.asarray(grip.current_action).copy() for key, grip in robot.gripper.items()}}


def static_workspace_metadata(env):
    """Compiled collision geometry only; no live simulator state or contacts."""
    import mujoco
    model = env.raw.sim.model._model
    name = lambda kind, i: mujoco.mj_id2name(model, kind, int(i))
    def matrix(quat):
        out = np.empty(9); mujoco.mju_quat2Mat(out, quat); return out.reshape(3, 3)

    def static_body_pose(body):
        if body == 0:
            return np.zeros(3), np.eye(3)
        assert int(model.body_jntnum[body]) == 0, 'Workspace body must be static'
        p, r = static_body_pose(int(model.body_parentid[body]))
        return p + r @ model.body_pos[body], r @ matrix(model.body_quat[body])

    geometry, meshes = [], {}
    fields = ['bodyid', 'type', 'size', 'pos', 'quat', 'friction', 'solref', 'solimp',
              'contype', 'conaffinity', 'condim', 'priority', 'solmix', 'margin', 'gap', 'dataid']
    for i in range(model.ngeom):
        geom_name = name(mujoco.mjtObj.mjOBJ_GEOM, i) or ''
        robot_geom = geom_name.startswith(('robot0_', 'gripper0_'))
        table_geom = geom_name == 'table_collision'
        if not (robot_geom or table_geom) or not (int(model.geom_contype[i]) or int(model.geom_conaffinity[i])):
            continue
        entry = {'id': i, 'name': geom_name, 'is_static_workspace': table_geom,
                 **{field: np.asarray(getattr(model, 'geom_' + field)[i]).copy() for field in fields}}
        if table_geom:
            p, r = static_body_pose(int(model.geom_bodyid[i]))
            entry['world_pos'] = p + r @ model.geom_pos[i]
            entry['world_rotation'] = r @ matrix(model.geom_quat[i])
        if int(model.geom_type[i]) == int(mujoco.mjtGeom.mjGEOM_MESH):
            mesh = int(model.geom_dataid[i])
            va, vn = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
            fa, fn = int(model.mesh_faceadr[mesh]), int(model.mesh_facenum[mesh])
            meshes[str(mesh)] = {'name': name(mujoco.mjtObj.mjOBJ_MESH, mesh),
                'compiled_vertices': model.mesh_vert[va:va+vn].copy(),
                'faces': model.mesh_face[fa:fa+fn].copy()}
        geometry.append(entry)
    assert any(g['is_static_workspace'] for g in geometry)
    return {'schema': 'dml-static-workspace-collision-v1',
            'scope': 'Static compiled table and robot collision geometry only. No object geometry/state, actual contacts, contact forces or trajectories.',
            'geometries': geometry, 'meshes': meshes,
            'contact_override_options': {key: np.asarray(getattr(model.opt, key)).copy()
                for key in ['o_solref', 'o_solimp', 'o_friction', 'o_margin', 'disableflags', 'enableflags']},
            'model_exclude_body_id_pairs': [[int(x) >> 16, int(x) & 65535] for x in model.exclude_signature]}


def current_controller_parity_metadata(env):
    """Current robot parity signals, recomputed on independent MjData."""
    import mujoco
    model = env.raw.sim.model._model
    ctrl = env.raw.robots[0].part_controllers['right']
    data = mujoco.MjData(model)
    mujoco.mj_setState(model, data, env.integration(), env.spec)
    mujoco.mj_forward(model, data)
    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, 'gripper0_right_grip_site')
    arm = np.asarray(ctrl.qvel_index)
    robot_dofs = []
    for i in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) or ''
        if name.startswith(('robot0_', 'gripper0_')):
            assert int(model.jnt_type[i]) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
            robot_dofs.append(int(model.jnt_dofadr[i]))
    mass = np.zeros((model.nv, model.nv)); mujoco.mj_fullM(model, mass, data.qM)
    jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jp, jr, site)
    cached_keys = ['mass_matrix', 'J_pos', 'J_ori', 'J_full', 'joint_pos', 'joint_vel',
                   'ref_pos', 'ref_ori_mat', 'ref_pos_vel', 'ref_ori_vel']
    return {'schema': 'dml-current-controller-parity-v1',
            'scope': 'Pre-action robot/controller quantities only. No contacts/constraint forces/object state/future rollout.',
            'native_lite_physics': ctrl.lite_physics,
            'native_environment_lite_physics': env.raw.lite_physics,
            'native_new_update_flag': ctrl.new_update,
            'native_cached_note': 'Restored controller cache; may predate the current integration state by an internal step.',
            'native_cached': {key: np.asarray(getattr(ctrl, key)).copy() for key in cached_keys},
            'passive_verification_only': {
                'scope': 'Current independently recomputed robot forces; parity check only, never an inverse/model input.',
                **{key + '_arm': np.asarray(getattr(data, key))[arm].copy() for key in
                    ['qfrc_passive', 'qfrc_spring', 'qfrc_damper', 'qfrc_gravcomp', 'qfrc_fluid']},
                **{key + '_robot': np.asarray(getattr(data, key))[robot_dofs].copy() for key in
                    ['qfrc_passive', 'qfrc_spring', 'qfrc_damper', 'qfrc_gravcomp', 'qfrc_fluid']},
            },
            'independent_current': {
                'arm_dof_ids': arm, 'robot_dof_ids': robot_dofs,
                'mass_matrix_arm': mass[np.ix_(arm, arm)],
                'mass_matrix_robot': mass[np.ix_(robot_dofs, robot_dofs)],
                'J_pos_arm': jp[:, arm], 'J_ori_arm': jr[:, arm],
                'J_pos_robot': jp[:, robot_dofs], 'J_ori_robot': jr[:, robot_dofs],
                'qfrc_bias_arm': data.qfrc_bias[arm].copy(),
                'qfrc_bias_robot': data.qfrc_bias[robot_dofs].copy(),
                'tool_world_pos': data.site_xpos[site].copy(),
                'tool_world_rotation': data.site_xmat[site].reshape(3, 3).copy(),
                'tool_world_pos_vel': jp @ data.qvel,
                'tool_world_rot_vel': jr @ data.qvel,
            }}


def static_passive_metadata(env):
    """Export unfitted native fluid/passive parameters, with no force samples."""
    import mujoco
    model = env.raw.sim.model._model
    robot_bodies = [i for i in range(model.nbody) if
        (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or '').startswith(('robot0_', 'gripper0_'))]
    assert model.ntendon == 0 and model.neq == 0 and model.nplugin == 0
    assert mujoco.get_mjcb_passive() is None
    geoms = []
    for i in range(model.ngeom):
        if int(model.geom_bodyid[i]) in robot_bodies:
            geoms.append({'id': i, 'name': mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i),
                **{key: np.asarray(getattr(model, 'geom_' + key)[i]).copy() for key in
                    ['bodyid', 'type', 'size', 'pos', 'quat', 'fluid', 'dataid', 'group', 'contype', 'conaffinity']}})
    return {'schema': 'dml-static-robot-passive-v1',
            'scope': 'Native static passive/fluid parameters only; no current or future forces, trajectories, objects or contacts.',
            'options': {key: np.asarray(getattr(model.opt, key)).copy() for key in
                ['density', 'viscosity', 'wind', 'gravity', 'disableflags', 'enableflags']},
            'robot_geoms_including_noncollision': geoms,
            'robot_bodies': [{
                'id': i, 'name': mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i),
                **{key: np.asarray(getattr(model, 'body_' + key)[i]).copy() for key in
                    ['mass', 'inertia', 'ipos', 'iquat', 'gravcomp']}} for i in robot_bodies],
            'tendon_count': int(model.ntendon), 'equality_count': int(model.neq),
            'plugin_count': int(model.nplugin), 'passive_callback_present': False,
            'joint_damping_armature_friction_stiffness': 'See matching causal-robot-dynamics.json joints/dof fields.'}


def instrumented_rollout(env, snapshot, commands):
    import mujoco
    from robosuite.controllers.parts.arm.osc import opspace_matrices, orientation_error
    from check_policy_refinement_controller import physical_rollout

    env.restore(snapshot)
    robot = env.raw.robots[0]
    ctrl = robot.part_controllers['right']
    model, data = env.raw.sim.model._model, env.raw.sim.data._data
    arm_act = np.asarray(robot._ref_actuators_indexes_dict['right'])
    qvel_ids = np.asarray(ctrl.qvel_index)
    original = robot.control
    numeric, contacts = [], []
    metadata = {
        'model_timestep_s': model.opt.timestep,
        'control_freq_hz': robot.control_freq,
        'arm_actuator_ids': arm_act,
        'arm_actuator_ctrlrange': model.actuator_ctrlrange[arm_act],
        'arm_actuator_forcerange': model.actuator_forcerange[arm_act],
        'arm_actuator_forcelimited': model.actuator_forcelimited[arm_act],
        'arm_dof_frictionloss': model.dof_frictionloss[qvel_ids],
        'arm_dof_damping': model.dof_damping[qvel_ids],
        'uncoupling': ctrl.uncoupling,
        'interpolator_pos_is_none': ctrl.interpolator_pos is None,
        'interpolator_ori_is_none': ctrl.interpolator_ori is None,
        'origin_pos': np.asarray(ctrl.origin_pos).copy(),
        'origin_ori': np.asarray(ctrl.origin_ori).copy(),
    }

    def traced_control(action, policy_step=False):
        result = original(action, policy_step=policy_step)
        lam_full, lam_pos, lam_ori, null = opspace_matrices(ctrl.mass_matrix, ctrl.J_full, ctrl.J_pos, ctrl.J_ori)
        task_inverse_inertia = ctrl.J_full @ np.linalg.solve(ctrl.mass_matrix, ctrl.J_full.T)
        block = np.zeros((6, 6)); block[:3, :3] = lam_pos; block[3:, 3:] = lam_ori
        goal_world = ctrl.origin_pos + ctrl.origin_ori @ ctrl.goal_pos
        goal_ori_world = ctrl.origin_ori @ ctrl.goal_ori
        pos_error = goal_world - ctrl.ref_pos
        ori_error = orientation_error(goal_ori_world, ctrl.ref_ori_mat)
        base_vel = np.asarray(env.raw.sim.data.get_site_xvelp(f'{ctrl.naming_prefix}{ctrl.part_name}_center'))
        base_rot_vel = np.asarray(env.raw.sim.data.get_site_xvelr(f'{ctrl.naming_prefix}{ctrl.part_name}_center'))
        desired_force = ctrl.kp[:3] * pos_error - ctrl.kd[:3] * (ctrl.ref_pos_vel - base_vel)
        desired_torque = ctrl.kp[3:] * ori_error - ctrl.kd[3:] * (ctrl.ref_ori_vel - base_rot_vel)
        pos_tau = ctrl.J_pos.T @ lam_pos @ desired_force
        ori_tau = ctrl.J_ori.T @ lam_ori @ desired_torque
        constraint = data.qfrc_constraint[qvel_ids].copy()
        passive = data.qfrc_passive[qvel_ids].copy()
        numeric.append({
            'sim_time': np.asarray(data.time), 'policy_step': np.asarray(policy_step),
            'input_action': np.asarray(action).copy(),
            'input_clipped_arm': np.clip(np.asarray(action)[:6], ctrl.input_min, ctrl.input_max),
            'goal_pos_base': np.asarray(ctrl.goal_pos).copy(), 'goal_pos_world': goal_world.copy(),
            'goal_ori_base': np.asarray(ctrl.goal_ori).copy(),
            'reference_pos': np.asarray(ctrl.ref_pos).copy(),
            'reference_ori': np.asarray(ctrl.ref_ori_mat).copy(),
            'reference_pos_vel': np.asarray(ctrl.ref_pos_vel).copy(),
            'reference_ori_vel': np.asarray(ctrl.ref_ori_vel).copy(),
            'kp': np.asarray(ctrl.kp).copy(), 'kd': np.asarray(ctrl.kd).copy(),
            'q': np.asarray(ctrl.joint_pos).copy(), 'qdot': np.asarray(ctrl.joint_vel).copy(),
            'qacc': data.qacc[qvel_ids].copy(),
            'torque_requested': np.asarray(ctrl.torques).copy(),
            'torque_applied_ctrl': data.ctrl[arm_act].copy(),
            'actuator_force': data.actuator_force[arm_act].copy(),
            'torque_position': pos_tau.copy(), 'torque_orientation': ori_tau.copy(),
            'torque_compensation': np.asarray(ctrl.torque_compensation).copy(),
            'torque_residual_null': np.asarray(ctrl.torques) - pos_tau - ori_tau - ctrl.torque_compensation,
            'qfrc_constraint': constraint, 'qfrc_passive': passive,
            'constraint_cartesian_acceleration': ctrl.J_full @ np.linalg.solve(ctrl.mass_matrix, constraint),
            'passive_cartesian_acceleration': ctrl.J_full @ np.linalg.solve(ctrl.mass_matrix, passive),
            'desired_task_acceleration': np.r_[desired_force, desired_torque],
            'uncoupled_task_acceleration_map': task_inverse_inertia @ block,
            'position_torque_cartesian_acceleration': ctrl.J_full @ np.linalg.solve(ctrl.mass_matrix, pos_tau),
            'orientation_torque_cartesian_acceleration': ctrl.J_full @ np.linalg.solve(ctrl.mass_matrix, ori_tau),
            'jacobian': np.asarray(ctrl.J_full).copy(), 'arm_mass_matrix': np.asarray(ctrl.mass_matrix).copy(),
        })
        step_contacts = []
        for index in range(data.ncon):
            contact = data.contact[index]
            force = np.zeros(6); mujoco.mj_contactForce(model, data, index, force)
            step_contacts.append({
                'geom1': mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom1),
                'geom2': mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom2),
                'distance_m': float(contact.dist), 'position_world': np.asarray(contact.pos).copy(),
                'frame': np.asarray(contact.frame).copy(), 'force_local': force,
                'efc_address': int(contact.efc_address), 'dim': int(contact.dim),
            })
        contacts.append({'sim_time': float(data.time), 'contacts': step_contacts})
        return result

    robot.control = traced_control
    try:
        knots = physical_rollout(env, snapshot, commands)
    finally:
        robot.control = original
    return knots, {key: np.stack([row[key] for row in numeric]) for key in numeric[0]}, contacts, metadata


def summary(trace, contacts, metadata):
    arm_error = trace['input_action'][:, :6] - trace['input_clipped_arm']
    torque_difference = trace['torque_requested'] - trace['torque_applied_ctrl']
    pairs = {}
    for row in contacts:
        for contact in row['contacts']:
            key = f"{contact['geom1']} | {contact['geom2']}"
            stats = pairs.setdefault(key, {'samples': 0, 'max_force_norm': 0.0, 'max_normal_force': 0.0})
            stats['samples'] += 1
            stats['max_force_norm'] = max(stats['max_force_norm'], float(np.linalg.norm(contact['force_local'][:3])))
            stats['max_normal_force'] = max(stats['max_normal_force'], float(contact['force_local'][0]))
    return {
        'internal_control_calls': len(trace['sim_time']),
        'policy_updates': int(trace['policy_step'].sum()),
        'input_clipping_entries': int(np.count_nonzero(arm_error)),
        'actuator_clipping_entries': int(np.count_nonzero(torque_difference)),
        'actuator_clipping_max_nm': float(np.abs(torque_difference).max()),
        'joint_requested_torque_max_abs_nm': np.abs(trace['torque_requested']).max(axis=0),
        'joint_constraint_torque_max_abs_nm': np.abs(trace['qfrc_constraint']).max(axis=0),
        'joint_passive_torque_max_abs_nm': np.abs(trace['qfrc_passive']).max(axis=0),
        'translation_from_rotation_cross_map_max_abs': float(np.abs(trace['uncoupled_task_acceleration_map'][:, :3, 3:]).max()),
        'rotation_from_translation_cross_map_max_abs': float(np.abs(trace['uncoupled_task_acceleration_map'][:, 3:, :3]).max()),
        'contacts': pairs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--screen', type=Path, default=Path('runs/policy-refinement-2026-12-01-engineering/gtdynamics-screen-01'))
    parser.add_argument('--output', type=Path, default=Path('runs/policy-refinement-2026-12-01-engineering/diagnosis-01'))
    parser.add_argument('--metadata-only', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    screen_lock = json.loads((args.screen / 'lock.json').read_text())
    sources, slots = [66990, 66991], [0, 7, 15]
    parent = Path(screen_lock['config']['parent_run'])
    protocol = json.loads((parent / 'protocol.json').read_text())
    from visual_fullbank_runtime import PortableSquare
    from robosuite.controllers.parts.arm.osc import OperationalSpaceController
    from robosuite.robots.fixed_base_robot import FixedBaseRobot
    locked_files = [Path(__file__), args.screen / 'lock.json', parent / 'protocol.json',
                    Path('scripts/mulligan_runtime.py'), Path('scripts/visual_fullbank_runtime.py'),
                    Path('scripts/check_policy_refinement_controller.py'),
                    Path(inspect.getfile(OperationalSpaceController)), Path(inspect.getfile(FixedBaseRobot))]
    for source in sources:
        locked_files += [parent / 'inputs' / str(source) / 'snapshot.pkl', args.screen / str(source) / 'locked-bank.npz']
        locked_files += [args.screen / str(source) / f'forward-{slot:02d}.npz' for slot in slots]
    lock = {'created_unix': time.time(), 'sources': sources, 'slots': slots,
            'scope': 'Existing excluded engineering chunks only; no outcomes, fitting, controller changes, or continuation',
            'hashes': {str(path): sha(path) for path in locked_files}}
    write(args.output / 'lock.json', lock)
    shutil.copy2(__file__, args.output / Path(__file__).name)
    env = PortableSquare(protocol['model_portability'])
    all_summary = []
    try:
        for source in sources:
            sd = args.output / str(source); sd.mkdir()
            snapshot = pickle.loads((parent / 'inputs' / str(source) / 'snapshot.pkl').read_bytes())
            bank = np.load(args.screen / str(source) / 'locked-bank.npz')
            env.reset(source)
            env.restore(snapshot)
            metadata = causal_robot_metadata(env, source)
            write(sd / 'causal-robot-dynamics.json', metadata)
            print(json.dumps({'source': source, 'causal_robot_metadata_saved': str(sd / 'causal-robot-dynamics.json')}), flush=True)
            write(sd / 'static-workspace-collision.json', static_workspace_metadata(env))
            write(sd / 'current-controller-parity.json', current_controller_parity_metadata(env))
            write(sd / 'static-robot-passive.json', static_passive_metadata(env))
            if args.metadata_only:
                continue
            records = []
            for slot in slots:
                commands = bank['commands'][slot].copy()
                knots, trace, contacts, metadata = instrumented_rollout(env, snapshot, commands)
                archived = np.load(args.screen / str(source) / f'forward-{slot:02d}.npz')
                checks = {key: exact(value, archived[key]) for key, value in knots.items()}
                np.savez_compressed(sd / f'knots-{slot:02d}.npz', **knots)
                np.savez_compressed(sd / f'trace-{slot:02d}.npz', **trace)
                write(sd / f'contacts-{slot:02d}.json', contacts)
                write(sd / f'controller-{slot:02d}.json', metadata)
                row = {'source': source, 'slot': slot, 'archived_replay_exact': all(checks.values()),
                       'archived_replay_checks': checks, **summary(trace, contacts, metadata)}
                records.append(row)
                print(json.dumps({'source': source, 'slot': slot, 'archived_replay_exact': row['archived_replay_exact'],
                                  'internal_calls': row['internal_control_calls'], 'torque_clips': row['actuator_clipping_entries']}), flush=True)
            write(sd / 'summary.json', records)
            all_summary.extend(records)
    finally:
        env.close()
    if args.metadata_only:
        write(args.output / 'summary.json', {'metadata_only': True, 'physical_checks_run': False,
              'elapsed_seconds': time.time() - lock['created_unix']})
        return
    write(args.output / 'summary.json', {'records': all_summary,
          'all_archived_replays_exact': all(row['archived_replay_exact'] for row in all_summary),
          'elapsed_seconds': time.time() - lock['created_unix']})
    if not all(row['archived_replay_exact'] for row in all_summary):
        raise SystemExit('Instrumentation changed archived execution; no interpretation accepted')


if __name__ == '__main__':
    main()
