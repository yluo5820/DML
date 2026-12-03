#!/usr/bin/env python3
"""Causal mechanical model used to invert the existing OSC command interface.

Inputs are static robot/controller metadata, current robot state, and optionally
the identical known static table. No dynamic object state, observed contacts or
forces, future observations, outcomes, or detector scores enter prediction.
This model does not replace the native controller. All constructed commands
must pass the unchanged physical replay/tracking gate before scientific use.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import time
from typing import Any, Mapping
import xml.etree.ElementTree as ET

import numpy as np


INVERSE_BUDGET = {
    "max_function_evaluations": 40,
    "max_predictor_calls": 800,
    "finite_difference_step": 1e-4,
    "ftol": 1e-8,
    "xtol": 1e-8,
    "gtol": 1e-8,
    "predicted_tracking_max_abs_error_m": 1e-5,
    "max_wall_seconds": 120.,
}


def _finite(value, shape, name):
    raw = np.asarray(value)
    if raw.dtype.kind not in "fiu" or raw.shape != shape:
        raise ValueError(f"{name} must be a real array of shape {shape}")
    out = raw.astype(np.float64)
    if not np.isfinite(out).all():
        raise ValueError(f"{name} contains a nonfinite value")
    return out


def _text(value):
    return " ".join(format(float(x), ".17g") for x in np.asarray(value).ravel())


def _canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def inputs_from_robot_receipt(receipt: Mapping[str, Any]):
    """Allowlist the pre-action exporter schema into static and current inputs."""
    if receipt.get("schema") != "dml-current-robot-dynamics-v1":
        raise ValueError("unsupported robot receipt schema")
    options=receipt["simulator_options"]
    if any(key not in options for key in ("density","viscosity","wind")):
        raise ValueError("native static fluid parameters density/viscosity/wind are required")
    _finite(options["wind"],(3,),"native wind")
    for name in ("density","viscosity"):
        value=_finite(options[name],(),"native "+name)
        if value<0:raise ValueError("native "+name+" must be nonnegative")
    raw_joints = receipt["joints"]
    joints = []
    for j in raw_joints:
        joints.append({**{k:j[k] for k in ("id","name","bodyid","type","pos","axis","range","limited","stiffness","margin")},
            "qpos0":j["qpos_reference"],"springref":j["qpos_spring"],
            "damping":j["dof"]["damping"],"armature":j["dof"]["armature"],
            "frictionloss":j["dof"]["frictionloss"],"solreflimit":j["solref"],"solimplimit":j["solimp"],
            "solreffriction":j["dof"]["solref"],"solimpfriction":j["dof"]["solimp"]})
    byid={j["id"]:j for j in joints}
    actuator_keys=("id","name","trntype","dyntype","gaintype","biastype","gear","gainprm","biasprm","ctrllimited","ctrlrange","forcelimited","forcerange")
    actuators=[{**{k:a[k] for k in actuator_keys},"joint_name":byid[a["trnid"][0]]["name"]} for a in receipt["actuators"]]
    arm_names=[j["name"] for j in raw_joints if j["name"].startswith("robot")]
    controller={k:receipt["controller"][k] for k in ("kp","kd","origin_pos","origin_ori","input_min","input_max","output_min","output_max")}
    controller.update({k:receipt["controller_contract"][k] for k in ("input_type","input_ref_frame","goal_update_mode","uncoupling")})
    contract=receipt["controller_contract"]
    if not contract["interpolator_pos_is_none"] or not contract["interpolator_ori_is_none"] or contract["nullspace_joint_kp"]!=10:
        raise ValueError("unsupported interpolator or nullspace gain")
    controller.update(control_period=1./contract["control_frequency_hz"],eef_site_name="gripper0_right_grip_site",
                      lite_physics=contract.get("lite_physics",True))
    metadata={"bodies":[{**{k:b[k] for k in ("id","name","pos","mass","inertia","ipos")},"parent":b["parentid"],"quat_wxyz":b["quat"],"iquat_wxyz":b["iquat"]} for b in receipt["bodies"]],
       "joints":joints,"actuators":actuators,
       "sites":[{**{k:s[k] for k in ("id","name","bodyid","pos")},"quat_wxyz":s["quat"]} for s in receipt["sites"]],
       "option":receipt["simulator_options"],"controller":controller,"arm_joint_names":arm_names,
       "arm_actuator_names":[a["name"] for a in actuators if a["joint_name"] in arm_names],
       "gripper_actuator_names":[a["name"] for a in actuators if a["joint_name"] not in arm_names]}
    current={"joint_names":[j["name"] for j in raw_joints],"qpos":[j["q"] for j in raw_joints],
       "qvel":[j["qvel"] for j in raw_joints],"initial_joint":receipt["controller"]["initial_joint"],
       "gripper_current_action":receipt["gripper_current_action"]["right"]}
    return metadata,current


def axis_angle_matrix(delta):
    delta = _finite(delta, (3,), "rotation delta")
    theta = np.linalg.norm(delta)
    if theta == 0:
        return np.eye(3)
    x, y, z = delta / theta
    cross = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    return np.eye(3) + np.sin(theta)*cross + (1-np.cos(theta))*(cross@cross)


def osc_torque(*, mass_matrix, jacobian_position, jacobian_orientation,
               position, orientation, linear_velocity, angular_velocity,
               goal_position, goal_orientation, joint_positions,
               joint_velocities, initial_joint, compensation, kp, kd,
               uncoupling=True):
    """Independent NumPy transcription of the frozen native OSC equations."""
    M = _finite(mass_matrix, (7,7), "mass matrix")
    Jp = _finite(jacobian_position, (3,7), "position Jacobian")
    Jr = _finite(jacobian_orientation, (3,7), "orientation Jacobian")
    J = np.concatenate([Jp,Jr])
    invM = np.linalg.inv(M)
    full = np.linalg.pinv(J@invM@J.T)
    trans = np.linalg.pinv(Jp@invM@Jp.T)
    rot = np.linalg.pinv(Jr@invM@Jr.T)
    nullspace = np.eye(7)-invM@J.T@full@J
    R = _finite(orientation, (3,3), "orientation")
    Rd = _finite(goal_orientation, (3,3), "goal orientation")
    orientation_error = .5*np.cross(R.T,Rd.T).sum(axis=0)
    gains = _finite(kp, (6,), "kp")
    damping = _finite(kd, (6,), "kd")
    force = gains[:3]*(np.asarray(goal_position)-position)-damping[:3]*linear_velocity
    torque = gains[3:]*orientation_error-damping[3:]*angular_velocity
    wrench = np.concatenate([trans@force,rot@torque]) if uncoupling else full@np.concatenate([force,torque])
    null_torque = nullspace.T@M@(10.*(np.asarray(initial_joint)-joint_positions)-2*np.sqrt(10.)*joint_velocities)
    return J.T@wrench+compensation+null_torque


def robot_only_xml(metadata: Mapping[str, Any], static_workspace: Mapping[str, Any] | None = None) -> str:
    """Build robot mechanics and optional static table collision geometry.

    Names and parent ids are validated. The optional scene permits only robot
    collision meshes and the fixed table; dynamic object metadata is forbidden.
    Native body-inertia fluid forces use the explicitly supplied fluid options.
    """
    bodies = metadata["bodies"]
    if not bodies or any(not b["name"].startswith(("robot", "gripper", "fixed_mount")) for b in bodies):
        raise ValueError("robot-only bodies required; environment bodies forbidden")
    byid = {int(b["id"]): b for b in bodies}
    if len(byid) != len(bodies):
        raise ValueError("duplicate body id")
    roots = [b for b in bodies if int(b["parent"]) not in byid]
    if len(roots) != 1:
        raise ValueError("exactly one fixed robot root required")
    joints = metadata["joints"]
    if any(int(j["bodyid"]) not in byid or int(j["type"]) not in (2,3) for j in joints):
        raise ValueError("only robot hinge and slide joints supported")
    sites = metadata["sites"]
    if any(int(s["bodyid"]) not in byid for s in sites):
        raise ValueError("nonrobot site supplied")
    node = ET.Element("mujoco", model="dml_causal_robot_only")
    ET.SubElement(node,"compiler",angle="radian",inertiafromgeom="false")
    option = metadata["option"]
    integrator = {0:"Euler",1:"RK4",2:"implicit",3:"implicitfast"}[int(option["integrator"])]
    opt = ET.SubElement(node,"option",timestep=_text(option["timestep"]),
                        gravity=_text(option["gravity"]),integrator=integrator)
    for key in ("density","viscosity","wind"):
        if key in option:opt.set(key,_text(option[key]))
    if "iterations" in option:
        opt.set("iterations",str(int(option["iterations"])))
    if "tolerance" in option:
        opt.set("tolerance",_text(option["tolerance"]))
    if "solver" in option:
        opt.set("solver", {0:"PGS",1:"CG",2:"Newton"}[int(option["solver"])])
    if static_workspace is None:
        ET.SubElement(opt,"flag",contact="disable")
    else:
        if static_workspace.get("schema") != "dml-static-workspace-collision-v1":
            raise ValueError("unsupported static workspace schema")
        fixed = [g for g in static_workspace["geometries"] if g["is_static_workspace"]]
        if len(fixed)!=1 or fixed[0]["name"]!="table_collision" or int(fixed[0]["type"])!=6:
            raise ValueError("only the fixed task table is allowed as workspace geometry")
        if any(not g["is_static_workspace"] and int(g["bodyid"]) not in byid
               for g in static_workspace["geometries"]):
            raise ValueError("nonrobot dynamic geometry forbidden")
        asset=ET.SubElement(node,"asset")
        for key,mesh in static_workspace["meshes"].items():
            vertices=np.asarray(mesh["compiled_vertices"],dtype=float)
            faces=np.asarray(mesh["faces"],dtype=int)
            if vertices.ndim!=2 or vertices.shape[1]!=3 or faces.ndim!=2 or faces.shape[1]!=3 or not np.isfinite(vertices).all():
                raise ValueError("invalid static robot mesh")
            ET.SubElement(asset,"mesh",name="compiled_robot_mesh_"+key,vertex=_text(vertices),
                          face=" ".join(str(int(x)) for x in faces.ravel()))
    world = ET.SubElement(node,"worldbody")
    body_nodes={}
    def add_body(b, parent):
        out = ET.SubElement(parent,"body",name=b["name"],pos=_text(b["pos"]),quat=_text(b["quat_wxyz"]))
        body_nodes[int(b["id"])]=out
        if float(b["mass"]) > 0:
            ET.SubElement(out,"inertial",mass=_text(b["mass"]),pos=_text(b["ipos"]),
                          quat=_text(b["iquat_wxyz"]),diaginertia=_text(b["inertia"]))
        for j in joints:
            if int(j["bodyid"]) != int(b["id"]):
                continue
            attributes = {"name":j["name"],"type":{2:"slide",3:"hinge"}[int(j["type"])],
                "pos":_text(j["pos"]),"axis":_text(j["axis"]),"ref":_text(j["qpos0"]),
                "limited":"true" if j["limited"] else "false",
                "range":_text(j["range"]),"damping":_text(j["damping"]),
                "armature":_text(j["armature"]),"frictionloss":_text(j["frictionloss"])}
            for key in ("stiffness", "springref", "margin", "solreflimit", "solimplimit", "solreffriction", "solimpfriction"):
                if key in j:
                    attributes[key] = _text(j[key])
            ET.SubElement(out,"joint",**attributes)
        for site in sites:
            if int(site["bodyid"]) == int(b["id"]):
                ET.SubElement(out,"site",name=site["name"],pos=_text(site["pos"]),
                              quat=_text(site["quat_wxyz"]),size="0.001")
        for child in bodies:
            if int(child["parent"]) == int(b["id"]):
                add_body(child,out)
    add_body(roots[0],world)
    if static_workspace is not None:
        for g in static_workspace["geometries"]:
            attributes={k:_text(g[k]) for k in ("friction","solref","solimp","solmix","margin","gap")}
            attributes.update({k:str(int(g[k])) for k in ("contype","conaffinity","condim","priority")})
            attributes.update(name=g["name"],type={2:"sphere",3:"capsule",4:"ellipsoid",5:"cylinder",6:"box",7:"mesh"}[int(g["type"])])
            if int(g["type"])==7:
                attributes["mesh"]="compiled_robot_mesh_"+str(g["dataid"])
            else:
                size_count={2:1,3:2,4:3,5:2,6:3}[int(g["type"])]
                attributes["size"]=_text(g["size"][:size_count])
            if g["is_static_workspace"]:
                rotation=_finite(g["world_rotation"],(3,3),"fixed table orientation")
                attributes.update(pos=_text(g["world_pos"]),xyaxes=_text(rotation[:,:2].T))
                parent=world
            else:
                attributes.update(pos=_text(g["pos"]),quat=_text(g["quat"]))
                parent=body_nodes[int(g["bodyid"])]
            ET.SubElement(parent,"geom",**attributes)
        contact=ET.SubElement(node,"contact")
        for a,b in static_workspace["model_exclude_body_id_pairs"]:
            if a in byid and b in byid:
                ET.SubElement(contact,"exclude",body1=byid[a]["name"],body2=byid[b]["name"])
    actuators = ET.SubElement(node,"actuator")
    names = {j["name"] for j in joints}
    for a in metadata["actuators"]:
        if a["joint_name"] not in names or int(a["trntype"]) != 0 or int(a["dyntype"]) != 0:
            raise ValueError("only instantaneous scalar robot-joint actuators supported")
        if int(a["gaintype"]) != 0 or int(a["biastype"]) not in (0,1):
            raise ValueError("unsupported actuator law")
        ET.SubElement(actuators,"general",name=a["name"],joint=a["joint_name"],
            dyntype="none",gaintype="fixed",biastype={0:"none",1:"affine"}[int(a["biastype"])],
            gear=_text(a["gear"]),gainprm=_text(a["gainprm"]),biasprm=_text(a["biasprm"]),
            ctrllimited="true" if a["ctrllimited"] else "false",ctrlrange=_text(a["ctrlrange"]),
            forcelimited="true" if a["forcelimited"] else "false",forcerange=_text(a["forcerange"]))
    return ET.tostring(node,encoding="unicode")


@dataclass
class Prediction:
    positions: np.ndarray
    orientations: np.ndarray
    joint_positions: np.ndarray
    joint_velocities: np.ndarray
    torque_saturation_count: int
    raw_torques: np.ndarray
    applied_torques: np.ndarray


class RobotOnlyPredictor:
    """Fresh MjData per call; mutable state never carries across predictions."""
    def __init__(self, metadata: Mapping[str, Any], current: Mapping[str, Any], *,
                 static_workspace: Mapping[str, Any] | None = None):
        import mujoco
        self.mujoco = mujoco
        self.metadata = json.loads(json.dumps(metadata,allow_nan=False))
        self.current = json.loads(json.dumps(current,allow_nan=False))
        self.static_workspace = None if static_workspace is None else json.loads(json.dumps(static_workspace,allow_nan=False))
        self.mode = "robot_only_free_space" if self.static_workspace is None else "robot_and_known_static_table"
        self.xml = robot_only_xml(self.metadata,self.static_workspace)
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        # Use actual static solver options, including joint-friction behavior.
        for key,value in self.metadata["option"].items():
            if hasattr(self.model.opt,key):setattr(self.model.opt,key,value)
        if self.static_workspace is None:
            self.model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        else:
            for key,value in self.static_workspace["contact_override_options"].items():
                setattr(self.model.opt,key,value)
        self.xml_sha256 = hashlib.sha256(self.xml.encode()).hexdigest()
        self.input_sha256 = _canonical_hash({"metadata":self.metadata,"current":self.current,"static_workspace":self.static_workspace})
        self.controller = self.metadata["controller"]
        c = self.controller
        for key,value in (("input_type","delta"),("input_ref_frame","base"),("goal_update_mode","achieved")):
            if c[key] != value:
                raise ValueError(f"unsupported native controller {key}")
        self.arm_names = self.metadata["arm_joint_names"]
        if len(self.arm_names) != 7:
            raise ValueError("seven arm joints required")
        self.arm_joint_ids = np.array([mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_JOINT,n) for n in self.arm_names])
        self.arm_qids = self.model.jnt_qposadr[self.arm_joint_ids]
        self.arm_vids = self.model.jnt_dofadr[self.arm_joint_ids]
        self.arm_actuators = np.array([mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_ACTUATOR,n) for n in self.metadata["arm_actuator_names"]])
        self.grip_actuators = np.array([mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_ACTUATOR,n) for n in self.metadata.get("gripper_actuator_names",[])],dtype=int)
        self.site = mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_SITE,c["eef_site_name"])
        if self.site < 0 or (self.arm_joint_ids < 0).any() or (self.arm_actuators < 0).any() or (self.grip_actuators < 0).any():
            raise ValueError("missing robot model element")
        self.R = _finite(c["origin_ori"],(3,3),"base rotation")
        self.origin = _finite(c["origin_pos"],(3,),"base origin")
        self.period = float(c["control_period"])
        self.steps = int(self.period/self.model.opt.timestep)
        if self.steps <= 0 or abs(self.steps*self.model.opt.timestep-self.period)>1e-12:
            raise ValueError("native policy period must be an exact positive multiple of simulator timestep")
        if bool(c.get("lite_physics",True)) and self.model.opt.integrator != 0:
            raise ValueError("split-step predictor supports the actual Euler integrator only")
        self.initial_joint = _finite(current["initial_joint"],(7,),"initial nullspace joint target")
        self.kp = _finite(c["kp"],(6,),"controller kp")
        self.kd = _finite(c["kd"],(6,),"controller kd")
        self.scale = .5*(_finite(c["output_max"],(6,),"output_max")-_finite(c["output_min"],(6,),"output_min"))
        if not np.array_equal(np.asarray(c["input_min"]),-np.ones(6)) or not np.array_equal(np.asarray(c["input_max"]),np.ones(6)):
            raise ValueError("only native normalized symmetric command bounds supported")
        if not np.array_equal(np.asarray(c["output_max"]),-np.asarray(c["output_min"])):
            raise ValueError("only symmetric native output scaling supported")
        names=self.current["joint_names"]
        if len(names)!=len(set(names)) or set(names)!={j["name"] for j in self.metadata["joints"]}:
            raise ValueError("current state must contain every robot joint exactly once")
        _finite(self.current["qpos"],(len(names),),"current robot positions")
        _finite(self.current["qvel"],(len(names),),"current robot velocities")

    def _fresh_data(self):
        d = self.mujoco.MjData(self.model)
        for name,position,velocity in zip(self.current["joint_names"], self.current["qpos"],self.current["qvel"]):
            j = self.mujoco.mj_name2id(self.model,self.mujoco.mjtObj.mjOBJ_JOINT,name)
            if j < 0:
                raise ValueError(f"unknown initial robot joint {name}")
            d.qpos[self.model.jnt_qposadr[j]] = position
            d.qvel[self.model.jnt_dofadr[j]] = velocity
        self.mujoco.mj_forward(self.model,d)
        return d

    def controller_state(self, data=None):
        """Return causal dynamics quantities, useful for current-state parity."""
        d = self._fresh_data() if data is None else data
        M = np.empty((self.model.nv,self.model.nv))
        self.mujoco.mj_fullM(self.model,M,d.qM)
        Jp,Jr = np.zeros((3,self.model.nv)),np.zeros((3,self.model.nv))
        self.mujoco.mj_jacSite(self.model,d,Jp,Jr,self.site)
        ids=self.arm_vids
        return {"mass_matrix":M[np.ix_(ids,ids)],"jacobian_position":Jp[:,ids],
            "jacobian_orientation":Jr[:,ids],"position":d.site_xpos[self.site].copy(),
            "orientation":d.site_xmat[self.site].reshape(3,3).copy(),
            "linear_velocity":Jp@d.qvel,"angular_velocity":Jr@d.qvel,
            "joint_positions":d.qpos[self.arm_qids].copy(),
            "joint_velocities":d.qvel[ids].copy(),"initial_joint":self.initial_joint,
            "compensation":d.qfrc_bias[ids].copy(),"kp":self.kp,"kd":self.kd,
            "uncoupling":bool(self.controller["uncoupling"])}

    def predict(self, commands) -> Prediction:
        commands = _finite(commands,(6,7),"fixed commands")
        if (np.abs(commands)>1.).any():
            raise ValueError("proposed command exceeds native bounds; no clipping permitted")
        d = self._fresh_data()
        positions,orientations,qs,vs,raw,applied = [],[],[],[],[],[]
        def record():
            # Kinematics only: observing a knot must not alter solver warmstart.
            self.mujoco.mj_kinematics(self.model,d)
            positions.append(self.R.T@(d.site_xpos[self.site]-self.origin))
            orientations.append(self.R.T@d.site_xmat[self.site].reshape(3,3))
            qs.append(d.qpos[self.arm_qids].copy());vs.append(d.qvel[self.arm_vids].copy())
        record()
        grip = _finite(self.current.get("gripper_current_action",[-1.,1.]),(2,),"gripper current action")
        saturation=0
        for command in commands:
            # PandaGripper.format_action is called once per policy command.
            if len(self.grip_actuators):
                grip = np.clip(grip+np.array([-1.,1.])*.2*np.sign(command[6]),-1.,1.)
                bounds=self.model.actuator_ctrlrange[self.grip_actuators]
                grip_ctrl=.5*(bounds[:,0]+bounds[:,1])+.5*(bounds[:,1]-bounds[:,0])*grip
            for substep in range(self.steps):
                if self.controller.get("lite_physics",True):
                    self.mujoco.mj_step1(self.model,d)
                else:
                    self.mujoco.mj_forward(self.model,d)
                state=self.controller_state(d)
                if substep == 0:
                    goal_pos=state["position"]+self.R@(self.scale[:3]*command[:3])
                    base_orientation=self.R.T@state["orientation"]
                    goal_ori=self.R@axis_angle_matrix(self.scale[3:]*command[3:6])@base_orientation
                torque=osc_torque(**state,goal_position=goal_pos,goal_orientation=goal_ori)
                bounds=self.model.actuator_ctrlrange[self.arm_actuators]
                actuated=np.clip(torque,bounds[:,0],bounds[:,1])
                saturation+=int(np.count_nonzero(torque!=actuated))
                raw.append(torque);applied.append(actuated)
                d.ctrl[self.arm_actuators]=actuated
                if len(self.grip_actuators):d.ctrl[self.grip_actuators]=grip_ctrl
                if self.controller.get("lite_physics",True):
                    self.mujoco.mj_step2(self.model,d)
                else:
                    self.mujoco.mj_step(self.model,d)
            record()
        return Prediction(np.asarray(positions),np.asarray(orientations),np.asarray(qs),np.asarray(vs),saturation,np.asarray(raw),np.asarray(applied))


class ControllerInverseFailure(RuntimeError):
    """An explicit failed construction with its complete audit receipt."""
    def __init__(self, message, receipt):
        super().__init__(message)
        self.receipt=receipt


class ControllerResponseModel(RobotOnlyPredictor):
    def __init__(self, dynamics_receipt, static_workspace_receipt=None):
        metadata,current=inputs_from_robot_receipt(dynamics_receipt)
        super().__init__(metadata,current,static_workspace=static_workspace_receipt)

    def convert(self, nominal, planned_offsets):
        return commands_from_robot_model(nominal,planned_offsets,self)

    def verify_current_parity(self, parity_receipt):
        """Verify robot model at the current state; never uses later samples."""
        if parity_receipt.get("schema")!="dml-current-controller-parity-v1":
            raise ValueError("unsupported current-state parity receipt")
        if parity_receipt["native_environment_lite_physics"]!=self.controller.get("lite_physics",True):
            raise ValueError("native model stepping contract mismatch")
        expected=parity_receipt["independent_current"]
        actual=self.controller_state()
        keys={"mass_matrix":"mass_matrix_arm","jacobian_position":"J_pos_arm",
              "jacobian_orientation":"J_ori_arm","compensation":"qfrc_bias_arm",
              "position":"tool_world_pos","orientation":"tool_world_rotation",
              "linear_velocity":"tool_world_pos_vel","angular_velocity":"tool_world_rot_vel"}
        errors={key:float(np.max(np.abs(np.asarray(actual[key])-np.asarray(expected[name]))))
                for key,name in keys.items()}
        # These current force observations are validation-only. They never
        # modify the predictor, inverse objective, or initial model state.
        if "passive_verification_only" in parity_receipt:
            d=self._fresh_data()
            for name in ("passive","spring","damper","gravcomp","fluid"):
                field="qfrc_"+name
                errors[field]=float(np.max(np.abs(getattr(d,field)[self.arm_vids]-np.asarray(
                    parity_receipt["passive_verification_only"][field+"_arm"]))))
        return {"passed":all(error<=2e-10 for error in errors.values()),
                "current_robot_max_abs_errors":errors,"tolerance":2e-10,
                "model_scope":self.mode,"robot_input_sha256":self.input_sha256}


def commands_from_robot_model(nominal, offsets, predictor: RobotOnlyPredictor):
    """Invert predicted paired offsets with a fixed bounded numerical budget."""
    from scipy.optimize import least_squares
    raw=np.asarray(nominal)
    if raw.dtype.kind!="f":raise ValueError("nominal must retain a floating command dtype")
    nominal64=_finite(raw,(6,7),"nominal")
    desired=_finite(offsets,(7,3),"offsets")
    if np.any(desired[0]!=0):raise ValueError("initial requested offset must be exactly zero")
    if np.any(np.abs(nominal64)>1.):raise ValueError("nominal exceeds native bounds")
    request_hash=hashlib.sha256(raw.dtype.str.encode()+raw.tobytes()+desired.tobytes()+predictor.input_sha256.encode()).hexdigest()
    basic={"bridge":"causal_robot_dynamics_numerical_inverse","model_scope":predictor.mode,"request_sha256":request_hash,
        "robot_input_sha256":predictor.input_sha256,"robot_xml_sha256":predictor.xml_sha256,
        "budget":dict(INVERSE_BUDGET),"clipped":False,"future_actual_observations_used":False,
        "dynamic_object_geometry_or_state_used":False,
        "observed_contact_points_or_forces_used":False,
        "known_static_table_geometry_used":predictor.static_workspace is not None,"physical_tracking_verified":False,
        "rotation_gripper_bytes_preserved":True,"dtype":raw.dtype.str,
        "input_allowlist":"static robot tree/inertia/joints/actuators/sites/controller, current robot q/qdot/nullspace target/gripper state, optional identical fixed table/robot collision geometry",
        "fixed_commands_before_scoring":True}
    if not np.any(desired):
        return raw.copy(),{**basic,"passed":True,"zero_offset_bypass":True,"predictor_calls":0,
                          "optimizer_trace":[],"nominal_bytes_preserved":True}
    start=time.monotonic()
    baseline=predictor.predict(nominal64)
    calls=1;trace=[]
    class BudgetExceeded(RuntimeError):pass
    def predict_x(x,kind):
        nonlocal calls
        if calls>=INVERSE_BUDGET["max_predictor_calls"]:raise BudgetExceeded("fixed robot-prediction budget exhausted")
        if time.monotonic()-start>=INVERSE_BUDGET["max_wall_seconds"]:raise BudgetExceeded("fixed inverse wall guard exceeded")
        commands=nominal64.copy();commands[:,:3]=x.reshape(6,3)
        result=predictor.predict(commands);calls+=1
        error=(result.positions[1:]-baseline.positions[1:]-desired[1:]).ravel()
        trace.append({"call":calls,"kind":kind,"commands_xyz":x.tolist(),
                      "squared_error_m2":float(error@error),"max_abs_error_m":float(abs(error).max())})
        return error,result
    def fun(x):return predict_x(x,"objective")[0]
    def jac(x):
        y=predict_x(x,"jacobian_base")[0]
        J=np.empty((18,18));step=INVERSE_BUDGET["finite_difference_step"]
        for k in range(18):
            delta=step if x[k]+step<=1 else -step
            perturbed=x.copy();perturbed[k]+=delta
            J[:,k]=(predict_x(perturbed,"jacobian_column")[0]-y)/delta
        return J
    try:
        result=least_squares(fun,nominal64[:,:3].ravel(),jac=jac,bounds=(-np.ones(18),np.ones(18)),
            max_nfev=INVERSE_BUDGET["max_function_evaluations"],
            ftol=INVERSE_BUDGET["ftol"],xtol=INVERSE_BUDGET["xtol"],gtol=INVERSE_BUDGET["gtol"])
        commands=raw.copy();commands[:,:3]=result.x.reshape(6,3).astype(raw.dtype)
        if (np.abs(commands)>1.).any():raise RuntimeError("rounding put a command outside native bounds")
        # Verify the actual emitted floating command, rather than the unrounded iterate.
        final_error,final_path=predict_x(commands[:,:3].astype(float).ravel(),"emitted_command_verification")
        relative=final_path.orientations@baseline.orientations.transpose(0,2,1)
        angles=np.arccos(np.clip((np.trace(relative,axis1=1,axis2=2)-1)/2,-1,1))
        limits=np.asarray([j["range"] for j in predictor.metadata["joints"] if j["name"] in predictor.arm_names])
        violation=np.maximum(np.maximum(limits[:,0]-final_path.joint_positions, final_path.joint_positions-limits[:,1]),0)
        checks={"optimizer_converged":bool(result.success),
                "predicted_tracking":bool(abs(final_error).max()<=INVERSE_BUDGET["predicted_tracking_max_abs_error_m"]),
                "predicted_orientation":bool(angles.max()<=.01),
                "predicted_joint_limits":bool(violation.max()<=.001)}
        passed=all(checks.values())
        receipt={**basic,"passed":passed,"zero_offset_bypass":False,"predictor_calls":calls,
            "optimizer_success":bool(result.success),"optimizer_status":int(result.status),
            "optimizer_message":str(result.message),"function_evaluations":int(result.nfev),
            "jacobian_evaluations":int(result.njev),"optimizer_trace":trace,
            "predicted_nominal_positions":baseline.positions.tolist(),
            "predicted_nominal_orientations":baseline.orientations.tolist(),
            "predicted_candidate_positions":final_path.positions.tolist(),
            "predicted_candidate_orientations":final_path.orientations.tolist(),
            "predicted_candidate_joint_positions":final_path.joint_positions.tolist(),
            "predicted_tracking_max_abs_error_m":float(abs(final_error).max()),
            "predicted_torque_saturations":final_path.torque_saturation_count,
            "construction_checks":checks,
            "predicted_orientation_change_rad":angles.tolist(),
            "predicted_joint_limit_violation_rad":float(violation.max()),
            "emitted_commands_sha256":hashlib.sha256(commands.dtype.str.encode()+commands.tobytes()).hexdigest(),
            "elapsed_seconds":time.monotonic()-start,
            "rejection_reason":None if passed else "inverse_did_not_satisfy_fixed_model_tolerance"}
        assert commands[:,3:].tobytes()==raw[:,3:].tobytes()
        return commands,receipt
    except BudgetExceeded as error:
        # Do not silently substitute nominal or return a partially optimized action.
        failed={**basic,"passed":False,"predictor_calls":calls,"optimizer_trace":trace,
                "rejection_reason":str(error),"elapsed_seconds":time.monotonic()-start,
                "predicted_nominal_positions":baseline.positions.tolist()}
        raise ControllerInverseFailure(f"{error}; request={request_hash}, calls={calls}",failed) from error
    except Exception as error:
        failed={**basic,"passed":False,"predictor_calls":calls,"optimizer_trace":trace,
                "rejection_reason":f"solver_error:{type(error).__name__}:{error}",
                "elapsed_seconds":time.monotonic()-start,
                "predicted_nominal_positions":baseline.positions.tolist()}
        raise ControllerInverseFailure(f"inverse construction failed: {error}",failed) from error
