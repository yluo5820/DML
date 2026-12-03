"""Focused causal inverse tests, independent of task outcomes or simulator runs."""
import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from policy_refinement_controller_model import (
    Prediction, ControllerInverseFailure, INVERSE_BUDGET,
    axis_angle_matrix, osc_torque, robot_only_xml, commands_from_robot_model,
    inputs_from_robot_receipt,
)


class LinearPredictor:
    input_sha256="current-state-input"
    xml_sha256="robot-static-model"
    static_workspace=None
    mode="unit_test_linear_robot"
    arm_names=[f"robot_joint{i}" for i in range(7)]
    metadata={"joints":[{"name":f"robot_joint{i}","range":[-10.,10.]} for i in range(7)]}
    def __init__(self): self.calls=0
    def predict(self,commands):
        self.calls+=1
        positions=np.zeros((7,3));positions[1:]=np.cumsum(.05*np.asarray(commands)[:,:3],axis=0)
        return Prediction(positions,np.tile(np.eye(3),(7,1,1)),np.zeros((7,7)),np.zeros((7,7)),
                          0,np.zeros((150,7)),np.zeros((150,7)))


def test_axis_angle_uses_base_frame_left_rotation():
    R=axis_angle_matrix(np.array([0.,0.,np.pi/2]))
    np.testing.assert_allclose(R@np.array([1.,0.,0.]),[0.,1.,0.],atol=1e-15)
    np.testing.assert_array_equal(axis_angle_matrix(np.zeros(3)),np.eye(3))


def test_native_osc_equations_include_task_damping_bias_and_nullspace():
    M=np.diag(np.arange(1.,8.));J=np.c_[np.eye(6),np.zeros(6)]
    q=np.zeros(7);v=np.arange(7)*.01;initial=q.copy();initial[-1]=.2
    velocity=J@v;kp=np.ones(6)*150;kd=np.ones(6)*2*np.sqrt(150.)
    delta=np.array([.01,-.02,.03]);bias=np.arange(7)*.1
    torque=osc_torque(mass_matrix=M,jacobian_position=J[:3],jacobian_orientation=J[3:],
        position=np.zeros(3),orientation=np.eye(3),linear_velocity=velocity[:3],angular_velocity=velocity[3:],
        goal_position=delta,goal_orientation=np.eye(3),joint_positions=q,joint_velocities=v,
        initial_joint=initial,compensation=bias,kp=kp,kd=kd)
    expected=bias.copy();expected[:3]+=np.diag(M)[:3]*(150*delta-kd[:3]*velocity[:3])
    expected[3:6]+=np.diag(M)[3:6]*(-kd[3:]*velocity[3:])
    expected[6]+=7*(10*.2-2*np.sqrt(10.)*v[6])
    np.testing.assert_allclose(torque,expected,rtol=1e-14,atol=1e-14)


def test_zero_offset_bypasses_prediction_and_preserves_signed_zeros():
    nominal=np.zeros((6,7),np.float32);nominal[0,0]=-0.;nominal[:,6]=-1.
    model=LinearPredictor()
    commands,receipt=commands_from_robot_model(nominal,np.zeros((7,3)),model)
    assert commands.tobytes()==nominal.tobytes() and commands.dtype==nominal.dtype
    assert receipt["passed"] and model.calls==0 and receipt["predictor_calls"]==0


def test_inverse_is_bounded_deterministic_and_preserves_other_channels():
    nominal=np.zeros((6,7),np.float32);nominal[:,3]=.03;nominal[:,6]=-1.
    offsets=np.zeros((7,3));offsets[:,0]=np.linspace(0,.006,7)
    a,ra=commands_from_robot_model(nominal,offsets,LinearPredictor())
    b,rb=commands_from_robot_model(nominal,offsets,LinearPredictor())
    assert ra["passed"] and rb["passed"] and a.tobytes()==b.tobytes()
    assert ra["optimizer_trace"]==rb["optimizer_trace"]
    assert a[:,3:].tobytes()==nominal[:,3:].tobytes() and np.abs(a).max()<=1.
    assert ra["predictor_calls"]<=INVERSE_BUDGET["max_predictor_calls"]
    np.testing.assert_allclose(a[:,0],.02,atol=2e-7)


def test_unreachable_target_is_explicit_rejection_without_clipping():
    offsets=np.zeros((7,3));offsets[:,0]=np.arange(7,dtype=float)
    commands,receipt=commands_from_robot_model(np.zeros((6,7),np.float32),offsets,LinearPredictor())
    assert not receipt["passed"] and not receipt["clipped"]
    assert not receipt["construction_checks"]["predicted_tracking"]
    assert np.abs(commands).max()<=1.


def test_inputs_reject_changed_start_and_out_of_range_nominal():
    offsets=np.zeros((7,3));offsets[0,1]=1e-7
    with pytest.raises(ValueError,match="initial requested"):
        commands_from_robot_model(np.zeros((6,7),np.float32),offsets,LinearPredictor())
    nominal=np.zeros((6,7),np.float32);nominal[2,0]=1.01
    with pytest.raises(ValueError,match="nominal exceeds"):
        commands_from_robot_model(nominal,np.zeros((7,3)),LinearPredictor())


def test_solver_failure_preserves_trace_and_input_identity():
    class BrokenPredictor(LinearPredictor):
        def predict(self,commands):
            if self.calls>2:raise RuntimeError("synthetic prediction failure")
            return super().predict(commands)
    offsets=np.zeros((7,3));offsets[1:,0]=.001
    with pytest.raises(ControllerInverseFailure) as caught:
        commands_from_robot_model(np.zeros((6,7),np.float32),offsets,BrokenPredictor())
    receipt=caught.value.receipt
    assert not receipt["passed"] and receipt["optimizer_trace"]
    assert receipt["robot_input_sha256"]=="current-state-input"
    assert "synthetic prediction failure" in receipt["rejection_reason"]


def test_environment_body_is_forbidden_before_model_construction():
    with pytest.raises(ValueError,match="environment bodies forbidden"):
        robot_only_xml({"bodies":[{"name":"SquareNut_main"}]})


def test_missing_native_fluid_metadata_is_rejected_before_construction():
    with pytest.raises(ValueError,match="native static fluid parameters"):
        inputs_from_robot_receipt({"schema":"dml-current-robot-dynamics-v1",
                                  "simulator_options":{"timestep":.002}})


def test_serialized_fluid_model_reproduces_passive_force_independently():
    mujoco=pytest.importorskip("mujoco")
    metadata={"bodies":[{"id":1,"name":"robot_test","parent":0,"pos":[0,0,0],
        "quat_wxyz":[1,0,0,0],"mass":1.,"ipos":[0,0,0],"iquat_wxyz":[1,0,0,0],
        "inertia":[.1,.1,.1]}],"joints":[{"bodyid":1,"name":"robot_joint","type":3,
        "pos":[0,0,0],"axis":[0,0,1],"qpos0":0.,"limited":False,"range":[-10,10],
        "damping":.1,"armature":0.,"frictionloss":0.}],"sites":[],"actuators":[],
        "option":{"timestep":.002,"gravity":[0,0,-9.81],"integrator":0,
                  "density":1.2,"viscosity":2e-5,"wind":[0,0,0]}}
    imported=mujoco.MjModel.from_xml_string(robot_only_xml(metadata))
    direct=mujoco.MjModel.from_xml_string('<mujoco><option density="1.2" viscosity="0.00002"/>'
        '<worldbody><body><inertial pos="0 0 0" mass="1" diaginertia=".1 .1 .1"/>'
        '<joint type="hinge" axis="0 0 1" damping=".1"/></body></worldbody></mujoco>')
    states=[]
    for m in (imported,direct):
        d=mujoco.MjData(m);d.qvel[:]=1.;mujoco.mj_forward(m,d);states.append(d)
    assert np.max(abs(states[0].qfrc_fluid))>0
    np.testing.assert_array_equal(states[0].qfrc_passive,states[1].qfrc_passive)
    np.testing.assert_array_equal(states[0].qfrc_fluid,states[1].qfrc_fluid)
