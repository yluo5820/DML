#!/usr/bin/env python3
"""Engineering verification only: no simulator continuation or outcomes.

Independent NumPy MuJoCo-body-tree FK versus upstream GTDynamics FK, analytic
derivatives versus finite differences, neutral invariance, and both fixed
Cartesian reference families. Uses a saved excluded engineering model receipt.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from gtdynamics_refinement_backend import (
    geometry_from_mujoco_receipt, forward_kinematics, solve_refinement,
    causal_refinement_bank, DEFAULT_WEIGHTS,
)


def independent_fk(receipt, q):
    """Direct MuJoCo body recursion, not GTDynamics link/screw conventions."""
    bodies = {b["id"]: b for b in receipt["bodies"]}
    selected = {n: float(v) for n, v in zip(receipt["robot_joint_names"], q)}
    joints = {j["bodyid"]: j for j in receipt["joints"] if j["name"] in selected}
    def transform(pos, quat):
        # Quaternion vector formula independent of the wrapper matrix entries.
        quat = np.asarray(quat, dtype=float)
        quat = quat / np.linalg.norm(quat)
        w, v = quat[0], quat[1:]
        cross = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        result = np.eye(4)
        result[:3,:3] = (w*w-v@v)*np.eye(3)+2*np.outer(v,v)+2*w*cross
        result[:3,3] = pos
        return result
    values = {0: np.eye(4)}
    def body_pose(i):
        if i not in values:
            b = bodies[i]
            T = body_pose(b["parent"]) @ transform(b["pos"],b["quat_wxyz"])
            if i in joints:
                j = joints[i]
                a = selected[j["name"]] - j["qpos0"]
                axis = np.asarray(j["axis"])
                anchor = np.asarray(j["pos"])
                motion = transform([0,0,0], [np.cos(a/2), *(axis*np.sin(a/2))])
                motion[:3,3] = anchor-motion[:3,:3]@anchor
                T = T @ motion
            values[i] = T
        return values[i]
    site = next(s for s in receipt["sites"] if s["name"]=="gripper0_right_grip_site")
    world = body_pose(site["bodyid"]) @ transform(site["pos"],site["quat_wxyz"])
    base = np.eye(4)
    base[:3,:3] = receipt["controller"]["origin_ori"]
    base[:3,3] = receipt["controller"]["origin_pos"]
    return np.linalg.solve(base,world)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--geometry-receipt", "--model", dest="model",required=True,type=Path,
                        help="Saved actual MuJoCo model receipt from an excluded engineering source")
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--binary",type=Path)
    parser.add_argument("--cached-screen", type=Path,
                        help="Optional existing engineering-screen directory containing source folders")
    parser.add_argument("--cached-sources", type=int, nargs="+", default=[66990,66991],
                        help="Engineering source folders checked when --cached-screen is supplied")
    args=parser.parse_args()
    if args.output.exists():
        parser.error(f"Refusing to overwrite existing verification output: {args.output}")
    if args.cached_screen and set(args.cached_sources) - {66990, 66991}:
        parser.error("Cached bank checks are restricted to excluded engineering sources 66990 and 66991")
    receipt=json.loads(args.model.read_text())
    geometry=geometry_from_mujoco_receipt(receipt)
    q0=np.asarray(receipt["joint_positions"])
    rng=np.random.default_rng(2026120101)
    configurations=np.vstack([q0, rng.uniform(geometry["joint_lower"],geometry["joint_upper"],(69,7))])
    max_fk_error=max_jacobian_error=0.
    for block in configurations.reshape(10,7,7):
        out=forward_kinematics(geometry,block,binary=args.binary)
        expected=np.array([independent_fk(receipt,q) for q in block])
        max_fk_error=max(max_fk_error,float(np.max(np.abs(out["tool_poses"]-expected))))
        max_jacobian_error=max(max_jacobian_error,out["receipt"]["analytic_jacobian_max_abs_error"])
        assert max_fk_error<2e-12
    qpath=np.tile(q0,(7,1))
    poses=forward_kinematics(geometry,qpath,binary=args.binary)["tool_poses"]
    neutral=solve_refinement(geometry,qpath,poses[:,:3,3],poses[:,:3,:3],binary=args.binary)
    assert np.array_equal(neutral["q_path"],qpath)
    assert np.array_equal(neutral["tool_poses"],poses)
    source_site=next(s for s in receipt["sites"] if s["name"]=="gripper0_right_grip_site")
    R=np.asarray(receipt["controller"]["origin_ori"])
    p=R.T@(np.asarray(source_site["world_pos"])-receipt["controller"]["origin_pos"])
    measured_error=float(np.max(np.abs(poses[0,:3,3]-p)))
    measured_rotation_error=float(np.max(np.abs(poses[0,:3,:3]-R.T@np.asarray(source_site["world_mat"]))))
    assert measured_error<2e-12 and measured_rotation_error<2e-12
    details=[]
    s=np.arange(7)/6
    for family,basis in (("endpoint",3*s*s-2*s*s*s),("bend",16*s*s*(1-s)*(1-s))):
        basis=basis/np.sqrt(np.mean(basis[1:]**2))
        for rms in (.0025,.005):
            for axis in (0,1):
                for sign in (-1,1):
                    target=poses[:,:3,3].copy()
                    target[:,axis]+=sign*rms*basis
                    result=solve_refinement(geometry,qpath,target,poses[:,:3,:3],binary=args.binary)
                    check=result["receipt"]
                    assert np.array_equal(result["q_path"][0],q0)
                    assert not check["iteration_cap_reached"]
                    assert check["final_objective"]<=check["initial_objective"]
                    assert check["max_joint_limit_violation_rad"]==0
                    assert max(check["position_error_m"])<1e-4
                    details.append({"family":family,"rms_m":rms,"axis":axis,"sign":sign,**check})
    cached_checks=[]
    if args.cached_screen:
        for source in args.cached_sources:
            directory=args.cached_screen/str(source)
            bank_file=directory/"locked-bank.npz"
            trace_file=directory/"forward-00.npz"
            with np.load(bank_file) as saved:
                nominal=saved["commands"][0].copy()
            # The saved trajectory contains later samples, but ONLY its common
            # initial measured q0 enters this constructor. No outcomes or later
            # observations are inputs to the causal bank.
            with np.load(trace_file) as saved:
                current_q=saved["joints"][0].copy()
            bank=causal_refinement_bank(geometry,current_q,nominal,binary=args.binary)
            assert len(bank["proposals"])==17
            assert bank["nominal_commands"].dtype==nominal.dtype
            assert bank["nominal_commands"].tobytes()==nominal.tobytes()
            for proposal in bank["proposals"]:
                check=proposal["receipt"]
                assert np.array_equal(proposal["q_path"][0],current_q)
                assert not check["iteration_cap_reached"]
                assert check["final_objective"]<=check["initial_objective"]+1e-20
                assert check["max_joint_limit_violation_rad"]==0
                assert max(check["position_error_m"])<1e-4
            cached_checks.append({
                "source":source,
                "nominal_input_file_sha256":hashlib.sha256(bank_file.read_bytes()).hexdigest(),
                "initial_q_input_file_sha256":hashlib.sha256(trace_file.read_bytes()).hexdigest(),
                "read_from_trace":"joints[0] only; later states and outcomes unused",
                "nominal_bytes_preserved":True,
                "causal_contract":bank["causal_contract"],
                "nominal_reconstruction":bank["nominal_reconstruction_receipt"],
                "neutral_max_offset_m":float(abs(bank["proposals"][0]["optimized_offsets"]).max()),
                "proposals":[{"spec":p["spec"],"receipt":p["receipt"]} for p in bank["proposals"]],
            })
    output={"passed":True,"model_sha256":hashlib.sha256(args.model.read_bytes()).hexdigest(),
      "scope":"engineering kinematics/optimization only, no rollout or continuation outcomes",
      "fk_configurations":70,"fk_max_matrix_abs_error":max_fk_error,
      "analytic_jacobian_max_abs_error":max_jacobian_error,
      "measured_site_max_position_abs_error_m":measured_error,
      "measured_site_max_rotation_abs_error":measured_rotation_error,
      "neutral_exact":True,"fixed_objective":DEFAULT_WEIGHTS,"refinements":details,
      "cached_causal_banks":cached_checks}
    # Exclusive creation also prevents a race after the initial existence check.
    with args.output.open("x") as stream:
        stream.write(json.dumps(output,indent=2)+"\n")
    print(json.dumps({k:v for k,v in output.items() if k not in {"refinements","cached_causal_banks"}},indent=2))
    print(f"Cached causal bank checks passed: {len(cached_checks)}")


if __name__=="__main__":main()
