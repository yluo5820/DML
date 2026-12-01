#!/usr/bin/env python3
"""Verified interface to the isolated, pinned GTDynamics kinematic backend.

The optimizer uses real upstream GTDynamics revolute-joint kinematics and joint
limit factors. Tracking and smoothing objectives are project-specific GTSAM
factors. It is not a contact/dynamics optimizer or a guarantee that OSC execution
will track its output. Geometry must come from the actual simulator model.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import time
from typing import Any, Mapping

import numpy as np

GTDYNAMICS_REVISION = "6e8347469d7619c963e9c6adfa597bd3c29f2482"
GTSAM_REVISION = "43ed4c07232375d5ac8ac9399e7f0f6cc09df453"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BINARY = (ROOT / "runs/policy-refinement-2026-12-01-engineering/"
                  "dependencies/install/bin/gtdynamics_refinement")
DEFAULT_WEIGHTS = {
    "position_sigma_m": 0.001,
    "orientation_sigma_rad": 0.02,
    "joint_reference_sigma_rad": 0.2,
    "deviation_second_difference_sigma_rad": 0.05,
    "joint_limit_sigma_rad": 0.0001,
    "max_iterations": 80,
    "relative_absolute_error_tolerance": 1e-9,
}
GEOMETRY_SHAPES = {
    "link_poses_zero": (8, 4, 4),
    "joint_poses_zero": (7, 4, 4),
    "joint_axes": (7, 3),
    "tool_in_last_link": (4, 4),
    "qpos_reference": (7,),
    "joint_lower": (7,),
    "joint_upper": (7,),
}


def geometry_from_mujoco_receipt(receipt: Mapping[str, Any], *,
                                 site_name: str = "gripper0_right_grip_site") -> dict[str, Any]:
    """Convert actual MuJoCo fixed transforms into GTDynamics link frames.

    The seven scalar hinge joints must form a serial chain. Link frames are
    used as kinematic frames (not inertial CoMs); only kinematics is computed.
    All external poses are expressed in the original controller's base frame.
    """
    def transform(pos: Any, quat: Any) -> np.ndarray:
        q = _array(quat, (4,), "quaternion_wxyz")
        if abs(np.linalg.norm(q)-1) > 1e-8:
            raise ValueError("MuJoCo body quaternion is not unit")
        w, x, y, z = q / np.linalg.norm(q)
        rotation = np.array([
            [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
            [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
            [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
        ])
        t = np.eye(4)
        t[:3, :3] = rotation
        t[:3, 3] = _array(pos, (3,), "position")
        return t

    bodies = {int(b["id"]): b for b in receipt["bodies"]}
    world_poses: dict[int, np.ndarray] = {0: np.eye(4)}
    def world_pose(body_id: int) -> np.ndarray:
        if body_id not in world_poses:
            b = bodies[body_id]
            world_poses[body_id] = world_pose(int(b["parent"])) @ transform(b["pos"], b["quat_wxyz"])
        return world_poses[body_id]

    joints_by_name = {j["name"]: j for j in receipt["joints"]}
    joints = [joints_by_name[name] for name in receipt["robot_joint_names"]]
    if len(joints) != 7 or any(j["type"] != 3 or not j["limited"] for j in joints):
        raise ValueError("expected seven limited MuJoCo hinge joints")
    child_ids = [int(j["bodyid"]) for j in joints]
    chain_ids = [int(bodies[child_ids[0]]["parent"]), *child_ids]
    if any(int(bodies[child_ids[i]]["parent"]) != chain_ids[i] for i in range(7)):
        raise ValueError("joint bodies do not form the required serial chain")
    base_to_world = np.eye(4)
    base_to_world[:3, :3] = _array(receipt["controller"]["origin_ori"], (3, 3), "origin_ori")
    base_to_world[:3, 3] = _array(receipt["controller"]["origin_pos"], (3,), "origin_pos")
    world_to_base = np.linalg.inv(base_to_world)
    link_poses = np.array([world_to_base @ world_pose(i) for i in chain_ids])
    joint_poses = []
    for j in joints:
        joint_in_body = np.eye(4)
        joint_in_body[:3, 3] = j["pos"]
        joint_poses.append(world_to_base @ world_pose(int(j["bodyid"])) @ joint_in_body)
    site = next(s for s in receipt["sites"] if s["name"] == site_name)
    ancestor = int(site["bodyid"])
    while ancestor != chain_ids[-1] and ancestor:
        if any(int(j["bodyid"]) == ancestor for j in receipt["joints"]):
            raise ValueError("moving joint lies between final arm link and tool site")
        ancestor = int(bodies[ancestor]["parent"])
    if ancestor != chain_ids[-1]:
        raise ValueError("tool site does not descend from final arm link")
    tool_world = world_pose(int(site["bodyid"])) @ transform(site["pos"], site["quat_wxyz"])
    tool = np.linalg.inv(world_pose(chain_ids[-1])) @ tool_world
    return {
        "link_poses_zero": link_poses,
        "joint_poses_zero": np.array(joint_poses),
        "joint_axes": np.array([j["axis"] for j in joints]),
        "tool_in_last_link": tool,
        "qpos_reference": np.array([j["qpos0"] for j in joints]),
        "joint_lower": np.array([j["range"][0] for j in joints]),
        "joint_upper": np.array([j["range"][1] for j in joints]),
    }


def _array(value: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    out = np.asarray(value, dtype=np.float64)
    if out.shape != shape or not np.isfinite(out).all():
        raise ValueError(f"{name}: expected finite array of shape {shape}")
    return out


def _poses(value: np.ndarray, name: str) -> None:
    poses = value.reshape(-1, 4, 4)
    if not np.allclose(poses[:, 3, :], [0, 0, 0, 1], atol=1e-12, rtol=0):
        raise ValueError(f"{name}: malformed homogeneous transform")
    rotations = poses[:, :3, :3]
    if (not np.allclose(rotations.swapaxes(-1, -2) @ rotations,
                        np.eye(3), atol=1e-8, rtol=0)
            or not np.allclose(np.linalg.det(rotations), 1., atol=1e-8, rtol=0)):
        raise ValueError(f"{name}: rotation must be orthonormal, right handed")


def _run(geometry: Mapping[str, Any], q_reference: Any, targets: Any,
         *, binary: str | Path | None, weights: Mapping[str, Any] | None,
         mode: str) -> dict[str, Any]:
    geom = {name: _array(geometry[name], shape, name)
            for name, shape in GEOMETRY_SHAPES.items()}
    for name in ("link_poses_zero", "joint_poses_zero", "tool_in_last_link"):
        _poses(geom[name], name)
    if not np.allclose(np.linalg.norm(geom["joint_axes"], axis=1), 1., atol=1e-10, rtol=0):
        raise ValueError("joint_axes must have unit norm in each joint frame")
    if not np.all(geom["joint_lower"] < geom["joint_upper"]):
        raise ValueError("joint limits must define nonempty intervals")
    ref = _array(q_reference, (7, 7), "q_reference")
    target = _array(targets, (7, 4, 4), "targets")
    _poses(target, "targets")
    config = dict(DEFAULT_WEIGHTS)
    if weights is not None:
        if set(weights) - set(config):
            raise ValueError("unrecognized objective configuration")
        config.update(weights)
    if any(not np.isfinite(v) or v <= 0 for v in config.values()):
        raise ValueError("all objective scales and budgets must be finite positive")
    if int(config["max_iterations"]) != config["max_iterations"]:
        raise ValueError("max_iterations must be an integer")
    executable = Path(binary) if binary is not None else DEFAULT_BINARY
    if not executable.is_file():
        raise FileNotFoundError(f"Build the pinned backend first: {executable}")
    blocks = ["DML_GTD_REFINEMENT_V1"]
    for data in [*geom.values(), ref, target, list(config.values())]:
        blocks.append(" ".join(format(float(v), ".17g") for v in np.asarray(data).flat))
    blocks.append(mode)
    payload = "\n".join(blocks) + "\n"
    started = time.monotonic()
    completed = subprocess.run([str(executable.resolve())], input=payload, text=True,
                               capture_output=True, check=False, timeout=120)
    elapsed = time.monotonic() - started
    if completed.returncode:
        raise RuntimeError(f"GTDynamics backend failed ({completed.returncode}): "
                           f"{completed.stderr.strip()}")
    lines = completed.stdout.splitlines()
    if not lines or lines[0] != "DML_GTD_REFINEMENT_RESULT_V1":
        raise RuntimeError("Unexpected GTDynamics response version")
    numbers = np.fromstring(" ".join(lines[1:]), sep=" ")
    if numbers.shape != (4 + 49 + 112,) or not np.isfinite(numbers).all():
        raise RuntimeError("Malformed or nonfinite GTDynamics result")
    initial_error, final_error, iterations, jac_error = numbers[:4]
    q_path = numbers[4:53].reshape(7, 7)
    tool_poses = numbers[53:].reshape(7, 4, 4)
    if not np.array_equal(q_path[0], ref[0]):
        raise RuntimeError("Fixed initial joint state changed")
    if jac_error > 2e-6:
        raise RuntimeError(f"Analytic tracking Jacobian check failed: {jac_error}")
    position_error = np.linalg.norm(tool_poses[:, :3, 3] - target[:, :3, 3], axis=1)
    relative_rotations = target[:, :3, :3].swapaxes(-1, -2) @ tool_poses[:, :3, :3]
    orientation_error = np.arccos(np.clip((np.trace(relative_rotations, axis1=1, axis2=2)-1)/2, -1, 1))
    violation = np.maximum(np.maximum(geom["joint_lower"]-q_path, q_path-geom["joint_upper"]), 0.)
    return {
        "q_path": q_path,
        "tool_poses": tool_poses,
        "receipt": {
            "backend": "pinned_gtdynamics_joint_kinematics_with_gtsam_lm",
            "gtdynamics_revision": GTDYNAMICS_REVISION,
            "gtsam_revision": GTSAM_REVISION,
            "scope": "kinematics only; project tracking/smoothing graph; no collision/contact/dynamics guarantee",
            "operation": mode,
            "binary_sha256": hashlib.sha256(executable.read_bytes()).hexdigest(),
            "request_sha256": hashlib.sha256(payload.encode()).hexdigest(),
            "weights": config,
            "initial_objective": float(initial_error),
            "final_objective": float(final_error),
            "iterations": int(iterations),
            "iteration_cap_reached": bool(iterations >= config["max_iterations"]),
            "analytic_jacobian_max_abs_error": float(jac_error),
            "position_error_m": position_error.tolist(),
            "orientation_error_rad": orientation_error.tolist(),
            "max_joint_limit_violation_rad": float(violation.max()),
            "q0_exact": True,
            "elapsed_seconds": elapsed,
        },
    }


def solve_refinement(geometry: Mapping[str, Any], q_reference: Any,
                     target_positions: Any, target_rotations: Any, *,
                     binary: str | Path | None = None,
                     weights: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Optimize seven reference knots; the first measured joint state is fixed.

    Geometry link/joint rest poses use one common frame and qpos_reference is
    the numerical joint position at that rest pose. Joint axes use the supplied
    joint frames. Positions/rotations must use that same common frame. No
    observed continuation, detector score, or success label is accepted.
    """
    targets = np.tile(np.eye(4), (7, 1, 1))
    targets[:, :3, 3] = _array(target_positions, (7, 3), "target_positions")
    targets[:, :3, :3] = _array(target_rotations, (7, 3, 3), "target_rotations")
    return _run(geometry, q_reference, targets, binary=binary, weights=weights, mode="solve")


def forward_kinematics(geometry: Mapping[str, Any], q_path: Any, *,
                       binary: str | Path | None = None) -> dict[str, Any]:
    """Evaluate real upstream GTDynamics FK for seven joint configurations."""
    return _run(geometry, q_path, np.tile(np.eye(4), (7, 1, 1)),
                binary=binary, weights=None, mode="fk")


def causal_refinement_bank(geometry: Mapping[str, Any], q0: Any,
                           nominal_commands: Any, *,
                           binary: str | Path | None = None) -> dict[str, Any]:
    """Build the complete frozen bank without future state/outcome inputs.

    The desired nominal reference assumes each OSC target is attained before
    the next command. Actual OSC uses achieved-state delta targets; therefore
    this is an explicit quasistatic approximation, not an executed rollout.
    Raw nominal is returned unchanged and must bypass planning at execution.
    No failed proposal is discarded, repaired, or silently replaced here.
    """
    from dml_pilot.policy_refinement import refinement_specs, requested_offsets
    current = _array(q0, (7,), "q0")
    raw = np.asarray(nominal_commands)
    if raw.dtype.kind != "f" or raw.shape != (6, 7) or not np.isfinite(raw).all():
        raise ValueError("nominal_commands must be finite floating 6-by-7 commands")
    if np.any(np.abs(raw) > 1.):
        raise ValueError("nominal commands exceed native bounds; do not silently clip the causal reference")
    repeated = np.tile(current, (7, 1))
    initial_fk = forward_kinematics(geometry, repeated, binary=binary)["tool_poses"]
    desired = initial_fk.copy()
    desired[1:, :3, 3] += np.cumsum(0.05 * raw[:, :3].astype(np.float64), axis=0)
    for k, command in enumerate(raw):
        delta = 0.5 * command[3:6].astype(np.float64)
        angle = np.linalg.norm(delta)
        if angle == 0:
            rotation = np.eye(3)
        else:
            x, y, z = delta / angle
            cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
            rotation = np.eye(3)+np.sin(angle)*cross+(1-np.cos(angle))*(cross@cross)
        desired[k+1, :3, :3] = rotation @ desired[k, :3, :3]
    reconstruction = solve_refinement(geometry, repeated,
        desired[:, :3, 3], desired[:, :3, :3], binary=binary)
    qref = reconstruction["q_path"]
    reference_poses = reconstruction["tool_poses"]
    proposals = []
    for spec in refinement_specs()[1:]:
        offset = requested_offsets(spec)
        target_positions = reference_poses[:, :3, 3] + offset
        result = solve_refinement(geometry, qref, target_positions,
                                  reference_poses[:, :3, :3], binary=binary)
        optimized_offsets = result["tool_poses"][:, :3, 3]-reference_poses[:, :3, 3]
        if np.any(optimized_offsets[0] != 0.):
            raise RuntimeError("refinement changed fixed knot-zero tool pose")
        proposals.append({
            "spec": spec,
            "requested_offsets": offset,
            "target_positions": target_positions,
            "target_rotations": reference_poses[:, :3, :3].copy(),
            "optimized_offsets": optimized_offsets,
            "q_path": result["q_path"],
            "tool_poses": result["tool_poses"],
            "receipt": result["receipt"],
        })
    return {
        "nominal_commands": raw.copy(),
        "nominal_bytes_preserved": raw.tobytes()==raw.copy().tobytes(),
        "desired_nominal_poses": desired,
        "reconstructed_nominal_q_path": qref,
        "reconstructed_nominal_tool_poses": reference_poses,
        "nominal_reconstruction_receipt": reconstruction["receipt"],
        "proposals": proposals,
        "causal_contract": {
            "inputs": ["current measured q0", "actual static robot geometry", "frozen nominal six-command chunk"],
            "reference": "quasistatic cumulative native base-frame deltas, not predicted or observed execution",
            "orientation_rule": "Exp(0.5*u_rot) @ previous_base_orientation",
            "position_rule": "previous_base_position + 0.05*u_xyz",
            "dt_seconds": 0.05,
            "future_observations_or_outcomes_used": False,
            "candidate_count_including_original_nominal": 18,
            "objective": dict(DEFAULT_WEIGHTS),
            "neutral_target": "reconstructed nominal FK with reconstructed nominal q as regularizer",
            "output_offsets_relative_to": "reconstructed nominal FK",
            "silent_fallback": False,
            "execution_tracking_verified": False,
        },
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--binary", type=Path)
    args = parser.parse_args()
    request = json.loads(args.input.read_text())
    result = solve_refinement(**request, binary=args.binary)
    result["q_path"] = result["q_path"].tolist()
    result["tool_poses"] = result["tool_poses"].tolist()
    args.output.write_text(json.dumps(result, indent=2) + "\n")
