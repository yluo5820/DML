"""Pure motion-family and command-bridge contracts for the refinement pilot.

This module performs no planning, simulation, scoring, or outcome selection.
Offsets and measured positions are expressed in the *same controller base
frame*.  The feedforward bridge is an approximation to achieved-position OSC;
these algebraic checks do not certify its physical tracking.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np


FAMILIES = ("endpoint", "bend")
RMS_RADII_M = (0.0025, 0.005)
HORIZON = 6


def _horizon(value: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 2:
        raise ValueError("horizon must be an integer of at least two commands")
    return int(value)


def _positions(value, name: str, shape=None) -> np.ndarray:
    raw = np.asarray(value)
    if raw.dtype.kind not in "fi" or raw.ndim != 2 or raw.shape[1] != 3 or len(raw) < 2:
        raise ValueError(f"{name} must be a real (H+1, 3) array")
    result = raw.astype(np.float64)
    if not np.isfinite(result).all() or (shape is not None and result.shape != shape):
        raise ValueError(f"{name} has nonfinite values or an incompatible shape")
    return result


def family_basis(family: str, horizon: int = HORIZON) -> np.ndarray:
    """Return H+1 knots, zero at the start and unit RMS over knots 1..H.

    The endpoint family is a smoothstep ramp.  The bend family has a zero
    terminal correction and a central peak.  Normalization is discrete at the
    command times, not over an unrelated dense visualization grid.
    """
    horizon = _horizon(horizon)
    s = np.arange(horizon + 1, dtype=np.float64) / horizon
    if family == "endpoint":
        basis = s * s * (3.0 - 2.0 * s)
    elif family == "bend":
        basis = 16.0 * s * s * (1.0 - s) ** 2
    else:
        raise ValueError(f"Unknown refinement family: {family!r}")
    basis /= np.sqrt(np.mean(np.square(basis[1:])))
    return basis


def refinement_specs() -> list[dict]:
    """Return the complete deterministic 18-slot logical bank description.

    Slot multiplicity is intentional: failed construction can fall back to
    nominal, but must not silently disappear from the uniform-selection bank.
    """
    specs = [
        {"slot": 0, "name": "nominal", "family": "nominal", "axis": None, "sign": 0, "rms_m": 0.0},
        {"slot": 1, "name": "neutral_replan", "family": "neutral", "axis": None, "sign": 0, "rms_m": 0.0},
    ]
    for family in FAMILIES:
        for radius in RMS_RADII_M:
            for axis, axis_name in enumerate(("x", "y")):
                for sign in (-1, 1):
                    specs.append({
                        "slot": len(specs),
                        "name": f"{family}_{'minus' if sign < 0 else 'plus'}_{axis_name}_{radius * 1000:g}mm_rms",
                        "family": family,
                        "axis": axis,
                        "sign": sign,
                        "rms_m": radius,
                    })
    return specs


def requested_offsets(spec: Mapping, horizon: int = HORIZON) -> np.ndarray:
    """Construct one requested displacement profile, including its zero start."""
    horizon = _horizon(horizon)
    if not isinstance(spec, Mapping):
        raise ValueError("spec must be a mapping")
    family = spec.get("family")
    axis, sign, radius = spec.get("axis"), spec.get("sign"), spec.get("rms_m")
    if family in ("nominal", "neutral"):
        if axis is not None or sign != 0 or radius != 0.0:
            raise ValueError("nominal and neutral descriptors require zero displacement")
        return np.zeros((horizon + 1, 3), dtype=np.float64)
    if family not in FAMILIES:
        raise ValueError("unknown refinement family")
    if isinstance(axis, (bool, np.bool_)) or axis not in (0, 1):
        raise ValueError("the frozen pilot uses only base x/y displacement")
    if isinstance(sign, (bool, np.bool_)) or sign not in (-1, 1):
        raise ValueError("sign must be minus or plus one")
    if isinstance(radius, (bool, np.bool_)) or not np.isscalar(radius):
        raise ValueError("rms_m must be a finite positive scalar")
    try:
        radius = float(radius)
    except (TypeError, ValueError) as error:
        raise ValueError("rms_m must be a finite positive scalar") from error
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("rms_m must be finite and positive")
    offsets = np.zeros((horizon + 1, 3), dtype=np.float64)
    offsets[:, int(axis)] = int(sign) * radius * family_basis(family, horizon)
    return offsets


def _commands(value, name: str = "commands") -> np.ndarray:
    result = np.asarray(value)
    if result.dtype.kind != "f" or result.ndim != 2 or result.shape[1] != 7 or len(result) < 1:
        raise ValueError(f"{name} must be a floating (H, 7) array")
    if not np.isfinite(result).all():
        raise ValueError(f"{name} contains nonfinite values")
    return result


def _translation_scale(value) -> np.ndarray:
    scale = np.asarray(value, dtype=np.float64)
    if scale.ndim == 0:
        scale = np.full(3, float(scale))
    elif scale.shape == (3, 3):
        if not np.array_equal(scale, np.diag(np.diag(scale))):
            raise ValueError("translation scaling must be diagonal; rotate into the base frame first")
        scale = np.diag(scale)
    if scale.shape != (3,) or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("translation_scale must contain three finite positive diagonal scales")
    return scale


def command_bounds_report(commands, lower=-1.0, upper=1.0) -> dict:
    """Report all out-of-bounds command entries without altering any value."""
    commands = _commands(commands)
    lower, upper = np.asarray(lower, dtype=np.float64), np.asarray(upper, dtype=np.float64)
    if lower.shape not in ((), (7,)) or upper.shape not in ((), (7,)):
        raise ValueError("command bounds must be scalar or seven-dimensional")
    if not np.isfinite(lower).all() or not np.isfinite(upper).all() or np.any(lower >= upper):
        raise ValueError("command bounds must be finite and strictly ordered")
    bad = (commands < lower) | (commands > upper)
    return {
        "passed": not bool(np.any(bad)),
        "out_of_bounds": np.argwhere(bad).tolist(),
        "out_of_bounds_count": int(np.count_nonzero(bad)),
        "minimum": float(np.min(commands)),
        "maximum": float(np.max(commands)),
        "clipped": False,
    }


def commands_from_offsets(nominal, offsets, translation_scale, *, lower=-1.0, upper=1.0) -> tuple[np.ndarray, dict]:
    """Return a proposed fixed chunk and validation receipt; never clip.

    u'_k,xyz = u^0_k,xyz + (d_(k+1) - d_k) / translation_scale.

    Rotation/gripper channels and the original floating dtype are preserved.
    The caller must check report['passed'] and explicitly handle a rejected
    proposal.  A zero-offset request is an exact copy of nominal, including
    signed-zero bits.  This does not replace a separately recorded neutral
    optimizer replan: if that replan moves the reference, pass its actual d.
    """
    nominal = _commands(nominal, "nominal")
    offsets = _positions(offsets, "offsets", (len(nominal) + 1, 3))
    if np.any(offsets[0] != 0):
        raise ValueError("the initial offset must be exactly zero")
    scale = _translation_scale(translation_scale)
    commands = nominal.copy()
    unrounded = nominal.astype(np.float64)
    if np.any(offsets != 0):
        with np.errstate(over="ignore", invalid="ignore"):
            unrounded[:, :3] += np.diff(offsets, axis=0) / scale
            commands[:, :3] = unrounded[:, :3].astype(nominal.dtype)
        if not np.isfinite(unrounded).all() or not np.isfinite(commands).all():
            raise ValueError("command conversion overflowed")
    report = command_bounds_report(commands, lower, upper)
    before_rounding = command_bounds_report(unrounded, lower, upper)
    report.update({
        "passed": report["passed"] and before_rounding["passed"],
        "unrounded_out_of_bounds": before_rounding["out_of_bounds"],
        "unrounded_out_of_bounds_count": before_rounding["out_of_bounds_count"],
        "rounding_max_abs": float(np.max(np.abs(commands[:, :3].astype(np.float64) - unrounded[:, :3]))),
        "dtype": commands.dtype.str,
        "translation_scale": scale.tolist(),
        "zero_offset_bypass": not bool(np.any(offsets != 0)),
        "rotation_gripper_bytes_preserved": commands[:, 3:].tobytes() == nominal[:, 3:].tobytes(),
        "physical_tracking_verified": False,
    })
    return commands, report


def commands_from_offsets_response_model(
    nominal, offsets, translation_scale, *, stiffness=150.0,
    control_period=0.05, damping_ratio=1.0, lower=-1.0, upper=1.0,
) -> tuple[np.ndarray, dict]:
    """Invert an unfitted, critically damped achieved-goal OSC approximation.

    This is a distinct engineering bridge, not a fitted correction to the
    direct-offset bridge.  Each axis assumes x'' + 2*sqrt(kp)*x' + kp*x =
    kp*goal during a command, with an achieved-position goal update.  The
    residual between revised and nominal tool motion starts at zero position
    and velocity.  If the current residual is d_k, an extra goal displacement
    delta yields d_(k+1)-d_k = A*delta + B*v_k.  Solving this and propagating
    the model velocity supplies a fixed open-loop command chunk.

    Stiffness must be the verified *acceleration* gain (scalar or three axes).
    Only critical damping is implemented.  Contact, rotational/null-space
    coupling, varying inertia compensation, and torque saturation are absent
    from this approximation; physical tracking must still pass independent
    simulator checks.  No outcomes or measured tracking enter this function.
    """
    nominal = _commands(nominal, "nominal")
    offsets = _positions(offsets, "offsets", (len(nominal) + 1, 3))
    if np.any(offsets[0] != 0):
        raise ValueError("the initial offset must be exactly zero")
    scale = _translation_scale(translation_scale)
    kp = np.asarray(stiffness)
    if kp.dtype.kind not in "fi" or kp.shape not in ((), (3,)):
        raise ValueError("stiffness must be a finite positive scalar or three-vector")
    kp = np.broadcast_to(kp.astype(np.float64), (3,)).copy()
    if not np.isfinite(kp).all() or np.any(kp <= 0):
        raise ValueError("stiffness must be finite and positive")
    if isinstance(control_period, (bool, np.bool_)) or not np.isscalar(control_period):
        raise ValueError("control_period must be a finite positive scalar")
    period = float(control_period)
    if not np.isfinite(period) or period <= 0:
        raise ValueError("control_period must be finite and positive")
    if isinstance(damping_ratio, (bool, np.bool_)) or not np.isscalar(damping_ratio) or damping_ratio != 1.0:
        raise ValueError("this response model requires critical damping_ratio=1")

    omega = np.sqrt(kp)
    wdt = omega * period
    decay = np.exp(-wdt)
    a = -np.expm1(-wdt) - wdt * decay
    b = period * decay
    c = kp * period * decay
    d = (1.0 - wdt) * decay
    if not np.isfinite(np.stack((a, b, c, d))).all() or np.any(a <= 0):
        raise ValueError("response-model inversion is numerically unresolved")
    extra_goal = np.empty((len(nominal), 3), dtype=np.float64)
    velocities = np.zeros((len(nominal) + 1, 3), dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for k, desired_step in enumerate(np.diff(offsets, axis=0)):
            extra_goal[k] = (desired_step - b * velocities[k]) / a
            velocities[k + 1] = c * extra_goal[k] + d * velocities[k]
    if not np.isfinite(extra_goal).all() or not np.isfinite(velocities).all():
        raise ValueError("response-model inversion overflowed")
    zero = not bool(np.any(offsets != 0))
    commands = nominal.copy()
    unrounded = nominal.astype(np.float64)
    if not zero:
        with np.errstate(over="ignore", invalid="ignore"):
            unrounded[:, :3] += extra_goal / scale
            commands[:, :3] = unrounded[:, :3].astype(nominal.dtype)
        if not np.isfinite(unrounded).all() or not np.isfinite(commands).all():
            raise ValueError("command conversion overflowed")
    report = command_bounds_report(commands, lower, upper)
    before_rounding = command_bounds_report(unrounded, lower, upper)
    report.update({
        "passed": report["passed"] and before_rounding["passed"],
        "unrounded_out_of_bounds": before_rounding["out_of_bounds"],
        "unrounded_out_of_bounds_count": before_rounding["out_of_bounds_count"],
        "rounding_max_abs": float(np.max(np.abs(commands[:, :3].astype(np.float64) - unrounded[:, :3]))),
        "dtype": commands.dtype.str,
        "translation_scale": scale.tolist(),
        "zero_offset_bypass": zero,
        "rotation_gripper_bytes_preserved": commands[:, 3:].tobytes() == nominal[:, 3:].tobytes(),
        "physical_tracking_verified": False,
        "response_model": {
            "type": "critical_damped_achieved_goal_v1",
            "stiffness": kp.tolist(),
            "control_period_seconds": period,
            "damping_ratio": 1.0,
            "fitted_from_tracking": False,
            "extra_goal_displacement_m": extra_goal.tolist(),
            "model_predicted_residual_velocity_m_s": velocities.tolist(),
            "coefficients": {key: value.tolist() for key, value in zip("ABCD", (a, b, c, d))},
        },
    })
    return commands, report


def command_representatives(bank: Sequence[np.ndarray] | np.ndarray) -> list[int]:
    """Map every logical slot to the first bit-identical executable chunk.

    Shape and dtype are part of the identity.  Signed zeros and adjacent
    floating values remain distinct.  The returned map never removes slots.
    """
    seen: dict[tuple, int] = {}
    representatives = []
    for slot, commands in enumerate(bank):
        commands = _commands(commands)
        key = (commands.dtype.str, commands.shape, commands.tobytes(order="C"))
        representatives.append(seen.setdefault(key, slot))
    return representatives


def tracking_metrics(achieved, nominal_achieved, requested) -> dict:
    """Describe paired offset tracking; impose no post-hoc pass threshold.

    Inputs include the common start at knot zero and share a frame.  RMS
    means root mean squared vector norm over command knots 1..H.  Gain is
    least-squares projection onto the requested displacement profile.  Sign
    agreement counts nonzero requested scalar coordinates; zero achieved
    offsets count as disagreements.  Undefined ratios are None, not NaN.
    """
    achieved = _positions(achieved, "achieved")
    nominal = _positions(nominal_achieved, "nominal_achieved", achieved.shape)
    requested = _positions(requested, "requested", achieved.shape)
    if np.any(requested[0] != 0):
        raise ValueError("the initial requested offset must be exactly zero")
    actual = achieved - nominal
    a, r = actual[1:], requested[1:]
    error = a - r
    rms = lambda x: float(np.sqrt(np.mean(np.sum(np.square(x), axis=1))))
    energy = float(np.sum(np.square(r)))
    active = r != 0
    agreements = int(np.count_nonzero((np.sign(a) == np.sign(r)) & active))
    n_active = int(np.count_nonzero(active))
    gain = float(np.sum(a * r) / energy) if energy else None
    orthogonal = a - gain * r if gain is not None else a
    requested_rms = rms(r)
    error_rms = rms(error)
    return {
        "command_knots": len(a),
        "requested_rms_m": requested_rms,
        "achieved_rms_m": rms(a),
        "error_rms_m": error_rms,
        "relative_error_rms": error_rms / requested_rms if requested_rms else None,
        "gain": gain,
        "orthogonal_error_rms_m": rms(orthogonal),
        "sign_agreements": agreements,
        "sign_denominator": n_active,
        "sign_agreement": agreements / n_active if n_active else None,
        "requested_peak_m": float(np.max(np.linalg.norm(r, axis=1))),
        "achieved_peak_m": float(np.max(np.linalg.norm(a, axis=1))),
        "requested_endpoint_m": requested[-1].tolist(),
        "achieved_endpoint_m": actual[-1].tolist(),
        "endpoint_error_m": float(np.linalg.norm(error[-1])),
        "endpoint_residual_m": float(np.linalg.norm(actual[-1])),
        "initial_pair_discrepancy_m": float(np.linalg.norm(actual[0])),
    }
