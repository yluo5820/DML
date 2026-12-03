"""Bounded translation-only corrections for the first mechanism pilot.

Predictions use the official float32 (10, 10) layout. Only xyz in rows 1
through 8 is executable here; all other prediction bits are preserved.
"""

from __future__ import annotations

import numpy as np


_ENVELOPE = np.sin(np.pi * np.arange(1, 9, dtype=np.float64) / 9.0) ** 2
_AXES = {"x": 0, "y": 1, "z": 2}


def _prediction(value: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(value)
    if array.shape != (10, 10):
        raise ValueError(f"{name} must have shape (10, 10)")
    if array.dtype != np.dtype(np.float32):
        raise ValueError(f"{name} must have dtype float32")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def _vector(value: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(value)
    if array.shape != (3,) or array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a real numeric vector of shape (3,)")
    array = array.astype(np.float64, copy=True)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def _parameters(z: np.ndarray, limits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z_array = _vector(z, "z")
    limits_array = _vector(limits, "limits")
    if np.any(np.abs(z_array) > 1.0):
        raise ValueError("z must lie within [-1, 1]")
    if np.any(limits_array <= 0.0):
        raise ValueError("limits must be strictly positive")
    return z_array, limits_array


def _same_bits(left: np.ndarray, right: np.ndarray) -> bool:
    return bool(np.array_equal(left.view(np.uint32), right.view(np.uint32)))


def _expected_xyz(
    nominal: np.ndarray, z: np.ndarray, limits: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    residual = _ENVELOPE[:, None] * (limits * z)[None, :]
    with np.errstate(over="ignore", invalid="ignore"):
        xyz = (nominal[1:9, :3].astype(np.float64) + residual).astype(np.float32)
    if not np.isfinite(xyz).all():
        raise ValueError("correction must remain finite when rounded to float32")
    return xyz, residual


def correct_chunk(full: np.ndarray, z: np.ndarray, limits: np.ndarray) -> np.ndarray:
    """Return a copied chunk with a sine-squared xyz correction in rows 1:9.

    ``limits`` are positive xyz distances in meters and ``z`` lies in [-1, 1].
    The envelope at executable row j is sin²(pi*j/9), j=1,...,8. Arithmetic
    uses float64 before one float32 rounding. A zero z returns an exact copy,
    including signed zeros. Inputs are never mutated.
    """
    nominal = _prediction(full, "full")
    z_array, limits_array = _parameters(z, limits)
    corrected = nominal.copy()
    if np.any(z_array != 0.0):
        corrected[1:9, :3], _ = _expected_xyz(nominal, z_array, limits_array)
    return corrected


def geometric_probe(full: np.ndarray, axis: int | str, limits: np.ndarray) -> list[dict]:
    """Return nominal, minus-full, minus-half, plus-half, plus-full candidates.

    ``axis`` is 0, 1, 2, or the corresponding x, y, z label. Each candidate
    owns its prediction and z arrays, and candidate IDs do not depend on data.
    """
    if isinstance(axis, str):
        axis_index = _AXES.get(axis)
    elif isinstance(axis, (int, np.integer)) and not isinstance(axis, (bool, np.bool_)):
        axis_index = int(axis)
    else:
        axis_index = None
    if axis_index not in (0, 1, 2):
        raise ValueError("axis must be 0, 1, 2, 'x', 'y', or 'z'")

    nominal = _prediction(full, "full")
    _, limits_array = _parameters(np.zeros(3), limits)
    candidates = []
    for candidate_id, amplitude in (
        ("nominal", 0.0),
        ("minus_full", -1.0),
        ("minus_half", -0.5),
        ("plus_half", 0.5),
        ("plus_full", 1.0),
    ):
        z = np.zeros(3, dtype=np.float32)
        z[axis_index] = amplitude
        candidates.append(
            {
                "candidate_id": candidate_id,
                "z": z,
                "full_prediction": correct_chunk(nominal, z, limits_array),
            }
        )
    return candidates


def _rounding_tolerance(expected: np.ndarray) -> np.ndarray:
    """One float32 ULP, using the larger adjacent finite spacing per value.

    This covers rounding the requested displacement onto the absolute xyz
    coordinate, including subnormal coordinates and float32 bin boundaries.
    At the largest finite float32 value, use its finite neighbor's spacing.
    """
    expected64 = expected.astype(np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        below = np.nextafter(expected, np.float32(-np.inf)).astype(np.float64)
        above = np.nextafter(expected, np.float32(np.inf)).astype(np.float64)
    lower_gap = np.where(np.isfinite(below), expected64 - below, 0.0)
    upper_gap = np.where(np.isfinite(above), above - expected64, 0.0)
    return np.maximum(lower_gap, upper_gap)


def audit_correction(
    nominal: np.ndarray, candidate: np.ndarray, z: np.ndarray, limits: np.ndarray
) -> dict:
    """Validate a candidate and return JSON-serializable correction checks.

    Violations raise ValueError. Unexecuted rows, rotation, gripper, and an
    all-zero correction must match bitwise. Translation checks allow one
    float32 ULP at the expected absolute coordinate, explicitly accounting
    for rounding when adding a small displacement to that coordinate.
    """
    nominal_array = _prediction(nominal, "nominal")
    candidate_array = _prediction(candidate, "candidate")
    z_array, limits_array = _parameters(z, limits)
    if not _same_bits(nominal_array[[0, 9]], candidate_array[[0, 9]]):
        raise ValueError("unexecuted rows 0 and 9 must be bitwise unchanged")
    if not _same_bits(nominal_array[:, 3:], candidate_array[:, 3:]):
        raise ValueError("rotation and gripper must be bitwise unchanged")

    zero_correction = bool(np.all(z_array == 0.0))
    zero_equivalent = _same_bits(nominal_array, candidate_array) if zero_correction else None
    if zero_correction and not zero_equivalent:
        raise ValueError("zero correction must be bitwise identical to nominal")

    expected_xyz, expected_residual = _expected_xyz(nominal_array, z_array, limits_array)
    tolerance = _rounding_tolerance(expected_xyz)
    actual_residual = (
        candidate_array[1:9, :3].astype(np.float64)
        - nominal_array[1:9, :3].astype(np.float64)
    )
    if np.any(np.abs(actual_residual) > limits_array[None, :] + tolerance):
        raise ValueError("xyz residual exceeds limits plus float32 rounding tolerance")
    if np.any(np.abs(actual_residual - expected_residual) > tolerance):
        raise ValueError("xyz residual does not match the sine-squared correction envelope")

    return {
        "passed": True,
        "prediction_shape": [10, 10],
        "prediction_dtype": "float32",
        "finite": True,
        "unexecuted_rows_bitwise_equal": True,
        "rotation_gripper_bitwise_equal": True,
        "zero_correction": zero_correction,
        "zero_correction_bitwise_equal": zero_equivalent,
        "residual_within_limits": True,
        "envelope_matches": True,
        "z": z_array.tolist(),
        "limits_m": limits_array.tolist(),
        "max_abs_xyz_residual_m": np.max(np.abs(actual_residual), axis=0).tolist(),
        "float32_rounding_tolerance_ulps": 1,
        "max_float32_rounding_tolerance_m": float(np.max(tolerance)),
    }
