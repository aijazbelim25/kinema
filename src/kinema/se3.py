"""Rigid-body transforms in SE(3) and SO(3).

Conventions
-----------
* Rotations are 3x3 orthonormal matrices with ``det(R) == +1``.
* A transform is a 4x4 homogeneous matrix ``T = [[R, p], [0, 1]]``.
* Twists/velocities use the *spatial* convention ``xi = [rho, phi]`` where
  ``phi`` is the angular velocity and ``rho`` the linear part of the twist.
* All angles are radians.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = [
    "skew",
    "is_rotation",
    "so3_exp",
    "so3_log",
    "se3",
    "rotation",
    "translation",
    "se3_exp",
    "se3_log",
    "se3_inverse",
    "adjoint",
    "quat_to_rot",
    "rot_to_quat",
    "slerp",
    "euler_to_rot",
]

_EPS = 1e-12


# --------------------------------------------------------------------------- #
# basic helpers
# --------------------------------------------------------------------------- #
def skew(v: np.ndarray) -> np.ndarray:
    """Return the skew-symmetric matrix ``[v]_x`` such that ``[v]_x @ u == v x u``."""
    v = np.asarray(v, dtype=float).reshape(3)
    return np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ]
    )


def is_rotation(R: np.ndarray, tol: float = 1e-8) -> bool:
    """True when ``R`` is a valid rotation matrix within ``tol``."""
    R = np.asarray(R, dtype=float)
    if R.shape != (3, 3):
        return False
    return bool(np.allclose(R @ R.T, np.eye(3), atol=tol) and abs(np.linalg.det(R) - 1.0) < tol)


def se3(R: np.ndarray | None = None, p: np.ndarray | None = None) -> np.ndarray:
    """Assemble a 4x4 homogeneous transform from a rotation and a position."""
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = np.asarray(R, dtype=float)
    if p is not None:
        T[:3, 3] = np.asarray(p, dtype=float).reshape(3)
    return T


def rotation(R: np.ndarray) -> np.ndarray:
    """4x4 transform that carries only the rotation ``R``."""
    return se3(R=R, p=np.zeros(3))


def translation(p: np.ndarray) -> np.ndarray:
    """4x4 transform that carries only the translation ``p``."""
    return se3(p=p)


def se3_inverse(T: np.ndarray) -> np.ndarray:
    """Closed-form inverse of a homogeneous transform (no generic solver)."""
    T = np.asarray(T, dtype=float)
    R, p = T[:3, :3], T[:3, 3]
    out = np.eye(4)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ p
    return out


def adjoint(T: np.ndarray) -> np.ndarray:
    """6x6 adjoint of a transform, mapping twists between frames.

    With the ``[rho, phi]`` twist ordering used here, the Adjoint is

        Ad_T = [[R, [p]x R],
                [0,      R]]

    so that ``T exp([xi]) T^-1 == exp([Ad_T xi])``. Rows 0:3 are the linear
    part and rows 3:6 the angular part, matching :func:`se3_exp`.
    """
    T = np.asarray(T, dtype=float)
    R, p = T[:3, :3], T[:3, 3]
    Ad = np.zeros((6, 6))
    Ad[:3, :3] = R
    Ad[:3, 3:] = skew(p) @ R
    Ad[3:, 3:] = R
    return Ad


# --------------------------------------------------------------------------- #
# SO(3) exponential / logarithm
# --------------------------------------------------------------------------- #
def so3_exp(omega: np.ndarray) -> np.ndarray:
    """Rodrigues' formula: rotation matrix for the rotation vector ``omega``."""
    w = np.asarray(omega, dtype=float).reshape(3)
    theta = float(np.linalg.norm(w))
    K = skew(w)
    if theta < 1e-9:
        # 2nd-order series keeps the map smooth through zero.
        return np.eye(3) + K + 0.5 * (K @ K)
    a = math.sin(theta) / theta
    b = (1.0 - math.cos(theta)) / (theta * theta)
    return np.eye(3) + a * K + b * (K @ K)


def so3_log(R: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Rotation vector ``omega`` with ``so3_exp(omega) == R``.

    Handles the theta -> 0 and theta -> pi singularities explicitly.
    """
    R = np.asarray(R, dtype=float)
    ct = (np.trace(R) - 1.0) * 0.5
    ct = min(1.0, max(-1.0, ct))
    theta = math.acos(ct)

    if theta < 1e-9:
        # Near identity: log(R) ~ 0.5 * (R - R^T), accurate to O(theta^3).
        return 0.5 * np.array(
            [
                R[2, 1] - R[1, 2],
                R[0, 2] - R[2, 0],
                R[1, 0] - R[0, 1],
            ]
        )

    if math.pi - theta < 1e-4:
        # theta ~ pi: the general formula multiplies a huge scale by a tiny
        # skew term and loses all significance. Recover the axis from the
        # symmetric part A = (R + I)/2 ~ w w^T instead, then polish with one
        # Newton step so the result is accurate to machine precision.
        A = (R + np.eye(3)) * 0.5
        i = int(np.argmax(np.diag(A)))
        diag = float(A[i, i])
        if diag < tol:  # pragma: no cover - would need a malformed R
            axis = np.zeros(3)
            axis[i] = 1.0
        else:
            axis = A[:, i].copy()
            n = np.linalg.norm(axis)
            axis = axis / n if n > tol else axis
        # Resolve the +/- ambiguity inherent in A ~ w w^T.
        skew_vec = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
        if float(np.dot(axis, skew_vec)) < 0.0:
            axis = -axis

        # Newton polish: the residual is close to identity, where the
        # small-angle branch of this same function is fully accurate.
        w = axis * theta
        for _ in range(2):
            residual = so3_exp(w).T @ R
            d = (
                so3_log(residual)
                if math.pi - math.acos(min(1.0, max(-1.0, (np.trace(residual) - 1.0) * 0.5))) > 1e-6
                else np.zeros(3)
            )
            w = w + d
            if np.linalg.norm(d) < 1e-15:
                break
        return w

    scale = theta / (2.0 * math.sin(theta))
    return scale * np.array(
        [
            R[2, 1] - R[1, 2],
            R[0, 2] - R[2, 0],
            R[1, 0] - R[0, 1],
        ]
    )


# --------------------------------------------------------------------------- #
# SE(3) exponential / logarithm
# --------------------------------------------------------------------------- #
def _left_jacobian_so3(phi: np.ndarray) -> np.ndarray:
    """Left Jacobian ``V`` of SO(3), used by the SE(3) exponential."""
    phi = np.asarray(phi, dtype=float).reshape(3)
    theta = float(np.linalg.norm(phi))
    P = skew(phi)
    if theta < 1e-9:
        return np.eye(3) + 0.5 * P + (1.0 / 6.0) * (P @ P)
    return (
        np.eye(3)
        + ((1.0 - math.cos(theta)) / theta**2) * P
        + ((theta - math.sin(theta)) / theta**3) * (P @ P)
    )


def _left_jacobian_inverse_so3(phi: np.ndarray) -> np.ndarray:
    phi = np.asarray(phi, dtype=float).reshape(3)
    theta = float(np.linalg.norm(phi))
    P = skew(phi)
    if theta < 1e-9:
        return np.eye(3) - 0.5 * P + (1.0 / 12.0) * (P @ P)
    c = 1.0 / (theta**2) - (1.0 + math.cos(theta)) / (2.0 * theta * math.sin(theta))
    return np.eye(3) - 0.5 * P + c * (P @ P)


def se3_exp(xi: np.ndarray) -> np.ndarray:
    """Exponential map of a twist ``xi = [rho(3), phi(3)]``."""
    xi = np.asarray(xi, dtype=float).reshape(6)
    rho, phi = xi[:3], xi[3:]
    T = np.eye(4)
    T[:3, :3] = so3_exp(phi)
    T[:3, 3] = _left_jacobian_so3(phi) @ rho
    return T


def se3_log(T: np.ndarray) -> np.ndarray:
    """Logarithm map: twist ``[rho, phi]`` with ``se3_exp(xi) == T``."""
    T = np.asarray(T, dtype=float)
    phi = so3_log(T[:3, :3])
    V_inv = _left_jacobian_inverse_so3(phi)
    rho = V_inv @ T[:3, 3]
    return np.concatenate([rho, phi])


# --------------------------------------------------------------------------- #
# quaternions and interpolation
# --------------------------------------------------------------------------- #
def rot_to_quat(R: np.ndarray) -> np.ndarray:
    """Convert a rotation matrix to a unit quaternion ``[w, x, y, z]``."""
    R = np.asarray(R, dtype=float)
    tr = np.trace(R)
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def quat_to_rot(q: np.ndarray) -> np.ndarray:
    """Convert a quaternion ``[w, x, y, z]`` to a rotation matrix."""
    q = np.asarray(q, dtype=float).reshape(4)
    q = q / np.linalg.norm(q)
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def slerp(R0: np.ndarray, R1: np.ndarray, t: float) -> np.ndarray:
    """Spherical interpolation between two rotations along the shortest arc."""
    q0 = rot_to_quat(R0)
    q1 = rot_to_quat(R1)
    d = float(np.dot(q0, q1))
    if d < 0.0:  # take the short way round
        q1, d = -q1, -d
    d = min(1.0, max(-1.0, d))
    if d > 0.9995:  # nearly parallel: linear blend is stable here
        q = q0 + t * (q1 - q0)
        return quat_to_rot(q / np.linalg.norm(q))
    theta0 = math.acos(d)
    theta = theta0 * t
    s0 = math.sin(theta0 - theta) / math.sin(theta0)
    s1 = math.sin(theta) / math.sin(theta0)
    return quat_to_rot(s0 * q0 + s1 * q1)


def euler_to_rot(roll: float, pitch: float, yaw: float, degrees: bool = True) -> np.ndarray:
    """Intrinsic ZYX (yaw-pitch-roll) Euler angles to a rotation matrix."""
    if degrees:
        roll, pitch, yaw = map(math.radians, (roll, pitch, yaw))
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )
