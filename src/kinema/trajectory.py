"""Joint- and task-space trajectory generation."""

from __future__ import annotations

import math

import numpy as np

from .chain import SerialChain
from .se3 import se3_exp, slerp

__all__ = [
    "min_jerk",
    "quintic",
    "trapezoidal",
    "joint_trajectory",
    "line_trajectory",
    "arc_trajectory",
]


def min_jerk(t):
    """Minimum-jerk time scaling ``s(t)`` on ``t in [0, 1]``.

    Smoother than a cubic and the standard choice for human-like motion:
    it has zero velocity and acceleration at both ends.
    """
    t = np.clip(np.asarray(t, dtype=float), 0.0, 1.0)
    return 10 * t**3 - 15 * t**4 + 6 * t**5


def quintic(t, v0: float = 0.0, v1: float = 0.0):
    """Quintic polynomial scaling with prescribed end velocities.

    The unique quintic ``s(t) = a1 t + ... + a5 t^5`` satisfying
    ``s(0)=0, s(1)=1, s'(0)=v0, s'(1)=v1, s''(0)=s''(1)=0``. With
    ``v0 = v1 = 0`` it is *identical* to :func:`min_jerk`, which is why
    ``min_jerk`` exists as the named special case rather than a second
    implementation. Non-zero end velocities matter when blending into a
    motion that is already moving: the alternative is a velocity
    discontinuity at the seam.
    """
    t = np.clip(np.asarray(t, dtype=float), 0.0, 1.0)
    a3 = 10.0 - 6.0 * v0 - 4.0 * v1
    a4 = -15.0 + 8.0 * v0 + 7.0 * v1
    a5 = 6.0 - 3.0 * v0 - 3.0 * v1
    return a3 * t**3 + a4 * t**4 + a5 * t**5 + v0 * t


def trapezoidal(t, accel_frac: float = 0.25):
    """Trapezoidal velocity profile normalised to ``t in [0, 1]``."""
    t = np.clip(np.asarray(t, dtype=float), 0.0, 1.0)
    a = float(np.clip(accel_frac, 1e-3, 0.49))
    v_peak = 1.0 / (1.0 - a)
    out = np.where(
        t < a,
        0.5 * v_peak * t**2 / a,
        np.where(t < 1.0 - a, v_peak * (t - 0.5 * a), 1.0 - 0.5 * v_peak * (1.0 - t) ** 2 / a),
    )
    return np.clip(out, 0.0, 1.0)


def joint_trajectory(
    chain: SerialChain,
    q_start,
    q_goal,
    *,
    samples: int = 100,
    profile=min_jerk,
) -> np.ndarray:
    """Interpolate between two joint configurations.

    Returns an ``(samples, n_joints)`` array. Joint-space interpolation never
    passes through singularities by accident, which is why it is the default
    for free-space moves.
    """
    q0 = np.asarray(q_start, dtype=float).reshape(chain.n_joints)
    q1 = np.asarray(q_goal, dtype=float).reshape(chain.n_joints)
    s = profile(np.linspace(0.0, 1.0, samples))
    return q0[None, :] + (q1 - q0)[None, :] * s[:, None]


def line_trajectory(
    T_start: np.ndarray,
    T_goal: np.ndarray,
    *,
    samples: int = 100,
    profile=min_jerk,
) -> list[np.ndarray]:
    """Straight-line tool motion with SLERP orientation.

    The orientation is interpolated geodesically so the tool never spins the
    long way round between two nearby poses.
    """
    T0 = np.asarray(T_start, dtype=float)
    T1 = np.asarray(T_goal, dtype=float)
    p0, p1 = T0[:3, 3], T1[:3, 3]
    s = profile(np.linspace(0.0, 1.0, samples))
    out = []
    for si in s:
        T = np.eye(4)
        T[:3, :3] = slerp(T0[:3, :3], T1[:3, :3], float(si))
        T[:3, 3] = p0 + (p1 - p0) * si
        out.append(T)
    return out


def arc_trajectory(
    T_start: np.ndarray,
    T_goal: np.ndarray,
    center,
    *,
    samples: int = 100,
    profile=min_jerk,
) -> list[np.ndarray]:
    """Circular tool motion about ``center``, sweeping the shorter arc."""
    T0 = np.asarray(T_start, dtype=float)
    T1 = np.asarray(T_goal, dtype=float)
    c = np.asarray(center, dtype=float).reshape(3)

    v0 = T0[:3, 3] - c
    v1 = T1[:3, 3] - c

    n0, n1 = np.linalg.norm(v0), np.linalg.norm(v1)
    if n0 < 1e-12 or n1 < 1e-12:
        return line_trajectory(T0, T1, samples=samples, profile=profile)

    # Decompose each offset vector into an axial part (along the rotation
    # axis) and a radial part. Only the radial part is rotated; the axial
    # component is interpolated linearly. Interpolating the raw radius would
    # let it drift whenever the endpoints are not equidistant from the centre,
    # and the result would not be a circle at all.
    radial0 = v0 / n0
    axis_vec = np.cross(radial0, v1)
    n_axis = np.linalg.norm(axis_vec)
    if n_axis < 1e-9:  # coincident radial directions: nothing to sweep
        return line_trajectory(T0, T1, samples=samples, profile=profile)
    axis_vec = axis_vec / n_axis

    h0 = float(v0 @ axis_vec)
    h1 = float(v1 @ axis_vec)
    r0 = float(np.linalg.norm(v0 - h0 * axis_vec))
    r1 = float(np.linalg.norm(v1 - h1 * axis_vec))

    e1 = v0 - h0 * axis_vec
    e1 = e1 / max(np.linalg.norm(e1), 1e-12)
    e2 = np.cross(axis_vec, e1)

    vr1 = v1 - h1 * axis_vec
    theta = math.atan2(float(vr1 @ e2), float(vr1 @ e1))

    out = []
    s = profile(np.linspace(0.0, 1.0, samples))
    for si in s:
        ang = theta * si
        radius = r0 + (r1 - r0) * si
        h = h0 + (h1 - h0) * si
        radial = np.cos(ang) * e1 + np.sin(ang) * e2
        T = np.eye(4)
        R_arc = se3_exp(np.concatenate([np.zeros(3), axis_vec * ang]))[:3, :3]
        T[:3, :3] = R_arc @ T0[:3, :3]
        T[:3, 3] = c + h * axis_vec + radius * radial
        out.append(T)
    return out
