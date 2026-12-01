"""Independent reference verification for the UR5 kinematic model.

``kinema.robots.ur5()`` uses published Universal Robots UR5 link lengths
(``d1=0.089159, a2=-0.425, a3=-0.39225, d4=0.10915, d5=0.09465, d6=0.0823`` m,
limits ``[-2*pi, 2*pi]`` rad, joints ``q1..q6`` base-to-tool) in a PoE
spherical-wrist variant with mutually orthogonal ``[z, y, y, x, y, x]`` axes
and home pose ``M = se3(p=[a2 + a3 + d5 + d6, 0, d1 + d4])``.

This differs from the standard Universal Robots DH convention (where at ``q=0``
the axes are ``[z, y, y, y, -z, y]``, ``d4`` offsets along ``-y``, and
``M_dh[:3, 3] = [-0.81725, -0.19145, -0.005491]`` m). Both models share the
same physical link dimensions; this test verifies ``kinema.robots.ur5()``
against an independent 4x4 homogeneous-matrix implementation and central
finite-difference geometric Jacobian without importing ``kinema.se3``.
"""

from __future__ import annotations

import math

import numpy as np

from kinema.robots import ur5


def _indep_rot(axis: list[float], theta: float) -> np.ndarray:
    ax = np.asarray(axis, dtype=float)
    skew = np.array(
        [
            [0.0, -ax[2], ax[1]],
            [ax[2], 0.0, -ax[0]],
            [-ax[1], ax[0], 0.0],
        ]
    )
    return np.eye(3) + math.sin(theta) * skew + (1.0 - math.cos(theta)) * (skew @ skew)


def _indep_ur5_fk(q: np.ndarray) -> np.ndarray:
    d1, a2, a3, d4, d5, d6 = 0.089159, -0.425, -0.39225, 0.10915, 0.09465, 0.0823
    axes = [
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
    ]
    pts = [
        [0.0, 0.0, d1],
        [0.0, 0.0, d1],
        [a2, 0.0, d1],
        [a2, 0.0, d1],
        [a2 + a3, 0.0, d1 + d4],
        [a2 + a3, 0.0, d1 + d4],
    ]
    T = np.eye(4)
    for ax, pt, qi in zip(axes, pts, q, strict=True):
        R = _indep_rot(ax, float(qi))
        p = np.asarray(pt, dtype=float)
        tf = np.eye(4)
        tf[:3, :3] = R
        tf[:3, 3] = p - R @ p
        T = T @ tf
    home = np.eye(4)
    home[:3, 3] = [a2 + a3 + d5 + d6, 0.0, d1 + d4]
    return T @ home


def test_ur5_matches_independent_fk_and_fd_jacobian():
    ch = ur5()
    rng = np.random.default_rng(42)
    eps = 1e-7
    for _ in range(25):
        q = rng.uniform(-np.pi, np.pi, 6)
        T_kin = ch.fk(q)
        T_ind = _indep_ur5_fk(q)
        assert np.allclose(T_kin, T_ind, atol=1e-13)

        J_kin = ch.jacobian(q)
        J_fd = np.zeros((6, 6))
        for i in range(6):
            dq = np.zeros(6)
            dq[i] = eps
            Tp = _indep_ur5_fk(q + dq)
            Tm = _indep_ur5_fk(q - dq)
            J_fd[:3, i] = (Tp[:3, 3] - Tm[:3, 3]) / (2.0 * eps)
            dR = Tp[:3, :3] @ Tm[:3, :3].T
            J_fd[3:, i] = (
                np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]])
                / (4.0 * eps)
            )
        assert np.allclose(J_kin, J_fd, atol=1e-7)
