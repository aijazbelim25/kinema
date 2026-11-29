"""Tests for the SE(3) / SO(3) layer.

These are the foundation of the whole library, so they are tested hard:
round-trip identities, singularities at theta=0 and theta=pi, and agreement
with independently verifiable special cases.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from kinema.se3 import (
    adjoint,
    euler_to_rot,
    is_rotation,
    quat_to_rot,
    rot_to_quat,
    se3,
    se3_exp,
    se3_inverse,
    se3_log,
    skew,
    slerp,
    so3_exp,
    so3_log,
)


def random_rotation(rng):
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    angle = rng.uniform(-math.pi + 1e-3, math.pi - 1e-3)
    return so3_exp(axis * angle)


class TestSkew:
    def test_cross_product_equivalence(self):
        rng = np.random.default_rng(0)
        for _ in range(50):
            v, u = rng.normal(size=3), rng.normal(size=3)
            assert np.allclose(skew(v) @ u, np.cross(v, u))

    def test_skew_is_antisymmetric(self):
        rng = np.random.default_rng(1)
        v = rng.normal(size=3)
        assert np.allclose(skew(v), -skew(v).T)
        assert np.allclose(np.diag(skew(v)), 0.0)


class TestSO3:
    def test_exp_gives_rotation(self):
        rng = np.random.default_rng(2)
        for _ in range(100):
            w = rng.normal(size=3) * rng.uniform(0, 3)
            assert is_rotation(so3_exp(w))

    def test_exp_log_roundtrip(self):
        rng = np.random.default_rng(3)
        for _ in range(200):
            R = random_rotation(rng)
            assert np.allclose(so3_exp(so3_log(R)), R, atol=1e-9)

    def test_log_exp_roundtrip(self):
        rng = np.random.default_rng(4)
        for _ in range(200):
            w = rng.normal(size=3)
            w *= rng.uniform(0.0, 3.0) / max(np.linalg.norm(w), 1e-9)
            assert np.allclose(so3_log(so3_exp(w)), w, atol=1e-8)

    def test_zero_angle(self):
        assert np.allclose(so3_exp(np.zeros(3)), np.eye(3))
        assert np.allclose(so3_log(np.eye(3)), np.zeros(3))

    def test_ninety_degree_rotation_is_exact(self):
        # A 90 deg rotation about z maps x -> y. Hand-checkable.
        R = so3_exp(np.array([0.0, 0.0, math.pi / 2]))
        assert np.allclose(R @ np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), atol=1e-12)

    @pytest.mark.parametrize("axis", [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 1, 1]])
    def test_rotation_by_pi(self, axis):
        """theta = pi is the singular case for the log map; must still invert."""
        a = np.array(axis, dtype=float)
        a /= np.linalg.norm(a)
        R = so3_exp(a * math.pi)
        w = so3_log(R)
        assert np.allclose(so3_exp(w), R, atol=1e-8)

    def test_log_near_pi_is_stable(self):
        for eps in (1e-3, 1e-5, 1e-7):
            R = so3_exp(np.array([1.0, 0.0, 0.0]) * (math.pi - eps))
            assert np.allclose(so3_exp(so3_log(R)), R, atol=1e-7)

    def test_log_near_zero_is_stable(self):
        for eps in (1e-3, 1e-6, 1e-9):
            R = so3_exp(np.array([0.0, 1.0, 0.0]) * eps)
            assert np.allclose(so3_exp(so3_log(R)), R, atol=1e-12)

    def test_small_angle_first_order(self):
        """For tiny angles the log must equal the rotation vector to O(theta^2)."""
        w = np.array([1e-7, -2e-7, 3e-7])
        assert np.allclose(so3_log(so3_exp(w)), w, atol=1e-12)


class TestSE3:
    def test_exp_log_roundtrip(self):
        rng = np.random.default_rng(5)
        for _ in range(200):
            xi = rng.normal(size=6) * 0.5
            assert np.allclose(se3_exp(se3_log(se3_exp(xi))), se3_exp(xi), atol=1e-8)

    def test_pure_translation(self):
        T = se3_exp(np.array([1.0, 2.0, 3.0, 0.0, 0.0, 0.0]))
        assert np.allclose(T[:3, 3], [1.0, 2.0, 3.0])
        assert np.allclose(T[:3, :3], np.eye(3))

    def test_pure_rotation_has_no_translation(self):
        T = se3_exp(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0]))
        assert np.allclose(T[:3, 3], np.zeros(3), atol=1e-12)

    def test_rotation_about_offset_axis_moves_origin(self):
        # Screw motion about a line offset from the origin must translate.
        xi = np.array([-1.0, 0.0, 0.0, 0.0, 0.0, math.pi / 2])
        T = se3_exp(xi)
        assert np.linalg.norm(T[:3, 3]) > 0.5

    def test_inverse(self):
        rng = np.random.default_rng(6)
        for _ in range(50):
            T = se3_exp(rng.normal(size=6))
            assert np.allclose(T @ se3_inverse(T), np.eye(4), atol=1e-12)
            assert np.allclose(se3_inverse(T) @ T, np.eye(4), atol=1e-12)

    def test_inverse_cheaper_than_generic(self):
        """The closed form must agree with numpy's general inverse."""
        rng = np.random.default_rng(7)
        T = se3_exp(rng.normal(size=6))
        assert np.allclose(se3_inverse(T), np.linalg.inv(T), atol=1e-10)

    def test_adjoint_action(self):
        """Adjoint must conjugate: T exp(xi) T^-1 == exp(Ad_T xi)."""
        rng = np.random.default_rng(8)
        for _ in range(50):
            T = se3_exp(rng.normal(size=6) * 0.4)
            xi = rng.normal(size=6) * 0.4
            left = T @ se3_exp(xi) @ se3_inverse(T)
            right = se3_exp(adjoint(T) @ xi)
            assert np.allclose(left, right, atol=1e-9)

    def test_adjoint_identity(self):
        assert np.allclose(adjoint(np.eye(4)), np.eye(6))

    def test_adjoint_homomorphism(self):
        rng = np.random.default_rng(9)
        for _ in range(20):
            A = se3_exp(rng.normal(size=6) * 0.3)
            B = se3_exp(rng.normal(size=6) * 0.3)
            assert np.allclose(adjoint(A @ B), adjoint(A) @ adjoint(B), atol=1e-10)


class TestQuaternion:
    def test_roundtrip(self):
        rng = np.random.default_rng(10)
        for _ in range(100):
            R = random_rotation(rng)
            assert np.allclose(quat_to_rot(rot_to_quat(R)), R, atol=1e-10)

    def test_unit_norm(self):
        rng = np.random.default_rng(11)
        for _ in range(50):
            q = rot_to_quat(random_rotation(rng))
            assert abs(np.linalg.norm(q) - 1.0) < 1e-12

    def test_identity(self):
        assert np.allclose(quat_to_rot([1, 0, 0, 0]), np.eye(3))

    @pytest.mark.parametrize("sign", [1, -1])
    def test_double_cover(self, sign):
        """q and -q represent the same rotation."""
        rng = np.random.default_rng(12)
        R = random_rotation(rng)
        q = rot_to_quat(R)
        assert np.allclose(quat_to_rot(sign * q), R)


class TestSlerp:
    def test_endpoints(self):
        rng = np.random.default_rng(13)
        R0, R1 = random_rotation(rng), random_rotation(rng)
        assert np.allclose(slerp(R0, R1, 0.0), R0, atol=1e-9)
        assert np.allclose(slerp(R0, R1, 1.0), R1, atol=1e-9)

    def test_stays_on_manifold(self):
        rng = np.random.default_rng(14)
        R0, R1 = random_rotation(rng), random_rotation(rng)
        for t in np.linspace(0, 1, 21):
            assert is_rotation(slerp(R0, R1, float(t)))

    def test_constant_angular_speed(self):
        """Equal parameter steps must give equal angular distances."""
        R0 = np.eye(3)
        R1 = so3_exp(np.array([0.0, 0.0, 1.5]))
        angles = []
        prev = R0
        for t in np.linspace(0, 1, 11)[1:]:
            cur = slerp(R0, R1, float(t))
            dR = prev.T @ cur
            angles.append(math.acos(min(1.0, max(-1.0, (np.trace(dR) - 1) / 2))))
            prev = cur
        assert np.allclose(angles, angles[0], atol=1e-6)


class TestEuler:
    def test_zero_is_identity(self):
        assert np.allclose(euler_to_rot(0, 0, 0), np.eye(3))

    def test_yaw_only(self):
        R = euler_to_rot(0, 0, 90)
        assert np.allclose(R @ [1, 0, 0], [0, 1, 0], atol=1e-12)

    def test_produces_valid_rotation(self):
        for r in (-170, -45, 0, 33, 120):
            for p in (-80, 0, 60):
                for y in (-179, 10, 95):
                    assert is_rotation(euler_to_rot(r, p, y))

    def test_radians_flag(self):
        assert np.allclose(
            euler_to_rot(0, 0, math.pi / 2, degrees=False), euler_to_rot(0, 0, 90, degrees=True)
        )


class TestSe3Helpers:
    def test_se3_assembly(self):
        R = euler_to_rot(10, 20, 30)
        p = np.array([1.0, 2.0, 3.0])
        T = se3(R=R, p=p)
        assert np.allclose(T[:3, :3], R)
        assert np.allclose(T[:3, 3], p)
        assert np.allclose(T[3], [0, 0, 0, 1])

    def test_is_rotation_rejects_bad_input(self):
        assert not is_rotation(np.eye(4))
        assert not is_rotation(np.diag([1.0, 1.0, -1.0]))  # det = -1, a reflection
        assert not is_rotation(np.eye(3) * 2)
