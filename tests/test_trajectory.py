"""Tests for trajectory generation and time scalings."""

from __future__ import annotations

import numpy as np
import pytest

from kinema.chain import SerialChain, revolute
from kinema.robots import planar_2r, ur5
from kinema.se3 import euler_to_rot, se3
from kinema.trajectory import (
    arc_trajectory,
    joint_trajectory,
    line_trajectory,
    min_jerk,
    quintic,
    trapezoidal,
)


class TestScaling:
    @pytest.mark.parametrize("fn", [min_jerk, quintic, trapezoidal])
    def test_endpoints(self, fn):
        assert abs(float(fn(0.0)) - 0.0) < 1e-12
        assert abs(float(fn(1.0)) - 1.0) < 1e-12

    @pytest.mark.parametrize("fn", [min_jerk, quintic])
    def test_monotone(self, fn):
        s = fn(np.linspace(0, 1, 200))
        assert np.all(np.diff(s) >= -1e-15)

    @pytest.mark.parametrize("fn", [min_jerk, quintic])
    def test_zero_velocity_at_ends(self, fn):
        """The whole point of a smooth scaling: velocity must vanish at the ends."""
        h = 1e-6
        v_start = (float(fn(h)) - float(fn(0.0))) / h
        v_end = (float(fn(1.0)) - float(fn(1.0 - h))) / h
        assert abs(v_start) < 1e-3
        assert abs(v_end) < 1e-3

    def test_min_jerk_has_zero_acceleration_at_ends(self):
        h = 1e-4
        a_start = (float(min_jerk(2 * h)) - 2 * float(min_jerk(h))) / (h * h)
        assert abs(a_start) < 5e-2

    def test_clamped_outside_unit_interval(self):
        for fn in (min_jerk, quintic, trapezoidal):
            assert float(fn(-5.0)) == 0.0
            assert float(fn(5.0)) == 1.0

    def test_quintic_with_zero_velocity_is_min_jerk(self):
        """The two scalings coincide exactly when both end velocities are zero.

        That identity is the whole reason ``min_jerk`` exists as a named case
        rather than a second implementation.
        """
        t = np.linspace(0, 1, 50)
        assert np.allclose(min_jerk(t), quintic(t), atol=1e-12)

    def test_quintic_with_nonzero_velocity_endpoints(self):
        """Prescribed end velocities must actually be met."""
        h = 1e-6
        v0, v1 = 0.8, -0.3
        assert abs(float(quintic(h, v0, v1)) / h - v0) < 1e-3
        # s'(1) = v1, so s(1 - h) = 1 - h*v1 and (1 - s(1-h))/h -> v1.
        assert abs((1.0 - float(quintic(1.0 - h, v0, v1))) / h - v1) < 1e-3
        assert abs(float(quintic(0.0, v0, v1))) < 1e-12
        assert abs(float(quintic(1.0, v0, v1)) - 1.0) < 1e-12

    def test_trapezoidal_is_symmetric(self):
        t = np.linspace(0, 1, 101)
        a = trapezoidal(t)
        assert np.allclose(a, 1.0 - a[::-1], atol=1e-12)

    def test_trapezoidal_reaches_peak_velocity(self):
        """Mid-travel slope must exceed the average slope (it is a plateau)."""
        t = np.linspace(0, 1, 201)
        s = trapezoidal(t)
        v = np.diff(s) / np.diff(t)
        assert v.max() > 1.2


class TestJointTrajectory:
    def test_endpoints(self):
        ch = ur5()
        q0 = np.zeros(6)
        q1 = np.full(6, 0.7)
        traj = joint_trajectory(ch, q0, q1, samples=40)
        assert traj.shape == (40, 6)
        assert np.allclose(traj[0], q0)
        assert np.allclose(traj[-1], q1)

    def test_intermediate_points_are_interpolated(self):
        ch = planar_2r()
        traj = joint_trajectory(ch, [0.0, 0.0], [1.0, 1.0], samples=11)
        # s is symmetric, so the midpoint must be the average
        assert np.allclose(traj[5], [0.5, 0.5])

    def test_stays_within_joint_limits_for_interior_targets(self):
        ch = ur5()
        q0 = ch.lower * 0.2
        q1 = ch.upper * 0.2
        traj = joint_trajectory(ch, q0, q1, samples=30)
        for q in traj:
            assert ch.in_limits(q, tol=1e-9)

    def test_custom_profile(self):
        ch = planar_2r()

        def linear(t):
            return t

        traj = joint_trajectory(ch, [0, 0], [1, 1], samples=5, profile=linear)
        expected = np.linspace(0, 1, 5)
        assert np.allclose(traj[:, 0], expected)


class TestCartesianTrajectories:
    def _poses(self):
        T0 = se3(R=euler_to_rot(0, 0, 0), p=np.array([0.0, 0.0, 0.5]))
        T1 = se3(R=euler_to_rot(0, 0, 60), p=np.array([0.3, 0.2, 0.5]))
        return T0, T1

    def test_line_endpoints(self):
        T0, T1 = self._poses()
        path = line_trajectory(T0, T1, samples=20)
        assert len(path) == 20
        assert np.allclose(path[0], T0)
        assert np.allclose(path[-1], T1, atol=1e-9)

    def test_line_is_straight_in_position(self):
        """A straight-line motion must not bow: all points lie on the segment."""
        T0, T1 = self._poses()
        path = line_trajectory(T0, T1, samples=25)
        p0, p1 = T0[:3, 3], T1[:3, 3]
        d = p1 - p0
        d /= np.linalg.norm(d)
        for T in path:
            v = T[:3, 3] - p0
            perp = v - float(v @ d) * d
            assert np.linalg.norm(perp) < 1e-9

    def test_line_rotations_stay_valid(self):
        T0, T1 = self._poses()
        for T in line_trajectory(T0, T1, samples=15):
            R = T[:3, :3]
            assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)
            assert abs(np.linalg.det(R) - 1.0) < 1e-9

    def test_line_uses_slerp_not_lerp(self):
        """A 170 deg orientation change must not collapse the rotation."""
        T0 = se3(R=euler_to_rot(0, 0, 0), p=np.zeros(3))
        T1 = se3(R=euler_to_rot(0, 0, 170), p=np.zeros(3))
        mid = line_trajectory(T0, T1, samples=3)[1]
        dR = T0[:3, :3].T @ mid[:3, :3]
        angle = np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1)))
        assert abs(angle - 85.0) < 1.0

    def test_arc_endpoints(self):
        T0, T1 = self._poses()
        center = np.array([0.15, 0.10, 0.5])
        path = arc_trajectory(T0, T1, center, samples=20)
        assert np.allclose(path[0], T0, atol=1e-9)
        assert np.allclose(path[-1], T1, atol=1e-6)

    def test_arc_keeps_constant_radius(self):
        """On a true circle every point sits at the same distance from centre.

        The endpoints must be equidistant for this to have any meaning, so
        they are constructed on a common circle about the centre.
        """
        center = np.array([0.1, 0.1, 0.5])
        r = 0.2
        T0 = se3(p=center + np.array([r, 0.0, 0.0]))
        T1 = se3(p=center + np.array([0.0, r, 0.0]))
        path = arc_trajectory(T0, T1, center, samples=20)
        radii = [np.linalg.norm(T[:3, 3] - center) for T in path]
        assert np.allclose(radii, r, atol=1e-9)

    def test_arc_radius_interpolates_when_endpoints_differ(self):
        """Unequal endpoint radii give a spiral, and it must stay finite."""
        center = np.array([0.1, 0.1, 0.5])
        T0 = se3(p=center + np.array([0.2, 0.0, 0.0]))
        T1 = se3(p=center + np.array([0.0, 0.35, 0.0]))
        path = arc_trajectory(T0, T1, center, samples=20)
        radii = np.array([np.linalg.norm(T[:3, 3] - center) for T in path])
        assert abs(radii[0] - 0.2) < 1e-9
        assert abs(radii[-1] - 0.35) < 1e-9
        assert np.all(np.diff(radii) >= -1e-12)

    def test_arc_handles_coincident_direction(self):
        """Degenerate arcs (same direction) must fall back, not divide by zero."""
        T0 = se3(p=np.array([1.0, 0.0, 0.0]))
        T1 = se3(p=np.array([2.0, 0.0, 0.0]))
        center = np.zeros(3)
        path = arc_trajectory(T0, T1, center, samples=10)
        assert len(path) == 10
        assert np.all(np.isfinite(path[0]))

    def test_trajectories_are_chain_agnostic(self):
        """Trajectories are pure SE(3) objects; they must not need a chain."""
        assert isinstance(se3(), np.ndarray)
        ch = SerialChain([revolute([0, 0, 1], [0, 0, 0])], np.eye(4))
        T0 = ch.fk([0.0])
        T1 = ch.fk([0.5])
        assert len(line_trajectory(T0, T1, samples=5)) == 5
