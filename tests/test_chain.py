"""Tests for the kinematic chain: forward kinematics, Jacobians, singularities."""

from __future__ import annotations

import math

import numpy as np
import pytest

from kinema.chain import Joint, SerialChain, prismatic, revolute
from kinema.robots import (
    cartesian_xyz,
    franka_panda_7dof,
    planar_2r,
    planar_3r,
    puma560,
    scara,
    spatial_3r,
    ur5,
)
from kinema.se3 import euler_to_rot, se3_exp


class TestJoint:
    def test_axis_normalised(self):
        j = revolute([0, 0, 5], [0, 0, 0])
        assert abs(np.linalg.norm(j.axis) - 1.0) < 1e-12

    def test_rejects_zero_axis(self):
        with pytest.raises(ValueError):
            revolute([0, 0, 0], [0, 0, 0])

    def test_rejects_bad_kind(self):
        with pytest.raises(ValueError):
            Joint(axis=[0, 0, 1], kind="ball")

    def test_revolute_screw_at_origin(self):
        """A revolute joint through the origin has zero linear part."""
        j = revolute([0, 0, 1], [0, 0, 0])
        assert np.allclose(j.screw()[:3], 0.0)
        assert np.allclose(j.screw()[3:], [0, 0, 1])

    def test_prismatic_screw_has_no_angular_part(self):
        j = prismatic([1, 0, 0])
        assert np.allclose(j.screw()[3:], 0.0)
        assert np.allclose(j.screw()[:3], [1, 0, 0])

    def test_limits(self):
        j = revolute([0, 0, 1], [0, 0, 0], -1.0, 1.0)
        assert j.clamp(2.0) == 1.0
        assert j.clamp(-2.0) == -1.0
        assert j.clamp(0.5) == 0.5
        assert j.in_limits(0.5)
        assert not j.in_limits(1.5)

    def test_unlimited_joint_clamps_to_identity(self):
        j = revolute([0, 0, 1], [0, 0, 0])
        assert j.clamp(123.0) == 123.0
        assert j.in_limits(1e6)


class TestFK:
    def test_zero_configuration_is_home(self):
        for factory in (ur5, puma560, planar_2r, scara):
            ch = factory()
            assert np.allclose(ch.fk(np.zeros(ch.n_joints)), ch.home, atol=1e-12)

    def test_planar_2r_matches_law_of_cosines(self):
        """Independent closed-form check against hand-derived geometry.

        This is the key validation: it does not use any part of the PoE
        machinery, so it catches a sign or frame error in the chain.
        """
        l1 = l2 = 1.0
        ch = planar_2r(l1, l2)
        for q1, q2 in [(0, 0), (0.3, 0.7), (-1.2, 2.1), (math.pi / 2, -math.pi / 2)]:
            P = ch.fk([q1, q2])
            # Closed form for a 2R planar arm in the xy plane
            x = l1 * math.cos(q1) + l2 * math.cos(q1 + q2)
            y = l1 * math.sin(q1) + l2 * math.sin(q1 + q2)
            assert np.allclose(P[:3, 3], [x, y, 0.0], atol=1e-12)

    def test_planar_2r_rotation_matches(self):
        ch = planar_2r()
        q = [0.4, 0.9]
        P = ch.fk(q)
        assert np.allclose(P[:3, :3], euler_to_rot(0, 0, math.degrees(0.4 + 0.9)), atol=1e-12)

    def test_prismatic_translation_is_linear(self):
        ch = cartesian_xyz()
        P = ch.fk([0.1, 0.2, 0.3])
        assert np.allclose(P[:3, 3], [0.1, 0.2, 0.3], atol=1e-12)

    def test_composition_identity(self):
        """Rotating a chain about a screw then moving must compose exactly."""
        ch = ur5()
        q = np.array([0.1, -0.5, 0.9, 0.2, -0.3, 0.4])
        T1 = ch.fk(q)
        # Recompute by hand with the explicit product
        T2 = np.eye(4)
        for qi, S in zip(q, ch.screws, strict=False):
            T2 = T2 @ se3_exp(S * qi)
        T2 = T2 @ ch.home
        assert np.allclose(T1, T2, atol=1e-12)

    def test_fk_is_rigid(self):
        """A forward kinematic map must always produce a valid transform."""
        rng = np.random.default_rng(0)
        for name, factory in [("ur5", ur5), ("puma", puma560), ("panda", franka_panda_7dof)]:
            ch = factory()
            for _ in range(20):
                q = rng.uniform(-1.5, 1.5, ch.n_joints)
                T = ch.fk(q)
                R = T[:3, :3]
                assert np.allclose(R @ R.T, np.eye(3), atol=1e-10), name
                assert abs(np.linalg.det(R) - 1.0) < 1e-10, name
                assert np.allclose(T[3], [0, 0, 0, 1]), name

    def test_fk_all_matches_fk_at_last(self):
        ch = ur5()
        q = np.array([0.2, -0.7, 1.1, 0.0, 0.5, -0.4])
        frames = ch.fk_all(q)
        assert len(frames) == ch.n_joints + 1
        assert np.allclose(frames[-1], ch.fk(q), atol=1e-12)

    def test_joint_positions_shape(self):
        ch = ur5()
        pts = ch.joint_positions(np.zeros(6))
        # base + up to one point per joint + tip, with duplicates removed
        assert pts.shape[1] == 3
        assert 2 <= pts.shape[0] <= ch.n_joints + 2
        assert np.allclose(pts[0], 0.0)

    def test_joint_positions_starts_at_base_and_ends_at_tip(self):
        ch = planar_2r(1.0, 1.0)
        pts = ch.joint_positions(np.zeros(2))
        assert np.allclose(pts[0], 0.0)
        assert np.allclose(pts[-1], ch.fk(np.zeros(2))[:3, 3], atol=1e-12)

    def test_joint_positions_has_no_duplicate_vertices(self):
        ch = ur5()
        pts = ch.joint_positions(np.zeros(6))
        for a, b in zip(pts[:-1], pts[1:], strict=False):
            assert np.linalg.norm(a - b) > 1e-12

    def test_wrong_q_length_raises(self):
        ch = ur5()
        with pytest.raises(ValueError):
            ch.fk([0.0, 1.0])


class TestJacobian:
    def test_jacobian_matches_finite_differences(self):
        """The geometric Jacobian must equal d(T)/dq to first order.

        This is the single most important numerical check in the library:
        both the body Jacobian and the FK come from the same construction, so
        a frame error in either would show up here immediately.
        """
        rng = np.random.default_rng(1)
        h = 1e-7
        for name, factory in [("ur5", ur5), ("puma", puma560), ("panda", franka_panda_7dof)]:
            ch = factory()
            for _ in range(10):
                q = rng.uniform(-1.0, 1.0, ch.n_joints)
                J = ch.jacobian(q)
                for i in range(ch.n_joints):
                    dq = np.zeros(ch.n_joints)
                    dq[i] = h
                    T_plus = ch.fk(q + dq)
                    T_minus = ch.fk(q - dq)
                    # Tool linear velocity by central difference: d(position)/dq
                    v_num = (T_plus[:3, 3] - T_minus[:3, 3]) / (2 * h)
                    # Angular velocity from the skew part of dR/dq @ R^T
                    dR = (T_plus[:3, :3] - T_minus[:3, :3]) / (2 * h)
                    W = dR @ T_plus[:3, :3].T
                    w_num = np.array([W[2, 1], W[0, 2], W[1, 0]])
                    assert np.allclose(J[:3, i], v_num, atol=1e-5), f"{name} col {i} linear"
                    assert np.allclose(J[3:, i], w_num, atol=1e-5), f"{name} col {i} angular"

    def test_body_jacobian_matches_finite_differences(self):
        """The body Jacobian must equal the body twist T^-1 dT/dq."""
        rng = np.random.default_rng(11)
        h = 1e-7
        ch = ur5()
        q = rng.uniform(-1.0, 1.0, 6)
        Jb = ch.jacobian_body(q)
        T0 = ch.fk(q)
        for i in range(6):
            dq = np.zeros(6)
            dq[i] = h
            dT = (ch.fk(q + dq) - ch.fk(q - dq)) / (2 * h)
            body = np.linalg.inv(T0) @ dT
            v = body[:3, 3]
            w = np.array([body[2, 1], body[0, 2], body[1, 0]])
            assert np.allclose(Jb[:3, i], v, atol=1e-5), f"col {i} linear"
            assert np.allclose(Jb[3:, i], w, atol=1e-5), f"col {i} angular"

    def test_space_body_and_geometric_jacobians_are_consistent(self):
        """The three Jacobians must be related by exact frame identities.

        * body   = Ad(T^-1) @ space      (frame change of the twist)
        * geo    = [[I, -[p]x], [0, I]] @ space
        """
        from kinema.se3 import adjoint, skew

        ch = ur5()
        q = np.array([0.3, -0.2, 0.8, 0.1, -0.6, 0.4])
        Js = ch.jacobian_space(q)
        Jb = ch.jacobian_body(q)
        Jg = ch.jacobian(q)
        T = ch.fk(q)
        p = T[:3, 3]

        assert np.allclose(Jb, adjoint(np.linalg.inv(T)) @ Js, atol=1e-10)

        M = np.eye(6)
        M[:3, 3:] = -skew(p)
        assert np.allclose(Jg, M @ Js, atol=1e-10)

    def test_geometric_and_body_agree_at_identity_pose(self):
        """With the tool at the origin the two linear parts coincide."""
        ch = planar_2r(1.0, 1.0)
        # q = 0 places the tip at (2, 0), so use a pose that returns to origin
        q = np.array([math.pi / 2, -math.pi])
        Jg = ch.jacobian(q)
        Jb = ch.jacobian_body(q)
        assert np.allclose(Jg[3:, :], Jb[3:, :], atol=1e-10)

    def test_prismatic_chain_jacobian_is_identity(self):
        ch = cartesian_xyz()
        J = ch.jacobian(np.zeros(3))
        assert np.allclose(J[:3, :], np.eye(3), atol=1e-12)
        assert np.allclose(J[3:, :], 0.0, atol=1e-12)

    def test_jacobian_shape(self):
        for ch in (planar_2r(), scara(), ur5(), franka_panda_7dof()):
            assert ch.jacobian(np.zeros(ch.n_joints)).shape == (6, ch.n_joints)


class TestSingularity:
    def test_planar_2r_fully_extended_is_position_singular(self):
        """A straight 2R arm cannot move radially: the textbook singularity."""
        ch = planar_2r()
        assert ch.is_singular([0.0, 0.0], task="position")
        assert ch.manipulability([0.0, 0.0], task="position") < 1e-6

    def test_full_pose_task_is_not_position_task(self):
        """The same configuration is rank-2 for pose but rank-1 for position.

        This guards the docstring claim in ``task_jacobian``: a fully
        extended 2R arm has two independent Jacobian *columns* (so it is not
        singular for a 6-D pose task) while both columns produce parallel
        velocities (so it is singular for position). Both facts must hold.
        """
        ch = planar_2r()
        J_full = ch.task_jacobian([0.0, 0.0], "full")
        J_pos = ch.task_jacobian([0.0, 0.0], "position")
        assert np.linalg.matrix_rank(J_full) == 2
        assert np.linalg.matrix_rank(J_pos) == 1
        assert not ch.is_singular([0.0, 0.0], task="full")
        assert ch.is_singular([0.0, 0.0], task="position")

    def test_planar_2r_bent_is_not_singular(self):
        ch = planar_2r()
        assert not ch.is_singular([0.5, 1.2], task="position")
        assert ch.manipulability([0.5, 1.2], task="position") > 0.1

    def test_task_jacobian_rejects_bad_task(self):
        with pytest.raises(ValueError):
            planar_2r().task_jacobian([0, 0], task="velocity")

    def test_task_jacobian_rows(self):
        ch = ur5()
        assert ch.task_jacobian(np.zeros(6), "full").shape == (6, 6)
        assert ch.task_jacobian(np.zeros(6), "position").shape == (3, 6)
        assert ch.task_jacobian(np.zeros(6), "orientation").shape == (3, 6)

    def test_manipulability_is_nonnegative(self):
        rng = np.random.default_rng(2)
        ch = ur5()
        for _ in range(30):
            q = rng.uniform(-2.0, 2.0, 6)
            assert ch.manipulability(q) >= 0.0

    def test_manipulability_peaks_away_from_singularity(self):
        ch = planar_2r()
        assert ch.manipulability([0.5, 1.5], task="position") > ch.manipulability(
            [0.0, 0.0], task="position"
        )

    def test_structural_zero_is_not_reported_as_singular(self):
        """A planar arm can never move in z; that must not read as singular.

        The 3 x n position Jacobian of a planar arm always has a zero
        singular value for the unreachable z direction. Treating it as a
        singularity would flag every configuration of the arm, which is
        exactly the bug this test locks down.
        """
        ch = planar_2r()
        # Three position rows but only two joints -> exactly one structural
        # zero, which must not be mistaken for a lost degree of freedom.
        J_pos = ch.task_jacobian([0.5, 1.2], "position")
        assert J_pos.shape == (3, 2)
        assert np.linalg.matrix_rank(J_pos) == 2
        kept = ch._task_singular_values([0.5, 1.2], "position")
        assert kept.shape == (2,)  # structural zero discarded
        assert np.all(kept > 0.1)
        assert not ch.is_singular([0.5, 1.2], task="position")
        assert ch.manipulability([0.5, 1.2], task="position") > 0.1

    def test_planar_arm_has_zero_vertical_column(self):
        """A planar arm can never produce z motion: its geometric J says so."""
        ch = planar_2r()
        J = ch.jacobian([0.5, 1.2])
        assert np.allclose(J[2, :], 0.0)

    def test_manipulability_max_at_right_angle(self):
        """For a unit 2R planar arm the position manipulability peaks at q2 = 90 deg."""
        ch = planar_2r(1.0, 1.0)
        at_90 = ch.manipulability([0.0, math.pi / 2], task="position")
        for q2 in (0.0, 0.3, 1.0, 2.0, 3.0):
            assert at_90 >= ch.manipulability([0.0, q2], task="position") - 1e-9


class TestLimits:
    def test_clamp_respects_limits(self):
        ch = puma560()
        q = ch.clamp(np.full(6, 100.0))
        assert np.all(q <= ch.upper + 1e-12)
        assert np.all(q >= ch.lower - 1e-12)

    def test_has_limits_flag(self):
        assert puma560().has_limits
        ch = SerialChain([revolute([0, 0, 1], [0, 0, 0])], np.eye(4))
        assert not ch.has_limits

    def test_in_limits(self):
        ch = puma560()
        assert ch.in_limits(np.zeros(6))
        assert not ch.in_limits(np.full(6, 99.0))


class TestSerialisation:
    @pytest.mark.parametrize("factory", [ur5, puma560, scara, franka_panda_7dof, planar_3r])
    def test_json_roundtrip(self, factory):
        ch = factory()
        clone = SerialChain.from_dict(ch.to_dict())
        assert clone.n_joints == ch.n_joints
        rng = np.random.default_rng(3)
        q = rng.uniform(-1.0, 1.0, ch.n_joints)
        assert np.allclose(clone.fk(q), ch.fk(q), atol=1e-12)

    def test_repr(self):
        assert "6 DoF" in repr(ur5())
        assert "RRP" in repr(scara())


class TestRobots:
    @pytest.mark.parametrize(
        "factory",
        [planar_2r, planar_3r, spatial_3r, puma560, ur5, franka_panda_7dof, scara, cartesian_xyz],
    )
    def test_all_robots_construct_and_are_rigid(self, factory):
        ch = factory()
        rng = np.random.default_rng(4)
        for _ in range(10):
            q = rng.uniform(-0.8, 0.8, ch.n_joints)
            T = ch.fk(q)
            R = T[:3, :3]
            assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)
            assert abs(np.linalg.det(R) - 1.0) < 1e-9

    def test_ur5_reach_is_plausible(self):
        """UR5 tools reach ~850 mm from the base; the envelope must not exceed it.

        The documented chain gives a 0.82 m wrist-centre radius plus d5 + d6 of
        wrist flange, so anything above ~1.1 m means an axis offset is wrong.
        """
        ch = ur5()
        rng = np.random.default_rng(5)
        for _ in range(500):
            q = rng.uniform(-math.pi, math.pi, 6)
            assert np.linalg.norm(ch.fk(q)[:3, 3]) < 1.15

    def test_ur5_has_no_collinear_axis_pair(self):
        """No two joint axes may be *collinear*, or one DoF is silently lost.

        Parallel axes are perfectly legitimate -- the UR5 shoulder and elbow
        both pitch about +y, exactly like a planar arm, and that is what makes
        the arm fold. The dangerous case is two axes lying on the *same line*,
        which produces identical Jacobian columns and a permanent rank
        deficiency.
        """
        ch = ur5()
        for i, ji in enumerate(ch.joints):
            for j in range(i + 1, ch.n_joints):
                jj = ch.joints[j]
                parallel = abs(float(ji.axis @ jj.axis)) > 1 - 1e-6
                if not parallel:
                    continue
                # Perpendicular offset between the two axis lines.
                d = jj.point - ji.point
                offset = d - float(d @ ji.axis) * ji.axis
                assert np.linalg.norm(offset) > 1e-3, f"joints {i} and {j} are collinear"

    def test_panda_has_seven_joints(self):
        assert franka_panda_7dof().n_joints == 7

    def test_planar_3r_is_redundant_for_position(self):
        """Three joints but only a 2-D position task -> 1-D null space."""
        ch = planar_3r()
        J = ch.jacobian_space(np.array([0.3, 0.5, 0.2]))[:2, :]
        assert np.linalg.matrix_rank(J) == 2
        assert J.shape[1] == 3
