"""Serial-chain kinematics using the product-of-exponentials (PoE) formulation.

Why PoE rather than Denavit-Hartenberg?
---------------------------------------
DH forces a frame convention on every joint and its parameters are not
continuous (a small change in the mechanism can make the parameters jump).
PoE describes the chain with *screw axes in the space frame* plus the
zero-configuration pose, which is smooth, needs no per-joint frame bookkeeping,
and makes both the forward map and the Jacobian a one-liner:

    T(q) = exp([S1] q1) exp([S2] q2) ... exp([Sn] qn) M

The body Jacobian falls out of the same structure, so everything downstream
(IK, dynamics, control) consumes one consistent representation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .se3 import adjoint, se3_inverse, skew, so3_exp

__all__ = ["Joint", "SerialChain", "revolute", "prismatic"]


@dataclass
class Joint:
    """A single 1-DoF joint expressed as a screw axis in the space frame.

    Attributes
    ----------
    axis:
        Unit direction of the screw axis.
    point:
        Any point on the axis (only the component perpendicular to ``axis``
        matters for a revolute joint).
    kind:
        ``"revolute"`` or ``"prismatic"``.
    lower, upper:
        Joint limits in radians (revolute) or metres (prismatic). ``None``
        means unlimited.
    name:
        Optional label used in reports and plots.
    """

    axis: np.ndarray
    point: np.ndarray = field(default_factory=lambda: np.zeros(3))
    kind: str = "revolute"
    lower: float | None = None
    upper: float | None = None
    name: str = ""

    def __post_init__(self) -> None:
        self.axis = np.asarray(self.axis, dtype=float).reshape(3)
        n = np.linalg.norm(self.axis)
        if n < 1e-12:
            raise ValueError("joint axis must be non-zero")
        self.axis = self.axis / n
        self.point = np.asarray(self.point, dtype=float).reshape(3)
        if self.kind not in ("revolute", "prismatic"):
            raise ValueError(f"unknown joint kind {self.kind!r}")

    def screw(self) -> np.ndarray:
        """6-vector screw axis ``[v, omega]`` in the space frame."""
        if self.kind == "revolute":
            return np.concatenate([-np.cross(self.axis, self.point), self.axis])
        return np.concatenate([self.axis, np.zeros(3)])

    # -- fast exponential ---------------------------------------------------
    def transform(self, q: float) -> np.ndarray:
        """Closed-form ``exp([S] q)`` for this joint.

        The general :func:`kinema.se3.se3_exp` builds the SO(3) left Jacobian
        and a `V @ rho` product, which costs several small matrix products
        per joint even though a screw already carries all the structure
        needed. For a unit-axis screw the exponential has a closed form:

        * revolute about the line ``{point + t * axis}``:
          ``R = Rodrigues(axis * q)`` and ``p = (I - R) point - (axis . point) axis``
        * prismatic: ``R = I`` and ``p = axis * q``

        Both are validated against ``se3_exp`` in the test suite. This matters
        because forward kinematics is called hundreds of times per IK solve.
        """
        if abs(q) < 1e-12:
            return np.eye(4)

        T = np.eye(4)
        if self.kind == "prismatic":
            T[:3, 3] = self.axis * q
            return T

        R = so3_exp(self.axis * q)
        T[:3, :3] = R
        T[:3, 3] = (np.eye(3) - R) @ self.point
        return T

    def clamp(self, q: float) -> float:
        """Clamp ``q`` into the joint's limits (identity when unlimited)."""
        if self.lower is not None:
            q = max(q, self.lower)
        if self.upper is not None:
            q = min(q, self.upper)
        return q

    def in_limits(self, q: float, tol: float = 1e-9) -> bool:
        if self.lower is not None and q < self.lower - tol:
            return False
        return not (self.upper is not None and q > self.upper + tol)


def revolute(
    axis, point, lower: float | None = None, upper: float | None = None, name: str = ""
) -> Joint:
    """Convenience constructor for a revolute joint."""
    return Joint(axis=axis, point=point, kind="revolute", lower=lower, upper=upper, name=name)


def prismatic(
    axis, lower: float | None = None, upper: float | None = None, name: str = ""
) -> Joint:
    """Convenience constructor for a prismatic joint."""
    return Joint(axis=axis, kind="prismatic", lower=lower, upper=upper, name=name)


class SerialChain:
    """An open kinematic chain of 1-DoF joints.

    Parameters
    ----------
    joints:
        Ordered from base to tip.
    home:
        The 4x4 pose of the tool frame at ``q = 0``.
    """

    def __init__(self, joints: list[Joint], home: np.ndarray, name: str = "chain"):
        if not joints:
            raise ValueError("a chain needs at least one joint")
        self.joints = list(joints)
        self.home = np.asarray(home, dtype=float)
        if self.home.shape != (4, 4):
            raise ValueError("home must be a 4x4 transform")
        self.name = name
        self.screws = np.array([j.screw() for j in self.joints])
        self._n = len(self.joints)

    _TASKS = ("full", "position", "orientation")

    # ------------------------------------------------------------------ #
    # properties
    # ------------------------------------------------------------------ #
    @property
    def n_joints(self) -> int:
        return self._n

    @property
    def lower(self) -> np.ndarray:
        return np.array([-np.inf if j.lower is None else j.lower for j in self.joints])

    @property
    def upper(self) -> np.ndarray:
        return np.array([np.inf if j.upper is None else j.upper for j in self.joints])

    @property
    def has_limits(self) -> bool:
        return any(j.lower is not None or j.upper is not None for j in self.joints)

    def clamp(self, q) -> np.ndarray:
        q = np.asarray(q, dtype=float).reshape(self._n)
        return np.array([j.clamp(v) for j, v in zip(self.joints, q, strict=False)])

    def in_limits(self, q, tol: float = 1e-9) -> bool:
        q = np.asarray(q, dtype=float).reshape(self._n)
        return all(j.in_limits(v, tol) for j, v in zip(self.joints, q, strict=False))

    # ------------------------------------------------------------------ #
    # forward kinematics
    # ------------------------------------------------------------------ #
    def fk(self, q) -> np.ndarray:
        """Tool pose for joint configuration ``q``."""
        q = np.asarray(q, dtype=float).reshape(self._n)
        T = np.eye(4)
        for qi, joint in zip(q, self.joints, strict=False):
            if abs(qi) > 0.0:
                T = T @ joint.transform(qi)
        return T @ self.home

    def fk_all(self, q) -> list[np.ndarray]:
        """Poses of every frame along the chain, base first, tool last."""
        q = np.asarray(q, dtype=float).reshape(self._n)
        out = [np.eye(4)]
        T = np.eye(4)
        for qi, joint in zip(q, self.joints, strict=False):
            if abs(qi) > 0.0:
                T = T @ joint.transform(qi)
            out.append(T.copy())
        out[-1] = out[-1] @ self.home
        return out

    def joint_positions(self, q) -> np.ndarray:
        """World positions along the chain, base first and tool tip last.

        The first row is the base origin and the last row is the tool tip, so
        the result can be fed straight to a plot. Coincident consecutive
        points are dropped: a ground-mounted base joint sits *at* the origin,
        and repeating it would put a spurious vertex in every rendering.
        """
        q = np.asarray(q, dtype=float).reshape(self._n)
        pts = [np.zeros(3)]
        T = np.eye(4)
        for qi, joint in zip(q, self.joints, strict=False):
            if abs(qi) > 0.0:
                T = T @ joint.transform(qi)
            pts.append(T[:3, 3].copy())
        pts.append((T @ self.home)[:3, 3])
        out = [pts[0]]
        for p in pts[1:]:
            if np.linalg.norm(p - out[-1]) > 1e-12:
                out.append(p)
        return np.array(out)

    # ------------------------------------------------------------------ #
    # differential kinematics
    # ------------------------------------------------------------------ #
    # Three distinct Jacobians live here, and conflating them is the classic
    # way to get subtly wrong robotics code:
    #
    #   jacobian_space  - the PoE space Jacobian. Its columns are screw axes
    #                     transformed into the space frame. It maps q_dot to
    #                     the *space twist* [v; w], whose linear part is the
    #                     velocity of the body-fixed point currently sitting
    #                     at the space origin -- not the tool velocity.
    #
    #   jacobian_body   - T^-1 T_dot. Maps q_dot to the body twist. This is
    #                     what pairs cleanly with an se3_log() pose error.
    #
    #   jacobian        - the geometric Jacobian everyone actually means when
    #                     they say "the Jacobian": maps q_dot to the tool's
    #                     velocity [p_dot; w], both in the space frame. This
    #                     is the one to use for task-space control and for
    #                     anything you would validate with finite differences.
    #
    # They are related by v_tool = v_space + w x p_tool, i.e.
    # J_geo = [[I, -skew(p)], [0, I]] @ J_space.
    # ------------------------------------------------------------------ #
    def jacobian_space(self, q) -> np.ndarray:
        """Product-of-exponentials space Jacobian, shape ``(6, n)``.

        Columns are the screw axes carried into the space frame by the joints
        that precede them. Returns the *space twist* Jacobian, not the
        geometric one -- see :meth:`jacobian` for the difference.
        """
        q = np.asarray(q, dtype=float).reshape(self._n)
        J = np.zeros((6, self._n))
        T = np.eye(4)
        for i, joint in enumerate(self.joints):
            J[:, i] = adjoint(T) @ self.screws[i]
            if abs(q[i]) > 0.0:
                T = T @ joint.transform(q[i])
        return J

    def jacobian_body(self, q, T: np.ndarray | None = None) -> np.ndarray:
        """Body Jacobian: maps ``q_dot`` to the twist ``T^-1 T_dot``.

        Pass ``T`` when the tool pose is already known to avoid recomputing
        forward kinematics.
        """
        if T is None:
            T = self.fk(q)
        return adjoint(se3_inverse(T)) @ self.jacobian_space(q)

    def fk_jacobian(self, q, task: str = "full") -> tuple[np.ndarray, np.ndarray]:
        """Tool pose and geometric Jacobian in a single pass.

        The space Jacobian needs every intermediate product
        ``exp(S1 q1) ... exp(Si qi)``, and forward kinematics needs the final
        one. Computing them separately evaluates each exponential twice, which
        in practice dominates the cost of a whole IK iteration. This walks the
        chain once and builds both.

        Returns ``(T, J)`` where ``J`` is the geometric Jacobian restricted to
        the rows for ``task`` (``"full"``, ``"position"`` or ``"orientation"``).
        """
        q = np.asarray(q, dtype=float).reshape(self._n)
        exps = [
            j.transform(qi) if abs(qi) > 0.0 else None
            for j, qi in zip(self.joints, q, strict=False)
        ]

        # Space Jacobian: column i uses the product of all *previous* factors.
        Js = np.zeros((6, self._n))
        T = np.eye(4)
        for i in range(self._n):
            Js[:, i] = adjoint(T) @ self.screws[i]
            exp_i = exps[i]
            if exp_i is not None:
                T = T @ exp_i
        T_tool = T @ self.home

        # Convert the space twist Jacobian to the geometric one.
        p = T_tool[:3, 3]
        J = Js
        J[:3, :] = Js[:3, :] - skew(p) @ Js[3:, :]

        if task == "position":
            return T_tool, J[:3, :]
        if task == "orientation":
            return T_tool, J[3:, :]
        return T_tool, J

    def jacobian(self, q, T: np.ndarray | None = None) -> np.ndarray:
        """Geometric Jacobian in the space frame, shape ``(6, n)``.

        Rows 0:3 give the tool's linear velocity and rows 3:6 its angular
        velocity, so ``J @ q_dot == [p_dot, omega]``. This is the Jacobian to
        use for task-space control and the one that survives a finite
        difference check against ``fk``.

        Pass ``T`` when the tool pose is already known to avoid recomputing
        forward kinematics.
        """
        if T is None:
            T = self.fk(q)
        p = T[:3, 3]
        J_s = self.jacobian_space(q)
        J = J_s.copy()
        J[:3, :] = J_s[:3, :] - skew(p) @ J_s[3:, :]
        return J

    # ------------------------------------------------------------------ #
    # singularities and manipulability
    # ------------------------------------------------------------------ #
    def task_jacobian(self, q, task: str = "full") -> np.ndarray:
        """Geometric Jacobian restricted to the rows relevant to ``task``.

        Parameters
        ----------
        task:
            ``"full"`` keeps all six rows (tool linear + angular velocity),
            ``"position"`` only the three linear rows, ``"orientation"`` only
            the three angular ones.

        Notes
        -----
        The distinction is not cosmetic. A 2R planar arm at full extension
        has two independent Jacobian *columns*, so for a 6-D pose task it is
        locally full rank and a naive minimum-singular-value test reports
        "fine". Yet both columns produce parallel tool velocities, so for a
        *position* task the arm cannot move radially at all. Both statements
        are correct; which one matters depends on the task.
        """
        if task not in self._TASKS:
            raise ValueError(f"task must be one of {self._TASKS}, got {task!r}")
        J = self.jacobian(q)
        if task == "position":
            return J[:3, :]
        if task == "orientation":
            return J[3:, :]
        return J

    def _task_singular_values(self, q, task: str) -> np.ndarray:
        """Singular values of the task Jacobian, excluding structural zeros.

        A ``k x n`` Jacobian with ``n < k`` has at least ``k - n`` zero
        singular values that say nothing about the mechanism: they describe
        task directions the arm was never built to move in (a planar arm has
        no vertical linear velocity, ever). Counting them would flag every
        configuration of every under-actuated arm as singular. Only the
        ``min(k, n)`` largest values carry kinematic information; a genuine
        singularity still shows up as a zero within that retained set.
        """
        J = self.task_jacobian(q, task)
        sv = np.linalg.svd(J, compute_uv=False)  # descending
        return sv[: min(J.shape)]

    def manipulability(self, q, task: str = "full") -> float:
        """Yoshikawa manipulability: the product of the Jacobian singular values.

        The original definition is ``sqrt(det(J J^T))``, valid only for a
        square Jacobian on a 6-DoF chain. Written literally it is
        *identically zero* for any arm with fewer than six joints, because
        ``J J^T`` is then rank deficient -- every under-actuated manipulator
        would score 0.0 everywhere and the measure would be worthless. The
        product of the non-structural singular values agrees with the paper
        in the square case, extends cleanly to redundant and under-actuated
        chains, and still returns exactly zero at a true singularity.
        """
        return float(np.prod(self._task_singular_values(q, task)))

    def is_singular(self, q, threshold: float = 1e-3, task: str = "full") -> bool:
        """True when the smallest meaningful singular value is below ``threshold``."""
        return bool(float(self._task_singular_values(q, task).min()) < threshold)

    # ------------------------------------------------------------------ #
    # representation helpers
    # ------------------------------------------------------------------ #
    def to_dict(self) -> dict:
        """JSON-serialisable description of the chain."""
        return {
            "name": self.name,
            "home": self.home.tolist(),
            "joints": [
                {
                    "axis": j.axis.tolist(),
                    "point": j.point.tolist(),
                    "kind": j.kind,
                    "lower": j.lower,
                    "upper": j.upper,
                    "name": j.name,
                }
                for j in self.joints
            ],
        }

    @classmethod
    def from_dict(cls, data: dict) -> SerialChain:
        joints = [
            Joint(
                axis=j["axis"],
                point=j["point"],
                kind=j["kind"],
                lower=j.get("lower"),
                upper=j.get("upper"),
                name=j.get("name", ""),
            )
            for j in data["joints"]
        ]
        return cls(joints, np.array(data["home"], dtype=float), data.get("name", "chain"))

    def __repr__(self) -> str:
        kinds = "".join(j.kind[0].upper() for j in self.joints)
        return f"<SerialChain {self.name!r} {self._n} DoF [{kinds}]>"
