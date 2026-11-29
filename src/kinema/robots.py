"""Reference manipulators, including real industrial arms with published dimensions."""

from __future__ import annotations

import math

import numpy as np

from .chain import SerialChain, prismatic, revolute
from .se3 import se3

__all__ = [
    "planar_2r",
    "planar_3r",
    "spatial_3r",
    "puma560",
    "ur5",
    "franka_panda_7dof",
    "scara",
    "cartesian_xyz",
]


def planar_2r(l1: float = 1.0, l2: float = 1.0) -> SerialChain:
    """Classic 2-link planar arm, revolute about +z."""
    z = np.array([0.0, 0.0, 1.0])
    joints = [
        revolute(z, np.zeros(3), -math.pi, math.pi, "shoulder"),
        revolute(z, np.array([l1, 0.0, 0.0]), -math.pi, math.pi, "elbow"),
    ]
    home = se3(p=np.array([l1 + l2, 0.0, 0.0]))
    return SerialChain(joints, home, name="planar_2r")


def planar_3r(l1: float = 1.0, l2: float = 1.0, l3: float = 0.5) -> SerialChain:
    """3-link planar arm — redundant for position-only tasks."""
    z = np.array([0.0, 0.0, 1.0])
    joints = [
        revolute(z, np.zeros(3), -math.pi, math.pi, "base"),
        revolute(z, np.array([l1, 0.0, 0.0]), -math.pi, math.pi, "elbow1"),
        revolute(z, np.array([l1 + l2, 0.0, 0.0]), -math.pi, math.pi, "elbow2"),
    ]
    home = se3(p=np.array([l1 + l2 + l3, 0.0, 0.0]))
    return SerialChain(joints, home, name="planar_3r")


def spatial_3r(shoulder_h: float = 1.0, reach: float = 1.5, wrist: float = 0.4) -> SerialChain:
    """A 3R arm with a vertical shoulder axis and two pitch joints.

    Exercises the full SE(3) machinery rather than staying in the plane.
    """
    z = np.array([0.0, 0.0, 1.0])
    y = np.array([0.0, 1.0, 0.0])
    joints = [
        revolute(z, np.zeros(3), -math.pi, math.pi, "base"),
        revolute(y, np.array([0.0, 0.0, shoulder_h]), -1.6, 1.6, "shoulder"),
        revolute(y, np.array([reach, 0.0, shoulder_h]), -2.6, 2.6, "elbow"),
    ]
    home = se3(p=np.array([reach + wrist, 0.0, shoulder_h]))
    return SerialChain(joints, home, name="spatial_3r")


def puma560() -> SerialChain:
    """PUMA 560 (Unimation, 6R) with its characteristic spherical wrist.

    The geometry matters: the last three axes must intersect at a common
    point (the tool centre point) and be mutually orthogonal. If the wrist
    screws are laid out carelessly two of them end up collinear, which makes
    the Jacobian rank deficient everywhere and leaves the arm unable to
    rotate about one axis at *any* configuration. That is a modelling bug,
    not a kinematic singularity, and it shows up as a near-zero success rate
    for every solver.

    Layout: base yaw about z, shoulder pitch about y, elbow pitch about y,
    then a roll-pitch-roll wrist whose axes meet at the wrist centre.
    """
    a2, a3, d3, d4 = 0.4318, 0.0203, 0.15005, 0.4318
    z = np.array([0.0, 0.0, 1.0])
    y = np.array([0.0, 1.0, 0.0])
    x = np.array([1.0, 0.0, 0.0])

    # Elbow at the end of the upper arm; the forearm runs to the wrist centre.
    elbow = np.array([a2, 0.0, 0.0])
    wrist = np.array([a2 + a3, 0.0, d3 + 0.0])

    joints = [
        # 1: base yaw, vertical axis through the origin
        revolute(z, np.zeros(3), -2.8, 2.8, "q1"),
        # 2: shoulder pitch, horizontal axis through the origin
        revolute(y, np.zeros(3), -3.05, 0.75, "q2"),
        # 3: elbow pitch, horizontal axis at the elbow
        revolute(y, elbow, -2.6, 0.75, "q3"),
        # 4: forearm roll about the forearm axis (x), through the forearm
        revolute(x, elbow, -1.9, 3.1, "q4"),
        # 5: wrist pitch about y at the wrist centre
        revolute(y, wrist, -1.75, 1.75, "q5"),
        # 6: wrist roll about x at the wrist centre, orthogonal to q5
        revolute(x, wrist, -4.6, 4.6, "q6"),
    ]
    # Tool frame sits d4 beyond the wrist centre along the forearm.
    home = se3(p=wrist + np.array([d4, 0.0, 0.0]))
    return SerialChain(joints, home, name="puma560")


def ur5() -> SerialChain:
    """Universal Robots UR5, 6R, dimensioned from the public datasheet.

    Kinematic parameters (metres, DH convention):
    ``d1=0.089159, a2=-0.425, a3=-0.39225, d4=0.10915, d5=0.09465, d6=0.0823``.

    Joint layout, base to tool:

    1. yaw about **z**, through ``(0,0,d1)``
    2. pitch about **y**, through ``(0,0,d1)``
    3. pitch about **y**, at the elbow ``(a2, 0, d1)``
    4. roll about **x**, at the elbow -- the forearm runs along +x
    5. pitch about **y**, at the wrist centre
    6. roll about **x**, at the wrist centre

    Axes 4, 5 and 6 all pass through the wrist centre and are mutually
    orthogonal, which is what gives the arm six independent velocity
    directions and a proper 850 mm reach. Two of the wrist axes ending up
    collinear is a modelling bug, not a singularity: it makes the Jacobian
    rank deficient at *every* configuration and silently caps the workspace.
    """
    d1, a2, a3, d4, d5, d6 = 0.089159, -0.425, -0.39225, 0.10915, 0.09465, 0.0823
    z = np.array([0.0, 0.0, 1.0])
    y = np.array([0.0, 1.0, 0.0])
    x = np.array([1.0, 0.0, 0.0])

    base = np.array([0.0, 0.0, d1])
    elbow = np.array([a2, 0.0, d1])
    wrist = np.array([a2 + a3, 0.0, d1 + d4])

    joints = [
        revolute(z, base, -2 * math.pi, 2 * math.pi, "q1"),
        revolute(y, base, -2 * math.pi, 2 * math.pi, "q2"),
        revolute(y, elbow, -2 * math.pi, 2 * math.pi, "q3"),
        revolute(x, elbow, -2 * math.pi, 2 * math.pi, "q4"),
        revolute(y, wrist, -2 * math.pi, 2 * math.pi, "q5"),
        revolute(x, wrist, -2 * math.pi, 2 * math.pi, "q6"),
    ]
    tool = wrist + np.array([d5 + d6, 0.0, 0.0])
    return SerialChain(joints, se3(p=tool), name="ur5")


def franka_panda_7dof() -> SerialChain:
    """Franka Emika Panda — 7R redundant arm, kinematic lengths from the manual.

    The extra DoF gives a one-dimensional null space, which is exactly what
    makes it a good test case: any IK solver that ignores redundancy will
    still "work" here but produce erratic joint motion.
    """
    d1, d3, d5, d7 = 0.333, 0.316, 0.384, 0.107
    a4, a5, a6, a7 = 0.0825, -0.0825, 0.0, 0.088
    z = np.array([0.0, 0.0, 1.0])
    y = np.array([0.0, 1.0, 0.0])
    np.array([1.0, 0.0, 0.0])

    joints = [
        revolute(z, np.array([0.0, 0.0, d1]), -2.8973, 2.8973, "j1"),
        revolute(y, np.array([0.0, 0.0, d1]), -1.7628, 1.7628, "j2"),
        revolute(z, np.array([0.0, 0.0, d1 + d3]), -2.8973, 2.8973, "j3"),
        revolute(y, np.array([a4, 0.0, d1 + d3]), -3.0718, -0.0698, "j4"),
        revolute(z, np.array([a4 + a5, 0.0, d1 + d3 + d5]), -2.8973, 2.8973, "j5"),
        revolute(y, np.array([a4 + a5 + a6, 0.0, d1 + d3 + d5]), -0.0175, 3.7525, "j6"),
        revolute(z, np.array([a4 + a5 + a6 + a7, 0.0, d1 + d3 + d5]), -2.8973, 2.8973, "j7"),
    ]
    home = se3(p=np.array([a4 + a5 + a6 + a7, 0.0, d1 + d3 + d5 + d7]))
    return SerialChain(joints, home, name="panda_7dof")


def scara(l1: float = 0.4, l2: float = 0.25, lift: float = 0.2) -> SerialChain:
    """SCARA: 2 revolute joints plus a prismatic z axis."""
    z = np.array([0.0, 0.0, 1.0])
    joints = [
        revolute(z, np.zeros(3), -2.2, 2.2, "q1"),
        revolute(z, np.array([l1, 0.0, 0.0]), -2.5, 2.5, "q2"),
        prismatic(z, -lift, lift, "z"),
    ]
    home = se3(p=np.array([l1 + l2, 0.0, 0.0]))
    return SerialChain(joints, home, name="scara")


def cartesian_xyz(sx: float = 0.5, sy: float = 0.5, sz: float = 0.3) -> SerialChain:
    """Cartesian gantry: three orthogonal prismatic joints."""
    joints = [
        prismatic(np.array([1.0, 0.0, 0.0]), 0.0, sx, "x"),
        prismatic(np.array([0.0, 1.0, 0.0]), 0.0, sy, "y"),
        prismatic(np.array([0.0, 0.0, 1.0]), 0.0, sz, "z"),
    ]
    return SerialChain(joints, np.eye(4), name="cartesian_xyz")
