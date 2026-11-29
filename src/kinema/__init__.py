"""kinema - rigid-body kinematics for serial robot arms.

A small, dependency-light library implementing the product-of-exponentials
formulation of robot kinematics on SE(3), with modern inverse-kinematics
solvers and reference models of real industrial manipulators.
"""

from __future__ import annotations

__version__ = "0.1.0"

from .chain import Joint, SerialChain, prismatic, revolute
from .ik import IKSolution, solve_dls, solve_lm, solve_multi_start
from .robots import (
    cartesian_xyz,
    franka_panda_7dof,
    planar_2r,
    planar_3r,
    puma560,
    scara,
    spatial_3r,
    ur5,
)
from .se3 import (
    adjoint,
    euler_to_rot,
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
from .trajectory import (
    arc_trajectory,
    joint_trajectory,
    line_trajectory,
    min_jerk,
    quintic,
    trapezoidal,
)

__all__ = [
    "__version__",
    # core
    "SerialChain",
    "Joint",
    "revolute",
    "prismatic",
    # lie group
    "so3_exp",
    "so3_log",
    "se3_exp",
    "se3_log",
    "se3",
    "se3_inverse",
    "adjoint",
    "skew",
    "slerp",
    "rot_to_quat",
    "quat_to_rot",
    "euler_to_rot",
    # ik
    "IKSolution",
    "solve_dls",
    "solve_lm",
    "solve_multi_start",
    # reference robots
    "ur5",
    "puma560",
    "franka_panda_7dof",
    "scara",
    "cartesian_xyz",
    "planar_2r",
    "planar_3r",
    "spatial_3r",
    # trajectories
    "min_jerk",
    "quintic",
    "trapezoidal",
    "joint_trajectory",
    "line_trajectory",
    "arc_trajectory",
]
