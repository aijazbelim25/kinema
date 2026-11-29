"""Minimal example: forward kinematics, Jacobian, and inverse kinematics.

Run::

    python examples/basic_usage.py
"""

from __future__ import annotations

import numpy as np

from kinema import euler_to_rot, se3, solve_dls, solve_multi_start, ur5


def main() -> None:
    arm = ur5()
    print(f"loaded: {arm}")

    # ---- forward kinematics -------------------------------------------------
    q = np.zeros(arm.n_joints)
    T = arm.fk(q)
    print("\nzero-configuration tool pose:")
    print(np.round(T, 4))

    # ---- Jacobian and manipulability ---------------------------------------
    J = arm.jacobian(q)
    print(f"\nJacobian shape: {J.shape}")
    print(f"manipulability at q=0: {arm.manipulability(q):.6f}")

    # A dyadic singularity is not the same as a rank deficiency: report both.
    sv = np.linalg.svd(J, compute_uv=False)
    print(f"condition number: {sv.max() / max(sv.min(), 1e-12):.2f}")

    # ---- inverse kinematics -------------------------------------------------
    goal = se3(R=euler_to_rot(0, 45, 0), p=np.array([0.35, 0.10, 0.55]))

    sol = solve_dls(arm, goal)
    print(f"\nDLS: {sol}")
    print(f"  q          = {np.round(sol.q, 4)}")
    print(f"  pos error  = {sol.pos_error:.2e} m")
    print(f"  rot error  = {sol.rot_error:.2e} rad")
    print(f"  iterations = {sol.iterations}")

    # ---- verify the answer independently -----------------------------------
    achieved = arm.fk(sol.q)
    drift = np.linalg.norm(achieved[:3, 3] - goal[:3, 3])
    print(f"\nindependent check: tool landed {drift:.2e} m from the target")

    # ---- multi-start for a harder (redundant) goal -------------------------
    sol2 = solve_multi_start(arm, goal, restarts=12, prefer="max_manipulability")
    print(f"\nmulti-start (max manipulability): {sol2}")
    print(f"  manipulability of the found pose: {arm.manipulability(sol2.q):.6f}")


if __name__ == "__main__":
    main()
