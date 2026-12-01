"""``kinema`` command-line interface.

Examples
--------
    kinema robots
    kinema fk ur5 --q 0 -1.2 1.4 -0.2 0 0
    kinema ik panda_7dof --pos 0.4 0.1 0.6 --rpy 0 45 0
    kinema bench --robot ur5 --trials 200
    kinema plot puma560 --out arm.png
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable

import numpy as np

from . import __version__
from .chain import SerialChain
from .ik import solve_dls, solve_lm, solve_multi_start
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
from .se3 import euler_to_rot, se3

ROBOTS: dict[str, Callable[[], SerialChain]] = {
    "planar_2r": planar_2r,
    "planar_3r": planar_3r,
    "spatial_3r": spatial_3r,
    "puma560": puma560,
    "ur5": ur5,
    "panda_7dof": franka_panda_7dof,
    "scara": scara,
    "cartesian_xyz": cartesian_xyz,
}


def _robot(name: str) -> SerialChain:
    key = name.lower()
    if key not in ROBOTS:
        raise SystemExit(f"unknown robot {name!r}. Available: {', '.join(sorted(ROBOTS))}")
    return ROBOTS[key]()


def _fmt_matrix(T: np.ndarray) -> str:
    lines = []
    for row in T:
        lines.append("  [" + "  ".join(f"{v: .5f}" for v in row) + "]")
    return "\n".join(lines)


def cmd_robots(args) -> int:
    rows = []
    for name in sorted(ROBOTS):
        ch = ROBOTS[name]()
        kinds = "".join("R" if j.kind == "revolute" else "P" for j in ch.joints)
        rows.append((name, ch.n_joints, kinds, ch.name))
    w = max(len(r[0]) for r in rows)
    print(f"{'robot'.ljust(w)}  dof  joints  name")
    print(f"{'-' * w}  ---  ------  ----")
    for name, n, kinds, disp in rows:
        print(f"{name.ljust(w)}  {n:>3}  {kinds:<6}  {disp}")
    return 0


def cmd_fk(args) -> int:
    ch = _robot(args.robot)
    q = np.array(args.q if args.q else [0.0] * ch.n_joints, dtype=float)
    if q.size != ch.n_joints:
        raise SystemExit(f"{args.robot} needs {ch.n_joints} joint values, got {q.size}")
    T = ch.fk(q)
    if args.json:
        print(json.dumps({"q": q.tolist(), "T": T.tolist()}, indent=2))
    else:
        print(f"{ch.name} forward kinematics at q = {np.round(q, 4).tolist()}")
        print("T =\n" + _fmt_matrix(T))
        print(f"\ntool position: {np.round(T[:3, 3], 5).tolist()}")
        print(f"manipulability: {ch.manipulability(q):.6f}")
        print(f"singular: {ch.is_singular(q)}")
    return 0


def cmd_ik(args) -> int:
    ch = _robot(args.robot)
    pos = np.array(args.pos, dtype=float)
    rpy = np.array(args.rpy, dtype=float)
    T_goal = se3(R=euler_to_rot(rpy[0], rpy[1], rpy[2], degrees=True), p=pos)

    t0 = time.perf_counter()
    if args.solver == "dls":
        sol = solve_dls(ch, T_goal)
    elif args.solver == "lm":
        sol = solve_lm(ch, T_goal)
    else:
        sol = solve_multi_start(ch, T_goal, restarts=args.restarts)
    dt = time.perf_counter() - t0

    if args.json:
        print(
            json.dumps(
                {
                    "robot": ch.name,
                    "solver": args.solver,
                    "q": sol.q.tolist(),
                    "success": sol.success,
                    "iterations": sol.iterations,
                    "pos_error_m": sol.pos_error,
                    "rot_error_rad": sol.rot_error,
                    "within_limits": sol.within_limits,
                    "solve_time_s": dt,
                },
                indent=2,
            )
        )
    else:
        print(f"{ch.name} IK ({args.solver})")
        print(f"  target    : pos={pos.tolist()} rpy={rpy.tolist()}")
        print(f"  solution  : {np.round(sol.q, 5).tolist()}")
        print(f"  converged : {sol.success} in {sol.iterations} iters ({dt * 1000:.2f} ms)")
        print(f"  pos error : {sol.pos_error:.3e} m")
        print(f"  rot error : {sol.rot_error:.3e} rad")
        print(f"  limits ok : {sol.within_limits}")
    return 0 if sol.success else 1


def cmd_bench(args) -> int:
    """Random-target IK benchmark: the numbers you put in a README."""
    ch = _robot(args.robot)
    rng = np.random.default_rng(args.seed)

    # Only sample reachable targets: use FK from random configurations.
    samples = []
    lo = np.where(np.isfinite(ch.lower), ch.lower, -np.pi)
    hi = np.where(np.isfinite(ch.upper), ch.upper, np.pi)
    for _ in range(args.trials):
        q_true = rng.uniform(lo * 0.85, hi * 0.85)
        samples.append(ch.fk(q_true))

    solver = {"dls": solve_dls, "lm": solve_lm}.get(args.solver)
    if solver is None:
        raise SystemExit("--solver must be dls or lm")

    ok, times, iters, perr, rerr = 0, [], [], [], []
    for T in samples:
        t0 = time.perf_counter()
        sol = solver(ch, T)
        times.append(time.perf_counter() - t0)
        iters.append(sol.iterations)
        perr.append(sol.pos_error)
        rerr.append(sol.rot_error)
        ok += int(sol.success)

    t = np.array(times) * 1000.0
    print(f"benchmark: {ch.name} ({ch.n_joints} DoF) - solver={args.solver}")
    print(f"  trials        : {args.trials}")
    print(f"  success rate  : {100.0 * ok / args.trials:.2f} %")
    print(f"  latency p50   : {np.percentile(t, 50):.3f} ms")
    print(f"  latency p95   : {np.percentile(t, 95):.3f} ms")
    print(f"  latency max   : {float(np.max(t)):.3f} ms")
    print(f"  iters (mean)  : {np.mean(iters):.1f}")
    print(f"  pos err (med) : {np.median(perr):.3e} m")
    print(f"  rot err (med) : {np.median(rerr):.3e} rad")
    return 0 if ok == args.trials else 1


def cmd_plot(args) -> int:
    """Render the arm and a workspace point cloud to a PNG."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise SystemExit("plotting needs matplotlib: pip install kinema[plot]") from exc

    ch = _robot(args.robot)

    # A zero configuration is usually straight, which renders as a single
    # uninformative line. Default to a bent pose unless the caller insists.
    if args.q:
        q = np.array(args.q, dtype=float)
    else:
        mid = np.where(np.isfinite(ch.lower), ch.lower, -np.pi) * 0.5
        top = np.where(np.isfinite(ch.upper), ch.upper, np.pi) * 0.5
        q = (mid + top) / 2.0

    pts = ch.joint_positions(q)

    BG = "#0b0c10"
    INK = "#e8e9ee"
    DIM = "#8b90a0"
    ACC = "#ff5d7d"
    CLOUD = "#4d9dff"

    fig = plt.figure(figsize=(7.2, 6.2), dpi=150, facecolor=BG)
    ax = fig.add_subplot(111, projection="3d", facecolor=BG)

    if args.workspace:
        rng = np.random.default_rng(0)
        lo = np.where(np.isfinite(ch.lower), ch.lower, -np.pi)
        hi = np.where(np.isfinite(ch.upper), ch.upper, np.pi)
        cloud = np.array([ch.fk(rng.uniform(lo, hi))[:3, 3] for _ in range(args.workspace)])
        ax.scatter(
            cloud[:, 0],
            cloud[:, 1],
            cloud[:, 2],
            s=1.2,
            alpha=0.30,
            c=CLOUD,
            depthshade=False,
            linewidths=0,
            label="reachable workspace",
        )

    # Glow pass then a crisp pass, so the arm reads against the cloud.
    ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], "-", lw=9, c=ACC, alpha=0.22, zorder=5)
    ax.plot(
        pts[:, 0],
        pts[:, 1],
        pts[:, 2],
        "-o",
        lw=3.4,
        ms=8,
        c=ACC,
        mec="#ffd0da",
        mew=1.4,
        zorder=6,
        label=f"{ch.name} at q",
    )
    ax.scatter(*pts[0], s=180, c="#ffffff", marker="s", zorder=7, label="base")
    ax.scatter(*pts[-1], s=130, c="#35d99b", marker="*", zorder=7, label="tool")

    labels = ((ax.set_xlabel, "x [m]"), (ax.set_ylabel, "y [m]"), (ax.set_zlabel, "z [m]"))
    for axis, name in labels:
        axis(name, color=DIM, fontsize=9, labelpad=2)

    ax.set_title(
        f"{ch.name}  ·  {ch.n_joints} DoF",
        color=INK,
        fontsize=13,
        pad=14,
        fontweight="600",
    )
    ax.set_box_aspect((1, 1, 0.85))
    ax.tick_params(colors=DIM, labelsize=7)
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.set_facecolor("#12141b")
        pane.set_edgecolor("#232733")
    ax.grid(True, color="#22262f", lw=0.5)
    leg = ax.legend(
        loc="upper left",
        fontsize=7.5,
        facecolor="#12141b",
        edgecolor="#232733",
        labelcolor=INK,
        framealpha=0.9,
    )
    for txt in leg.get_texts():
        txt.set_color(INK)

    fig.tight_layout()
    fig.savefig(args.out, facecolor=BG)
    plt.close(fig)
    print(f"wrote {args.out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="kinema",
        description="Kinematics toolkit for serial robot arms.",
    )
    p.add_argument("--version", action="version", version=f"kinema {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("robots", help="list the built-in manipulators")
    s.set_defaults(func=cmd_robots)

    s = sub.add_parser("fk", help="forward kinematics")
    s.add_argument("robot")
    s.add_argument("--q", type=float, nargs="+", help="joint values")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_fk)

    s = sub.add_parser("ik", help="inverse kinematics")
    s.add_argument("robot")
    s.add_argument("--pos", type=float, nargs=3, required=True, help="target x y z")
    s.add_argument(
        "--rpy", type=float, nargs=3, default=[0, 0, 0], help="roll pitch yaw in degrees"
    )
    s.add_argument("--solver", choices=["dls", "lm", "multistart"], default="dls")
    s.add_argument("--restarts", type=int, default=16)
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_ik)

    s = sub.add_parser("bench", help="random-target IK benchmark")
    s.add_argument("--robot", default="ur5")
    s.add_argument("--trials", type=int, default=200)
    s.add_argument("--solver", choices=["dls", "lm"], default="dls")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_bench)

    s = sub.add_parser("plot", help="render the arm to PNG")
    s.add_argument("robot")
    s.add_argument("--q", type=float, nargs="+")
    s.add_argument("--workspace", type=int, default=0, help="sample N workspace points")
    s.add_argument("--out", default="robot.png")
    s.set_defaults(func=cmd_plot)

    return p


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
