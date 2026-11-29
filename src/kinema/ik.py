"""Inverse kinematics solvers: damped least squares and full nonlinear least squares."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .chain import SerialChain
from .se3 import adjoint, se3_inverse, se3_log, so3_log

__all__ = ["IKSolution", "solve_dls", "solve_lm", "solve_multi_start"]


@dataclass
class IKSolution:
    """Outcome of an IK solve.

    Attributes
    ----------
    q:
        Joint configuration found.
    success:
        True when the position and orientation tolerances were both met.
    iterations:
        Outer iterations consumed.
    pos_error:
        Final translational error in metres.
    rot_error:
        Final rotational error in radians.
    residual:
        Pose error norm used as the convergence metric.
    history:
        Per-iteration residual norms (useful for plotting convergence).
    within_limits:
        Whether the solution respects the joint limits.
    """

    q: np.ndarray
    success: bool
    iterations: int
    pos_error: float
    rot_error: float
    residual: float
    history: list[float] = field(default_factory=list)
    within_limits: bool = True

    def __repr__(self) -> str:
        status = "converged" if self.success else "FAILED"
        return (
            f"<IKSolution {status} iters={self.iterations} "
            f"pos={self.pos_error:.2e} m rot={self.rot_error:.2e} rad>"
        )


def _pose_error(T_cur: np.ndarray, T_goal: np.ndarray) -> np.ndarray:
    """Body-frame pose error ``xi`` with ``T_goal == T_cur @ exp(xi)``.

    The order matters and getting it wrong is silent. ``T_cur @ inv(T_goal)``
    is *not* this quantity: for a pure translation it returns the negated
    displacement, so a gradient solver built on it walks directly away from
    the goal while every dimension and dtype still look correct. The
    right-invariant error is ``inv(T_cur) @ T_goal``, whose log is the body
    twist that carries the current tool frame onto the goal.
    """
    return se3_log(se3_inverse(T_cur) @ T_goal)


def _split_error(e: np.ndarray) -> tuple[float, float]:
    return float(np.linalg.norm(e[:3])), float(np.linalg.norm(e[3:]))


def _errors(T_cur, T_goal) -> tuple[float, float]:
    dp = float(np.linalg.norm(T_cur[:3, 3] - T_goal[:3, 3]))
    dR = T_cur[:3, :3].T @ T_goal[:3, :3]
    ct = min(1.0, max(-1.0, (np.trace(dR) - 1.0) * 0.5))
    return dp, float(np.arccos(ct))


def _task_error_and_jacobian(
    chain: SerialChain,
    q: np.ndarray,
    T_goal: np.ndarray,
    task: str,
    T_cur: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the (error, Jacobian) pair appropriate for the requested task.

    This is where most hand-rolled IK implementations go wrong, so it is done
    explicitly rather than by slicing a pose-twist vector.

    The body twist ``xi = log(T_cur^-1 T_goal)`` looks like it decomposes
    cleanly into a linear and an angular half, and its first three components
    are often used as a "position error". They are not one. The linear part
    is ``V^-1(phi) R^T (p_goal - p_cur)``, so it is *coupled to the rotation
    error*: solving position-only with ``xi[:3]`` silently drags orientation
    into the objective, and the solver then fights a task it was told to
    ignore. Correct decomposition:

    * ``position``    -> error ``p_goal - p_cur`` (world frame),
                         Jacobian = rows 0:3 of the geometric Jacobian, whose
                         rows are literally ``d p_tool / d q``.
    * ``orientation`` -> error ``log(R_cur^T R_goal)``,
                         Jacobian = rows 3:6 of the geometric Jacobian.
    * ``full``        -> the body twist paired with the body Jacobian, which
                         is the numerically well-behaved choice for the
                         complete pose.
    """
    if T_cur is None:
        T_cur = chain.fk(q)
    if task == "position":
        return T_goal[:3, 3] - T_cur[:3, 3], chain.jacobian(q, T=T_cur)[:3, :]
    if task == "orientation":
        R_cur, R_goal = T_cur[:3, :3], T_goal[:3, :3]
        return so3_log(R_cur.T @ R_goal), chain.jacobian(q, T=T_cur)[3:, :]
    if task == "full":
        return se3_log(se3_inverse(T_cur) @ T_goal), chain.jacobian_body(q, T=T_cur)
    raise ValueError(f"task must be 'full', 'position' or 'orientation', got {task!r}")


def _task_rows(task: str) -> np.ndarray:
    """Row index selection for a task-restricted pose error."""
    if task == "full":
        return np.arange(6)
    if task == "position":
        return np.arange(3)
    if task == "orientation":
        return np.arange(3, 6)
    raise ValueError(f"task must be 'full', 'position' or 'orientation', got {task!r}")


def _converged(dp: float, dr: float, task: str, pos_tol: float, rot_tol: float) -> bool:
    """Convergence test restricted to the components the task constrains."""
    ok = True
    if task in ("full", "position"):
        ok = ok and dp < pos_tol
    if task in ("full", "orientation"):
        ok = ok and dr < rot_tol
    return bool(ok)


def _fresh_seed(
    chain: SerialChain, T_goal: np.ndarray, task: str, samples: int = 20, seed: int = 0
) -> np.ndarray:
    """Sample random configurations and return the one with the lowest task error.

    Used when a solve has stalled: the point is to escape the current basin,
    so the sample is drawn from the whole joint range rather than around the
    previous iterate.
    """
    lower, upper = chain.lower, chain.upper
    lo = np.where(np.isfinite(lower), lower, -np.pi)
    hi = np.where(np.isfinite(upper), upper, np.pi)
    rng = np.random.default_rng(seed)
    rows = _task_rows(task)
    best, best_err = None, np.inf
    for _ in range(samples):
        cand = chain.clamp(rng.uniform(lo, hi))
        err = float(np.linalg.norm(_pose_error(chain.fk(cand), T_goal)[rows]))
        if err < best_err:
            best, best_err = cand, err
    return best if best is not None else (lo + hi) / 2.0


def _best_initial_guess(
    chain: SerialChain, T_goal: np.ndarray, task: str, samples: int = 12, seed: int = 0
) -> np.ndarray:
    """Choose a starting configuration by evaluating a spread of candidates.

    A local IK solver converges to the nearest solution, so the seed decides
    which one you get -- and a badly placed seed makes convergence
    impossible, not merely slow. The textbook example: solve for a planar arm
    reaching the point directly *opposite* its mid-range pose and the
    gradient walk must pass exactly through the singularity, where the
    Jacobian is rank deficient and the step vanishes.

    The fix used by production IK stacks is cheap coarse sampling: score a
    handful of well-spread configurations by their actual task error and
    start from the best. This costs a few dozen forward evaluations (well
    under a millisecond for these chains) and removes an entire class of
    failures that no amount of damping can address.

    Candidates are the mid-range pose, the nudge from a singular start, and a
    low-discrepancy coverage of the joint range.
    """
    lower, upper = chain.lower, chain.upper
    lo = np.where(np.isfinite(lower), lower, -np.pi)
    hi = np.where(np.isfinite(upper), upper, np.pi)
    mid = (lo + hi) / 2.0

    # Cheap first: only consult the nudge when the mid-range pose is actually
    # singular, which is the common case but not the majority of solves.
    candidates = [mid]
    if chain.is_singular(mid, threshold=1e-2, task=task):
        candidates.append(_nudge_off_singularity(chain, mid, task))

    # Low-discrepancy spread over the joint range.
    golden = (math.sqrt(5.0) - 1.0) / 2.0
    for k in range(samples):
        offsets = np.array([((k + 1) * (j + 1) * golden) % 1.0 for j in range(chain.n_joints)])
        candidates.append(lo + offsets * (hi - lo))

    rows = _task_rows(task)
    best, best_err = mid, np.inf
    for cand in candidates:
        cand = chain.clamp(cand)
        err = float(np.linalg.norm(_pose_error(chain.fk(cand), T_goal)[rows]))
        if err < best_err:
            best, best_err = cand, err
    return best


def _nudge_off_singularity(chain: SerialChain, q: np.ndarray, task: str = "full") -> np.ndarray:
    """Perturb an initial guess that starts on a kinematic singularity.

    The mid-range configuration is a conventional default, but for many arms
    it is *itself* a singularity -- a planar arm at mid-range sits perfectly
    straight, and a fully extended arm has no usable gradient direction. With
    joint limits active the solver can then pin against a limit and stall
    while reporting a huge residual. A deterministic perturbation avoids the
    trap at negligible cost.

    Two details matter and both are easy to get wrong:

    * The check is *task-aware*. Being well conditioned for a 6-D pose task
      says nothing about the position rows, and vice versa.
    * The search must move into the *interior* of the joint range. A random
      walk that is merely clamped to the limits cannot escape, because the
      degenerate start usually sits on a limit and clamping returns it
      unchanged. Candidates are therefore projected inside the range with a
      margin before being tested.
    """
    if not chain.is_singular(q, threshold=1e-2, task=task):
        return q

    lower, upper = chain.lower, chain.upper
    span = np.where(np.isfinite(lower) & np.isfinite(upper), upper - lower, np.pi)

    def interior(cand: np.ndarray) -> np.ndarray:
        margin = 0.15 * span
        lo = np.where(np.isfinite(lower), lower + margin, cand - margin)
        hi = np.where(np.isfinite(upper), upper - margin, cand + margin)
        return np.clip(cand, lo, hi)

    # Deterministic, limit-aware candidates: pull each joint in from the
    # limit it is sitting on, plus a small low-discrepancy spread. Kept
    # deliberately small -- this runs on every solve that starts singular, so
    # it must stay in the microseconds, not tens of milliseconds.
    n = q.size
    candidates = []
    for frac in (0.12, 0.28):
        candidates.append(interior(q - span * frac))
        candidates.append(interior(q + span * frac))
        for i in range(n):
            c = q.copy()
            c[i] = interior(np.array([q[i] + span[i] * frac]))[0]
            candidates.append(c)
            c = q.copy()
            c[i] = interior(np.array([q[i] - span[i] * frac]))[0]
            candidates.append(c)

    # Golden-ratio (low-discrepancy) offsets: 8 samples, not 64.
    golden = (math.sqrt(5.0) - 1.0) / 2.0
    for k in range(8):
        offsets = np.array([((k + 1) * (j + 1) * golden) % 1.0 - 0.5 for j in range(n)])
        candidates.append(interior(q + offsets * span))

    best, best_manip = q, -1.0
    for cand in candidates:
        m = chain.manipulability(cand, task)
        if m > best_manip:
            best, best_manip = cand, m
    return best if best_manip > 0.0 else q


def _damped_step(
    J: np.ndarray,
    e: np.ndarray,
    lam: float,
    lower: np.ndarray,
    upper: np.ndarray,
    q: np.ndarray | None,
) -> np.ndarray:
    """Damped least-squares step with active-set handling of joint limits.

    Solving ``dq = J^T (J J^T + lam^2 I)^-1 e`` and *then* clamping the result
    is the naive approach, and it stalls: a joint that hits its limit keeps
    receiving a step it cannot take, so its intended motion is never
    redistributed to the joints that still have room. Instead, joints already
    sitting on an active limit are frozen, their Jacobian columns removed, and
    the step is recomputed in the reduced space. That is what lets the solver
    walk along a limit instead of pressing into it.
    """
    m = J.shape[0]
    # A small absolute floor on the damping keeps ``A`` invertible even when
    # the caller drives lambda to zero on a perfectly conditioned problem and
    # an active limit removes a column. Without it numpy raises
    # LinAlgError("Singular matrix") on an otherwise solvable task.
    lam = max(float(lam), 1e-9)
    damp = (lam**2 + 1e-12) * np.eye(m)
    A = J @ J.T + damp

    try:
        x = J.T @ np.linalg.solve(A, e)
    except np.linalg.LinAlgError:  # pragma: no cover - defensive
        x = J.T @ np.linalg.lstsq(A, e, rcond=None)[0]

    if q is None:
        return x

    tol = 1e-9
    # A joint blocks only if the desired step pushes it further out.
    blocked = ((q <= lower + tol) & (x < 0)) | ((q >= upper - tol) & (x > 0))
    if not np.any(blocked):
        return x

    keep = ~blocked
    if not np.any(keep):
        return np.zeros_like(x)

    Jr = J[:, keep]
    Ar = Jr @ Jr.T + damp
    try:
        xr = Jr.T @ np.linalg.solve(Ar, e)
    except np.linalg.LinAlgError:  # pragma: no cover - defensive
        xr = Jr.T @ np.linalg.lstsq(Ar, e, rcond=None)[0]
    out = np.zeros_like(x)
    out[keep] = xr
    return out


def solve_dls(
    chain: SerialChain,
    T_goal: np.ndarray,
    q0=None,
    *,
    max_iters: int = 200,
    pos_tol: float = 1e-6,
    rot_tol: float = 1e-5,
    damping: float = 1e-2,
    max_step: float | None = None,
    respect_limits: bool = True,
    task: str = "full",
) -> IKSolution:
    """Damped least squares (Levenberg-Marquardt style) IK.

    Three things make this reliable rather than merely "usually works", and
    each addresses a distinct failure mode:

    1. **Damping.** The plain Newton step ``J^T (J J^T)^-1 e`` diverges at
       kinematic singularities, where ``J J^T`` is rank deficient. Adding
       ``lambda^2 I`` bounds the step and biases it toward gradient descent.
    2. **Backtracking.** A Gauss-Newton step is only tangent to the manifold;
       on a curved workspace it can overshoot. The step is halved until the
       residual genuinely decreases, or rejected.
    3. **Seed selection and restarts.** A local solver converges to whichever
       solution is nearest its start, and some starts are separated from the
       target by a singularity that no step size can cross. The seed is
       chosen by coarse sampling, and a stalled solve is restarted from a new
       seed instead of returning a bad answer.

    Parameters
    ----------
    chain:
        The serial chain to solve.
    T_goal:
        Desired tool pose (4x4).
    q0:
        Initial guess. When ``None``, a seed is chosen by coarse sampling.
    max_iters:
        Maximum outer iterations.
    pos_tol, rot_tol:
        Convergence thresholds in metres and radians.
    damping:
        Initial Levenberg-Marquardt damping ``lambda``.
    max_step:
        Per-joint step clamp in radians (or metres for prismatic joints).
    respect_limits:
        Clamp the solution into the joint limits each iteration.
    task:
        ``"full"`` solves the complete pose, ``"position"`` ignores
        orientation, ``"orientation"`` ignores position. A 6-D pose task on an
        arm with fewer than six joints is over-constrained; restricting the
        task is the correct fix, not a larger damping constant.
    """
    T_goal = np.asarray(T_goal, dtype=float)
    n = chain.n_joints
    _task_rows(task)  # validate early, before any work is done

    if q0 is None:
        q = _best_initial_guess(chain, T_goal, task)
    else:
        q = chain.clamp(np.asarray(q0, dtype=float).reshape(n).copy())

    lower, upper = chain.lower, chain.upper
    limited = chain.has_limits

    history: list[float] = []
    lam = float(damping)
    restarts_left = 8
    best_q, best_res = q.copy(), np.inf
    it = 0

    for it in range(1, max_iters + 1):  # noqa: B007 - reported in the result
        if task == "full":
            # One traversal yields both the pose and the Jacobian.
            _, J_geo = chain.fk_jacobian(q, task="full")
            T_cur = chain.fk(q)
            e = se3_log(se3_inverse(T_cur) @ T_goal)
            J = adjoint(se3_inverse(T_cur)) @ J_geo
        else:
            T_cur = chain.fk(q)
            e, J = _task_error_and_jacobian(chain, q, T_goal, task, T_cur=T_cur)
        residual = float(np.linalg.norm(e))
        history.append(residual)

        if residual < best_res:
            best_q, best_res = q.copy(), residual

        dp, dr = _errors(T_cur, T_goal)
        if _converged(dp, dr, task, pos_tol, rot_tol):
            best_q = q.copy()
            break

        # --- step -------------------------------------------------------
        dq = _damped_step(J, e, lam, lower, upper, q if (limited and respect_limits) else None)
        if max_step is not None:
            m = float(np.max(np.abs(dq)))
            if m > max_step:
                dq *= max_step / m

        # --- backtracking line search -----------------------------------
        accepted = False
        alpha = 1.0
        for _ in range(5):
            q_try = q + alpha * dq
            if limited and respect_limits:
                q_try = chain.clamp(q_try)
            T_try = chain.fk(q_try)
            if task == "full":
                e_try = se3_log(se3_inverse(T_try) @ T_goal)
            else:
                e_try, _ = _task_error_and_jacobian(chain, q_try, T_goal, task, T_cur=T_try)
            if float(np.linalg.norm(e_try)) < residual:
                q, accepted = q_try, True
                lam = max(lam * 0.5, 1e-8)
                break
            alpha *= 0.4

        if accepted:
            continue

        # --- recovery ---------------------------------------------------
        lam *= 8.0
        if lam < 1e7:
            continue  # more damping first: cheaper than a restart

        if restarts_left <= 0:
            break
        restarts_left -= 1
        lam = float(damping)
        # Seek a *different* starting basin: score fresh random seeds against
        # the target and take the best one. Restarting from the same seed
        # with a tiny jitter just walks back into the same local minimum.
        q = _fresh_seed(chain, T_goal, task, samples=32, seed=restarts_left + 101)

    # Report the best configuration visited, not merely the last one.
    q = best_q
    T_best = chain.fk(q)
    dp, dr = _errors(T_best, T_goal)
    ok = True
    if task in ("full", "position"):
        ok = ok and dp < max(pos_tol, 1e-6)
    if task in ("full", "orientation"):
        ok = ok and dr < max(rot_tol, 1e-5)

    return IKSolution(
        q=q,
        success=bool(ok),
        iterations=it,
        pos_error=dp,
        rot_error=dr,
        residual=best_res,
        history=history,
        within_limits=chain.in_limits(q, tol=1e-6),
    )


def solve_lm(
    chain: SerialChain,
    T_goal: np.ndarray,
    q0=None,
    *,
    max_iters: int = 300,
    pos_tol: float = 1e-7,
    rot_tol: float = 1e-6,
    respect_limits: bool = True,
    task: str = "full",
) -> IKSolution:
    """Full nonlinear least squares IK (trust-region Levenberg-Marquardt).

    Slower per iteration than :func:`solve_dls` but converges much more
    reliably on redundant (7-DoF) chains, because the damping is chosen by
    actual cost reduction rather than heuristically.
    """
    T_goal = np.asarray(T_goal, dtype=float)
    n = chain.n_joints
    if q0 is None:
        q = (chain.lower + chain.upper) / 2.0
        q = np.where(np.isfinite(q), q, 0.0)
    else:
        q = np.asarray(q0, dtype=float).reshape(n).copy()

    rows = _task_rows(task)

    def cost(x):
        e = _pose_error(chain.fk(x), T_goal)[rows]
        return float(e @ e)

    lam = 1e-3
    history = [float(np.sqrt(cost(q)))]
    it = 0
    for it in range(1, max_iters + 1):  # noqa: B007 - exposed in IKSolution
        dp, dr = _errors(chain.fk(q), T_goal)
        if dp < pos_tol and dr < rot_tol:
            break
        e = _pose_error(chain.fk(q), T_goal)[rows]
        J = chain.jacobian_body(q)  # pairs with the body-twist error above
        J = J[rows, :]
        c0 = float(e @ e)
        improved = False
        for _ in range(12):
            A = J @ J.T + lam * np.eye(len(rows))
            dq = J.T @ np.linalg.solve(A, e)
            max_step = 0.5
            m = float(np.max(np.abs(dq)))
            if m > max_step:
                dq *= max_step / m
            q_try = q + dq
            if respect_limits:
                q_try = chain.clamp(q_try)
            c1 = cost(q_try)
            if c1 < c0:
                q = q_try
                lam = max(lam * 0.3, 1e-9)
                improved = True
                break
            lam *= 10.0
        history.append(float(np.sqrt(cost(q))))
        if not improved:
            break

    dp, dr = _errors(chain.fk(q), T_goal)
    ok = True
    if task in ("full", "position"):
        ok = ok and dp < max(pos_tol, 1e-6)
    if task in ("full", "orientation"):
        ok = ok and dr < max(rot_tol, 1e-5)
    return IKSolution(
        q=q,
        success=bool(ok),
        iterations=it,
        pos_error=dp,
        rot_error=dr,
        residual=float(history[-1]),
        history=history,
        within_limits=chain.in_limits(q, tol=1e-6),
    )


def solve_multi_start(
    chain: SerialChain,
    T_goal: np.ndarray,
    *,
    restarts: int = 16,
    seed: int = 0,
    prefer: str = "min_norm",
    **kwargs,
) -> IKSolution:
    """Run :func:`solve_dls` from many random seeds and keep the best result.

    Inverse kinematics on a redundant chain has a continuum of solutions.
    Restarting and then *choosing* among them is what turns an IK solver into
    something you can actually drive a robot with.

    Parameters
    ----------
    restarts:
        Number of random restarts (in addition to the mid-range seed).
    seed:
        RNG seed for reproducibility.
    prefer:
        ``"min_norm"`` picks the solution closest to the mid-range pose,
        ``"best_error"`` picks the lowest residual, ``"max_manipulability"``
        picks the least singular configuration.
    """
    rng = np.random.default_rng(seed)
    lower, upper = chain.lower, chain.upper
    lo = np.where(np.isfinite(lower), lower, -np.pi)
    hi = np.where(np.isfinite(upper), upper, np.pi)

    seeds = [(lo + hi) / 2.0]
    for _ in range(restarts):
        seeds.append(rng.uniform(lo, hi))

    sols: list[IKSolution] = []
    for s in seeds:
        sol = solve_dls(chain, T_goal, s, **kwargs)
        if sol.success:
            sols.append(sol)

    if not sols:
        # Nothing converged: return the best attempt so the caller can inspect it.
        best = min(
            (solve_dls(chain, T_goal, s, **kwargs) for s in seeds),
            key=lambda r: r.residual,
        )
        return best

    mid = (lo + hi) / 2.0
    if prefer == "min_norm":
        sols.sort(key=lambda r: float(np.linalg.norm(r.q - mid)))
    elif prefer == "max_manipulability":
        sols.sort(key=lambda r: -chain.manipulability(r.q))
    else:
        sols.sort(key=lambda r: r.residual)
    return sols[0]
