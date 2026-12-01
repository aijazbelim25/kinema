# How a Frame-Convention Error Survived 161 Tests

## Summary

In `src/kinema/ik.py`, the full-pose damped least-squares solver (`solve_dls(..., task="full")`) paired a **body-frame** pose error $\xi = \log(T_{\text{cur}}^{-1} T_{\text{goal}})$ with an inconsistent Jacobian: it took the **space-frame geometric Jacobian** $J_{\text{geo}}$ returned by `SerialChain.fk_jacobian(q, task="full")` and multiplied it by $\operatorname{Ad}_{T_{\text{cur}}^{-1}}$, which is only valid on the **space twist Jacobian** $J_s$.

Because $J_{\text{geo}}$ already subtracts $p \times \omega$ from its linear rows ($J_{\text{geo},v} = J_{s,v} - [p]_\times J_{s,\omega}$), applying $\operatorname{Ad}_{T_{\text{cur}}^{-1}}$ subtracted $R^T [p]_\times \omega$ a second time. All 161 existing unit tests still passed.

---

## Failing Example

Starting at UR5 configuration $q_0 = [0.3, -0.7, 0.8, -0.2, 0.4, 0.1]\text{ rad}$:

- Comparing the Jacobian used inside `solve_dls` against a central finite-difference body Jacobian ($\varepsilon = 10^{-7}$):
  - `chain.jacobian_body(q0)` vs. finite-difference body Jacobian: max absolute error **$1.09 \times 10^{-9}$**
  - `adjoint(se3_inverse(T)) @ J_geo` (the solver's Jacobian) vs. finite-difference body Jacobian: max absolute error **$0.5459$**, Frobenius norm error **$1.1904$**
  - Specifically, joint 6 (`q6`) rotates about the tool $x$-axis through the wrist centre, so its true body linear velocity is $[0, 0, 0]^T$; the broken conversion assigned it $[0.0000, 0.3686, 0.0062]^T$.
- Asking `solve_dls` for a pure $0.3\text{ rad}$ body-frame rotation about the tool $x$-axis ($T_{\text{goal}} = T(q_0) \exp([0, 0, 0, 0.3, 0, 0])$) with `damping=1e-6, max_iters=5`:
  - **Before fix:** `<IKSolution FAILED iters=5 pos=2.06e-03 m rot=3.24e-03 rad>` (9 iterations needed even at default damping).
  - **After fix:** `<IKSolution converged iters=2 pos=0.00e+00 m rot=0.00e+00 rad>`.

---

## Why 161 Tests Passed

1. **Standalone Jacobian tests tested the right method:** `tests/test_chain.py` validated `chain.jacobian_body(q)` and `chain.jacobian(q)` directly against finite differences, never exercising the inline `adjoint(se3_inverse(T_cur)) @ J_geo` expression inside `solve_dls`.
2. **IK tests had permissive assertions:** In `tests/test_ik.py`, random-target loops checked `if sol.success:` rather than asserting convergence, and `task="position"` / `task="orientation"` tests bypassed the `if task == "full":` branch entirely.
3. **Backtracking masked the gradient error:** Even with a corrupted linear-velocity block in $J$, `solve_dls` still had the exact angular-velocity block, and backtracking line search (`alpha *= 0.4`) plus 8 random restarts eventually dragged most 6-DoF solves to a solution—just in 1.4×–4.5× more iterations.

---

## The Fix

In `src/kinema/ik.py`, `solve_dls` now routes all tasks uniformly through `_task_error_and_jacobian(chain, q, T_goal, task, T_cur=T_cur)`, which pairs `se3_log(se3_inverse(T_cur) @ T_goal)` with `chain.jacobian_body(q, T=T_cur)` for `task="full"`. It also caches `T_try` from accepted line-search steps so `T_cur` is not recomputed on the next iteration, and `solve_lm` passes `T=T_cur` to `jacobian_body` for the same reason.

---

## Measured Results (8 Robots, 1,600 Reachable Targets)

Identical benchmark (`benchmarks/run_bench.py` methodology: `seed=0`, 200 targets/robot sampled in $0.85 \times [\text{lower}, \text{upper}]$, `solve_dls` default settings, Windows 11 / CPython 3.14):

| Robot | DoF | Task | Before (conv / med iters / p95) | After (conv / med iters / p95) |
|---|---|---|---|---|
| `planar_2r` | 2 | position | 200/200 · 5.0 · 6.34 ms | 200/200 · 5.0 · 5.93 ms |
| `planar_3r` | 3 | full | 200/200 · 7.0 · 27.65 ms | 200/200 · 6.0 · 22.66 ms |
| `spatial_3r` | 3 | full | 200/200 · 18.0 · 12.53 ms | **200/200 · 4.0 · 3.79 ms** |
| `scara` | 3 | full | 200/200 · 7.0 · 4.28 ms | **200/200 · 4.0 · 2.63 ms** |
| `cartesian_xyz` | 3 | full | 200/200 · 3.0 · 1.99 ms | 200/200 · 3.0 · 2.03 ms |
| `puma560` | 6 | full | 173/200 · 41.5 · 215.98 ms | 164/200 · **23.0 · 183.52 ms** |
| `ur5` | 6 | full | 197/200 · 18.0 · 129.56 ms | **197/200 · 13.0 · 92.16 ms** |
| `panda_7dof` | 7 | full | 189/200 · 21.5 · 188.47 ms | 173/200 · **10.0 · 118.45 ms** |

### Single-Target Trace: UR5 Trial #142

- **Before (83 iterations, `pos_err = 1.07e-07 m`):** stalled around residual `0.284` before restarting (`1.616 -> 1.437 -> 1.420 -> 1.414 -> 1.370 -> 1.011 -> 0.916 -> 0.478 -> 0.411 -> 0.366 -> 0.306 -> 0.295 -> 0.289 -> 0.285 -> 0.284 ...`).
- **After (10 iterations, `pos_err = 8.69e-09 m`):** `[1.616179, 1.306407, 1.288018, 1.288018, 1.005850, 0.576454, 0.332423, 0.016777, 0.000134, 0.000000]`.

### Honest Note on `puma560` and `panda_7dof` Convergence Counts

With the exact body Jacobian, median iterations dropped by ~2× (`puma560`: 41.5 → 23.0; `panda_7dof`: 21.5 → 10.0), but convergence counts dropped from 173/200 to 164/200 on `puma560` and 189/200 to 173/200 on `panda_7dof`. Because a consistent Gauss-Newton step descends cleanly into the nearest local minimum or joint-limit boundary, it can stall there until damping hits `1e7` and triggers a restart; the earlier corrupted Jacobian inadvertently added off-axis perturbations that occasionally bumped iterates out of a local basin.

---

## Independent UR5 Model Check

`kinema.robots.ur5()` uses published Universal Robots UR5 link lengths (`d1=0.089159, a2=-0.425, a3=-0.39225, d4=0.10915, d5=0.09465, d6=0.0823` m, joint limits `[-2pi, 2pi]` rad, joints `q1..q6` base-to-tool) in a PoE spherical-wrist variant with axes `[z, y, y, x, y, x]` and home pose `M = se3(p=[-0.6403, 0, 0.198309])` (`R_M = I_3`).

Compared to the standard Universal Robots DH convention (`[z, y, y, y, -z, y]` axes, `d4` along `-y`, `M_dh[:3, 3] = [-0.81725, -0.19145, -0.005491]` m), the two share physical link lengths but are distinct kinematic variants. Verified against an independent 4×4 homogeneous-matrix implementation in `tests/test_ur5_reference.py` across 25 random configurations: max pose discrepancy `< 1e-13` (observed `4.59e-16 m` position, `7.26e-16` rotation matrix norm) and max geometric Jacobian discrepancy vs. central finite differences `< 1e-7` (`2.88e-09`).
