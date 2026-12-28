# Linear solvers

`cg_solve`, `pcg_solve` and `cr_solve` work on arrays or PyTrees of floating or complex arrays. Operators must preserve tree structure, shapes and dtypes. Use a symmetric or Hermitian linear operator. CG additionally requires positive definiteness. In PCG, `Minv` applies a positive definite approximation to the inverse. CR also handles symmetric indefinite systems. When a residual step makes no progress, it searches along the image of the previous direction instead. On a singular system whose right-hand side is out of range, CR stops near the least-squares point and reports `ITERATION_LIMIT`.

## Verify a small solve

```python
import jax
import jax.numpy as jnp
import opttx as tx

a = jnp.array([[4.0, 1.0], [1.0, 3.0]])
b = jnp.array([1.0, 2.0])
solve = jax.jit(
    lambda rhs: tx.pcg_solve(
        lambda v: a @ v, rhs, Minv=lambda v: v / jnp.diag(a), maxiter=4, rtol=1e-5
    )
)
result = solve(b)
print(tx.SolverStatus(int(result.info.reason)), result.info.matvecs)
assert result.info.converged and result.info.iterations <= 4
assert jnp.linalg.norm(b - a @ result.solution) < 1e-5 * jnp.linalg.norm(b)
assert result.history is not None
```

## Interpret a result

The stopping threshold is $\max(\mathrm{atol}, \mathrm{rtol}\,\lVert b\rVert_2)$. Both tolerances are nonnegative and refer to norms. Set a meaningful absolute floor when $b$ is close to zero. `x0=None` uses zero and saves the initial product. A zero iteration budget evaluates the initial residual and returns without an iteration.

`result.info` reports the initial and final **recursive** residual norms, actual iteration count, matrix-vector products, convergence and termination reason. If the initial components are finite but their norm overflows, `initial_residual` can be `inf` even when the solver converges. Recompute $b-Ax$ independently when accuracy matters.

For PCG, `result.history["P"]` stores search directions and `result.history["AP"]` their images. Both trees have a leading axis of length `maxiter`. `result.history["q0"]` is the first quotient $(p_0^\top A p_0)/(p_0^\top r_0)$, or 1 when no pair is available.

| `SolverStatus` | Interpretation and action |
| --- | --- |
| `CONVERGED` | Recursive residual reached the threshold during the solve. |
| `INITIAL_RESIDUAL` | Initial guess already satisfies the criterion. |
| `ITERATION_LIMIT` | Inspect the remaining residual. If `iterations` equals `maxiter`, increase the budget or improve conditioning. A smaller count from CR means that rounding or a singular operator prevents further progress. |
| `NONPOSITIVE_CURVATURE` | Check positive definiteness and the preconditioner. Try damping or CR. |
| `BREAKDOWN` | Check rank, scaling and whether the right hand side is in range. PCG also returns it when `Minv` is not positive definite. |
| `NONFINITE` | Check operator outputs, arithmetic precision and vector scales. |
| `INVALID_INPUT` | Check traced tolerances. Invalid concrete inputs can raise before solving. |

An optimizer may accept a finite truncated solve. Compare `metrics["accepted"]` and `metrics["solver/converged"]` separately. On breakdown the optimizer returns the input state unchanged.

## Fixed loops and differentiation

The standard solvers use early-exit loops. The `opttx.solvers` namespace also provides `cg_solve_fori`, `pcg_solve_fori` and `cr_solve_fori`. They mask completed iterations inside a static loop for reverse-mode differentiation through the arithmetic. Keep the iteration bound static. A change of stopping reason can introduce a discontinuity in derivatives.

A fixed loop differentiates the iterations it performed. If the solve converges early, the result can differ from the derivative of $A^{-1}b$. For $A=\mathrm{diag}(1,2,4)$ and $b=(1,0,0)$, CG converges in one iteration and never sees the other two eigenvalues. When you need the derivative of the exact solution, solve the adjoint system, for example with `jax.lax.custom_linear_solve`.

`tgs_solve_fori` and `nltgcr_solve_fori` implement nonlinear fixed-budget iterations with their own history. They return a new point and iteration count. The starting point must have floating or complex leaves. See [TGS](../optimizers/tgs.md) and [NL-TGCR](../optimizers/nltgcr.md) for the training managers.
