"""Conjugate gradients for Hermitian positive definite operators."""

from __future__ import annotations

from typing import Any

from ..curvature import Matvec
from ._linear import SolveResult
from .pcg import _pcg


def cg_solve(
    matvec: Matvec, b: Any, x0: Any = None, maxiter: int = 10, *, rtol: Any = 1e-5, atol: Any = 0.0
) -> SolveResult:
    """Solve Ax=b until ||b-Ax|| <= max(atol, rtol*||b||) or the iteration budget."""
    return _pcg(matvec, b, None, x0, maxiter, rtol, atol, harvest=False)


def cg_solve_fori(matvec: Matvec, b: Any, x0: Any = None, maxiter: int = 10) -> SolveResult:
    """Use a static loop with inactive steps masked after exact convergence."""
    return _pcg(matvec, b, None, x0, maxiter, 0.0, 0.0, fixed=True, harvest=False)
