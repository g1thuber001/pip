"""solver.py

Linear static solver for the assembled global stiffness matrix.

This module focuses on the standard workflow:

  1) Assemble global stiffness K (sparse CSR preferred)
  2) Build global load vector f
  3) Apply Dirichlet boundary conditions u[c] = u_c
  4) Solve for unknown displacements u
  5) Compute reactions r = K u - f

We apply Dirichlet BCs by **elimination** (partitioning into free/fixed DOFs),
which avoids ill-conditioning from penalty methods.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence, Tuple

import numpy as np

try:
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
except Exception:  # pragma: no cover
    sp = None  # type: ignore
    spla = None  # type: ignore


@dataclass(frozen=True)
class LinearSolution:
    """Results of a linear static solve."""

    u: np.ndarray                 # full displacement vector (ndof,)
    reactions: np.ndarray         # full reaction vector r = K u - f (ndof,)
    free_dofs: np.ndarray         # indices of free DOFs
    fixed_dofs: np.ndarray        # indices of fixed DOFs
    info: str = ""


def _as_array_int(x: Sequence[int]) -> np.ndarray:
    a = np.asarray(x, dtype=np.int64)
    return a.reshape(-1)


def _as_array_float(x: Sequence[float], n: int) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    a = a.reshape(-1)
    if a.size == 1 and n > 1:
        a = np.full(n, float(a[0]), dtype=float)
    return a


def apply_dirichlet_elimination(
    K,
    f: np.ndarray,
    bc_dofs: Sequence[int],
    bc_values: Optional[Sequence[float]] = None,
) -> Tuple[object, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Partition (K, f) into free/fixed blocks using Dirichlet elimination.

    Returns
    -------
    Kff, rhs, free, fixed, u_fixed

    Where:
      - Kff is the reduced stiffness
      - rhs is the reduced right-hand side
      - free/fixed are index arrays
      - u_fixed are the prescribed values on fixed dofs
    """

    ndof = int(f.shape[0])
    fixed = _as_array_int(bc_dofs)
    if fixed.size == 0:
        free = np.arange(ndof, dtype=np.int64)
        u_fixed = np.zeros(0, dtype=float)
        return K, f.copy(), free, fixed, u_fixed

    # ensure unique + sorted
    fixed = np.unique(fixed)
    if fixed.min() < 0 or fixed.max() >= ndof:
        raise IndexError(f"bc_dofs out of range [0,{ndof-1}].")

    free_mask = np.ones(ndof, dtype=bool)
    free_mask[fixed] = False
    free = np.nonzero(free_mask)[0].astype(np.int64)

    if bc_values is None:
        u_fixed = np.zeros(fixed.size, dtype=float)
    else:
        u_fixed = _as_array_float(bc_values, fixed.size)
        if u_fixed.size != fixed.size:
            raise ValueError("bc_values must be scalar or same length as bc_dofs")

    # Build reduced system: Kff * u_free = f_free - Kfc * u_fixed
    if sp is not None and sp.issparse(K):
        K = K.tocsr()
        Kff = K[free][:, free]
        rhs = f[free].copy()
        if fixed.size:
            Kfc = K[free][:, fixed]
            rhs -= Kfc @ u_fixed
    else:
        K_arr = np.asarray(K, dtype=float)
        Kff = K_arr[np.ix_(free, free)]
        rhs = f[free].copy()
        if fixed.size:
            rhs -= K_arr[np.ix_(free, fixed)] @ u_fixed

    return Kff, rhs, free, fixed, u_fixed


def solve_linear(
    K,
    f: np.ndarray,
    bc_dofs: Sequence[int] = (),
    bc_values: Optional[Sequence[float]] = None,
    *,
    solver: str = "auto",
    rtol: float = 1e-10,
    atol: float = 0.0,
    maxiter: Optional[int] = None,
) -> LinearSolution:
    """Solve K u = f with Dirichlet BCs.

    Parameters
    ----------
    K:
        Global stiffness (numpy array or scipy sparse).
    f:
        Global load vector (ndof,).
    bc_dofs / bc_values:
        Dirichlet constraints u[bc_dofs] = bc_values (default 0).
    solver:
        'auto' | 'spsolve' | 'cg' | 'dense'.
        - auto: sparse -> spsolve, dense -> numpy.linalg.solve
        - cg: iterative conjugate-gradient (requires SPD-ish Kff)
    """

    f = np.asarray(f, dtype=float).reshape(-1)
    ndof = int(f.size)

    Kff, rhs, free, fixed, u_fixed = apply_dirichlet_elimination(K, f, bc_dofs, bc_values)

    # Solve for free dofs
    u_free = np.zeros_like(rhs)
    info = ""
    if rhs.size == 0:
        u_free = rhs
        info = "All DOFs are fixed; nothing to solve."
    else:
        is_sparse = sp is not None and sp.issparse(Kff)
        if solver == "auto":
            solver = "spsolve" if is_sparse else "dense"

        if solver == "dense":
            u_free = np.linalg.solve(np.asarray(Kff, dtype=float), rhs)
        elif solver == "spsolve":
            if not is_sparse:
                # fall back
                u_free = np.linalg.solve(np.asarray(Kff, dtype=float), rhs)
            else:
                u_free = spla.spsolve(Kff.tocsr(), rhs)
        elif solver == "cg":
            if not is_sparse:
                # numpy doesn't have cg; convert
                if sp is None:
                    raise RuntimeError("scipy is required for cg solver")
                Kff_sp = sp.csr_matrix(np.asarray(Kff, dtype=float))
            else:
                Kff_sp = Kff.tocsr()
            if maxiter is None:
                maxiter = max(1000, 10 * Kff_sp.shape[0])
            u_free, exit_code = spla.cg(Kff_sp, rhs, rtol=rtol, atol=atol, maxiter=maxiter)
            if exit_code != 0:
                info = f"cg did not fully converge (exit_code={exit_code})."
        else:
            raise ValueError("solver must be one of: auto, spsolve, cg, dense")

    # Reconstruct full u
    u = np.zeros(ndof, dtype=float)
    if fixed.size:
        u[fixed] = u_fixed
    if free.size:
        u[free] = u_free

    # Reactions: r = K u - f
    if sp is not None and sp.issparse(K):
        reactions = (K @ u) - f
    else:
        reactions = (np.asarray(K, dtype=float) @ u) - f

    return LinearSolution(u=u, reactions=reactions, free_dofs=free, fixed_dofs=fixed, info=info)
