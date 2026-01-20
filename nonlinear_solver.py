"""nonlinear_solver.py

Global Newton-Raphson + incremental load stepping for material nonlinearity.

This module is written to *reuse* the existing linear solver (`solver.py`)
for each Newton correction solve.

Equations
---------
We solve, at each load step with load factor \lambda:

    R(u) = \lambda f_ext - f_int(u) = 0

where f_int(u) is assembled by integrating B^T sigma over the element volume.

Dirichlet BCs
-------------
We assume the model has Dirichlet constraints u[c] = u_c that do NOT change
with the load steps (most pipe problems: fixed supports). We enforce them by:

- Always keeping u[c] = u_c in the current Newton iterate.
- Solving for corrections du with du[c] = 0.

State update
------------
Integration-point states are *committed* only after a load step converges.
During Newton iterations, stresses are recomputed from the committed state
of the previous converged step and the current step's total strain increment.

"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from solver import solve_linear
from assemble_nonlinear import PreparedModel, assemble_tangent_and_internal_force
from j2_update import J2State, J2LinHardMat


@dataclass
class NewtonOptions:
    n_steps: int = 10
    load_factors: Optional[Sequence[float]] = None  # if provided, overrides n_steps

    max_iter: int = 25
    tol_res: float = 1e-6
    tol_du: float = 1e-8

    # If Newton doesn't converge, allow step cut-back (only for uniform stepping)
    enable_cutback: bool = True
    min_dlambda: float = 1e-3
    max_cutback: int = 12

    # plane stress local Newton
    plane_stress_tol: float = 1e-10
    plane_stress_maxit: int = 30

    # linear solve options
    lin_solver: str = "spsolve"  # 'auto'|'spsolve'|'cg'|'dense'

    verbose: bool = True


@dataclass
class LoadStepInfo:
    step: int
    lam: float
    n_iter: int
    res_norm: float
    du_norm: float


@dataclass
class NonlinearSolution:
    u: np.ndarray
    states: Dict[int, List[J2State]]
    history: List[LoadStepInfo]


def _split_free_fixed(ndof: int, bc_dofs: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
    fixed = np.unique(np.asarray(bc_dofs, dtype=np.int64).reshape(-1))
    if fixed.size == 0:
        free = np.arange(int(ndof), dtype=np.int64)
        return free, fixed
    if fixed.min() < 0 or fixed.max() >= ndof:
        raise IndexError(f"bc_dofs out of range [0,{ndof-1}]")
    free_mask = np.ones(int(ndof), dtype=bool)
    free_mask[fixed] = False
    free = np.nonzero(free_mask)[0].astype(np.int64)
    return free, fixed


def solve_elastoplastic_newton(
    prep: PreparedModel,
    *,
    f_ext: np.ndarray,
    bc_dofs: Sequence[int],
    bc_values: Optional[Sequence[float]] = None,
    u0: Optional[np.ndarray] = None,
    states0: Optional[Dict[int, List[J2State]]] = None,
    mats_by_elem: Mapping[int, J2LinHardMat],
    opt: NewtonOptions = NewtonOptions(),
) -> NonlinearSolution:
    """Solve elastoplastic equilibrium with incremental loading (material nonlinearity).

    Parameters
    ----------
    prep:
        PreparedModel from `assemble_nonlinear.prepare_model_from_cdb`.
    f_ext:
        Global reference load vector (corresponding to load factor lambda=1).
    bc_dofs / bc_values:
        Dirichlet boundary conditions (global indices).
    u0:
        Initial displacement guess (global). Defaults to zeros.
    states0:
        Initial committed IP states. Defaults to zero stress/eqp.
    mats_by_elem:
        Per-element J2 material.
    opt:
        Newton + load stepping options.

    Returns
    -------
    NonlinearSolution
    """

    ndof = int(prep.ndof)
    f_ext = np.asarray(f_ext, dtype=float).reshape(-1)
    if f_ext.shape != (ndof,):
        raise ValueError(f"f_ext shape mismatch: expected ({ndof},)")

    free, fixed = _split_free_fixed(ndof, bc_dofs)

    # bc values
    if bc_values is None:
        bc_values_arr = np.zeros(int(fixed.size), dtype=float)
    else:
        bc_values_arr = np.asarray(bc_values, dtype=float).reshape(-1)
        if bc_values_arr.size == 1 and fixed.size > 1:
            bc_values_arr = np.full(int(fixed.size), float(bc_values_arr[0]), dtype=float)
        if bc_values_arr.size != fixed.size:
            raise ValueError("bc_values must be scalar or same length as bc_dofs")

    # initial displacement
    if u0 is None:
        u = np.zeros(ndof, dtype=float)
    else:
        u = np.asarray(u0, dtype=float).reshape(-1).copy()
        if u.shape != (ndof,):
            raise ValueError("u0 shape mismatch")

    # enforce BC on initial u
    if fixed.size:
        u[fixed] = bc_values_arr

    # initial states
    if states0 is None:
        from assemble_nonlinear import init_j2_states

        states = init_j2_states(prep)
    else:
        states = states0

    # build load factors list
    if opt.load_factors is not None:
        lam_list = [float(x) for x in opt.load_factors]
        if len(lam_list) < 1:
            raise ValueError("load_factors must have at least one entry")
        # ensure starts above 0; we will assume first is the first applied level
    else:
        if opt.n_steps < 1:
            raise ValueError("n_steps must be >= 1")
        lam_list = [float(i) / float(opt.n_steps) for i in range(1, opt.n_steps + 1)]

    history: List[LoadStepInfo] = []

    lam_prev = 0.0
    u_prev_step = u.copy()

    # for uniform stepping, allow cutback by manipulating target index
    step_idx = 0
    cutback_count = 0

    while step_idx < len(lam_list):
        lam_target = float(lam_list[step_idx])
        if lam_target <= lam_prev:
            # skip non-increasing factors
            step_idx += 1
            continue

        # if using uniform stepping, lam_list is monotonic; for cutback we'll insert
        dlambda = lam_target - lam_prev

        # initial guess: previous converged
        u_guess = u.copy()
        if fixed.size:
            u_guess[fixed] = bc_values_arr

        converged = False
        niter_done = 0
        last_res_norm = np.inf
        last_du_norm = np.inf
        last_trial_states: Optional[Dict[int, List[J2State]]] = None

        if opt.verbose:
            print(f"\n[STEP {step_idx+1}/{len(lam_list)}] lambda = {lam_target:.6g} (dlambda={dlambda:.6g})")

        for it in range(opt.max_iter):
            # assemble at current u_guess (this gives states consistent with u_guess)
            K_tan, f_int, trial_states = assemble_tangent_and_internal_force(
                prep,
                u=u_guess,
                u_prev_step=u_prev_step,
                states_prev=states,
                mats_by_elem=mats_by_elem,
                plane_stress_tol=opt.plane_stress_tol,
                plane_stress_maxit=opt.plane_stress_maxit,
            )
            last_trial_states = trial_states

            res = lam_target * f_ext - f_int
            res_free = res[free]

            # convergence check (residual-based)
            res_norm = float(np.linalg.norm(res_free))
            ref = float(np.linalg.norm((lam_target * f_ext)[free]))
            ref = max(ref, 1.0)
            rel_res = res_norm / ref

            if opt.verbose:
                print(f"  it={it:02d} |R_free|={res_norm:.6e} (rel {rel_res:.3e})")

            if rel_res < opt.tol_res:
                converged = True
                niter_done = it
                last_res_norm = res_norm
                last_du_norm = 0.0
                break

            # Newton correction solve: K_tan * du = res, with du_fixed = 0
            sol = solve_linear(
                K_tan,
                res,
                bc_dofs=fixed,
                bc_values=None,  # => du_fixed = 0
                solver=opt.lin_solver,
            )
            du = sol.u

            du_free = du[free]
            du_norm = float(np.linalg.norm(du_free))
            u_free_norm = float(np.linalg.norm(u_guess[free]))
            u_free_norm = max(u_free_norm, 1.0)
            rel_du = du_norm / u_free_norm

            if opt.verbose:
                print(f"        |du_free|={du_norm:.6e} (rel {rel_du:.3e})")

            # update
            u_guess = u_guess + du
            if fixed.size:
                u_guess[fixed] = bc_values_arr

            last_res_norm = res_norm
            last_du_norm = du_norm
            niter_done = it + 1

            # optional du-based early exit: if du very small, do one more residual check
            if rel_du < opt.tol_du and rel_res < 10.0 * opt.tol_res:
                # continue one more iteration to check residual at new u_guess
                continue

        if converged:
            # accept step
            u = u_guess
            u_prev_step = u.copy()
            if last_trial_states is None:
                raise RuntimeError("Internal error: missing trial states on convergence")
            states = last_trial_states
            history.append(
                LoadStepInfo(
                    step=step_idx + 1,
                    lam=lam_target,
                    n_iter=niter_done,
                    res_norm=last_res_norm,
                    du_norm=last_du_norm,
                )
            )
            lam_prev = lam_target
            step_idx += 1
            cutback_count = 0
            continue

        # not converged
        if opt.verbose:
            print(f"  !! step did not converge in {opt.max_iter} iterations (|R|={last_res_norm:.3e})")

        if opt.load_factors is not None or not opt.enable_cutback:
            # can't adjust a user-provided load schedule
            raise RuntimeError(
                f"Newton did not converge at step {step_idx+1} (lambda={lam_target}). "
                "Try smaller load increments or check BCs/material parameters."
            )

        # cutback
        cutback_count += 1
        if cutback_count > opt.max_cutback:
            raise RuntimeError("Exceeded max_cutback attempts.")

        dlambda_new = 0.5 * dlambda
        if dlambda_new < opt.min_dlambda:
            raise RuntimeError(
                f"Newton failed and dlambda would fall below min_dlambda={opt.min_dlambda}."
            )

        lam_mid = lam_prev + dlambda_new
        if opt.verbose:
            print(f"  -> cutback: inserting intermediate lambda={lam_mid:.6g}")

        # insert intermediate step right before current target
        lam_list.insert(step_idx, lam_mid)

    return NonlinearSolution(u=u, states=states, history=history)
