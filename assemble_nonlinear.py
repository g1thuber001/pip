"""assemble_nonlinear.py

Nonlinear (material) assembly for the pipe/elbow element set in this project.

What this module adds compared with `assemble_global.py`:

- Computes **internal force** f_int(u) = \int B^T \sigma dV
- Computes **consistent tangent** K_tan(u) = \int B^T C_tan B dV
- Stores/updates **integration-point states** for J2 plasticity with linear hardening
- Designed to be called inside a **global Newton-Raphson** loop with incremental loading.

Important modelling assumptions
------------------------------
- Small strains (no geometric nonlinearity).
- Plane stress (thin wall): thickness-normal stress is enforced to 0 at the material point.
- Stress/strain/state are stored in the element **local/material basis**.
- Global assembly uses the same base-change matrices (P) as the linear stiffness code.

This file intentionally reuses your existing B-matrix and Jacobian routines.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

from assemble_global import build_pipe_from_element_input
from element_stiffness import block_size
from beamB_new import beam_b_matrix_full_derivative
from element_stiffness import (
    PipeElem,
    make_support_integration,
    pipe_jacobian,
    pipe_radius_layer,
    simpson_weights,
    _zeta_coord,
)
from element_stiffness import (
    shell_b_matrix_straight_add,
    shell_b_matrix_curved_add,
)

from read_new1 import CDBModel, ElementInput, build_element_inputs, read_cdb
from j2_update import J2LinHardMat, J2State, j2_update_plane_stress_4


@dataclass
class PreparedModel:
    """Preprocessed data required for repeated nonlinear assembly."""

    cdb_path: str
    model: CDBModel
    elem_inputs: Dict[int, ElementInput]

    nb_fourier: int
    npg: int
    nb_layer: int
    nb_sect: int

    node_ids: List[int]
    node_to_base: Dict[int, int]
    bs: int
    ndof: int

    pipes: Dict[int, PipeElem]
    elem_dofs: Dict[int, np.ndarray]      # eid -> global dof indices (nd,)
    elem_P: Dict[int, np.ndarray]         # eid -> base-change matrix P (nd, nd)

    integ_cache: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]


# -----------------------------------------------------------------------------
# Base-change matrix P (element local <-> global)
# -----------------------------------------------------------------------------

def build_base_matrix(pipe: PipeElem) -> np.ndarray:
    """Return dense base-change matrix P for one element.

    Convention (same as in element_stiffness.pipe_base_for_matrix):
      - u_loc = P @ u_g
      - f_g   = P.T @ f_loc
      - K_g   = P.T @ K_loc @ P

    If no base information is available, P=I.
    """

    nd = int(pipe.total_dofs())
    bs = int(block_size(pipe.nb_fourier))

    P = np.eye(nd, dtype=float)

    # Straight: one cell base for all nodes
    if pipe.beam.beamType == 1:  # BEAM_TYPE_STRAIGHT
        if pipe.pgl_cell is None:
            return P
        R = np.asarray(pipe.pgl_cell, dtype=float)
        for i_node in range(pipe.nb_node):
            base = i_node * bs
            P[base + 0 : base + 3, base + 0 : base + 3] = R
            P[base + 3 : base + 6, base + 3 : base + 6] = R
        return P

    # Elbow: one base per node
    if pipe.beam.beamType == 2:  # BEAM_TYPE_ELBOW
        if pipe.pgl_nodes is None:
            return P
        if len(pipe.pgl_nodes) != pipe.nb_node:
            raise ValueError("pipe.pgl_nodes length mismatch with pipe.nb_node")
        for i_node in range(pipe.nb_node):
            R = np.asarray(pipe.pgl_nodes[i_node], dtype=float)
            base = i_node * bs
            P[base + 0 : base + 3, base + 0 : base + 3] = R
            P[base + 3 : base + 6, base + 3 : base + 6] = R
        return P

    return P


# -----------------------------------------------------------------------------
# Model preparation
# -----------------------------------------------------------------------------

def prepare_model_from_cdb(
    cdb_path: str,
    *,
    nb_fourier: int,
    npg: int,
    nb_layer: int,
    nb_sect: int,
    default_omega_elbow: float = 0.0,
) -> PreparedModel:
    """Read CDB + build pipes + precompute DOF maps and integration cache."""

    model = read_cdb(cdb_path)
    elem_inputs = build_element_inputs(model, default_nb_fourier=nb_fourier, default_omega_elbow=default_omega_elbow)

    # --- global DOF numbering (node-wise blocks)
    node_ids = sorted({nid for inp in elem_inputs.values() for nid in inp.nodes})
    bs = int(block_size(nb_fourier))
    node_to_base = {nid: i * bs for i, nid in enumerate(node_ids)}
    ndof = bs * len(node_ids)

    # --- integration cache per nb_node
    integ_cache: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    # --- build PipeElem objects and per-element DOF lists
    pipes: Dict[int, PipeElem] = {}
    elem_dofs: Dict[int, np.ndarray] = {}
    elem_P: Dict[int, np.ndarray] = {}

    for eid, inp in elem_inputs.items():
        pipe = build_pipe_from_element_input(inp, nb_fourier)
        pipes[eid] = pipe

        nb_node = int(pipe.nb_node)
        if nb_node not in integ_cache:
            xpg, wpg, ff, df1, df2 = make_support_integration(nb_node, npg)
            integ_cache[nb_node] = (xpg, wpg, ff, df1, df2)

        # element dof indices (global)
        edofs: List[int] = []
        for nid in inp.nodes:
            base = node_to_base[int(nid)]
            edofs.extend(range(base, base + bs))
        elem_dofs[eid] = np.array(edofs, dtype=np.int64)

        elem_P[eid] = build_base_matrix(pipe)

    return PreparedModel(
        cdb_path=cdb_path,
        model=model,
        elem_inputs=elem_inputs,
        nb_fourier=int(nb_fourier),
        npg=int(npg),
        nb_layer=int(nb_layer),
        nb_sect=int(nb_sect),
        node_ids=node_ids,
        node_to_base=node_to_base,
        bs=bs,
        ndof=ndof,
        pipes=pipes,
        elem_dofs=elem_dofs,
        elem_P=elem_P,
        integ_cache=integ_cache,
    )


# -----------------------------------------------------------------------------
# Integration-point state handling
# -----------------------------------------------------------------------------

def n_ip(npg: int, nb_layer: int, nb_sect: int) -> int:
    return int(npg * (2 * nb_layer + 1) * (2 * nb_sect + 1))


def init_j2_states(
    prep: PreparedModel,
) -> Dict[int, List[J2State]]:
    """Allocate zero state for every element's every integration point."""
    nip = n_ip(prep.npg, prep.nb_layer, prep.nb_sect)
    out: Dict[int, List[J2State]] = {}
    for eid in prep.elem_inputs.keys():
        out[eid] = [J2State(sigma6=np.zeros(6, dtype=float), eqp=0.0, eps_zz=0.0) for _ in range(nip)]
    return out


# -----------------------------------------------------------------------------
# Element-level integration (material nonlinearity)
# -----------------------------------------------------------------------------

def _element_tangent_and_internal_force_local(
    pipe: PipeElem,
    *,
    npg: int,
    nb_layer: int,
    nb_sect: int,
    xpg: np.ndarray,
    wpg: np.ndarray,
    ff: np.ndarray,
    df1: np.ndarray,
    df2: np.ndarray,
    du_loc: np.ndarray,                 # (nd,)
    state_prev: Sequence[J2State],       # len=nip
    mat: J2LinHardMat,
    plane_stress_tol: float = 1e-10,
    plane_stress_maxit: int = 30,
) -> Tuple[np.ndarray, np.ndarray, List[J2State]]:
    """Compute (K_loc, f_int_loc, state_trial) for one element."""

    nd = int(pipe.total_dofs())
    if du_loc.shape != (nd,):
        raise ValueError(f"du_loc shape mismatch: expected ({nd},), got {du_loc.shape}")

    nip_expected = n_ip(npg, nb_layer, nb_sect)
    if len(state_prev) != nip_expected:
        raise ValueError(f"state_prev length mismatch: expected {nip_expected}, got {len(state_prev)}")

    # Simpson weights for section & thickness
    w_layer = simpson_weights(nb_layer)
    w_sect = simpson_weights(nb_sect)

    K_loc = np.zeros((nd, nd), dtype=float)
    f_loc = np.zeros(nd, dtype=float)
    state_trial: List[J2State] = [None] * nip_expected  # type: ignore

    ip = 0

    # loop over axial/support Gauss points
    for kpg0 in range(npg):
        kpg = kpg0 + 1  # 1-based
        wp = float(wpg[kpg0])

        # loop over thickness (Simpson)
        for kl0 in range(2 * nb_layer + 1):
            kspg_layer = kl0 + 1
            r_layer = pipe_radius_layer(pipe, kspg_layer, nb_layer)
            zeta = _zeta_coord(kspg_layer, nb_layer, pipe.sect.thickness)
            wl = float(w_layer[kl0])

            # loop over section angle
            for ks0 in range(2 * nb_sect + 1):
                kspg_sect = ks0 + 1
                phi = (kspg_sect - 1) * 2.0 * np.pi / (2.0 * nb_sect)
                ws = float(w_sect[ks0])

                # B matrix (4 x nd)
                b = beam_b_matrix_full_derivative(
                    pipe.beam,
                    nb_dof=nd,
                    kpg=kpg,
                    phi=phi,
                    radius_section=r_layer,
                    shift_dof=block_size(pipe.nb_fourier),
                    ff=ff,
                    df1=df1,
                    npg=npg,
                    xpg=xpg,
                )

                if pipe.beam.beamType == 1:
                    shell_b_matrix_straight_add(
                        b,
                        nb_node=pipe.nb_node,
                        nb_fourier=pipe.nb_fourier,
                        kpg=kpg,
                        phi=phi,
                        zeta=zeta,
                        radius_layer=r_layer,
                        elem_length=pipe.beam.elemLength,
                        radius_pipe_moy=pipe.sect.radius_m,
                        ff=ff,
                        df1=df1,
                        df2=df2,
                    )
                else:
                    shell_b_matrix_curved_add(
                        b,
                        nb_node=pipe.nb_node,
                        nb_fourier=pipe.nb_fourier,
                        kpg=kpg,
                        npg=npg,
                        xpg=xpg,
                        phi=phi,
                        zeta=zeta,
                        radius_layer=r_layer,
                        theta_elbow=pipe.beam.thetaElbow,
                        radius_elbow=pipe.beam.radiusElbow,
                        omega_elbow=pipe.omega_elbow,
                        tk=pipe.beam.tk,
                        radius_pipe_moy=pipe.sect.radius_m,
                        ff=ff,
                        df1=df1,
                        df2=df2,
                    )

                # strain increment (engineering)
                deps4 = b @ du_loc  # (4,)

                # local constitutive update (plane stress)
                sig4, st_new, C_tan4, _is_plas = j2_update_plane_stress_4(
                    deps4,
                    state_prev[ip],
                    mat,
                    tol=plane_stress_tol,
                    max_iter=plane_stress_maxit,
                )
                state_trial[ip] = st_new

                # integration weight
                jac = pipe_jacobian(pipe, nb_sect, nb_layer, phi, r_layer)
                w = wp * wl * ws * jac

                # internal force and tangent
                f_loc += w * (b.T @ sig4)
                K_loc += w * (b.T @ (C_tan4 @ b))

                ip += 1

    return K_loc, f_loc, state_trial


# -----------------------------------------------------------------------------
# Global assembly
# -----------------------------------------------------------------------------

def assemble_tangent_and_internal_force(
    prep: PreparedModel,
    *,
    u: np.ndarray,
    u_prev_step: np.ndarray,
    states_prev: Mapping[int, Sequence[J2State]],
    mats_by_elem: Mapping[int, J2LinHardMat],
    plane_stress_tol: float = 1e-10,
    plane_stress_maxit: int = 30,
) -> Tuple[csr_matrix, np.ndarray, Dict[int, List[J2State]]]:
    """Assemble global (K_tan, f_int) for the current Newton iterate u.

    Parameters
    ----------
    u:
        Current displacement guess (global).
    u_prev_step:
        Converged displacement of the previous load step (global).  The local
        return mapping uses the *increment* (u-u_prev_step).
    states_prev:
        Committed integration-point states at previous step.
    mats_by_elem:
        Per-element J2 material parameters.

    Returns
    -------
    K_tan : csr_matrix
    f_int : ndarray (ndof,)
    trial_states : dict eid -> list[J2State]
        States consistent with the current u.
    """

    u = np.asarray(u, dtype=float).reshape(-1)
    u_prev_step = np.asarray(u_prev_step, dtype=float).reshape(-1)
    if u.shape != (prep.ndof,) or u_prev_step.shape != (prep.ndof,):
        raise ValueError("u/u_prev_step shape mismatch with prep.ndof")

    rows: List[int] = []
    cols: List[int] = []
    data: List[float] = []

    f_int = np.zeros(prep.ndof, dtype=float)
    trial_states: Dict[int, List[J2State]] = {}

    for eid, pipe in prep.pipes.items():
        edofs = prep.elem_dofs[eid]
        P = prep.elem_P[eid]

        # local displacement increment for this load step
        du_g = u[edofs] - u_prev_step[edofs]
        du_loc = P @ du_g

        # integration cache for this nb_node
        xpg, wpg, ff, df1, df2 = prep.integ_cache[int(pipe.nb_node)]

        mat = mats_by_elem[eid]
        st_prev = states_prev[eid]

        K_loc, f_loc, st_trial = _element_tangent_and_internal_force_local(
            pipe,
            npg=prep.npg,
            nb_layer=prep.nb_layer,
            nb_sect=prep.nb_sect,
            xpg=xpg,
            wpg=wpg,
            ff=ff,
            df1=df1,
            df2=df2,
            du_loc=du_loc,
            state_prev=st_prev,
            mat=mat,
            plane_stress_tol=plane_stress_tol,
            plane_stress_maxit=plane_stress_maxit,
        )

        # base-change to global
        f_e = P.T @ f_loc
        K_e = P.T @ K_loc @ P

        # assemble vector
        f_int[edofs] += f_e

        # assemble matrix
        rr, cc = np.meshgrid(edofs, edofs, indexing="ij")
        rows.extend(rr.ravel().tolist())
        cols.extend(cc.ravel().tolist())
        data.extend(K_e.ravel().tolist())

        trial_states[eid] = st_trial

    K = coo_matrix((data, (rows, cols)), shape=(prep.ndof, prep.ndof)).tocsr()
    K.sum_duplicates()

    return K, f_int, trial_states
