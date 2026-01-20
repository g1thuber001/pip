"""nonlinear_assembly_j2.py

Nonlinear (elasto-plastic) assembly for the Code_Aster-like pipe element in this
codebase.

What this module provides
-------------------------
For each *global* Newton iteration we need:

  - Global **tangent stiffness** matrix ``K_tan``
  - Global **internal force** vector ``f_int``

so the outer Newton solver can solve equilibrium:

    R(u) = f_ext - f_int(u) = 0

Key design choices (matches your current code structure)
--------------------------------------------------------
1) **Small strain** formulation. Geometry (B-matrices, Jacobians) are constant.
2) **Incremental plasticity**, but each Newton iteration recomputes the material
   update from the last *committed* state of the previous load step:

      deps = B @ (u_trial - u_committed)

   This avoids needing a "within-iteration" state update chain.
3) **Plane stress** return mapping at each integration point (sigma_zz=0), using
   the helper in ``j2_update.py``.
4) **Base change / rotations**: we follow the existing convention

      u_local = P @ u_global

   where P rotates ONLY the beam 6-DOF part per node-block (Fourier DOFs are left
   untouched). Instead of assembling K_local then doing ``P^T K P``, we precompute
   an effective B:

      B_eff = B_local @ P

   so that we can directly assemble in the *global* DOF basis:

      f_int = ∫ B_eff^T σ dV
      K_tan = ∫ B_eff^T C_tan B_eff dV

This module is meant to be used by an outer Newton + load stepping solver.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from scipy.sparse import coo_matrix, csr_matrix

from read_new1 import CDBModel, ElementInput, read_cdb, build_element_inputs
from assemble_global import build_pipe_from_element_input

from element_stiffness import (
    PIPE_TENS_SIZE,
    PipeElem,
    BEAM_TYPE_STRAIGHT,
    BEAM_TYPE_ELBOW,
    block_size,
    make_support_integration,
    simpson_weights,
    pipe_radius_layer,
    pipe_jacobian,
    beam_b_matrix_full_derivative,
    shell_b_matrix_straight_add,
    shell_b_matrix_curved_add,
)

from j2_update import J2LinHardMat, J2State, j2_update_plane_stress_4


def _zeta_coord(kspg_layer: int, nb_layer: int, thickness: float) -> float:
    """Thickness sub-point coordinate (same as element_stiffness._zeta_coord)."""
    return (kspg_layer - 1) * float(thickness) / (2.0 * nb_layer) - float(thickness) / 2.0


def pipe_base_transform_matrix(pipe: PipeElem) -> np.ndarray:
    """Return the base change matrix P such that u_local = P u_global.

    This is the same P implicitly built inside element_stiffness.pipe_base_for_matrix,
    but returned explicitly so we can precompute B_eff = B_local @ P.

    If no rotation matrices are available, this returns identity.
    """

    nd = pipe.total_dofs()
    bs = int(block_size(pipe.nb_fourier))
    P = np.eye(nd, dtype=float)

    if pipe.beam.beamType == BEAM_TYPE_STRAIGHT:
        if pipe.pgl_cell is None:
            return P
        R = np.asarray(pipe.pgl_cell, dtype=float)
        if R.shape != (3, 3):
            raise ValueError("pgl_cell must be shape (3,3)")
        for i_node in range(pipe.nb_node):
            base = i_node * bs
            P[base : base + 3, base : base + 3] = R
            P[base + 3 : base + 6, base + 3 : base + 6] = R
        return P

    if pipe.beam.beamType == BEAM_TYPE_ELBOW:
        if pipe.pgl_nodes is None:
            return P
        if len(pipe.pgl_nodes) < pipe.nb_node:
            raise ValueError("pgl_nodes must provide one 3x3 matrix per node")
        for i_node in range(pipe.nb_node):
            R = np.asarray(pipe.pgl_nodes[i_node], dtype=float)
            if R.shape != (3, 3):
                raise ValueError("each pgl_nodes[i] must be shape (3,3)")
            base = i_node * bs
            P[base : base + 3, base : base + 3] = R
            P[base + 3 : base + 6, base + 3 : base + 6] = R
        return P

    raise ValueError("Unsupported beamType in PipeElem")


@dataclass
class NonlinearPipeElementJ2:
    """A single pipe/elbow element with precomputed integration-point B matrices."""

    elem_id: int
    edofs: np.ndarray  # global DOF indices (nd,)

    B: np.ndarray      # (n_ip, 4, nd)  effective B (already includes base change)
    w: np.ndarray      # (n_ip,)        quadrature weights (includes jacobian)

    mat: J2LinHardMat

    # committed states (previous converged load step)
    sigma6_comm: np.ndarray  # (n_ip, 6)
    eqp_comm: np.ndarray     # (n_ip,)
    epszz_comm: np.ndarray   # (n_ip,)

    # trial states (current Newton iteration)
    sigma6_trial: np.ndarray  # (n_ip, 6)
    eqp_trial: np.ndarray     # (n_ip,)
    epszz_trial: np.ndarray   # (n_ip,)

    # local plane-stress Newton parameters
    tol_sigzz: float = 1e-8
    max_iter_local: int = 25

    def n_ip(self) -> int:
        return int(self.w.size)

    def compute_tangent_and_internal(self, du_elem: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """Compute element tangent Ke and internal force fint for current trial increment.

        Parameters
        ----------
        du_elem:
            Element DOF increment for the current *load step*, in global DOFs:

                du_elem = u_trial[edofs] - u_committed[edofs]

        Returns
        -------
        Ke, fint, info
        """

        du_elem = np.asarray(du_elem, dtype=float).reshape(-1)
        nd = int(du_elem.size)
        if self.B.shape[2] != nd:
            raise ValueError("du_elem size mismatch with B")

        Ke = np.zeros((nd, nd), dtype=float)
        fint = np.zeros(nd, dtype=float)

        n_plastic = 0

        # Loop over integration points
        for ip in range(self.n_ip()):
            Bip = self.B[ip, :, :]  # (4, nd)
            deps4 = Bip @ du_elem   # (4,)

            state_ip = J2State(
                sigma6=self.sigma6_comm[ip, :],
                eqp=float(self.eqp_comm[ip]),
                eps_zz=float(self.epszz_comm[ip]),
            )

            sig4_new, st_new, Ctan4, is_plas = j2_update_plane_stress_4(
                deps4,
                state_ip,
                self.mat,
                tol_sigzz=float(self.tol_sigzz),
                max_iter=int(self.max_iter_local),
                deps_zz_init=None,
            )

            # store trial state
            self.sigma6_trial[ip, :] = st_new.sigma6
            self.eqp_trial[ip] = float(st_new.eqp)
            self.epszz_trial[ip] = float(st_new.eps_zz)

            if bool(is_plas):
                n_plastic += 1

            wip = float(self.w[ip])

            # internal force
            fint += wip * (Bip.T @ sig4_new)

            # tangent stiffness
            CB = Ctan4 @ Bip  # (4, nd)
            Ke += wip * (Bip.T @ CB)

        info = {
            "n_ip": int(self.n_ip()),
            "n_plastic": int(n_plastic),
        }
        return Ke, fint, info

    def commit(self) -> None:
        """Commit the last computed trial state as the new converged state."""
        self.sigma6_comm[:, :] = self.sigma6_trial
        self.eqp_comm[:] = self.eqp_trial
        self.epszz_comm[:] = self.epszz_trial


@dataclass
class NonlinearAssemblyJ2:
    """Global nonlinear assembly with a fixed sparsity pattern."""

    node_ids: List[int]
    node_to_base: Dict[int, int]
    bs: int

    elements: List[NonlinearPipeElementJ2]

    pattern_rows: np.ndarray  # (nnz_pattern,)
    pattern_cols: np.ndarray  # (nnz_pattern,)
    elem_slices: List[slice]  # len(elements)

    ndof_total: int
    total_ip: int

    def assemble_tangent_and_internal(self, du_global: np.ndarray) -> Tuple[csr_matrix, np.ndarray, Dict[str, Any]]:
        """Assemble global tangent K and internal force f_int for a given trial increment."""

        du_global = np.asarray(du_global, dtype=float).reshape(-1)
        if du_global.size != self.ndof_total:
            raise ValueError("du_global has wrong size")

        f_int = np.zeros(self.ndof_total, dtype=float)

        data = np.zeros(self.pattern_rows.size, dtype=float)

        n_plastic_total = 0
        ip_total = 0

        for eidx, elem in enumerate(self.elements):
            du_elem = du_global[elem.edofs]
            Ke, fint, info = elem.compute_tangent_and_internal(du_elem)

            f_int[elem.edofs] += fint

            sl = self.elem_slices[eidx]
            data[sl] = Ke.ravel(order="C")

            n_plastic_total += int(info.get("n_plastic", 0))
            ip_total += int(info.get("n_ip", 0))

        K = coo_matrix((data, (self.pattern_rows, self.pattern_cols)), shape=(self.ndof_total, self.ndof_total)).tocsr()
        K.sum_duplicates()

        info = {
            "n_plastic_ip": int(n_plastic_total),
            "n_total_ip": int(ip_total),
        }
        return K, f_int, info

    def commit_all(self) -> None:
        for elem in self.elements:
            elem.commit()


def _build_element_B_and_w(
    pipe: PipeElem,
    *,
    nb_layer: int,
    nb_sect: int,
    npg: int,
    xpg: np.ndarray,
    weight_pg: np.ndarray,
    ff: np.ndarray,
    df1: np.ndarray,
    df2: np.ndarray,
    apply_base_change: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """Precompute (B_eff, w) for all integration points of one element."""

    nb_node = int(pipe.nb_node)
    nb_fourier = int(pipe.nb_fourier)
    nd = int(pipe.total_dofs())
    bs = int(block_size(nb_fourier))

    # base change P (global -> local) for beam DOFs only
    if apply_base_change:
        P = pipe_base_transform_matrix(pipe)
    else:
        P = np.eye(nd, dtype=float)

    weight_layer = simpson_weights(nb_layer)
    weight_sect = simpson_weights(nb_sect)

    n_ip = int(npg * (2 * nb_layer + 1) * (2 * nb_sect + 1))
    B_all = np.zeros((n_ip, PIPE_TENS_SIZE, nd), dtype=float)
    w_all = np.zeros(n_ip, dtype=float)

    ip = 0
    for kpg0 in range(int(npg)):
        kpg = kpg0 + 1
        wpg = float(weight_pg[kpg0])

        for kspg_layer0 in range(2 * nb_layer + 1):
            kspg_layer = kspg_layer0 + 1
            r_layer = float(pipe_radius_layer(pipe, kspg_layer, nb_layer))
            zeta = _zeta_coord(kspg_layer, nb_layer, pipe.sect.thickness)
            w_layer = float(weight_layer[kspg_layer0])

            for kspg_sect0 in range(2 * nb_sect + 1):
                kspg_sect = kspg_sect0 + 1
                phi = (kspg_sect - 1) * 2.0 * np.pi / (2.0 * nb_sect)
                w_se = float(weight_sect[kspg_sect0])

                # build B_local (4 x nd)
                if pipe.beam.beamType == BEAM_TYPE_STRAIGHT:
                    b = beam_b_matrix_full_derivative(
                        pipe.beam,
                        nb_dof=nd,
                        kpg=kpg,
                        phi=float(phi),
                        radius_section=float(r_layer),
                        shift_dof=bs,
                        ff=ff,
                        df1=df1,
                        npg=None,
                        xpg=None,
                    )

                    shell_b_matrix_straight_add(
                        b,
                        nb_node=nb_node,
                        nb_fourier=nb_fourier,
                        kpg=kpg,
                        phi=float(phi),
                        zeta=float(zeta),
                        radius_layer=float(r_layer),
                        elem_length=float(pipe.beam.elemLength),
                        radius_pipe_moy=float(pipe.sect.radius_moy),
                        ff=ff,
                        df1=df1,
                        df2=df2,
                    )

                elif pipe.beam.beamType == BEAM_TYPE_ELBOW:
                    b = beam_b_matrix_full_derivative(
                        pipe.beam,
                        nb_dof=nd,
                        kpg=kpg,
                        phi=float(phi),
                        radius_section=float(r_layer),
                        shift_dof=bs,
                        ff=ff,
                        df1=df1,
                        npg=int(npg),
                        xpg=xpg,
                    )

                    shell_b_matrix_curved_add(
                        b,
                        nb_node=nb_node,
                        nb_fourier=nb_fourier,
                        kpg=kpg,
                        npg=int(npg),
                        xpg=xpg,
                        phi=float(phi),
                        zeta=float(zeta),
                        radius_layer=float(r_layer),
                        theta_elbow=float(pipe.beam.thetaElbow),
                        radius_elbow=float(pipe.beam.radiusElbow),
                        omega_elbow=float(pipe.omega_elbow),
                        tk=np.asarray(pipe.beam.tk, dtype=float),
                        radius_pipe_moy=float(pipe.sect.radius_moy),
                        ff=ff,
                        df1=df1,
                        df2=df2,
                    )

                else:
                    raise ValueError("Unsupported beamType")

                # effective B in global DOF basis
                b_eff = b @ P

                jac = float(pipe_jacobian(pipe, nb_sect, nb_layer, float(phi), float(r_layer)))
                wip = float(wpg * w_layer * w_se * jac)

                B_all[ip, :, :] = b_eff
                w_all[ip] = wip
                ip += 1

    if ip != n_ip:
        raise RuntimeError("Internal error: ip counting mismatch")

    return B_all, w_all


def prepare_nonlinear_assembly_j2(
    cdb_path: str,
    *,
    nb_fourier: int = 3,
    npg: int = 2,
    nb_layer: int = 2,
    nb_sect: int = 15,
    plastic_by_mat: Optional[Mapping[int, Mapping[str, float]]] = None,
    default_sigy0: float = 250e6,
    default_H: float = 0.0,
    apply_base_change: bool = True,
    tol_sigzz: float = 1e-8,
    max_iter_local: int = 25,
) -> Tuple[NonlinearAssemblyJ2, CDBModel]:
    """Read CDB, precompute element integration data, and build a nonlinear assembly.

    Returns (assembly, model).

    Notes
    -----
    - ``plastic_by_mat`` is a dict keyed by mat_id, values like:
        { "sigy0": 250e6, "H": 1e9 }
      Any missing material id falls back to (default_sigy0, default_H).
    """

    model: CDBModel = read_cdb(cdb_path)

    elem_inputs: Dict[int, ElementInput] = build_element_inputs(
        model,
        default_nb_fourier=int(nb_fourier),
        default_omega_elbow=0.0,
    )

    bs = int(block_size(int(nb_fourier)))

    # global node list
    node_ids = sorted({nid for inp in elem_inputs.values() for nid in inp.nodes})
    node_to_base = {int(nid): i * bs for i, nid in enumerate(node_ids)}
    ndof_total = int(bs * len(node_ids))

    # cache support integration (SEG2/SEG3/SEG4)
    integ_cache: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    elements: List[NonlinearPipeElementJ2] = []
    rows_list: List[np.ndarray] = []
    cols_list: List[np.ndarray] = []
    elem_slices: List[slice] = []

    offset = 0
    total_ip = 0

    plastic_by_mat = dict(plastic_by_mat or {})

    for eid in sorted(elem_inputs.keys()):
        inp = elem_inputs[eid]
        nb_node = int(len(inp.nodes))

        if nb_node not in (2, 3, 4):
            raise ValueError(
                f"Element {eid}: nb_node={nb_node} not supported. "
                "Supported: SEG2/SEG3/SEG4 (nb_node=2/3/4)."
            )

        if nb_node not in integ_cache:
            xpg, wpg, ff, df1, df2 = make_support_integration(nb_node, int(npg))
            integ_cache[nb_node] = (xpg, wpg, ff, df1, df2)
        xpg, wpg, ff, df1, df2 = integ_cache[nb_node]

        pipe = build_pipe_from_element_input(inp, nb_fourier=int(nb_fourier))
        nd = int(pipe.total_dofs())

        # global DOFs of this element
        edofs: List[int] = []
        for nid in inp.nodes:
            base = int(node_to_base[int(nid)])
            edofs.extend(range(base, base + bs))
        edofs_arr = np.asarray(edofs, dtype=np.int64)

        # material (per element, from mat_id)
        p = plastic_by_mat.get(int(inp.mat_id), {})
        sigy0 = float(p.get("sigy0", default_sigy0))
        H = float(p.get("H", default_H))
        mat = J2LinHardMat(E=float(inp.E), nu=float(inp.nu), sigy0=sigy0, H=H)

        # precompute B and weights
        B_all, w_all = _build_element_B_and_w(
            pipe,
            nb_layer=int(nb_layer),
            nb_sect=int(nb_sect),
            npg=int(npg),
            xpg=np.asarray(xpg, dtype=float),
            weight_pg=np.asarray(wpg, dtype=float),
            ff=np.asarray(ff, dtype=float),
            df1=np.asarray(df1, dtype=float),
            df2=np.asarray(df2, dtype=float),
            apply_base_change=bool(apply_base_change),
        )

        n_ip = int(w_all.size)
        total_ip += n_ip

        # init states
        sigma6_comm = np.zeros((n_ip, 6), dtype=float)
        eqp_comm = np.zeros(n_ip, dtype=float)
        epszz_comm = np.zeros(n_ip, dtype=float)

        sigma6_trial = np.zeros((n_ip, 6), dtype=float)
        eqp_trial = np.zeros(n_ip, dtype=float)
        epszz_trial = np.zeros(n_ip, dtype=float)

        elem = NonlinearPipeElementJ2(
            elem_id=int(eid),
            edofs=edofs_arr,
            B=B_all,
            w=w_all,
            mat=mat,
            sigma6_comm=sigma6_comm,
            eqp_comm=eqp_comm,
            epszz_comm=epszz_comm,
            sigma6_trial=sigma6_trial,
            eqp_trial=eqp_trial,
            epszz_trial=epszz_trial,
            tol_sigzz=float(tol_sigzz),
            max_iter_local=int(max_iter_local),
        )

        elements.append(elem)

        # sparsity pattern for this element (dense block)
        rr, cc = np.meshgrid(edofs_arr, edofs_arr, indexing="ij")
        rr = rr.ravel(order="C")
        cc = cc.ravel(order="C")

        rows_list.append(rr)
        cols_list.append(cc)

        n_entry = int(rr.size)
        elem_slices.append(slice(offset, offset + n_entry))
        offset += n_entry

    pattern_rows = np.concatenate(rows_list) if rows_list else np.zeros(0, dtype=np.int64)
    pattern_cols = np.concatenate(cols_list) if cols_list else np.zeros(0, dtype=np.int64)

    assembly = NonlinearAssemblyJ2(
        node_ids=[int(n) for n in node_ids],
        node_to_base=node_to_base,
        bs=int(bs),
        elements=elements,
        pattern_rows=pattern_rows.astype(np.int64),
        pattern_cols=pattern_cols.astype(np.int64),
        elem_slices=elem_slices,
        ndof_total=int(ndof_total),
        total_ip=int(total_ip),
    )

    return assembly, model
