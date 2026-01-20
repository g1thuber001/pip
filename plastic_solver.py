"""plastic_solver.py

Elasto-plastic (J2 + linear isotropic hardening) solver for the current pipe/Elbow
element code base.

Design goals
------------
1) Reuse your existing infrastructure:
   - CDB reading and element geometry/orientation: read_new1.py
   - DOF mapping & BC/load helpers: bc_load.py
   - B-matrix routines: beamB_new.py and Pipa_Bc _new.py
   - Linear sparse solver (Dirichlet elimination): solver.py

2) Add the missing nonlinear pieces:
   - Element internal force: f_int = \int B^T sigma dV
   - Element algorithmic tangent: K_tan = \int B^T C_tan B dV
   - Global Newton-Raphson iterations per load step
   - Incremental load stepping (with optional cutback)

3) Use *plane stress* at the integration point level (thin wall assumption).
   This is implemented with a scalar local Newton on eps_zz so that
   sigma_zz == 0 in the element local coordinate system.

Important conventions
---------------------
* Global system DOFs:
  - Beam DOFs are in GLOBAL coordinates (because pipe_base_for_matrix rotates them).
  - Fourier/shell DOFs are *not* rotated (as in Code_Aster). They are assumed to be
    already consistent across connected elements due to your ref_dir transport.

* Element computations (B, stresses) are done in ELEMENT LOCAL base.
  We therefore transform the element displacement increment using the same P matrix
  used for stiffness base-change:

      u_loc = P @ u_glob
      f_glob = P^T @ f_loc
      K_glob = P^T @ K_loc @ P

"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import math
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

from read_new1 import CDBModel, ElementInput, read_cdb, build_element_inputs
from assemble_global import build_pipe_from_element_input

from element_stiffness import (
    PipeElem,
    make_support_integration,
    simpson_weights,
    pipe_radius_layer,
    pipe_jacobian,
    _zeta_coord,
    block_size,
    BEAM_TYPE_STRAIGHT,
    BEAM_TYPE_ELBOW,
    beam_b_matrix_full_derivative,
    shell_b_matrix_straight_add,
    shell_b_matrix_curved_add,
    PIPE_TENS_SIZE,
)

from j2_update import (
    J2LinHardMat,
    J2State,
    j2_update_plane_stress_4,
    j2_update_plane_strain_4,
)


# --------------------------------------------------------------------------------------
# Utilities
# --------------------------------------------------------------------------------------


def _pipe_base_matrix(pipe: PipeElem) -> np.ndarray:
    """Return the base-change matrix P (global -> local) for the element DOFs.

    This matches element_stiffness.pipe_base_for_matrix() but returns P itself.
    """

    nd = pipe.total_dofs()
    bs = int(block_size(pipe.nb_fourier))
    P = np.eye(nd, dtype=float)

    if pipe.beam.beamType == BEAM_TYPE_STRAIGHT:
        if pipe.pgl_cell is None:
            return P
        pgl = np.asarray(pipe.pgl_cell, dtype=float)
        if pgl.shape != (3, 3):
            raise ValueError("pgl_cell must be shape (3,3)")
        for i_node in range(pipe.nb_node):
            base = i_node * bs
            P[base : base + 3, base : base + 3] = pgl
            P[base + 3 : base + 6, base + 3 : base + 6] = pgl
        return P

    if pipe.beam.beamType == BEAM_TYPE_ELBOW:
        if pipe.pgl_nodes is None:
            return P
        if len(pipe.pgl_nodes) < pipe.nb_node:
            raise ValueError("pgl_nodes must provide one 3x3 matrix per node")
        for i_node in range(pipe.nb_node):
            pgl = np.asarray(pipe.pgl_nodes[i_node], dtype=float)
            if pgl.shape != (3, 3):
                raise ValueError("each pgl_nodes[i] must be shape (3,3)")
            base = i_node * bs
            P[base : base + 3, base : base + 3] = pgl
            P[base + 3 : base + 6, base + 3 : base + 6] = pgl
        return P

    raise ValueError("Unsupported beamType in PipeElem")


def _norm2(x: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(x, dtype=float).reshape(-1)))


def _convert_biso_to_H(E: float, Et: float) -> float:
    """Convert a bilinear tangent modulus Et (uniaxial) to isotropic hardening H.

    For J2 + linear isotropic hardening, in uniaxial tension the algorithmic
    tangent is:

        Et = E * H / (E + H)

    so:

        H = E*Et / (E - Et)
    """
    if Et <= 0.0:
        return 0.0
    if Et >= E:
        # Almost elastic; treat as very large hardening.
        return 1e30
    return float(E * Et / (E - Et))


# --------------------------------------------------------------------------------------
# Data structures
# --------------------------------------------------------------------------------------


@dataclass
class ElementCache:
    """All geometry/integration data that does not change during Newton iterations."""

    elem_id: int
    pipe: PipeElem
    edofs: np.ndarray              # (nd_elem,) global dof ids
    P: np.ndarray                  # (nd_elem, nd_elem) global->local (beam dofs rotated)
    B_ip: np.ndarray               # (n_ip, 4, nd_elem)
    w_ip: np.ndarray               # (n_ip,)
    mat: J2LinHardMat

    @property
    def nd(self) -> int:
        return int(self.edofs.size)

    @property
    def n_ip(self) -> int:
        return int(self.w_ip.size)


@dataclass
class ElementStatePack:
    """Committed state at the element's integration points."""

    sigma6: np.ndarray   # (n_ip, 6)
    eqp: np.ndarray      # (n_ip,)
    eps_zz: np.ndarray   # (n_ip,)

    @classmethod
    def zeros(cls, n_ip: int) -> "ElementStatePack":
        return cls(
            sigma6=np.zeros((n_ip, 6), dtype=float),
            eqp=np.zeros((n_ip,), dtype=float),
            eps_zz=np.zeros((n_ip,), dtype=float),
        )


@dataclass(frozen=True)
class NLAssembly:
    """Global assembly result for a given Newton iterate."""

    K: csr_matrix
    f_int: np.ndarray
    trial_states: Dict[int, ElementStatePack]


@dataclass(frozen=True)
class NewtonResult:
    converged: bool
    u: np.ndarray
    states: Dict[int, ElementStatePack]
    n_iter: int
    res_norm: float
    du_norm: float
    message: str = ""


@dataclass(frozen=True)
class LoadHistoryRecord:
    step: int
    load_factor: float
    n_iter: int
    converged: bool
    res_norm: float
    du_norm: float


@dataclass(frozen=True)
class ElastoPlasticSolution:
    u: np.ndarray
    states: Dict[int, ElementStatePack]
    history: List[LoadHistoryRecord]
    load_factor: float


# --------------------------------------------------------------------------------------
# Precomputation: build element caches (B, weights, transform, dof mapping)
# --------------------------------------------------------------------------------------


def _build_element_B_and_weights(
    pipe: PipeElem,
    *,
    nb_layer: int,
    nb_sect: int,
    npg: int,
    xpg: np.ndarray,
    wpg: np.ndarray,
    ff: np.ndarray,
    df1: np.ndarray,
    df2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute B_ip and w_ip for an element."""

    nd = pipe.total_dofs()
    nb_node = pipe.nb_node
    nb_fourier = pipe.nb_fourier
    bs = int(block_size(nb_fourier))

    weight_layer = simpson_weights(nb_layer)
    weight_sect = simpson_weights(nb_sect)

    n_ip = int(npg) * int(2 * nb_layer + 1) * int(2 * nb_sect + 1)
    B_ip = np.zeros((n_ip, PIPE_TENS_SIZE, nd), dtype=float)
    w_ip = np.zeros((n_ip,), dtype=float)

    ip = 0
    for kpg0 in range(npg):
        kpg = kpg0 + 1
        wpg_k = float(wpg[kpg0])

        for kspg_layer0 in range(2 * nb_layer + 1):
            kspg_layer = kspg_layer0 + 1
            r_layer = pipe_radius_layer(pipe, kspg_layer, nb_layer)
            zeta = _zeta_coord(kspg_layer, nb_layer, pipe.sect.thickness)
            w_layer = float(weight_layer[kspg_layer0])

            for kspg_sect0 in range(2 * nb_sect + 1):
                kspg_sect = kspg_sect0 + 1
                phi = (kspg_sect - 1) * 2.0 * math.pi / (2.0 * nb_sect)
                w_sect = float(weight_sect[kspg_sect0])

                # Beam part
                if pipe.beam.beamType == BEAM_TYPE_STRAIGHT:
                    b = beam_b_matrix_full_derivative(
                        pipe.beam,
                        nb_dof=nd,
                        kpg=kpg,
                        phi=phi,
                        radius_section=r_layer,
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
                        phi=phi,
                        zeta=zeta,
                        radius_layer=r_layer,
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
                        phi=phi,
                        radius_section=r_layer,
                        shift_dof=bs,
                        ff=ff,
                        df1=df1,
                        npg=npg,
                        xpg=xpg,
                    )

                    shell_b_matrix_curved_add(
                        b,
                        nb_node=nb_node,
                        nb_fourier=nb_fourier,
                        kpg=kpg,
                        npg=npg,
                        xpg=xpg,
                        phi=phi,
                        zeta=zeta,
                        radius_layer=r_layer,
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

                jac = pipe_jacobian(pipe, nb_sect, nb_layer, phi, r_layer)
                w = wpg_k * w_layer * w_sect * float(jac)

                B_ip[ip, :, :] = b
                w_ip[ip] = w
                ip += 1

    return B_ip, w_ip


def build_element_caches_from_cdb(
    cdb_path: str,
    *,
    nb_fourier: int,
    npg: int,
    nb_layer: int,
    nb_sect: int,
    # Plastic params (optional):
    default_sigy0: Optional[float] = None,
    default_tangent_modulus: Optional[float] = None,
    default_H: Optional[float] = None,
    # Local plane-stress Newton:
    plane_stress_tol: float = 1e-8,
    plane_stress_max_iter: int = 25,
    # straight reference-direction strategy (see read_new1.build_element_inputs)
    straight_ref_dir: Optional[Sequence[float]] = None,
    auto_plane_ref_for_straight: bool = False,
) -> tuple[CDBModel, List[ElementCache], List[int], Dict[int, int], int]:
    """Read CDB and build per-element caches for nonlinear analysis."""

    model = read_cdb(cdb_path)
    elem_inputs: Dict[int, ElementInput] = build_element_inputs(
        model,
        default_nb_fourier=nb_fourier,
        straight_ref_dir=straight_ref_dir,
        auto_plane_ref_for_straight=bool(auto_plane_ref_for_straight),
    )

    bs = int(block_size(int(nb_fourier)))
    node_ids = sorted({nid for inp in elem_inputs.values() for nid in inp.nodes})
    node_to_base = {nid: i * bs for i, nid in enumerate(node_ids)}

    # Support integration cache by nb_node
    integ_cache: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    caches: List[ElementCache] = []

    for inp in elem_inputs.values():
        pipe = build_pipe_from_element_input(inp, nb_fourier=int(nb_fourier))
        nd = pipe.total_dofs()

        nb_node = int(pipe.nb_node)
        if nb_node not in integ_cache:
            xpg, wpg, ff, df1, df2 = make_support_integration(nb_node, int(npg))
            integ_cache[nb_node] = (xpg, wpg, ff, df1, df2)
        xpg, wpg, ff, df1, df2 = integ_cache[nb_node]

        B_ip, w_ip = _build_element_B_and_weights(
            pipe,
            nb_layer=int(nb_layer),
            nb_sect=int(nb_sect),
            npg=int(npg),
            xpg=xpg,
            wpg=wpg,
            ff=ff,
            df1=df1,
            df2=df2,
        )

        # DOF list in global system
        edofs: List[int] = []
        for nid in inp.nodes:
            base = int(node_to_base[int(nid)])
            edofs.extend(range(base, base + bs))
        edofs_arr = np.asarray(edofs, dtype=np.int64)
        if edofs_arr.size != nd:
            raise RuntimeError(
                f"Element {inp.elem_id}: DOF size mismatch: got {edofs_arr.size}, expected {nd}."
            )

        # Base change matrix
        P = _pipe_base_matrix(pipe)

        # Material params (E, nu from CDB)
        E = float(inp.E)
        nu = float(inp.nu)

        # Try to infer sigy0 / tangent from CDB (TB,BISO -> stored in Material.props)
        sigy0 = None
        Et = None
        mat_obj = model.materials.get(int(inp.mat_id))
        if mat_obj is not None:
            if "SIGY0" in mat_obj.props:
                sigy0 = float(mat_obj.props["SIGY0"])
            if "ETAN" in mat_obj.props:
                Et = float(mat_obj.props["ETAN"])

        if sigy0 is None:
            sigy0 = float(default_sigy0) if default_sigy0 is not None else None
        if Et is None:
            Et = float(default_tangent_modulus) if default_tangent_modulus is not None else None

        if default_H is not None:
            H = float(default_H)
        else:
            if Et is None:
                raise RuntimeError(
                    f"Missing plastic hardening for MAT {inp.mat_id}. Provide default_H or default_tangent_modulus, "
                    "or include TB,BISO in the CDB so it can be parsed into ETAN."
                )
            H = _convert_biso_to_H(E, float(Et))

        if sigy0 is None:
            raise RuntimeError(
                f"Missing yield stress for MAT {inp.mat_id}. Provide default_sigy0 or include TB,BISO in the CDB."
            )

        mat = J2LinHardMat(E=E, nu=nu, sigy0=float(sigy0), H=float(H))

        caches.append(
            ElementCache(
                elem_id=int(inp.elem_id),
                pipe=pipe,
                edofs=edofs_arr,
                P=P,
                B_ip=B_ip,
                w_ip=w_ip,
                mat=mat,
            )
        )

    return model, caches, node_ids, node_to_base, bs


def init_states_for_caches(caches: Sequence[ElementCache]) -> Dict[int, ElementStatePack]:
    """Allocate zero initial states for all elements."""
    st: Dict[int, ElementStatePack] = {}
    for ec in caches:
        st[int(ec.elem_id)] = ElementStatePack.zeros(ec.n_ip)
    return st


# --------------------------------------------------------------------------------------
# Element + global assembly for a Newton iterate
# --------------------------------------------------------------------------------------


def assemble_global_tangent_and_internal(
    caches: Sequence[ElementCache],
    *,
    u_trial: np.ndarray,
    u_step0: np.ndarray,
    states_step0: Dict[int, ElementStatePack],
    ndof_total: int,
    # Plane stress local Newton control
    plane_stress_tol: float = 1e-8,
    plane_stress_max_iter: int = 25,
    # Kinematic assumption at integration points
    # "plane_stress" (default): enforce sigma_zz=0 with a local scalar Newton on eps_zz
    # "plane_strain": enforce eps_zz=0 (no local iteration)
    assumption: str = "plane_stress",
) -> NLAssembly:
    """Assemble global K_tan and f_int for the current Newton iterate.

    The material update is performed from (state_step0, u_step0) to the trial
    displacement u_trial, i.e. using the TOTAL increment within this load step:

        du = u_trial - u_step0

    This is the standard approach for global Newton-Raphson.
    """

    u_trial = np.asarray(u_trial, dtype=float).reshape(-1)
    u_step0 = np.asarray(u_step0, dtype=float).reshape(-1)
    if u_trial.shape != u_step0.shape:
        raise ValueError("u_trial and u_step0 must have same shape")

    # Global vectors
    f_int = np.zeros(int(ndof_total), dtype=float)

    rows: List[int] = []
    cols: List[int] = []
    data: List[float] = []

    trial_states: Dict[int, ElementStatePack] = {}

    for ec in caches:
        eid = int(ec.elem_id)
        edofs = ec.edofs
        nd = int(edofs.size)

        # Element displacement increment in GLOBAL base
        du_g = (u_trial[edofs] - u_step0[edofs]).reshape(nd)
        # Convert to LOCAL base (beam dofs rotated)
        du_l = (ec.P @ du_g).reshape(nd)

        # Committed states at step start
        st0 = states_step0[eid]
        if st0.sigma6.shape[0] != ec.n_ip:
            raise RuntimeError(f"Element {eid}: state size mismatch")

        # Element accumulators in LOCAL base
        K_loc = np.zeros((nd, nd), dtype=float)
        f_loc = np.zeros((nd,), dtype=float)

        # Trial state pack (local)
        sig6_new = np.zeros_like(st0.sigma6)
        eqp_new = np.zeros_like(st0.eqp)
        epszz_new = np.zeros_like(st0.eps_zz)

        mode = str(assumption).strip().lower()
        if mode not in ("plane_stress", "plane_strain"):
            raise ValueError(
                f"Unknown assumption={assumption!r}. Use 'plane_stress' or 'plane_strain'."
            )

        for ip in range(ec.n_ip):
            B = ec.B_ip[ip, :, :]  # (4, nd)
            w = float(ec.w_ip[ip])

            deps4 = B @ du_l

            state_ip = J2State(
                sigma6=st0.sigma6[ip, :].copy(),
                eqp=float(st0.eqp[ip]),
                eps_zz=float(st0.eps_zz[ip]),
            )

            if mode == "plane_stress":
                sig4, st_ip_new, C4, _is_plas = j2_update_plane_stress_4(
                    deps4,
                    state_ip,
                    ec.mat,
                    tol_sigzz=float(plane_stress_tol),
                    max_iter=int(plane_stress_max_iter),
                    deps_zz_init=None,
                )
            else:
                # plane_strain: eps_zz = 0, no local iteration
                sig4, st_ip_new, C4, _is_plas = j2_update_plane_strain_4(
                    deps4,
                    state_ip,
                    ec.mat,
                )

            sig6_new[ip, :] = st_ip_new.sigma6
            eqp_new[ip] = st_ip_new.eqp
            epszz_new[ip] = st_ip_new.eps_zz

            # Internal force: f += B^T sigma * w
            f_loc += w * (B.T @ sig4)

            # Tangent: K += B^T C B * w
            K_loc += w * (B.T @ (C4 @ B))

        trial_states[eid] = ElementStatePack(sigma6=sig6_new, eqp=eqp_new, eps_zz=epszz_new)

        # Transform to GLOBAL base
        f_g = ec.P.T @ f_loc
        K_g = ec.P.T @ K_loc @ ec.P

        # Assemble f_int
        np.add.at(f_int, edofs, f_g)

        # Assemble K (dense element -> COO triplets)
        rr, cc = np.meshgrid(edofs, edofs, indexing="ij")
        rows.extend(rr.ravel().tolist())
        cols.extend(cc.ravel().tolist())
        data.extend(K_g.ravel().tolist())

    K = coo_matrix((data, (rows, cols)), shape=(int(ndof_total), int(ndof_total))).tocsr()
    K.sum_duplicates()
    return NLAssembly(K=K, f_int=f_int, trial_states=trial_states)


# --------------------------------------------------------------------------------------
# Global Newton and load stepping
# --------------------------------------------------------------------------------------


def newton_solve_load_step(
    caches: Sequence[ElementCache],
    *,
    u_step0: np.ndarray,
    states_step0: Dict[int, ElementStatePack],
    f_ext: np.ndarray,
    bc_dofs: Sequence[int],
    ndof_total: int,
    # Newton settings
    max_iter: int = 25,
    tol_res: float = 1e-6,
    tol_du: float = 1e-9,
    solver: str = "auto",
    # Plane stress local Newton
    plane_stress_tol: float = 1e-8,
    plane_stress_max_iter: int = 25,
    # Kinematic assumption at integration points
    assumption: str = "plane_stress",
    verbose: bool = True,
) -> NewtonResult:
    """Solve one load step with Newton-Raphson."""

    from solver import solve_linear, apply_dirichlet_elimination

    u_step0 = np.asarray(u_step0, dtype=float).reshape(-1)
    u = u_step0.copy()
    f_ext = np.asarray(f_ext, dtype=float).reshape(-1)
    if f_ext.size != ndof_total:
        raise ValueError("f_ext has wrong size")

    # Build free dof list once (for residual norm)
    _K_dummy = csr_matrix((ndof_total, ndof_total))
    _Kff, _rhs, free, fixed, _uf = apply_dirichlet_elimination(_K_dummy, f_ext, bc_dofs, None)
    free = np.asarray(free, dtype=np.int64)

    last_res = math.inf
    last_du = math.inf
    last_states_trial: Optional[Dict[int, ElementStatePack]] = None

    f_scale = max(1.0, _norm2(f_ext[free]))

    for it in range(1, int(max_iter) + 1):
        assm = assemble_global_tangent_and_internal(
            caches,
            u_trial=u,
            u_step0=u_step0,
            states_step0=states_step0,
            ndof_total=ndof_total,
            plane_stress_tol=plane_stress_tol,
            plane_stress_max_iter=plane_stress_max_iter,
            assumption=assumption,
        )
        K = assm.K
        f_int = assm.f_int
        R = f_ext - f_int
        last_states_trial = assm.trial_states

        res = _norm2(R[free]) / f_scale

        # Convergence check
        if res <= float(tol_res):
            if verbose:
                print(f"    Newton converged at iter {it}: ||R||/||F||={res:.3e}")
            return NewtonResult(
                converged=True,
                u=u,
                states=last_states_trial,
                n_iter=it,
                res_norm=res,
                du_norm=0.0,
                message="converged",
            )

        # Solve for correction: K * du = R with du_fixed = 0
        sol = solve_linear(K, R, bc_dofs=bc_dofs, bc_values=None, solver=solver)
        du = np.asarray(sol.u, dtype=float)
        du[fixed] = 0.0
        du_norm = _norm2(du[free])
        u_norm = max(1.0, _norm2(u[free]))
        rel_du = du_norm / u_norm

        if verbose:
            print(
                f"    it={it:02d}  ||R||/||F||={res:.3e}  ||du||/||u||={rel_du:.3e}  "
                f"(abs du={du_norm:.3e})"
            )

        u = u + du

        last_res = res
        last_du = rel_du

        if rel_du <= float(tol_du) and res <= 10.0 * float(tol_res):
            # Sometimes residual stalls due to numerical issues; allow a du-based stop.
            if verbose:
                print(f"    Newton stop by du at iter {it}: ||du||/||u||={rel_du:.3e}")
            return NewtonResult(
                converged=True,
                u=u,
                states=last_states_trial,
                n_iter=it,
                res_norm=res,
                du_norm=rel_du,
                message="converged (du criterion)",
            )

    return NewtonResult(
        converged=False,
        u=u,
        states=last_states_trial if last_states_trial is not None else states_step0,
        n_iter=int(max_iter),
        res_norm=float(last_res),
        du_norm=float(last_du),
        message="not converged",
    )


def solve_elastoplastic_incremental(
    caches: Sequence[ElementCache],
    *,
    bc_dofs: Sequence[int],
    bc_values: Optional[Sequence[float]] = None,
    f_ref: np.ndarray,
    ndof_total: int,
    # Load stepping
    n_steps: int = 10,
    load_factor_final: float = 1.0,
    use_cutback: bool = True,
    max_cutbacks: int = 8,
    # Newton
    max_iter: int = 25,
    tol_res: float = 1e-6,
    tol_du: float = 1e-9,
    solver: str = "auto",
    # Plane stress local Newton
    plane_stress_tol: float = 1e-8,
    plane_stress_max_iter: int = 25,
    # Kinematic assumption at integration points
    assumption: str = "plane_stress",
    verbose: bool = True,
) -> ElastoPlasticSolution:
    """Incremental-iterative Newton solver."""

    f_ref = np.asarray(f_ref, dtype=float).reshape(-1)
    if f_ref.size != ndof_total:
        raise ValueError("f_ref has wrong size")

    # Initial (step 0)
    # NOTE: We store/solve the *total* displacement vector u. Dirichlet DOFs are
    # kept fixed during Newton by solving for corrections with du_fixed=0.
    u = np.zeros(int(ndof_total), dtype=float)

    # Enforce prescribed displacements (if any) on step-0 state.
    bc_dofs_arr = np.asarray(bc_dofs, dtype=np.int64).reshape(-1)
    if bc_dofs_arr.size:
        if bc_values is None:
            bc_vals_arr = np.zeros(bc_dofs_arr.size, dtype=float)
        else:
            bc_vals_arr = np.asarray(bc_values, dtype=float).reshape(-1)
            if bc_vals_arr.size == 1 and bc_dofs_arr.size > 1:
                bc_vals_arr = np.full(bc_dofs_arr.size, float(bc_vals_arr[0]), dtype=float)
            if bc_vals_arr.size != bc_dofs_arr.size:
                raise ValueError("bc_values must be scalar or same length as bc_dofs")
        u[bc_dofs_arr] = bc_vals_arr
    states = init_states_for_caches(caches)
    history: List[LoadHistoryRecord] = []

    lam = 0.0
    # initial step size
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1")
    dlam0 = float(load_factor_final) / float(n_steps)
    dlam = dlam0
    step = 0

    while lam < float(load_factor_final) - 1e-15:
        target = min(float(load_factor_final), lam + dlam)

        step += 1
        if verbose:
            print(f"\n=== Load step {step}: lambda {lam:.6g} -> {target:.6g} (dlam={target-lam:.3g}) ===")

        f_ext = target * f_ref

        # Newton solve for this step
        nr = newton_solve_load_step(
            caches,
            u_step0=u,
            states_step0=states,
            f_ext=f_ext,
            bc_dofs=bc_dofs,
            ndof_total=ndof_total,
            max_iter=max_iter,
            tol_res=tol_res,
            tol_du=tol_du,
            solver=solver,
            plane_stress_tol=plane_stress_tol,
            plane_stress_max_iter=plane_stress_max_iter,
            assumption=assumption,
            verbose=verbose,
        )

        history.append(
            LoadHistoryRecord(
                step=step,
                load_factor=target,
                n_iter=nr.n_iter,
                converged=nr.converged,
                res_norm=nr.res_norm,
                du_norm=nr.du_norm,
            )
        )

        if nr.converged:
            # Commit
            u = np.asarray(nr.u, dtype=float)
            states = {int(k): v for k, v in nr.states.items()}
            lam = float(target)

            # If we used cutback, we can try to grow step size back
            if use_cutback:
                dlam = min(dlam0, dlam * 1.25)
            continue

        # Not converged
        if not use_cutback:
            raise RuntimeError(f"Load step failed to converge at lambda={target} (no cutback).")

        if max_cutbacks <= 0:
            raise RuntimeError(f"Load step failed to converge at lambda={target} and cutback disabled.")

        # Cutback: reduce step size and retry (without advancing lam)
        max_cutbacks -= 1
        dlam *= 0.5
        if verbose:
            print(f"  [CUTBACK] step failed. Reduce dlam -> {dlam:.3g} and retry (remaining cutbacks={max_cutbacks}).")

        # Don't increment step counter for retry? (keep it, but record as failed)
        # We'll simply loop again with smaller dlam; state u/states remain committed.

        if dlam < 1e-12:
            raise RuntimeError("dlam became too small during cutback; abort.")

    return ElastoPlasticSolution(u=u, states=states, history=history, load_factor=lam)
