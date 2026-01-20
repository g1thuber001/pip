"""element_stiffness.py

Compute the element stiffness matrix for Code_Aster-like pipe elements.

This module mirrors the *numerical integration* approach used in the provided
Fortran `pipeElem_module`:

  K_local = sum_{kpg} sum_{kLayer} sum_{kSect}
              w_pg * w_layer * w_sect * jacobian(phi, radius_layer)
              * (B^T * C * B)

Where:
- kpg      : Gauss points on the 1D support (segment)
- kLayer   : Simpson sub-points across the thickness (2*nbLayer+1)
- kSect    : Simpson sub-points across the section angle (2*nbSect+1)
- B        : full pipe B-matrix (beam part + shell/Fourier part)
- C        : 4x4 elastic matrix from E and nu (same as `pipeGetElasProp`)

It then optionally applies the same base change as Fortran `pipeBaseForMatr`:

  K_global = P^T * K_local * P

with P assembled from the per-node 3x3 rotation matrices (beam DOFs only).

Dependencies
------------
- numpy
- your local files: `beamB_new.py` and `Pipa_Bc _new.py`

Notes
-----
- Indices kpg and i_node are passed to the imported routines as 1-based
  (consistent with the Fortran code and your Python ports).
- This file does not try to read Code_Aster JEVEUX buffers; all required
  geometry/material/integration data must be provided as arguments.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import pathlib
import importlib.util
from typing import Iterable, Optional, Sequence, Tuple

import numpy as np

# Elastoplastic material update (J2 + linear hardening)
from j2_update import J2LinHardMat, J2State, j2_update_plane_stress_4


# --------------------------------------------------------------------------------------
# Robust imports of the two provided Python ports
# --------------------------------------------------------------------------------------

def _load_module_from_path(path: pathlib.Path, module_name: str):
    """Load a Python file as a module (useful when filename isn't a valid identifier)."""
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[attr-defined]
    return mod


# beamB_new.py (valid module name)
try:
    from beamB_new import (
        BeamElemProp,
        BEAM_SECT_PIPE,
        BEAM_TYPE_STRAIGHT,
        BEAM_TYPE_ELBOW,
        beam_b_matrix_full_derivative,
    )
except Exception:
    _here = pathlib.Path(__file__).resolve().parent
    _beam_path = _here / "beamB_new.py"
    _beam_mod = _load_module_from_path(_beam_path, "beamB_new")
    BeamElemProp = _beam_mod.BeamElemProp
    BEAM_SECT_PIPE = _beam_mod.BEAM_SECT_PIPE
    BEAM_TYPE_STRAIGHT = _beam_mod.BEAM_TYPE_STRAIGHT
    BEAM_TYPE_ELBOW = _beam_mod.BEAM_TYPE_ELBOW
    beam_b_matrix_full_derivative = _beam_mod.beam_b_matrix_full_derivative


# Pipa_Bc _new.py (filename contains spaces => load by path)
_here = pathlib.Path(__file__).resolve().parent
_pipa_path = _here / "Pipa_Bc _new.py"
if not _pipa_path.exists():
    # fallback: allow a renamed version without spaces
    alt = _here / "Pipa_Bc_new.py"
    if alt.exists():
        _pipa_path = alt

_pipa_mod = _load_module_from_path(_pipa_path, "pipa_bc_new")

PIPE_TENS_SIZE: int = int(getattr(_pipa_mod, "PIPE_TENS_SIZE", 4))
block_size = _pipa_mod.block_size
nb_dof_pipe = _pipa_mod.nb_dof_pipe
shell_b_matrix_straight_add = _pipa_mod.shell_b_matrix_straight_add
shell_b_matrix_curved_add = _pipa_mod.shell_b_matrix_curved_add


# --------------------------------------------------------------------------------------
# Data structures
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PipeSection:
    """Pipe cross-section geometry (consistent with Fortran pipeGetSection)."""

    radius_ext: float
    thickness: float

    @property
    def radius_int(self) -> float:
        return self.radius_ext - self.thickness

    @property
    def radius_moy(self) -> float:
        return self.radius_ext - 0.5 * self.thickness

    @property
    def area(self) -> float:
        return math.pi * (self.radius_ext**2 - self.radius_int**2)


@dataclass
class PipeElem:
    """Minimal pipe element container needed for stiffness assembly."""

    nb_node: int
    nb_fourier: int
    beam: BeamElemProp
    sect: PipeSection

    # For elbow only
    omega_elbow: float = 0.0

    # Base change data (beam dofs only). For straight: pgl_cell.
    # For elbow: pgl_nodes (one 3x3 per node, in the same node ordering).
    pgl_cell: Optional[np.ndarray] = None
    pgl_nodes: Optional[Sequence[np.ndarray]] = None

    # Same meaning as Fortran lModiMetric
    l_modi_metric: bool = False

    def total_dofs(self) -> int:
        return int(nb_dof_pipe(self.nb_node, self.nb_fourier))


# --------------------------------------------------------------------------------------
# Integration helpers (Simpson on thickness/section + Gauss on support)
# --------------------------------------------------------------------------------------


def simpson_weights(nb_intervals: int) -> np.ndarray:
    """Fortran-like Simpson weights for (2*nb_intervals+1) points.

    Matches `pipeGetSubPoints`:
      w[0] = 1/3
      w[1] = 4/3
      w[2] = 2/3
      ...
      w[-1] = 1/3

    Parameters
    ----------
    nb_intervals : int
        nbLayer or nbSect in the Fortran code.

    Returns
    -------
    np.ndarray
        Shape (2*nb_intervals+1,)
    """
    if nb_intervals < 1:
        raise ValueError("nb_intervals must be >= 1")
    n = 2 * nb_intervals + 1
    w = np.zeros(n, dtype=np.float64)
    w[0] = 1.0 / 3.0
    # interior
    for i in range(1, nb_intervals):
        w[2 * i - 1] = 4.0 / 3.0
        w[2 * i] = 2.0 / 3.0
    w[2 * nb_intervals - 1] = 4.0 / 3.0
    w[2 * nb_intervals] = 1.0 / 3.0
    return w


def gauss_legendre(npg: int) -> Tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre points/weights on [-1, 1]."""
    if npg < 1:
        raise ValueError("npg must be >= 1")
    xpg, wpg = np.polynomial.legendre.leggauss(npg)
    return xpg.astype(np.float64), wpg.astype(np.float64)


# --------------------------------------------------------------------------------------
# Shape functions on the support (SEG3 / SEG4)
# --------------------------------------------------------------------------------------


def _lagrange_polys(x_nodes: np.ndarray):
    """Return poly1d for each Lagrange basis plus its 1st and 2nd derivatives."""
    polys = []
    dpolys = []
    d2polys = []
    for i in range(len(x_nodes)):
        p = np.poly1d([1.0])
        denom = 1.0
        xi = float(x_nodes[i])
        for j in range(len(x_nodes)):
            if j == i:
                continue
            xj = float(x_nodes[j])
            p *= np.poly1d([1.0, -xj])
            denom *= (xi - xj)
        p = p / denom
        polys.append(p)
        dpolys.append(np.polyder(p, 1))
        d2polys.append(np.polyder(p, 2))
    return polys, dpolys, d2polys


def segment_shape_functions(
    nb_node: int, xpg: Sequence[float]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute ff, df1, df2 arrays like Code_Aster stores for 1D support.

    The returned arrays are flattened with Fortran-like indexing:
      value(kpg, i_node) is arr[nb_node*(kpg-1) + (i_node-1)]

    Node ordering follows Code_Aster's SEG2/SEG3/SEG4 convention used by pipe elements:
      SEG2: node1=-1, node2=+1
      SEG3: node1=-1, node2=+1, node3=0
      SEG4: node1=-1, node2=+1, node3=-1/3, node4=+1/3

    Parameters
    ----------
    nb_node : int
        2 (SEG2), 3 (SEG3) or 4 (SEG4)
    xpg : Sequence[float]
        Gauss abscissae (length npg)

    Returns
    -------
    (ff, df1, df2) : tuple[np.ndarray, np.ndarray, np.ndarray]
        Each is shape (nb_node*npg,)
    """
    if nb_node == 2:
        # SEG2: linear support (PIPE288 straight elements in ANSYS are 2-node)
        x_nodes = np.array([-1.0, 1.0], dtype=np.float64)
    elif nb_node == 3:
        # SEG3: quadratic support with mid-node at xi=0
        x_nodes = np.array([-1.0, 1.0, 0.0], dtype=np.float64)
    elif nb_node == 4:
        # SEG4: cubic support with internal nodes at +/-1/3
        x_nodes = np.array([-1.0, 1.0, -1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)
    else:
        raise ValueError("nb_node must be 2 (SEG2), 3 (SEG3) or 4 (SEG4)")

    polys, dpolys, d2polys = _lagrange_polys(x_nodes)

    xpg = np.asarray(xpg, dtype=np.float64)
    npg = int(xpg.size)

    ff = np.zeros(nb_node * npg, dtype=np.float64)
    df1 = np.zeros(nb_node * npg, dtype=np.float64)
    df2 = np.zeros(nb_node * npg, dtype=np.float64)

    for k in range(npg):
        xi = float(xpg[k])
        for i in range(nb_node):
            idx = nb_node * k + i
            ff[idx] = float(polys[i](xi))
            df1[idx] = float(dpolys[i](xi))
            df2[idx] = float(d2polys[i](xi))

    return ff, df1, df2


def make_support_integration(nb_node: int, npg: int):
    """Convenience: Gauss points/weights + SEG2/SEG3/SEG4 shape arrays."""
    xpg, wpg = gauss_legendre(npg)
    ff, df1, df2 = segment_shape_functions(nb_node, xpg)
    return xpg, wpg, ff, df1, df2


# --------------------------------------------------------------------------------------
# Material + geometry helpers (matching Fortran formulas)
# --------------------------------------------------------------------------------------


def pipe_elastic_matrix(E: float, nu: float) -> np.ndarray:
    """4x4 elastic matrix as in Fortran `pipeGetElasProp` (plane-stress-like)."""
    if E <= 0.0:
        raise ValueError("E must be > 0")
    if not (-0.999 < nu < 0.499999):
        raise ValueError("nu out of expected physical range")

    beta = 1.0 / (1.0 - nu * nu)
    g = 1.0 / (2.0 * (1.0 + nu))

    C = np.zeros((PIPE_TENS_SIZE, PIPE_TENS_SIZE), dtype=np.float64)
    C[0, 0] = beta
    C[0, 1] = nu * beta
    C[1, 0] = nu * beta
    C[1, 1] = beta
    C[2, 2] = g
    C[3, 3] = g
    C *= float(E)
    return C


def pipe_radius_layer(pipe: PipeElem, kspg_layer: int, nb_layer: int) -> float:
    """Fortran `pipeGetRadiusLayer` (with or without MODI_METRIQUE)."""
    if kspg_layer < 1 or kspg_layer > (2 * nb_layer + 1):
        raise ValueError("kspg_layer out of range")

    r = pipe.sect.radius_moy
    if pipe.l_modi_metric:
        r = r + (kspg_layer - 1) * pipe.sect.thickness / (2.0 * nb_layer) - pipe.sect.thickness / 2.0
    return float(r)


def pipe_jacobian(
    pipe: PipeElem,
    nb_sect: int,
    nb_layer: int,
    phi: float,
    radius_layer: float,
) -> float:
    """Fortran `pipeGetJacobian` (straight vs elbow)."""
    th = pipe.sect.thickness
    factor = (2.0 * math.pi) / (4.0 * nb_layer * nb_sect)

    if pipe.beam.beamType == BEAM_TYPE_STRAIGHT:
        return (pipe.beam.elemLength / 2.0) * th * factor * radius_layer

    if pipe.beam.beamType == BEAM_TYPE_ELBOW:
        return (
            (pipe.beam.thetaElbow * (pipe.beam.radiusElbow + radius_layer * math.sin(phi)) / 2.0)
            * th
            * factor
            * radius_layer
        )

    raise ValueError("Unsupported beamType in PipeElem")


def _zeta_coord(kspg_layer: int, nb_layer: int, thickness: float) -> float:
    """Fortran zeta definition used in B-matrix routines."""
    return (kspg_layer - 1) * thickness / (2.0 * nb_layer) - thickness / 2.0


# --------------------------------------------------------------------------------------
# Base change (Fortran `pipeBaseForMatr`)
# --------------------------------------------------------------------------------------


def pipe_base_for_matrix(pipe: PipeElem, K_local: np.ndarray) -> np.ndarray:
    """Apply Fortran-like base change for beam DOFs only: K = P^T K P.

    - For straight elements, `pipe.pgl_cell` must be a 3x3 array.
    - For elbows, `pipe.pgl_nodes` must be a list/tuple of 3x3 arrays of length nb_node.

    If rotation matrices are missing, this returns K_local unchanged.
    """
    nd = pipe.total_dofs()
    if K_local.shape != (nd, nd):
        raise ValueError(f"K_local must have shape {(nd, nd)}, got {K_local.shape}")

    bs = int(block_size(pipe.nb_fourier))

    # If no base information is available, do nothing.
    if pipe.beam.beamType == BEAM_TYPE_STRAIGHT:
        if pipe.pgl_cell is None:
            return K_local
        pgl_cell = np.asarray(pipe.pgl_cell, dtype=np.float64)
        if pgl_cell.shape != (3, 3):
            raise ValueError("pgl_cell must be shape (3,3)")

        P = np.eye(nd, dtype=np.float64)
        for i_node in range(pipe.nb_node):
            base = i_node * bs
            P[base : base + 3, base : base + 3] = pgl_cell
            P[base + 3 : base + 6, base + 3 : base + 6] = pgl_cell

    elif pipe.beam.beamType == BEAM_TYPE_ELBOW:
        if pipe.pgl_nodes is None:
            return K_local
        if len(pipe.pgl_nodes) < pipe.nb_node:
            raise ValueError("pgl_nodes must provide one 3x3 matrix per node")

        P = np.eye(nd, dtype=np.float64)
        for i_node in range(pipe.nb_node):
            pgl = np.asarray(pipe.pgl_nodes[i_node], dtype=np.float64)
            if pgl.shape != (3, 3):
                raise ValueError("each pgl_nodes[i] must be shape (3,3)")
            base = i_node * bs
            P[base : base + 3, base : base + 3] = pgl
            P[base + 3 : base + 6, base + 3 : base + 6] = pgl

    else:
        raise ValueError("Unsupported beamType in PipeElem")

    # K_global = P^T * K_local * P
    return P.T @ K_local @ P


def pipe_base_matrix(pipe: PipeElem) -> np.ndarray:
    """Return the element base-change matrix P (global -> local for beam DOFs).

    This is the same P used in :func:`pipe_base_for_matrix`:
        K_global = P^T K_local P

    Therefore, for a global displacement vector ``u_g`` (beam DOFs expressed in
    the global frame), the corresponding local DOFs are:

        u_loc = P @ u_g

    If rotation matrices are missing, P is identity.
    """
    nd = int(pipe.total_dofs())
    bs = int(block_size(pipe.nb_fourier))

    if pipe.beam.beamType == BEAM_TYPE_STRAIGHT:
        if pipe.pgl_cell is None:
            return np.eye(nd, dtype=np.float64)
        pgl_cell = np.asarray(pipe.pgl_cell, dtype=np.float64)
        if pgl_cell.shape != (3, 3):
            raise ValueError("pgl_cell must be shape (3,3)")

        P = np.eye(nd, dtype=np.float64)
        for i_node in range(pipe.nb_node):
            base = i_node * bs
            P[base : base + 3, base : base + 3] = pgl_cell
            P[base + 3 : base + 6, base + 3 : base + 6] = pgl_cell
        return P

    if pipe.beam.beamType == BEAM_TYPE_ELBOW:
        if pipe.pgl_nodes is None:
            return np.eye(nd, dtype=np.float64)
        if len(pipe.pgl_nodes) < pipe.nb_node:
            raise ValueError("pgl_nodes must provide one 3x3 matrix per node")

        P = np.eye(nd, dtype=np.float64)
        for i_node in range(pipe.nb_node):
            pgl = np.asarray(pipe.pgl_nodes[i_node], dtype=np.float64)
            if pgl.shape != (3, 3):
                raise ValueError("each pgl_nodes[i] must be shape (3,3)")
            base = i_node * bs
            P[base : base + 3, base : base + 3] = pgl
            P[base + 3 : base + 6, base + 3 : base + 6] = pgl
        return P

    raise ValueError("Unsupported beamType in PipeElem")


# --------------------------------------------------------------------------------------
# Stiffness assembly
# --------------------------------------------------------------------------------------


def pipe_element_stiffness(
    pipe: PipeElem,
    *,
    E: float,
    nu: float,
    nb_layer: int,
    nb_sect: int,
    npg: int,
    xpg: Sequence[float],
    weight_pg: Sequence[float],
    ff: Sequence[float],
    df1: Sequence[float],
    df2: Sequence[float],
    apply_base_change: bool = True,
) -> np.ndarray:
    """Compute the element stiffness matrix.

    Parameters
    ----------
    pipe : PipeElem
        Geometry + element type + optional base data.
    E, nu : float
        Young modulus and Poisson ratio.
    nb_layer, nb_sect : int
        Integration parameters (same meaning as Fortran `PNBSP_I`).
    npg : int
        Number of Gauss points on the support.
    xpg, weight_pg : Sequence[float]
        Gauss abscissae and weights on [-1, 1].
    ff, df1, df2 : Sequence[float]
        Shape functions and first/second derivatives on the support.
        Flattened with Fortran layout: arr[nb_node*(kpg-1) + (i_node-1)].

    Returns
    -------
    np.ndarray
        K matrix of shape (nb_dof, nb_dof). If apply_base_change=True, this is
        in global base (beam DOFs rotated), otherwise in local element base.
    """

    if nb_layer < 1 or nb_sect < 1:
        raise ValueError("nb_layer and nb_sect must be >= 1")

    nb_node = pipe.nb_node
    nb_fourier = pipe.nb_fourier
    nd = pipe.total_dofs()

    # Validate sizes
    xpg = np.asarray(xpg, dtype=np.float64)
    weight_pg = np.asarray(weight_pg, dtype=np.float64)
    if xpg.size != npg or weight_pg.size != npg:
        raise ValueError("xpg/weight_pg length must equal npg")

    ff = np.asarray(ff, dtype=np.float64)
    df1 = np.asarray(df1, dtype=np.float64)
    df2 = np.asarray(df2, dtype=np.float64)
    expected = nb_node * npg
    if ff.size != expected or df1.size != expected or df2.size != expected:
        raise ValueError(f"ff/df1/df2 must each have length nb_node*npg = {expected}")

    # Integration weights for sub-points
    weight_layer = simpson_weights(nb_layer)  # length 2*nb_layer+1
    weight_sect = simpson_weights(nb_sect)    # length 2*nb_sect+1

    # Material matrix
    C = pipe_elastic_matrix(E, nu)

    # Pre-allocate
    K = np.zeros((nd, nd), dtype=np.float64)

    bs = int(block_size(nb_fourier))

    # Loops: support Gauss points, thickness sub-points, section sub-points
    for kpg0 in range(npg):
        kpg = kpg0 + 1  # 1-based for imported routines
        wpg = float(weight_pg[kpg0])

        for kspg_layer0 in range(2 * nb_layer + 1):
            kspg_layer = kspg_layer0 + 1  # 1-based
            r_layer = pipe_radius_layer(pipe, kspg_layer, nb_layer)
            zeta = _zeta_coord(kspg_layer, nb_layer, pipe.sect.thickness)
            w_layer = float(weight_layer[kspg_layer0])

            for kspg_sect0 in range(2 * nb_sect + 1):
                kspg_sect = kspg_sect0 + 1
                phi = (kspg_sect - 1) * 2.0 * math.pi / (2.0 * nb_sect)
                w_sect = float(weight_sect[kspg_sect0])

                # Build full B = B_beam + B_shell
                b = np.zeros((PIPE_TENS_SIZE, nd), dtype=np.float64)

                # Beam part (fills beam DOFs columns)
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

                    # Shell/Fourier part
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
                        tk=np.asarray(pipe.beam.tk, dtype=np.float64),
                        radius_pipe_moy=float(pipe.sect.radius_moy),
                        ff=ff,
                        df1=df1,
                        df2=df2,
                    )

                else:
                    raise ValueError("Unsupported beamType in PipeElem")

                # Jacobian (includes L/2 or theta*(...)/2 etc.)
                jac = pipe_jacobian(pipe, nb_sect, nb_layer, phi, r_layer)

                # Quadrature weight
                w = wpg * w_layer * w_sect * jac

                # K += w * (B^T C B)
                CB = C @ b
                K += w * (b.T @ CB)

    if apply_base_change:
        K = pipe_base_for_matrix(pipe, K)

    return K


def pipe_element_response_j2_plane_stress(
    pipe: PipeElem,
    *,
    u_elem_global: np.ndarray,
    u_elem0_global: np.ndarray,
    ip_states0: Sequence[J2State],
    mat: J2LinHardMat,
    nb_layer: int,
    nb_sect: int,
    npg: int,
    xpg: Sequence[float],
    weight_pg: Sequence[float],
    ff: Sequence[float],
    df1: Sequence[float],
    df2: Sequence[float],
    apply_base_change: bool = True,
    tol_sigzz: float = 1e-8,
    max_iter_sigzz: int = 25,
) -> tuple[np.ndarray, np.ndarray, list[J2State]]:
    """Element internal force + consistent tangent for J2 plane-stress plasticity.

    This routine mirrors :func:`pipe_element_stiffness` integration loops, but:
      - computes strain increments from ``du = u - u0``
      - updates each integration point stress using J2 (von Mises) + linear hardening
      - integrates internal force  f_int = ∫ B^T σ dV
      - integrates tangent stiffness K_tan = ∫ B^T C_tan B dV

    Notes
    -----
    - Stress/state are stored **in the element/local base** (same as your PPT).
    - If ``apply_base_change=True`` (default), the returned f_int and K_tan are
      rotated to the global base (beam DOFs only), consistent with global assembly.
    """

    if nb_layer < 1 or nb_sect < 1:
        raise ValueError("nb_layer and nb_sect must be >= 1")

    nb_node = int(pipe.nb_node)
    nb_fourier = int(pipe.nb_fourier)
    nd = int(pipe.total_dofs())

    # Validate sizes
    xpg = np.asarray(xpg, dtype=np.float64)
    weight_pg = np.asarray(weight_pg, dtype=np.float64)
    if xpg.size != npg or weight_pg.size != npg:
        raise ValueError("xpg/weight_pg length must equal npg")

    ff = np.asarray(ff, dtype=np.float64)
    df1 = np.asarray(df1, dtype=np.float64)
    df2 = np.asarray(df2, dtype=np.float64)
    expected = nb_node * npg
    if ff.size != expected or df1.size != expected or df2.size != expected:
        raise ValueError(f"ff/df1/df2 must each have length nb_node*npg = {expected}")

    # Integration weights for sub-points
    weight_layer = simpson_weights(nb_layer)  # length 2*nb_layer+1
    weight_sect = simpson_weights(nb_sect)    # length 2*nb_sect+1

    # Base change: global -> local (beam dofs)
    if apply_base_change:
        P = pipe_base_matrix(pipe)
        u_loc = P @ np.asarray(u_elem_global, dtype=np.float64).reshape(nd)
        u0_loc = P @ np.asarray(u_elem0_global, dtype=np.float64).reshape(nd)
    else:
        P = np.eye(nd, dtype=np.float64)
        u_loc = np.asarray(u_elem_global, dtype=np.float64).reshape(nd)
        u0_loc = np.asarray(u_elem0_global, dtype=np.float64).reshape(nd)

    du_loc = u_loc - u0_loc

    # Outputs (local base first)
    fint_loc = np.zeros(nd, dtype=np.float64)
    K_loc = np.zeros((nd, nd), dtype=np.float64)

    # Sanity: number of integration points
    nip = int(npg) * (2 * int(nb_layer) + 1) * (2 * int(nb_sect) + 1)
    if len(ip_states0) != nip:
        raise ValueError(
            f"ip_states0 length mismatch: expected nip={nip}, got {len(ip_states0)}"
        )

    # Loops: support Gauss points, thickness sub-points, section sub-points
    ip = 0
    bs = int(block_size(nb_fourier))

    ip_states_new: list[J2State] = [None] * nip  # type: ignore[assignment]

    for kpg0 in range(npg):
        kpg = kpg0 + 1  # 1-based for imported routines
        wpg = float(weight_pg[kpg0])

        for kspg_layer0 in range(2 * nb_layer + 1):
            kspg_layer = kspg_layer0 + 1  # 1-based
            r_layer = pipe_radius_layer(pipe, kspg_layer, nb_layer)
            zeta = _zeta_coord(kspg_layer, nb_layer, pipe.sect.thickness)
            w_layer = float(weight_layer[kspg_layer0])

            for kspg_sect0 in range(2 * nb_sect + 1):
                kspg_sect = kspg_sect0 + 1
                phi = (kspg_sect - 1) * 2.0 * math.pi / (2.0 * nb_sect)
                w_sect = float(weight_sect[kspg_sect0])

                # Build full B = B_beam + B_shell
                b = np.zeros((PIPE_TENS_SIZE, nd), dtype=np.float64)

                # Beam part (fills beam DOFs columns)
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

                    # Shell/Fourier part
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
                        tk=np.asarray(pipe.beam.tk, dtype=np.float64),
                        radius_pipe_moy=float(pipe.sect.radius_moy),
                        ff=ff,
                        df1=df1,
                        df2=df2,
                    )

                else:
                    raise ValueError("Unsupported beamType in PipeElem")

                # Jacobian (includes L/2 or theta*(...)/2 etc.)
                jac = pipe_jacobian(pipe, nb_sect, nb_layer, phi, r_layer)

                # Quadrature weight
                w = wpg * w_layer * w_sect * jac

                # Strain increment at this integration point
                deps4 = b @ du_loc

                # Material update (plane stress)
                sig4, st_new, C4, _is_plas = j2_update_plane_stress_4(
                    deps4,
                    ip_states0[ip],
                    mat,
                    tol_sigzz=tol_sigzz,
                    max_iter=max_iter_sigzz,
                )
                ip_states_new[ip] = st_new

                # Internal force + tangent
                fint_loc += w * (b.T @ sig4)
                K_loc += w * (b.T @ (C4 @ b))

                ip += 1

    # Rotate back to global base (beam DOFs) for assembly
    if apply_base_change:
        fint_g = P.T @ fint_loc
        K_g = P.T @ K_loc @ P
    else:
        fint_g = fint_loc
        K_g = K_loc

    return fint_g, K_g, ip_states_new




# ======================================================================================
# 3D Timoshenko beam stiffness for straight pipe segments (PIPE288-like)
#
# This is used by assemble_global.assemble_from_cdb_beam_elbow() when straight segments
# are solved as pure beams (6 DOF/node), without any Fourier DOFs.
#
# DOF order per node: [UX, UY, UZ, ROTX, ROTY, ROTZ]
# Element order:      [node1 block, node2 block]
# ======================================================================================


def _shear_correction_hollow_circle(nu: float, ri: float, ro: float) -> float:
    """Shear correction factor kappa for a hollow circular section.

    Cowper-type closed form; reduces to the common solid-circle expression when ri=0.

    Let a = ri/ro (0 <= a < 1):
        kappa = 6(1+nu)(1+a^2)^2 / [ (7+6nu)(1+a^2)^2 + (20+12nu)a^2 ]

    Checks:
      - a=0 (solid):      kappa = 6(1+nu)/(7+6nu)
      - a->1 (thin-wall): kappa -> 2(1+nu)/(4+3nu)
    """
    ro = float(ro)
    ri = float(ri)
    nu = float(nu)
    if ro <= 0.0:
        raise ValueError("ro must be > 0")
    if ri < 0.0:
        ri = 0.0
    a = ri / ro
    a2 = a * a
    num = 6.0 * (1.0 + nu) * (1.0 + a2) ** 2
    den = (7.0 + 6.0 * nu) * (1.0 + a2) ** 2 + (20.0 + 12.0 * nu) * a2
    if abs(den) < 1e-30:
        return 1.0
    return float(num / den)


def _pipe_section_props_hollow_circle(
    *, outside_diameter: float, thickness: float, nu: float, kappa: Optional[float] = None
) -> tuple[float, float, float, float, float]:
    """Return (A, Iy, Iz, J, kappa) for a hollow circular tube."""
    do = float(outside_diameter)
    t = float(thickness)
    if do <= 0.0:
        raise ValueError("outside_diameter must be > 0")
    if t <= 0.0:
        raise ValueError("thickness must be > 0")

    ro = 0.5 * do
    ri = ro - t
    if ri < 0.0:
        # very thick wall -> clamp to solid
        ri = 0.0

    A = math.pi * (ro * ro - ri * ri)
    Iy = (math.pi / 4.0) * (ro**4 - ri**4)
    Iz = Iy
    J = (math.pi / 2.0) * (ro**4 - ri**4)

    if kappa is None:
        kappa = _shear_correction_hollow_circle(float(nu), float(ri), float(ro))

    return float(A), float(Iy), float(Iz), float(J), float(kappa)


def _timoshenko_beam_stiffness_local(
    *,
    E: float,
    nu: float,
    A: float,
    Iy: float,
    Iz: float,
    J: float,
    L: float,
    kappa_y: float,
    kappa_z: float,
) -> np.ndarray:
    """Local 12x12 stiffness for a 2-node 3D Timoshenko beam.

    DOF order per node: [ux, uy, uz, rx, ry, rz]. Beam axis is local x.
    """
    E = float(E)
    nu = float(nu)
    L = float(L)
    if L <= 0.0:
        raise ValueError("L must be > 0")
    if E <= 0.0:
        raise ValueError("E must be > 0")
    if A <= 0.0 or Iy <= 0.0 or Iz <= 0.0 or J <= 0.0:
        raise ValueError("Section properties must be > 0")

    G = E / (2.0 * (1.0 + nu))

    k = np.zeros((12, 12), dtype=float)

    # axial
    k_ax = E * A / L
    k[0, 0] += k_ax
    k[0, 6] -= k_ax
    k[6, 0] -= k_ax
    k[6, 6] += k_ax

    # torsion (about x)
    k_tor = G * J / L
    k[3, 3] += k_tor
    k[3, 9] -= k_tor
    k[9, 3] -= k_tor
    k[9, 9] += k_tor

    def _add_bending_plane(*, I: float, phi: float, dof_w1: int, dof_t1: int, dof_w2: int, dof_t2: int) -> None:
        denom = 1.0 + phi
        k1 = 12.0 * E * I / (L**3 * denom)
        k2 = 6.0 * E * I / (L**2 * denom)
        k3 = (4.0 + phi) * E * I / (L * denom)
        k4 = (2.0 - phi) * E * I / (L * denom)
        idx = [dof_w1, dof_t1, dof_w2, dof_t2]
        km = np.array(
            [
                [k1,  k2, -k1,  k2],
                [k2,  k3, -k2,  k4],
                [-k1, -k2,  k1, -k2],
                [k2,  k4, -k2,  k3],
            ],
            dtype=float,
        )
        for a in range(4):
            for b in range(4):
                k[idx[a], idx[b]] += km[a, b]

    # bending in x-y plane: w=uy, theta=rz, uses Iz
    phi_y = 12.0 * E * Iz / (max(float(kappa_y), 1e-30) * G * A * L**2)
    _add_bending_plane(I=Iz, phi=phi_y, dof_w1=1, dof_t1=5, dof_w2=7, dof_t2=11)

    # bending in x-z plane: w=uz, theta=ry, uses Iy
    phi_z = 12.0 * E * Iy / (max(float(kappa_z), 1e-30) * G * A * L**2)
    _add_bending_plane(I=Iy, phi=phi_z, dof_w1=2, dof_t1=4, dof_w2=8, dof_t2=10)

    return 0.5 * (k + k.T)


def _beam_base_matrix_2node(pgl: np.ndarray) -> np.ndarray:
    """Build the 12x12 base-change matrix P for a 2-node beam.

    pgl is 3x3 and maps global vector components -> local components.
    """
    pgl = np.asarray(pgl, dtype=float)
    if pgl.shape != (3, 3):
        raise ValueError("pgl must be (3,3)")
    P = np.eye(12, dtype=float)
    # node 1
    P[0:3, 0:3] = pgl
    P[3:6, 3:6] = pgl
    # node 2
    P[6:9, 6:9] = pgl
    P[9:12, 9:12] = pgl
    return P


def timoshenko_pipe_beam_stiffness_global(
    *,
    E: float,
    nu: float,
    outside_diameter: float,
    thickness: float,
    L: float,
    pgl_cell: Optional[np.ndarray] = None,
    kappa: Optional[float] = None,
) -> np.ndarray:
    """PIPE288-like straight pipe stiffness (global base)."""
    A, Iy, Iz, J, kappa_eff = _pipe_section_props_hollow_circle(
        outside_diameter=float(outside_diameter),
        thickness=float(thickness),
        nu=float(nu),
        kappa=kappa,
    )
    k_loc = _timoshenko_beam_stiffness_local(
        E=float(E),
        nu=float(nu),
        A=A,
        Iy=Iy,
        Iz=Iz,
        J=J,
        L=float(L),
        kappa_y=kappa_eff,
        kappa_z=kappa_eff,
    )
    if pgl_cell is None:
        return k_loc
    P = _beam_base_matrix_2node(np.asarray(pgl_cell, dtype=float))
    return P.T @ k_loc @ P
# --------------------------------------------------------------------------------------
# Small demo (optional)
# --------------------------------------------------------------------------------------

if __name__ == "__main__":
    # Example: straight SEG3 pipe with nb_fourier=3
    nb_node = 3
    nb_fourier = 3

    # Support integration
    npg = 3
    xpg, wpg, ff, df1, df2 = make_support_integration(nb_node, npg)

    # Geometry
    sect = PipeSection(radius_ext=0.5, thickness=0.02)

    # Beam element prop (straight)
    beam = BeamElemProp(
        sectType=BEAM_SECT_PIPE,
        beamType=BEAM_TYPE_STRAIGHT,
        nbNode=nb_node,
        elemLength=2.0,
    )

    pipe = PipeElem(
        nb_node=nb_node,
        nb_fourier=nb_fourier,
        beam=beam,
        sect=sect,
        l_modi_metric=False,
        # Optional: set pgl_cell / pgl_nodes if you want global base
        pgl_cell=np.eye(3),
    )

    K = pipe_element_stiffness(
        pipe,
        E=210e9,
        nu=0.3,
        nb_layer=2,
        nb_sect=4,
        npg=npg,
        xpg=xpg,
        weight_pg=wpg,
        ff=ff,
        df1=df1,
        df2=df2,
        apply_base_change=True,
    )

    print("K shape:", K.shape, "  symmetry check:", float(np.linalg.norm(K - K.T)))
