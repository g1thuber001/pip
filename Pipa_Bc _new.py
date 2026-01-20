"""Pipa_Bc _new.py

Python rewrite of the *Fourier/shell* part of the B-matrix for Code_Aster pipe elements,
ported from the Fortran90 `pipeElem_module` you provided.

Ported subroutines
------------------
- `shellBMatrStraight`  -> `shell_b_matrix_straight_add` / `shell_b_matrix_straight`
- `shellBMatrCurved`    -> `shell_b_matrix_curved_add`   / `shell_b_matrix_curved`

Notes
-----
1) These functions ONLY fill the shell/Fourier columns of B.
   They do NOT compute the beam-part B (computed in Fortran via `beamBMatr...`).

2) DOF ordering is assumed to match the Fortran implementation:

   block_size = 9 + 6*(nb_fourier-1)

   Within each node block (1-based columns shown):
     1..6                         : beam dofs
     7..(6+3*(nb_fourier-1))       : Fourier-cos (3 dof per mode m=2..nb_fourier)
     (7+3*(nb_fourier-1))..(6+6*(nb_fourier-1)) : Fourier-sin (3 dof per mode m=2..nb_fourier)
     (6+6*(nb_fourier-1)+1)..(6+6*(nb_fourier-1)+3) : special terms (axisym + m=1)

3) kpg is treated as 1-based (as in Fortran).

Dependencies
------------
Only NumPy is required.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

PIPE_TENS_SIZE: int = 4


def block_size(nb_fourier: int) -> int:
    """Per-node number of dofs for the pipe element."""
    if nb_fourier < 1:
        raise ValueError("nb_fourier must be >= 1")
    return 9 + 6 * (nb_fourier - 1)


def nb_dof_pipe(nb_node: int, nb_fourier: int) -> int:
    """Total number of dofs for the pipe element."""
    if nb_node < 1:
        raise ValueError("nb_node must be >= 1")
    return nb_node * block_size(nb_fourier)


def _val_at_pg(arr_1d, nb_node: int, kpg: int, i_node: int) -> float:
    """Fortran-like access: arr(nb_node*(kpg-1)+i_node). kpg/i_node are 1-based."""
    if kpg < 1:
        raise ValueError("kpg must be 1-based (>=1)")
    if i_node < 1 or i_node > nb_node:
        raise ValueError("i_node out of range")
    idx0 = nb_node * (kpg - 1) + (i_node - 1)
    return float(arr_1d[idx0])


def _ensure_b(b: np.ndarray, nb_node: int, nb_fourier: int) -> None:
    expected = (PIPE_TENS_SIZE, nb_dof_pipe(nb_node, nb_fourier))
    if b.shape != expected:
        raise ValueError(f"b must have shape {expected}, got {b.shape}")


def shell_b_matrix_straight_add(
    b: np.ndarray,
    *,
    nb_node: int,
    nb_fourier: int,
    kpg: int,
    phi: float,
    zeta: float,
    radius_layer: float,
    elem_length: float,
    radius_pipe_moy: float,
    ff,
    df1,
    df2,
) -> None:
    """Fill the Fourier/shell part of B for a straight pipe (in-place).

    Parameters mirror the Fortran `shellBMatrStraight`.

    b
        Existing B matrix of shape (4, nb_dof). Only shell columns are written.
    ff, df1, df2
        1D arrays storing shape functions and derivatives, with Fortran indexing:
        value at (kpg, i_node) is arr[nb_node*(kpg-1) + (i_node-1)].
    """
    _ensure_b(b, nb_node, nb_fourier)
    if elem_length == 0.0:
        raise ValueError("elem_length must be non-zero")
    if radius_layer == 0.0:
        raise ValueError("radius_layer must be non-zero")
    if radius_pipe_moy == 0.0:
        raise ValueError("radius_pipe_moy must be non-zero")

    cosfi = math.cos(phi)
    sinfi = math.sin(phi)

    bs = block_size(nb_fourier)
    dscale1 = 2.0 / elem_length
    dscale2 = dscale1 * dscale1

    # Loop on nodes (1-based like Fortran)
    for i_node in range(1, nb_node + 1):
        hk = _val_at_pg(ff, nb_node, kpg, i_node)
        dhk = _val_at_pg(df1, nb_node, kpg, i_node) * dscale1
        d2hk = _val_at_pg(df2, nb_node, kpg, i_node) * dscale2

        i_bloc = bs * (i_node - 1)  # 0-based start of node block

        # Fourier cosine part: modes m = 2..nb_fourier
        for m in range(2, nb_fourier + 1):
            i_colon = i_bloc + 6 + 3 * (m - 2)
            cosmfi = math.cos(m * phi)
            sinmfi = math.sin(m * phi)

            c1 = i_colon + 0
            c2 = i_colon + 1
            c3 = i_colon + 2

            b[0, c1] = dhk * cosmfi
            b[0, c2] = 0.0
            b[0, c3] = -zeta * d2hk * cosmfi

            b[1, c1] = 0.0
            b[1, c2] = (m / radius_layer) * hk * cosmfi * (1.0 + zeta / radius_pipe_moy)
            b[1, c3] = (1.0 / radius_layer) * hk * cosmfi * (
                1.0 + zeta * (m * m) / radius_pipe_moy
            )

            b[2, c1] = -(m / radius_layer) * hk * sinmfi
            b[2, c2] = dhk * sinmfi * (1.0 + zeta / radius_pipe_moy)
            b[2, c3] = zeta * m * dhk * sinmfi * (
                1.0 / radius_pipe_moy + 1.0 / radius_layer
            )

            b[3, c1] = 0.0
            b[3, c2] = 0.0
            b[3, c3] = 0.0

        # Fourier sine part: modes m = 2..nb_fourier
        for m in range(2, nb_fourier + 1):
            i_colon = i_bloc + 6 + 3 * (nb_fourier - 1) + 3 * (m - 2)
            cosmfi = math.cos(m * phi)
            sinmfi = math.sin(m * phi)

            c1 = i_colon + 0
            c2 = i_colon + 1
            c3 = i_colon + 2

            b[0, c1] = dhk * sinmfi
            b[0, c2] = 0.0
            b[0, c3] = -zeta * d2hk * sinmfi

            b[1, c1] = 0.0
            b[1, c2] = -(m / radius_layer) * hk * sinmfi * (1.0 + zeta / radius_pipe_moy)
            b[1, c3] = (1.0 / radius_layer) * hk * sinmfi * (
                1.0 + zeta * (m * m) / radius_pipe_moy
            )

            b[2, c1] = (m / radius_layer) * hk * cosmfi
            b[2, c2] = dhk * cosmfi * (1.0 + zeta / radius_pipe_moy)
            b[2, c3] = -zeta * m * dhk * cosmfi * (
                1.0 / radius_pipe_moy + 1.0 / radius_layer
            )

            b[3, c1] = 0.0
            b[3, c2] = 0.0
            b[3, c3] = 0.0

        # Special last 3 DOFs in the node block
        i_colon = i_bloc + 6 * (nb_fourier - 1) + 6
        c1 = i_colon + 0
        c2 = i_colon + 1
        c3 = i_colon + 2

        b[0, c1] = -zeta * d2hk
        b[1, c1] = hk / radius_layer
        b[2, c1] = 0.0
        b[3, c1] = 0.0

        b[0, c2] = -zeta * d2hk * cosfi
        b[1, c2] = (2.0 / radius_layer) * hk * cosfi * (1.0 + zeta / radius_pipe_moy)
        b[2, c2] = dhk * sinfi * (
            1.0 + 2.0 * zeta / radius_pipe_moy + zeta / radius_layer
        )
        b[3, c2] = 0.0

        b[0, c3] = -zeta * d2hk * sinfi
        b[1, c3] = (2.0 / radius_layer) * hk * sinfi * (1.0 + zeta / radius_pipe_moy)
        b[2, c3] = -dhk * cosfi * (
            1.0 + 2.0 * zeta / radius_pipe_moy + zeta / radius_layer
        )
        b[3, c3] = 0.0


def shell_b_matrix_straight(
    *,
    nb_node: int,
    nb_fourier: int,
    kpg: int,
    phi: float,
    zeta: float,
    radius_layer: float,
    elem_length: float,
    radius_pipe_moy: float,
    ff,
    df1,
    df2,
    dtype=np.float64,
) -> np.ndarray:
    """Return a new B matrix (shell/Fourier columns filled) for a straight pipe."""
    b = np.zeros((PIPE_TENS_SIZE, nb_dof_pipe(nb_node, nb_fourier)), dtype=dtype)
    shell_b_matrix_straight_add(
        b,
        nb_node=nb_node,
        nb_fourier=nb_fourier,
        kpg=kpg,
        phi=phi,
        zeta=zeta,
        radius_layer=radius_layer,
        elem_length=elem_length,
        radius_pipe_moy=radius_pipe_moy,
        ff=ff,
        df1=df1,
        df2=df2,
    )
    return b


def shell_b_matrix_curved_add(
    b: np.ndarray,
    *,
    nb_node: int,
    nb_fourier: int,
    kpg: int,
    npg: int,
    xpg,
    phi: float,
    zeta: float,
    radius_layer: float,
    theta_elbow: float,
    radius_elbow: float,
    omega_elbow: float,
    tk,
    radius_pipe_moy: float,
    ff,
    df1,
    df2,
) -> None:
    """Fill the Fourier/shell part of B for a curved pipe (elbow), in-place.

    Parameters mirror the Fortran `shellBMatrCurved`.

    Notes
    -----
    - `xpg` is the array of Gauss point coordinates along the support (length npg).
    - `tk` is the per-node angle offset array (length nb_node).
    """
    _ensure_b(b, nb_node, nb_fourier)
    if theta_elbow == 0.0:
        raise ValueError("theta_elbow must be non-zero")
    if radius_layer == 0.0:
        raise ValueError("radius_layer must be non-zero")
    if radius_pipe_moy == 0.0:
        raise ValueError("radius_pipe_moy must be non-zero")

    # Local trigonometric terms
    coste = math.cos(phi - omega_elbow)
    sinte = math.sin(phi - omega_elbow)
    cosfi = math.cos(phi)
    sinfi = math.sin(phi)

    denr = radius_elbow + radius_layer * sinfi
    dena = radius_elbow + radius_pipe_moy * sinfi
    dent = (1.0 / denr) + (radius_pipe_moy / (radius_layer * dena))

    bs = block_size(nb_fourier)
    dscale1 = 2.0 / theta_elbow
    dscale2 = dscale1 * dscale1

    # Loop on nodes (1-based like Fortran)
    for i_node in range(1, nb_node + 1):
        hk = _val_at_pg(ff, nb_node, kpg, i_node)
        dhk = _val_at_pg(df1, nb_node, kpg, i_node) * dscale1
        d2hk = _val_at_pg(df2, nb_node, kpg, i_node) * dscale2

        # ck/sk are computed in Fortran but not used later; we keep the computation optional.
        # Included here for traceability.
        _ = math.cos((1.0 + float(xpg[kpg - 1])) * theta_elbow / 2.0 - float(tk[i_node - 1]))
        _ = math.sin((1.0 + float(xpg[kpg - 1])) * theta_elbow / 2.0 - float(tk[i_node - 1]))

        i_bloc = bs * (i_node - 1)

        # Fourier cosine part (m = 2..nb_fourier)
        for m in range(2, nb_fourier + 1):
            i_colon = i_bloc + 6 + 3 * (m - 2)
            cosmte = math.cos(m * (phi - omega_elbow))
            sinmte = math.sin(m * (phi - omega_elbow))

            c1 = i_colon + 0
            c2 = i_colon + 1
            c3 = i_colon + 2

            b[0, c1] = dhk * cosmte / denr * (1.0 + zeta * sinfi / dena)
            b[0, c2] = hk * sinmte * cosfi * (1.0 + zeta / radius_pipe_moy) / denr
            b[0, c3] = (
                -zeta * d2hk * cosmte / (denr * dena)
                + hk * cosmte * sinfi / denr
                + zeta * m * hk * sinmte * cosfi / (radius_pipe_moy * denr)
            )

            b[1, c1] = 0.0
            b[1, c2] = (m / radius_layer) * hk * cosmte * (1.0 + zeta / radius_pipe_moy)
            b[1, c3] = (1.0 / radius_layer) * hk * cosmte * (
                1.0 + zeta * (m * m) / radius_pipe_moy
            )

            b[2, c1] = (
                -(m / radius_layer) * hk * sinmte
                - hk * cosmte * cosfi / denr
                - zeta * hk * cosfi * sinfi * cosmte / dena * dent
                + zeta * hk * (cosmte * cosfi - m * sinmte * sinfi) / (radius_layer * dena)
            )
            b[2, c2] = dhk * sinmte * (1.0 + zeta / radius_pipe_moy) / denr
            b[2, c3] = (
                zeta
                * m
                * dhk
                * sinmte
                * (1.0 / (radius_pipe_moy * denr) + 1.0 / (radius_layer * dena))
                + zeta * dhk * cosfi * cosmte / dena * dent
            )

            b[3, c1] = 0.0
            b[3, c2] = 0.0
            b[3, c3] = 0.0

        # Fourier sine part (m = 2..nb_fourier)
        for m in range(2, nb_fourier + 1):
            i_colon = i_bloc + 6 + 3 * (nb_fourier - 1) + 3 * (m - 2)
            cosmte = math.cos(m * (phi - omega_elbow))
            sinmte = math.sin(m * (phi - omega_elbow))

            c1 = i_colon + 0
            c2 = i_colon + 1
            c3 = i_colon + 2

            b[0, c1] = dhk * sinmte / denr * (1.0 + zeta * sinfi / dena)
            b[0, c2] = hk * cosmte * cosfi * (1.0 + zeta / radius_pipe_moy) / denr
            b[0, c3] = (
                -zeta * d2hk * sinmte / (denr * dena)
                + hk * sinmte * sinfi / denr
                - zeta * m * hk * cosmte * cosfi / (radius_pipe_moy * denr)
            )

            b[1, c1] = 0.0
            b[1, c2] = -(m / radius_layer) * hk * sinmte * (1.0 + zeta / radius_pipe_moy)
            b[1, c3] = (1.0 / radius_layer) * hk * sinmte * (
                1.0 + zeta * (m * m) / radius_pipe_moy
            )

            b[2, c1] = (
                (m / radius_layer) * hk * cosmte
                - hk * sinmte * cosfi / denr
                - zeta * hk * cosfi * sinfi * sinmte / dena * dent
                + zeta * hk * (sinmte * cosfi + m * cosmte * sinfi) / (radius_layer * dena)
            )
            b[2, c2] = dhk * cosmte * (1.0 + zeta / radius_pipe_moy) / denr
            b[2, c3] = (
                -zeta
                * m
                * dhk
                * cosmte
                * (1.0 / (radius_pipe_moy * denr) + 1.0 / (radius_layer * dena))
                + zeta * dhk * cosfi * sinmte / dena * dent
            )

            b[3, c1] = 0.0
            b[3, c2] = 0.0
            b[3, c3] = 0.0

        # Special last 3 DOFs in the node block
        i_colon = i_bloc + 6 * (nb_fourier - 1) + 6
        c1 = i_colon + 0
        c2 = i_colon + 1
        c3 = i_colon + 2

        b[0, c1] = hk * sinfi / denr - zeta * d2hk / (dena * denr)
        b[1, c1] = hk / radius_layer
        b[2, c1] = zeta * dhk * cosfi / dena * dent
        b[3, c1] = 0.0

        b[0, c2] = (
            -zeta * d2hk * coste / (denr * dena)
            + 2.0 * hk * cosfi * sinte / denr * zeta / radius_pipe_moy
            + hk * (coste * sinfi + cosfi * sinte) / denr
        )
        b[1, c2] = (2.0 / radius_layer) * hk * coste * (1.0 + zeta / radius_pipe_moy)
        b[2, c2] = (
            dhk
            * sinte
            * ((1.0 + 2.0 * zeta / radius_pipe_moy) / denr + zeta / (radius_layer * dena))
            + zeta * dhk * coste * cosfi / dena * dent
        )
        b[3, c2] = 0.0

        b[0, c3] = (
            -zeta * d2hk * sinte / (dena * denr)
            + hk * (sinfi * sinte - cosfi * coste) / denr
            - 2.0 * zeta * hk * cosfi * coste / (radius_pipe_moy * denr)
        )
        b[1, c3] = (2.0 / radius_layer) * hk * sinte * (1.0 + zeta / radius_pipe_moy)
        b[2, c3] = (
            -dhk
            * coste
            * ((1.0 + 2.0 * zeta / radius_pipe_moy) / denr + zeta / (radius_layer * dena))
            + zeta * dhk * sinte * cosfi / dena * dent
        )
        b[3, c3] = 0.0


def shell_b_matrix_curved(
    *,
    nb_node: int,
    nb_fourier: int,
    kpg: int,
    npg: int,
    xpg,
    phi: float,
    zeta: float,
    radius_layer: float,
    theta_elbow: float,
    radius_elbow: float,
    omega_elbow: float,
    tk,
    radius_pipe_moy: float,
    ff,
    df1,
    df2,
    dtype=np.float64,
) -> np.ndarray:
    """Return a new B matrix (shell/Fourier columns filled) for a curved (elbow) pipe."""
    b = np.zeros((PIPE_TENS_SIZE, nb_dof_pipe(nb_node, nb_fourier)), dtype=dtype)
    shell_b_matrix_curved_add(
        b,
        nb_node=nb_node,
        nb_fourier=nb_fourier,
        kpg=kpg,
        npg=npg,
        xpg=xpg,
        phi=phi,
        zeta=zeta,
        radius_layer=radius_layer,
        theta_elbow=theta_elbow,
        radius_elbow=radius_elbow,
        omega_elbow=omega_elbow,
        tk=tk,
        radius_pipe_moy=radius_pipe_moy,
        ff=ff,
        df1=df1,
        df2=df2,
    )
    return b


if __name__ == "__main__":
    # Minimal sanity check (shapes only)
    nn = 3
    nf = 3
    nd = nb_dof_pipe(nn, nf)
    b0 = np.zeros((PIPE_TENS_SIZE, nd))

    npg = 3
    kpg = 1
    ff = np.ones(nn * npg)
    df1 = np.ones(nn * npg)
    df2 = np.ones(nn * npg)

    shell_b_matrix_straight_add(
        b0,
        nb_node=nn,
        nb_fourier=nf,
        kpg=kpg,
        phi=0.1,
        zeta=0.0,
        radius_layer=1.0,
        elem_length=2.0,
        radius_pipe_moy=1.0,
        ff=ff,
        df1=df1,
        df2=df2,
    )

    b1 = np.zeros((PIPE_TENS_SIZE, nd))
    shell_b_matrix_curved_add(
        b1,
        nb_node=nn,
        nb_fourier=nf,
        kpg=kpg,
        npg=npg,
        xpg=np.array([-0.7745966692, 0.0, 0.7745966692]),
        phi=0.1,
        zeta=0.0,
        radius_layer=1.0,
        theta_elbow=1.57,
        radius_elbow=10.0,
        omega_elbow=0.0,
        tk=np.zeros(nn),
        radius_pipe_moy=1.0,
        ff=ff,
        df1=df1,
        df2=df2,
    )

    print("OK", b0.shape, b1.shape)
