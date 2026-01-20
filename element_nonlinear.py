"""element_nonlinear.py

在现有线弹性管单元基础上，提供“材料非线性 (J2 + 线性强化) + 平面应力”的
单元内力/切线刚度积分。

核心输出（给外层 Newton 用）
----------------------------
对每个单元（在其局部/材料坐标系下积分）：

  f_int_loc = \int B^T sigma dV
  K_tan_loc = \int B^T C_tan B dV

再用你现有的基变换矩阵 P 把它们转回到全局（beam DOF 旋转）：

  f_int_g = P^T f_int_loc
  K_tan_g = P^T K_tan_loc P

并且：应力/内变量始终存“单元局部基”即可（不需要旋回全局）。

依赖
----
- element_stiffness.py: B 矩阵生成、几何积分权重等
- j2_update.py: J2 + 线性强化 + (plane stress) 本构更新

注意
----
这里实现的是“小变形 + 材料非线性”。几何非线性（大转动/大位移）不在范围内。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple, List, Optional
import math

import numpy as np

from element_stiffness import (
    PipeElem,
    PIPE_TENS_SIZE,
    block_size,
    BEAM_TYPE_STRAIGHT,
    BEAM_TYPE_ELBOW,
    beam_b_matrix_full_derivative,
    shell_b_matrix_straight_add,
    shell_b_matrix_curved_add,
    simpson_weights,
    pipe_radius_layer,
    pipe_jacobian,
)

from j2_update import J2LinHardMat, J2State, j2_update_plane_stress_4


def _zeta_coord(kspg_layer: int, nb_layer: int, thickness: float) -> float:
    """与 element_stiffness.py 内部一致（保持完全同一套积分点坐标）"""
    return (kspg_layer - 1) * thickness / (2.0 * nb_layer) - thickness / 2.0


def pipe_base_matrix(pipe: PipeElem) -> np.ndarray:
    """构造与 element_stiffness.pipe_base_for_matrix 同定义的 P 矩阵。

    约定：u_loc = P @ u_g
          K_g   = P^T K_loc P
          f_g   = P^T f_loc

    若 pipe 没提供 pgl_cell / pgl_nodes，则返回单位阵。
    """

    nd = int(pipe.total_dofs())
    bs = int(block_size(pipe.nb_fourier))

    # default: identity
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

    raise ValueError(f"Unsupported beamType={pipe.beam.beamType}")


def pipe_element_tangent_internal_j2_plane_stress(
    pipe: PipeElem,
    *,
    du_elem_global: np.ndarray,
    states_n: Sequence[J2State],
    mat: J2LinHardMat,
    nb_layer: int,
    nb_sect: int,
    npg: int,
    xpg: Sequence[float],
    weight_pg: Sequence[float],
    ff: Sequence[float],
    df1: Sequence[float],
    df2: Sequence[float],
    P: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, List[J2State]]:
    """单元层面：给定本步试算增量 du_elem_global，积分得到 (Ke_tan, fe_int)。

    参数
    ----
    du_elem_global:
        元素 DOF 的 *全局基* 位移增量（长度 nd = nb_node*bs）。

    states_n:
        本步开始时刻（已收敛）的积分点状态列表（按固定顺序存）。

    返回
    ----
    Ke_g : (nd, nd)  元素一致切线刚度（已做 P^T K_loc P）
    fe_g : (nd,)     元素内力（已做 P^T f_loc）
    states_trial : list[J2State]
        在该 du 下更新得到的积分点状态（用于外层收敛后 commit）。
    """

    if nb_layer < 1 or nb_sect < 1 or npg < 1:
        raise ValueError("nb_layer, nb_sect, npg must be >= 1")

    nd = int(pipe.total_dofs())
    du_elem_global = np.asarray(du_elem_global, dtype=float).reshape(nd)

    # base transform
    if P is None:
        P = pipe_base_matrix(pipe)
    else:
        P = np.asarray(P, dtype=float)
        if P.shape != (nd, nd):
            raise ValueError(f"P must have shape {(nd, nd)}")

    du_loc = P @ du_elem_global

    # integration weights
    weight_layer = simpson_weights(nb_layer)
    weight_sect = simpson_weights(nb_sect)

    # validate sizes
    xpg = np.asarray(xpg, dtype=float)
    weight_pg = np.asarray(weight_pg, dtype=float)
    if xpg.size != npg or weight_pg.size != npg:
        raise ValueError("xpg/weight_pg length must equal npg")

    nb_node = int(pipe.nb_node)
    ff = np.asarray(ff, dtype=float)
    df1 = np.asarray(df1, dtype=float)
    df2 = np.asarray(df2, dtype=float)
    if ff.size != nb_node * npg or df1.size != nb_node * npg or df2.size != nb_node * npg:
        raise ValueError("ff/df1/df2 length must be nb_node*npg")

    nip_expected = int(npg * (2 * nb_layer + 1) * (2 * nb_sect + 1))
    if len(states_n) != nip_expected:
        raise ValueError(
            f"states_n length mismatch: expect {nip_expected} ips, got {len(states_n)}"
        )

    # outputs (local, then rotate)
    K_loc = np.zeros((nd, nd), dtype=float)
    f_loc = np.zeros(nd, dtype=float)
    states_trial: List[J2State] = []

    bs = int(block_size(pipe.nb_fourier))

    ip = 0
    for kpg0 in range(npg):
        kpg = kpg0 + 1
        wpg = float(weight_pg[kpg0])

        for kspg_layer0 in range(2 * nb_layer + 1):
            kspg_layer = kspg_layer0 + 1
            r_layer = pipe_radius_layer(pipe, kspg_layer, nb_layer)
            zeta = _zeta_coord(kspg_layer, nb_layer, pipe.sect.thickness)
            w_layer = float(weight_layer[kspg_layer0])

            for kspg_sect0 in range(2 * nb_sect + 1):
                kspg_sect = kspg_sect0 + 1
                phi = (kspg_sect - 1) * 2.0 * math.pi / (2.0 * nb_sect)
                w_sect = float(weight_sect[kspg_sect0])

                # Build B (4 x nd)
                b = np.zeros((PIPE_TENS_SIZE, nd), dtype=float)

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
                        nb_fourier=pipe.nb_fourier,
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
                        nb_fourier=pipe.nb_fourier,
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
                    raise ValueError("Unsupported beamType in PipeElem")

                # strain increment
                deps4 = b @ du_loc

                # material point update (plane stress)
                sig4, st_new, C4, _is_plas = j2_update_plane_stress_4(deps4, states_n[ip], mat)

                # Jacobian and weight
                jac = pipe_jacobian(pipe, nb_sect, nb_layer, phi, r_layer)
                w = wpg * w_layer * w_sect * jac

                # internal force and tangent
                f_loc += w * (b.T @ sig4)
                K_loc += w * (b.T @ (C4 @ b))

                states_trial.append(st_new)
                ip += 1

    # rotate back to global
    f_g = P.T @ f_loc
    K_g = P.T @ K_loc @ P

    return K_g, f_g, states_trial
