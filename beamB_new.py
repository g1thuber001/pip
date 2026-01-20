#beamB_new.py
from dataclasses import dataclass
from typing import Sequence, Optional
import numpy as np
import math

# ---- 常量：仅用于断言/选择分支（数值你可按自己工程统一）
BEAM_SECT_PIPE = 1
BEAM_TYPE_STRAIGHT = 1
BEAM_TYPE_ELBOW = 2


@dataclass(frozen=True)
class BeamElemProp:
    sectType: int              # 例如 BEAM_SECT_PIPE
    beamType: int              # BEAM_TYPE_STRAIGHT / BEAM_TYPE_ELBOW
    nbNode: int                # 节点数 (3或4等)
    elemLength: float          # 直梁长度 L（straight 用）
    radiusElbow: float = 0.0   # 弯头半径 R（curved 用）
    thetaElbow: float = 0.0    # 弯头总角 theta（curved 用）
    tk: Sequence[float] = ()   # 每节点 tk(i)（curved 用，长度>=nbNode）


def beam_b_matrix_full_derivative(
    beam: BeamElemProp,
    nb_dof: int,
    kpg: int,
    phi: float,
    radius_section: float,
    shift_dof: int,
    ff: Sequence[float],
    df1: Sequence[float],
    npg: Optional[int] = None,
    xpg: Optional[Sequence[float]] = None,
    # 允许“位移形函数 H”和“转角形函数 Hbar”不同：不传则默认同一套
    ff_rot: Optional[Sequence[float]] = None,
    df1_rot: Optional[Sequence[float]] = None,
    b0: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    基于你给的版本，弯梁(ELBOW)分支改为“完整导数”(文档 B_k^P 那种：会出现 ±2*H 项)。
    直梁分支保持不变（仍是 code_aster 的 straight 写法）。

    默认认为旋转的形函数 Hbar 与位移形函数 H 相同；如不同可通过 ff_rot/df1_rot 传入。
    """
    if beam.sectType != BEAM_SECT_PIPE:
        raise ValueError(f"ASSERT failed: beam.sectType != BEAM_SECT_PIPE (got {beam.sectType})")
    if kpg < 1:
        raise ValueError("kpg must be 1-based and >= 1 (to match Fortran).")

    nb_node = int(beam.nbNode)
    ff = np.asarray(ff, dtype=np.float64)
    df1 = np.asarray(df1, dtype=np.float64)

    if ff_rot is None:
        ff_rot = ff
    else:
        ff_rot = np.asarray(ff_rot, dtype=np.float64)

    if df1_rot is None:
        df1_rot = df1
    else:
        df1_rot = np.asarray(df1_rot, dtype=np.float64)

    if b0 is None:
        b = np.zeros((4, nb_dof), dtype=np.float64)
    else:
        b0 = np.asarray(b0, dtype=np.float64)
        if b0.shape != (4, nb_dof):
            raise ValueError(f"b0 must have shape (4, nb_dof)=({4},{nb_dof}), got {b0.shape}")
        b = b0.copy()

    cosfi = math.cos(phi)
    sinfi = math.sin(phi)

    # ----------------------------
    # 直梁：原样保留（你的版本照抄）
    # ----------------------------
    if beam.beamType == BEAM_TYPE_STRAIGHT:
        L = float(beam.elemLength)
        if L == 0.0:
            raise ValueError("elemLength must be non-zero for straight beam.")

        for iNode in range(1, nb_node + 1):
            idx = nb_node * (kpg - 1) + (iNode - 1)
            hk = float(ff[idx])
            dhk = float(df1[idx]) * (2.0 / L)

            iBloc = shift_dof * (iNode - 1)
            if iBloc + 6 > nb_dof:
                raise ValueError(f"ASSERT failed: iBloc+6 <= nb_dof (iBloc={iBloc}, nb_dof={nb_dof})")

            b[0, iBloc + 0] = dhk
            b[0, iBloc + 1] = 0.0
            b[0, iBloc + 2] = 0.0
            b[0, iBloc + 3] = 0.0
            b[0, iBloc + 4] = -radius_section * cosfi * dhk
            b[0, iBloc + 5] =  radius_section * sinfi * dhk

            b[1, iBloc + 0] = 0.0
            b[1, iBloc + 1] = 0.0
            b[1, iBloc + 2] = 0.0
            b[1, iBloc + 3] = 0.0
            b[1, iBloc + 4] = 0.0
            b[1, iBloc + 5] = 0.0

            b[2, iBloc + 0] = 0.0
            b[2, iBloc + 1] = -cosfi * dhk
            b[2, iBloc + 2] =  sinfi * dhk
            b[2, iBloc + 3] = -radius_section * dhk
            b[2, iBloc + 4] =  sinfi * hk
            b[2, iBloc + 5] =  cosfi * hk

            b[3, iBloc + 0] = 0.0
            b[3, iBloc + 1] = -sinfi * dhk
            b[3, iBloc + 2] = -cosfi * dhk
            b[3, iBloc + 3] = 0.0
            b[3, iBloc + 4] = -cosfi * hk
            b[3, iBloc + 5] =  sinfi * hk

        return b

    # ----------------------------
    # 弯梁：改为“完整导数”(出现 ±2*H 项)
    # ----------------------------
    if beam.beamType != BEAM_TYPE_ELBOW:
        raise ValueError(f"Unknown beamType: {beam.beamType}")

    if npg is None or xpg is None:
        raise ValueError("curved beam requires npg and xpg.")
    xpg = np.asarray(xpg, dtype=np.float64)
    if len(xpg) < npg:
        raise ValueError("len(xpg) must be >= npg.")
    if kpg > npg:
        raise ValueError("kpg must be <= npg for curved case.")

    R = float(beam.radiusElbow)
    theta = float(beam.thetaElbow)
    if theta == 0.0:
        raise ValueError("thetaElbow must be non-zero for curved beam.")
    tk = list(beam.tk)
    if len(tk) < nb_node:
        raise ValueError("beam.tk length must be >= nbNode for curved beam.")

    den = R + radius_section * sinfi
    if abs(den) < 1e-14:
        raise ZeroDivisionError("R + r*sin(phi) is too close to zero.")

    # 当前高斯点的“弯曲角” theta_g = (1+xpg)*theta/2
    theta_g = (1.0 + float(xpg[kpg - 1])) * theta / 2.0

    for iNode in range(1, nb_node + 1):
        idx = nb_node * (kpg - 1) + (iNode - 1)

        # 位移形函数 H, H'
        hk = float(ff[idx])
        dhk = float(df1[idx]) * (2.0 / theta)   # dH/d(theta_g)

        # 转角形函数 Hbar, Hbar'（默认同 H）
        hkb = float(ff_rot[idx])
        dhkb = float(df1_rot[idx]) * (2.0 / theta)

        # Ck = cos(theta_g - theta_k), Sk = sin(theta_g - theta_k)
        ang = theta_g - float(tk[iNode - 1])
        ck = math.cos(ang)
        sk = math.sin(ang)

        iBloc = shift_dof * (iNode - 1)
        if iBloc + 6 > nb_dof:
            raise ValueError(f"ASSERT failed: iBloc+6 <= nb_dof (iBloc={iBloc}, nb_dof={nb_dof})")

        r = radius_section

        # row 0 : ε_{θθ}（文档里那行：含 (H' C - 2H S), (-H' S - 2H C)）
        b[0, iBloc + 0] = (dhk * ck - 2.0 * hk * sk) / den
        b[0, iBloc + 1] = (-dhk * sk - 2.0 * hk * ck) / den
        b[0, iBloc + 2] = 0.0
        b[0, iBloc + 3] = (-r * cosfi * (dhkb * sk + 2.0 * hkb * ck)) / den
        b[0, iBloc + 4] = (-r * cosfi * (dhkb * ck - 2.0 * hkb * sk)) / den
        b[0, iBloc + 5] = ( r * sinfi * dhkb) / den

        # row 1 : ε_{φφ} = 0（保持 0）
        b[1, iBloc + 0] = 0.0
        b[1, iBloc + 1] = 0.0
        b[1, iBloc + 2] = 0.0
        b[1, iBloc + 3] = 0.0
        b[1, iBloc + 4] = 0.0
        b[1, iBloc + 5] = 0.0

        # row 2 : γ_{θφ}（文档那行：也会出现 ±2H 项 + (R sinφ + 2r) 项）
        b[2, iBloc + 0] = (-cosfi * (dhk * sk + 2.0 * hk * ck)) / den
        b[2, iBloc + 1] = (-cosfi * (dhk * ck - 2.0 * hk * sk)) / den
        b[2, iBloc + 2] = ( dhk * sinfi) / den
        b[2, iBloc + 3] = (hkb * sk * (R * sinfi + 2.0 * r) - r * dhkb * ck) / den
        b[2, iBloc + 4] = (hkb * ck * (R * sinfi + 2.0 * r) + r * dhkb * sk) / den
        b[2, iBloc + 5] = (R * hkb * cosfi) / den

        # row 3 : γ_{rθ}（文档那行：同样出现 ±2H 项）
        b[3, iBloc + 0] = (-sinfi * (dhk * sk + 2.0 * hk * ck)) / den
        b[3, iBloc + 1] = (-sinfi * (dhk * ck - 2.0 * hk * sk)) / den
        b[3, iBloc + 2] = (-dhk * cosfi) / den
        b[3, iBloc + 3] = (-R * hkb * sk * cosfi) / den
        b[3, iBloc + 4] = (-R * hkb * ck * cosfi) / den
        b[3, iBloc + 5] = ( R * hkb * sinfi) / den

    return b
