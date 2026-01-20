# j2_update.py
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import math

# ----------------------------
# 数据结构（按积分点存）
# ----------------------------

@dataclass
class J2LinHardMat:
    E: float
    nu: float
    sigy0: float  # 初始屈服
    H: float      # 线性强化模量 (sigma_y = sigy0 + H * eqp)

@dataclass
class J2State:
    # 建议始终存 6 分量应力（局部坐标系下）
    # plane stress 情况下 sigma_zz 最终应为 0（数值容差内）
    sigma6: np.ndarray  # shape (6,)
    eqp: float          # 等效塑性应变
    eps_zz: float = 0.0 # 可选：plane stress 时把厚度方向总应变也存一下，便于下一步做初值


# ----------------------------
# 3D: 弹性矩阵 + 一些小工具
# ----------------------------

def _elastic_stiffness_3d(E: float, nu: float) -> tuple[np.ndarray, float, float]:
    """
    3D 各向同性弹性矩阵（工程剪应变形式）:
    eps6=[exx, eyy, ezz, gxy, gyz, gzx]
    sig6=[sxx, syy, szz, txy, tyz, tzx]
    """
    if E <= 0.0:
        raise ValueError("E must be > 0")
    if not (-0.999 < nu < 0.499999):
        raise ValueError("nu out of range")

    G = E / (2.0 * (1.0 + nu))
    K = E / (3.0 * (1.0 - 2.0 * nu))
    lam = K - 2.0 * G / 3.0

    C = np.zeros((6, 6), dtype=float)
    # normal-normal
    for i in range(3):
        for j in range(3):
            C[i, j] = lam
        C[i, i] = lam + 2.0 * G
    # shear diag: tau = G * gamma
    for i in range(3, 6):
        C[i, i] = G
    return C, G, K

def _dev(sig6: np.ndarray) -> tuple[np.ndarray, float]:
    """返回 deviatoric stress s，以及 mean stress p"""
    p = (sig6[0] + sig6[1] + sig6[2]) / 3.0
    s = sig6.copy()
    s[0] -= p
    s[1] -= p
    s[2] -= p
    return s, p

def _von_mises_q(sig6: np.ndarray) -> float:
    """q = sqrt(3/2 * s:s)；注意 s:s 要对剪切项乘 2"""
    s, _ = _dev(sig6)
    s_sq = s[0]**2 + s[1]**2 + s[2]**2 + 2.0*(s[3]**2 + s[4]**2 + s[5]**2)
    return math.sqrt(1.5 * s_sq)

def _unit_dev_dir(s_dev6: np.ndarray) -> tuple[np.ndarray, float]:
    """
    m = s / ||s||，这里 ||s|| 用 tensor norm:
    ||s||^2 = sxx^2 + syy^2 + szz^2 + 2*(txy^2+...)
    返回 (m, ||s||)
    """
    s_sq = s_dev6[0]**2 + s_dev6[1]**2 + s_dev6[2]**2 + 2.0*(s_dev6[3]**2 + s_dev6[4]**2 + s_dev6[5]**2)
    r = math.sqrt(s_sq)
    if r < 1e-16:
        return np.zeros(6), r
    return s_dev6 / r, r

def _J_vol() -> np.ndarray:
    """体积投影张量（工程 Voigt 表示），用于 K * J"""
    J = np.zeros((6, 6), dtype=float)
    for i in range(3):
        for j in range(3):
            J[i, j] = 1.0
    return J

def _I_dev_eng() -> np.ndarray:
    """
    deviatoric projector I_dev 的工程 Voigt 矩阵表示（关键：剪切对 gamma 需要 1/2）
    使得 2G * I_dev @ eps6 给出 deviatoric 应力部分（tau = G * gamma）
    """
    P = np.zeros((6, 6), dtype=float)

    # normal part: dev = eps - tr(eps)/3 I
    P[0, 0] = 2/3; P[0, 1] = -1/3; P[0, 2] = -1/3
    P[1, 0] = -1/3; P[1, 1] = 2/3; P[1, 2] = -1/3
    P[2, 0] = -1/3; P[2, 1] = -1/3; P[2, 2] = 2/3

    # shear: eps_xy = gamma_xy/2，所以 projector 对 gamma 分量是 1/2
    P[3, 3] = 0.5
    P[4, 4] = 0.5
    P[5, 5] = 0.5
    return P

_JVOL = _J_vol()
_IDEV = _I_dev_eng()


# ----------------------------
# 3D J2 线性强化：闭式更新 + 一致切线
# ----------------------------

def j2_update_3d(
    deps6: np.ndarray,
    state: J2State,
    mat: J2LinHardMat,
    tol: float = 1e-12,
) -> tuple[np.ndarray, J2State, np.ndarray, bool]:
    """
    3D J2 + 线性各向同性强化：
    输入：工程应变增量 deps6, 上一步 state(sigma6, eqp)
    输出：sigma6_new, state_new, C_tan(6x6), is_plastic
    """
    deps6 = np.asarray(deps6, dtype=float).reshape(6)
    sig_n = np.asarray(state.sigma6, dtype=float).reshape(6)
    eqp_n = float(state.eqp)

    C_e, G, K = _elastic_stiffness_3d(mat.E, mat.nu)

    # trial stress
    sig_tr = sig_n + C_e @ deps6
    s_tr, p_tr = _dev(sig_tr)

    q_tr = _von_mises_q(sig_tr)
    sigy_n = mat.sigy0 + mat.H * eqp_n
    f_tr = q_tr - sigy_n

    # elastic
    if f_tr <= tol:
        sig_new = sig_tr
        st_new = J2State(sigma6=sig_new.copy(), eqp=eqp_n, eps_zz=state.eps_zz)
        return sig_new, st_new, C_e, False

    # plastic: closed-form radial return for linear hardening
    dgamma = f_tr / (3.0 * G + mat.H)       # = Δeqp
    eqp_new = eqp_n + dgamma
    sigy_new = mat.sigy0 + mat.H * eqp_new

    # deviatoric part scaled back
    a = sigy_new / q_tr if q_tr > 0.0 else 1.0
    s_new = a * s_tr

    sig_new = s_new.copy()
    sig_new[0] += p_tr
    sig_new[1] += p_tr
    sig_new[2] += p_tr

    # consistent tangent (工程 Voigt)
    m, _ = _unit_dev_dir(s_tr)  # unit deviatoric direction (tensor norm)
    C_tan = (
        K * _JVOL
        + 2.0 * G * a * _IDEV
        - 2.0 * G * (a - mat.H / (3.0 * G + mat.H)) * np.outer(m, m)
    )

    st_new = J2State(sigma6=sig_new.copy(), eqp=eqp_new, eps_zz=state.eps_zz)
    return sig_new, st_new, C_tan, True


# ----------------------------
# 你管单元的 4 分量接口：plane strain / plane stress
# deps4 = [exx, eyy, gxy, gxz]
# sig4  = [sxx, syy, txy, txz]
# ----------------------------

# 4分量 -> 6分量的索引映射
# 默认：第4个是 gamma_xz -> Voigt 里的 gzx(index=5)
# 如果你实际是 gamma_yz，把 5 改成 4 即可。
_A_IDX = [0, 1, 3, 5]  # a = {xx,yy,xy,zx}
_B_IDX = 2            # b = zz (用于 plane stress 消元)


def j2_update_plane_strain_4(
    deps4: np.ndarray,
    state: J2State,
    mat: J2LinHardMat,
) -> tuple[np.ndarray, J2State, np.ndarray, bool]:
    """
    平面应变（plane strain）：
    - 固定 eps_zz = 0 (因此 deps_zz = 0)
    - 不需要迭代
    返回：
      sig4_new (4,)
      state_new (注意 sigma6_new 的 sigma_zz 会一般不为0，必须保存！)
      C_tan_4 (4x4): d sig4 / d deps4
      is_plastic
    """
    deps4 = np.asarray(deps4, dtype=float).reshape(4)

    deps6 = np.zeros(6, dtype=float)
    deps6[_A_IDX[0]] = deps4[0]  # exx
    deps6[_A_IDX[1]] = deps4[1]  # eyy
    deps6[_A_IDX[2]] = deps4[2]  # gxy
    deps6[_A_IDX[3]] = deps4[3]  # gxz (or gzx)

    sig6_new, st_new, C6, is_plas = j2_update_3d(deps6, state, mat)

    sig4_new = sig6_new[_A_IDX].copy()
    # plane strain：eps_zz 固定，不更新 eps_zz
    st_new.eps_zz = 0.0

    C4 = C6[np.ix_(_A_IDX, _A_IDX)].copy()
    return sig4_new, st_new, C4, is_plas


def j2_update_plane_stress_4(
    deps4: np.ndarray,
    state: J2State,
    mat: J2LinHardMat,
    *,
    tol_sigzz: float = 1e-8,
    max_iter: int = 25,
    deps_zz_init: float | None = None,
) -> tuple[np.ndarray, J2State, np.ndarray, bool]:
    """
    平面应力（plane stress）：
    - 约束 sigma_zz(new) = 0
    - 通过迭代求解 deps_zz，使得更新后的局部 szz=0

    返回：
      sig4_new (4,)
      state_new (sigma6_new 会满足 sigma_zz≈0；并更新 eps_zz)
      C_tan_4 (4x4)  : 约束后的平面应力一致切线（对 eps_zz 做 Schur 消元）
      is_plastic
    """
    deps4 = np.asarray(deps4, dtype=float).reshape(4)

    # 初值：优先用外部给的；否则用上一步eps_zz做小增量初猜；再否则用纯弹性 plane stress 估计
    if deps_zz_init is not None:
        deps_zz = float(deps_zz_init)
    else:
        # 纯弹性 plane-stress 初值： deps_zz = -nu/(1-nu) * (deps_xx + deps_yy)
        nu = mat.nu
        deps_zz = -nu / (1.0 - nu) * (deps4[0] + deps4[1])

    # Newton iteration on deps_zz
    st_it = state
    sig6_new = None
    C6 = None
    is_plas = False

    for _ in range(max_iter):
        deps6 = np.zeros(6, dtype=float)
        deps6[0] = deps4[0]
        deps6[1] = deps4[1]
        deps6[2] = deps_zz
        deps6[_A_IDX[2]] = deps4[2]  # gxy
        deps6[_A_IDX[3]] = deps4[3]  # gxz / gzx
        # deps6[4] (gyz) stays 0

        sig6_new, st_new, C6, is_plas = j2_update_3d(deps6, state, mat)

        r = float(sig6_new[2])  # sigma_zz residual
        if abs(r) <= tol_sigzz:
            st_it = st_new
            break

        # derivative d(sigma_zz)/d(eps_zz) from 3D consistent tangent
        dr = float(C6[2, 2])
        if abs(dr) < 1e-18:
            raise RuntimeError("plane-stress Newton failed: dσzz/dεzz ~ 0")

        deps_zz -= r / dr
        st_it = st_new

    else:
        # not converged
        raise RuntimeError(f"plane-stress local Newton did not converge in {max_iter} iterations")

    # 现在 st_it, sig6_new, C6 都是收敛态
    sig4_new = sig6_new[_A_IDX].copy()

    # 更新 eps_zz（总应变）方便下一步做初值
    st_it.eps_zz = float(state.eps_zz + deps_zz)

    # 平面应力一致切线：对 eps_zz 消元 (Schur complement)
    # a = {xx,yy,xy,zx}, b = {zz}
    C_aa = C6[np.ix_(_A_IDX, _A_IDX)]         # 4x4
    C_ab = C6[np.ix_(_A_IDX, [_B_IDX])]       # 4x1
    C_ba = C6[np.ix_([_B_IDX], _A_IDX)]       # 1x4
    C_bb = float(C6[_B_IDX, _B_IDX])          # scalar

    if abs(C_bb) < 1e-18:
        raise RuntimeError("plane-stress Schur complement failed: C_bb ~ 0")

    C4 = C_aa - (C_ab @ C_ba) / C_bb
    return sig4_new, st_it, C4, is_plas
