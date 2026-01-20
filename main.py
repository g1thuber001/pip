import numpy as np
import math

from element_stiffness import (
    PipeSection, PipeElem,
    make_support_integration, pipe_element_stiffness,
    BeamElemProp, BEAM_SECT_PIPE,
    BEAM_TYPE_STRAIGHT, BEAM_TYPE_ELBOW,
)


def _default_tk_from_nbnode(nb_node: int, theta_elbow: float) -> np.ndarray:
    """
    给弯头默认 tk（每节点的“角度位置”），与 beamB_new.py / shell curved 里
    theta_g = (1+xpg)*theta/2 的映射保持一致。

    - SEG3 节点位置: [-1, +1, 0] -> tk: [0, theta, theta/2]
    - SEG4 节点位置: [-1, +1, -1/3, +1/3] -> tk: [0, theta, theta/3, 2theta/3]
    """
    if nb_node == 3:
        xi_nodes = np.array([-1.0, 1.0, 0.0], dtype=float)
    elif nb_node == 4:
        xi_nodes = np.array([-1.0, 1.0, -1.0 / 3.0, 1.0 / 3.0], dtype=float)
    else:
        raise ValueError("nb_node must be 3 or 4 to build default tk.")

    tk = (1.0 + xi_nodes) * float(theta_elbow) / 2.0
    return tk.astype(float)


def build_default_case(case: str = "straight"):
    """
    返回一套可直接运行的默认输入。
    case:
      - "straight": 直管
      - "elbow"   : 弯头
    """
    # -------------------------
    # 通用默认参数
    # -------------------------
    nb_node = 3
    nb_fourier = 3

    # 材料
    E = 210e9
    nu = 0.3

    # 截面几何
    sect = PipeSection(radius_ext=0.5, thickness=0.02)

    # 积分参数（你原来的取值）
    npg = 3
    nb_layer = 3
    nb_sect = 13

    case = case.lower().strip()
    if case not in ("straight", "elbow"):
        raise ValueError("case must be 'straight' or 'elbow'.")

    # -------------------------
    # 直管默认输入
    # -------------------------
    if case == "straight":
        beam = BeamElemProp(
            sectType=BEAM_SECT_PIPE,
            beamType=BEAM_TYPE_STRAIGHT,
            nbNode=nb_node,
            elemLength=2.0,
        )

        # 可选：全局基变换（beam dofs 用）
        pgl_cell = np.eye(3)

        pipe = PipeElem(
            nb_node=nb_node,
            nb_fourier=nb_fourier,
            beam=beam,
            sect=sect,
            l_modi_metric=False,
            pgl_cell=pgl_cell,
        )

        return pipe, E, nu, npg, nb_layer, nb_sect

    # -------------------------
    # 弯头默认输入（ELBOW）
    # -------------------------
    # 这些是弯头额外需要的：radiusElbow/thetaElbow/tk + PipeElem.omega_elbow + pgl_nodes（可选）
    radius_elbow = 5.0                 # R：取大一点避免 R + r*sin(phi) 接近 0
    theta_elbow = math.pi / 2.0        # 90 度弯头
    omega_elbow = 0.0                  # 默认 0（如果你有几何定义，可改成真实值）

    tk = _default_tk_from_nbnode(nb_node, theta_elbow)

    beam = BeamElemProp(
        sectType=BEAM_SECT_PIPE,
        beamType=BEAM_TYPE_ELBOW,
        nbNode=nb_node,
        elemLength=2.0,                # 这里即使不总是用到，也给一个合理值
        radiusElbow=radius_elbow,
        thetaElbow=theta_elbow,
        tk=tk,
    )

    # 可选：每节点一个 3x3 旋转矩阵（beam dofs 用），默认都用单位阵
    pgl_nodes = [np.eye(3) for _ in range(nb_node)]

    pipe = PipeElem(
        nb_node=nb_node,
        nb_fourier=nb_fourier,
        beam=beam,
        sect=sect,
        omega_elbow=omega_elbow,
        l_modi_metric=False,
        pgl_nodes=pgl_nodes,
    )

    return pipe, E, nu, npg, nb_layer, nb_sect


def compute_K(pipe: PipeElem, E: float, nu: float, npg: int, nb_layer: int, nb_sect: int):
    # 生成支撑线积分数据（Gauss点 + 形函数）
    xpg, wpg, ff, df1, df2 = make_support_integration(pipe.nb_node, npg)

    # 调用库函数计算刚度 K
    K = pipe_element_stiffness(
        pipe,
        E=E, nu=nu,
        nb_layer=nb_layer,
        nb_sect=nb_sect,
        npg=npg,
        xpg=xpg,
        weight_pg=wpg,
        ff=ff,
        df1=df1,
        df2=df2,
        apply_base_change=True,
    )
    return K


def main():
    # 选择算哪种： "straight" 或 "elbow"
    case = "straight"
    # case = "elbow"

    pipe, E, nu, npg, nb_layer, nb_sect = build_default_case(case)

    K = compute_K(pipe, E, nu, npg, nb_layer, nb_sect)

    print(f"case = {case}")
    print("K shape:", K.shape)
    print("symmetry check ||K-K^T||:", float(np.linalg.norm(K - K.T)))


if __name__ == "__main__":
    main()
