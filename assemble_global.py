"""assemble_global.py

把你现有的“单元刚度”代码扩展到：
  1) 读取 ANSYS ASCII CDB（read_new1.py 已实现）
  2) 对每个单元计算 Ke（pipe_element_stiffness）
  3) 按节点 DOF 号把 Ke 组装到全局刚度矩阵 K

说明（与你的 pipe/beam 实现保持一致）：
  - 每个节点的局部 DOF 块大小 bs = 9 + 6*(nb_fourier-1)
  - 全局自由度编号按“节点块连续编号”构造：
        dof_id(node_i, a) = node_offset[node_i] + a,  a=0..bs-1
  - 元素 DOF 顺序按 CDB 读到的 connectivity 顺序拼接：
        [node1块, node2块, node3块, ...]
  - Ke 默认会做 base change (apply_base_change=True)，所以可以直接装配到全局基。

如果你的模型里既有 PIPE288(2节点) 又有 ELBOW290(3节点)：
  - element_stiffness.py 已补齐 SEG2/SEG3/SEG4 的支撑线形函数，
    因此 PIPE288(2节点) 直管也可以直接组装。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Sequence

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

from read_new1 import CDBModel, ElementInput, read_cdb, build_element_inputs

from element_stiffness import (
    PipeSection, PipeElem,
    make_support_integration, pipe_element_stiffness,
    BeamElemProp, BEAM_SECT_PIPE,
    BEAM_TYPE_STRAIGHT, BEAM_TYPE_ELBOW,
    block_size,
    timoshenko_pipe_beam_stiffness_global,
)


@dataclass(frozen=True)
class GlobalAssemblyResult:
    K: csr_matrix
    node_ids: List[int]
    node_to_base: Dict[int, int]
    bs: int


def _default_tk_from_nbnode(nb_node: int, theta_elbow: float) -> np.ndarray:
    """与 main.py 里的版本一致，给弯头默认 tk。"""
    if nb_node == 3:
        xi_nodes = np.array([-1.0, 1.0, 0.0], dtype=float)
    elif nb_node == 4:
        xi_nodes = np.array([-1.0, 1.0, -1.0 / 3.0, 1.0 / 3.0], dtype=float)
    else:
        raise ValueError("nb_node must be 3 or 4 to build default tk.")
    tk = (1.0 + xi_nodes) * float(theta_elbow) / 2.0
    return tk.astype(float)


def build_pipe_from_element_input(inp: ElementInput, nb_fourier: int) -> PipeElem:
    """把 read_new1.ElementInput 转成你 stiffness 代码所需的 PipeElem/BeamElemProp。"""
    nb_node = int(len(inp.nodes))

    # PIPE288 in ANSYS is typically a 2-node straight element;
    # ELBOW290 is typically 3-node (SEG3). We keep supporting 3/4-node
    # quadratic/cubic variants as well.

    sect = PipeSection(radius_ext=0.5 * float(inp.outside_diameter), thickness=float(inp.thickness))

    if inp.ansys_elem_code == 290:  # ELBOW290 (also used for straight SEG3 in some meshes)
        # Some exports/meshes may contain ELBOW290 elements that are effectively straight
        # (collinear 3-node segments). In that case read_new1 will not provide
        # (radius_elbow, theta_elbow), and we should fall back to the straight formulation.
        is_straight_290 = (inp.radius_elbow is None) or (inp.theta_elbow is None) or (abs(float(inp.theta_elbow or 0.0)) < 1e-14)

        if is_straight_290:
            beam = BeamElemProp(
                sectType=BEAM_SECT_PIPE,
                beamType=BEAM_TYPE_STRAIGHT,
                nbNode=nb_node,
                elemLength=float(inp.elem_length),
            )
            pgl_cell = None
            if inp.pgl_cell is not None:
                pgl_cell = np.asarray(inp.pgl_cell, dtype=float)
            return PipeElem(
                nb_node=nb_node,
                nb_fourier=int(nb_fourier),
                beam=beam,
                sect=sect,
                l_modi_metric=False,
                pgl_cell=pgl_cell,
            )

        # True elbow
        tk = _default_tk_from_nbnode(nb_node, float(inp.theta_elbow))
        beam = BeamElemProp(
            sectType=BEAM_SECT_PIPE,
            beamType=BEAM_TYPE_ELBOW,
            nbNode=nb_node,
            elemLength=float(inp.elem_length),
            radiusElbow=float(inp.radius_elbow),
            thetaElbow=float(inp.theta_elbow),
            tk=tk,
        )

        pgl_nodes = None
        if inp.pgl_nodes is not None:
            # read_new1 给的是 (nb_node,3,3)
            pgl_nodes = [np.asarray(inp.pgl_nodes[i], dtype=float) for i in range(nb_node)]

        return PipeElem(
            nb_node=nb_node,
            nb_fourier=int(nb_fourier),
            beam=beam,
            sect=sect,
            omega_elbow=float(inp.omega_elbow or 0.0),
            l_modi_metric=False,
            pgl_nodes=pgl_nodes,
        )

    if inp.ansys_elem_code == 288:  # PIPE288 (直管)
        beam = BeamElemProp(
            sectType=BEAM_SECT_PIPE,
            beamType=BEAM_TYPE_STRAIGHT,
            nbNode=nb_node,
            elemLength=float(inp.elem_length),
        )

        pgl_cell = None
        if inp.pgl_cell is not None:
            pgl_cell = np.asarray(inp.pgl_cell, dtype=float)

        return PipeElem(
            nb_node=nb_node,
            nb_fourier=int(nb_fourier),
            beam=beam,
            sect=sect,
            l_modi_metric=False,
            pgl_cell=pgl_cell,
        )

    raise ValueError(f"Unsupported ANSYS element code {inp.ansys_elem_code} (elem {inp.elem_id}).")


def assemble_from_cdb(
    cdb_path: str,
    *,
    nb_fourier: int = 3,
    npg: int = 3,
    nb_layer: int = 3,
    nb_sect: int = 13,
    default_E: float = 210e9,
    default_nu: float = 0.3,
    default_thickness: float = 0.02,
    default_outside_diameter: float = 1.0,
    default_radius_elbow: float = 5.0,
    default_theta_elbow: float = np.pi / 2.0,
    default_omega_elbow: float = 0.0,
    apply_base_change: bool = True,
    straight_ref_dir: Optional[Sequence[float]] = None,
    auto_plane_ref_for_straight: bool = False,
) -> GlobalAssemblyResult:
    """读取 CDB → 计算每单元 Ke → 组装全局 K (CSR)。"""

    model: CDBModel = read_cdb(cdb_path)
    # read_new1.build_element_inputs 负责从 CDB 提取：
    #   - connectivity / 节点坐标
    #   - 材料 (E, nu) 与实常数 (外径、厚度、弯头几何...)
    #   - 以及用于基变换的 pgl_cell / pgl_nodes
    # 该函数在缺少关键数据时会直接跳过元素，因此这里不再传 default_*。
    elem_inputs: Dict[int, ElementInput] = build_element_inputs(
        model,
        default_nb_fourier=nb_fourier,
        default_omega_elbow=default_omega_elbow,
        straight_ref_dir=straight_ref_dir,
        auto_plane_ref_for_straight=bool(auto_plane_ref_for_straight),
    )

    bs = int(block_size(int(nb_fourier)))

    # 全部节点（含中间节点），用于全局 DOF 编号
    node_ids = sorted({nid for inp in elem_inputs.values() for nid in inp.nodes})
    node_to_base = {nid: i * bs for i, nid in enumerate(node_ids)}
    ndof_total = bs * len(node_ids)

    # 预缓存：不同 nb_node 的支撑线积分（ff/df1/df2/xpg）
    integ_cache: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    rows: List[int] = []
    cols: List[int] = []
    data: List[float] = []

    for inp in elem_inputs.values():
        nb_node = int(len(inp.nodes))
        if nb_node not in integ_cache:
            xpg, wpg, ff, df1, df2 = make_support_integration(nb_node, int(npg))
            integ_cache[nb_node] = (xpg, wpg, ff, df1, df2)
        xpg, wpg, ff, df1, df2 = integ_cache[nb_node]

        pipe = build_pipe_from_element_input(inp, nb_fourier=int(nb_fourier))

        Ke = pipe_element_stiffness(
            pipe,
            E=float(inp.E),
            nu=float(inp.nu),
            nb_layer=int(nb_layer),
            nb_sect=int(nb_sect),
            npg=int(npg),
            xpg=xpg,
            weight_pg=wpg,
            ff=ff,
            df1=df1,
            df2=df2,
            apply_base_change=bool(apply_base_change),
        )

        # 本单元全局 DOF 列表（按节点顺序拼接）
        edofs: List[int] = []
        for nid in inp.nodes:
            base = node_to_base[int(nid)]
            edofs.extend(range(base, base + bs))
        edofs_arr = np.asarray(edofs, dtype=np.int64)

        rr, cc = np.meshgrid(edofs_arr, edofs_arr, indexing="ij")
        rows.extend(rr.ravel().tolist())
        cols.extend(cc.ravel().tolist())
        data.extend(Ke.ravel().tolist())

    K = coo_matrix((data, (rows, cols)), shape=(ndof_total, ndof_total)).tocsr()
    K.sum_duplicates()

    return GlobalAssemblyResult(K=K, node_ids=node_ids, node_to_base=node_to_base, bs=bs)


# ======================================================================================
# NEW assembly mode: global DOF = 6 per node
#   - straight segments -> Timoshenko beam (PIPE288-like)
#   - elbows (ELBOW290) -> Fourier/shell stiffness, condensed to the 6 beam DOFs
#
# This matches the modelling idea:
#   直管走梁路线，弯管走傅里叶路线（但不把傅里叶自由度放到全局）。
# ======================================================================================


def _beam_keep_dofs_in_full_pipe(nb_node: int, bs: int) -> np.ndarray:
    """Indices of the 6 beam DOFs inside the full pipe element ordering."""
    keep: list[int] = []
    for i in range(int(nb_node)):
        base = i * int(bs)
        keep.extend(range(base, base + 6))
    return np.asarray(keep, dtype=np.int64)


def static_condense_stiffness(K: np.ndarray, *, keep: np.ndarray) -> np.ndarray:
    """Static condensation: eliminate all DOFs not in `keep`.

    We assume no external forces are applied on eliminated DOFs.

    Parameters
    ----------
    K:
        Full element stiffness (nd x nd), dense.
    keep:
        1D array of indices to keep.

    Returns
    -------
    Kc:
        Condensed stiffness on the kept DOFs.
    """
    K = np.asarray(K, dtype=float)
    nd = int(K.shape[0])
    if K.shape != (nd, nd):
        raise ValueError("K must be square")

    keep = np.asarray(keep, dtype=np.int64).reshape(-1)
    if keep.size == 0:
        raise ValueError("keep cannot be empty")
    if keep.min() < 0 or keep.max() >= nd:
        raise IndexError("keep indices out of range")

    keep = np.unique(keep)
    elim_mask = np.ones(nd, dtype=bool)
    elim_mask[keep] = False
    elim = np.nonzero(elim_mask)[0].astype(np.int64)

    # If nothing to eliminate, return the kept block.
    if elim.size == 0:
        return K[np.ix_(keep, keep)].copy()

    Kkk = K[np.ix_(keep, keep)]
    Kkf = K[np.ix_(keep, elim)]
    Kfk = K[np.ix_(elim, keep)]
    Kff = K[np.ix_(elim, elim)]

    # Solve Kff * X = Kfk instead of inverting Kff.
    try:
        X = np.linalg.solve(Kff, Kfk)
    except np.linalg.LinAlgError:
        # Fallback: least-squares / pseudo-inverse.
        X = np.linalg.pinv(Kff) @ Kfk

    Kc = Kkk - Kkf @ X
    # enforce symmetry (numerical)
    Kc = 0.5 * (Kc + Kc.T)
    return Kc


def assemble_from_cdb_beam_elbow(
    cdb_path: str,
    *,
    nb_fourier_elbow: int = 2,
    npg: int = 2,
    nb_layer: int = 2,
    nb_sect: int = 15,
    apply_base_change: bool = True,
    theta_tol: float = 1e-12,
    straight_ref_dir: Optional[Sequence[float]] = None,
    auto_plane_ref_for_straight: bool = False,
) -> GlobalAssemblyResult:
    """Assemble a *6-DOF-per-node* global stiffness from an ANSYS ASCII CDB.

    Behaviour
    ---------
    - Straight pipes (PIPE288) are treated as Timoshenko beams (no Fourier DOFs).
    - Elbows (ELBOW290) are computed with the existing Fourier/shell pipe element,
      then all non-beam DOFs are eliminated by static condensation.

    Notes
    -----
    - This is closer to how ANSYS exposes DOFs for PIPE288/ELBOW290: only 6 DOF
      per node.
    - Internal pressure loads (SFE,PRES) are parsed by read_new1.py, but this
      assembly routine does **not** convert them to nodal loads yet.
    """

    model: CDBModel = read_cdb(cdb_path)
    elem_inputs: Dict[int, ElementInput] = build_element_inputs(
        model,
        default_nb_fourier=int(nb_fourier_elbow),
        default_omega_elbow=0.0,
        straight_ref_dir=straight_ref_dir,
        auto_plane_ref_for_straight=bool(auto_plane_ref_for_straight),
    )

    # Global node list and DOF numbering (6 DOF per node).
    bs_global = 6
    node_ids = sorted({nid for inp in elem_inputs.values() for nid in inp.nodes})
    node_to_base = {int(nid): i * bs_global for i, nid in enumerate(node_ids)}
    ndof_total = bs_global * len(node_ids)

    # Cache: support integration arrays for different nb_node (for elbows).
    integ_cache: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    rows: List[int] = []
    cols: List[int] = []
    data: List[float] = []

    for inp in elem_inputs.values():
        code = int(inp.ansys_elem_code)
        nb_node = int(len(inp.nodes))

        is_elbow = False
        if code == 290:
            # Treat as elbow only when a real curvature has been derived.
            if (inp.radius_elbow is not None) and (inp.theta_elbow is not None) and (abs(float(inp.theta_elbow)) > float(theta_tol)):
                is_elbow = True

        if is_elbow:
            # --- Fourier/shell elbow -> condense to 6 DOF per node ---
            if nb_node not in integ_cache:
                xpg, wpg, ff, df1, df2 = make_support_integration(nb_node, int(npg))
                integ_cache[nb_node] = (xpg, wpg, ff, df1, df2)
            xpg, wpg, ff, df1, df2 = integ_cache[nb_node]

            pipe = build_pipe_from_element_input(inp, nb_fourier=int(nb_fourier_elbow))
            Ke_full = pipe_element_stiffness(
                pipe,
                E=float(inp.E),
                nu=float(inp.nu),
                nb_layer=int(nb_layer),
                nb_sect=int(nb_sect),
                npg=int(npg),
                xpg=xpg,
                weight_pg=wpg,
                ff=ff,
                df1=df1,
                df2=df2,
                apply_base_change=bool(apply_base_change),
            )

            bs_full = int(block_size(int(nb_fourier_elbow)))
            keep = _beam_keep_dofs_in_full_pipe(nb_node, bs_full)
            Ke = static_condense_stiffness(Ke_full, keep=keep)

            # Element global DOF list (6 per node)
            edofs: List[int] = []
            for nid in inp.nodes:
                base = node_to_base[int(nid)]
                edofs.extend(range(base, base + bs_global))

            edofs_arr = np.asarray(edofs, dtype=np.int64)
            rr, cc = np.meshgrid(edofs_arr, edofs_arr, indexing="ij")
            rows.extend(rr.ravel().tolist())
            cols.extend(cc.ravel().tolist())
            data.extend(Ke.ravel().tolist())
            continue

        # --- Straight segment -> pure beam stiffness (PIPE288-like) ---
        # Most PIPE288 are 2-node. If a straight 290 appears with 3/4 nodes,
        # we split it into 2-node beam segments using the existing mid nodes.
        nodes = list(map(int, inp.nodes))
        xyz = np.asarray(inp.xyz, dtype=float)

        # Segment list in node-id space.
        segs: list[tuple[int, int]] = []
        if len(nodes) == 2:
            segs = [(nodes[0], nodes[1])]
        elif len(nodes) == 3:
            # ANSYS SEG3 convention in this project: [end1, end2, mid]
            segs = [(nodes[0], nodes[2]), (nodes[2], nodes[1])]
        elif len(nodes) == 4:
            # Our convention: [end1, end2, mid(-1/3), mid(+1/3)] -> reorder
            segs = [(nodes[0], nodes[2]), (nodes[2], nodes[3]), (nodes[3], nodes[1])]
        else:
            # Fallback: chain in given order
            segs = list(zip(nodes[:-1], nodes[1:]))

        # Use the original pgl_cell (global->local) for all sub-segments.
        pgl = None
        if inp.pgl_cell is not None:
            pgl = np.asarray(inp.pgl_cell, dtype=float)

        # Build a quick node->coord map for this element
        n2p = {int(nid): xyz[i, :] for i, nid in enumerate(nodes)}

        for (n1, n2) in segs:
            p1 = n2p[n1]
            p2 = n2p[n2]
            L = float(np.linalg.norm(p2 - p1))
            if L <= 0:
                continue

            Ke = timoshenko_pipe_beam_stiffness_global(
                E=float(inp.E),
                nu=float(inp.nu),
                outside_diameter=float(inp.outside_diameter),
                thickness=float(inp.thickness),
                L=L,
                pgl_cell=pgl,
            )

            edofs = []
            for nid in (n1, n2):
                base = node_to_base[int(nid)]
                edofs.extend(range(base, base + bs_global))
            edofs_arr = np.asarray(edofs, dtype=np.int64)
            rr, cc = np.meshgrid(edofs_arr, edofs_arr, indexing="ij")
            rows.extend(rr.ravel().tolist())
            cols.extend(cc.ravel().tolist())
            data.extend(Ke.ravel().tolist())

    K = coo_matrix((data, (rows, cols)), shape=(ndof_total, ndof_total)).tocsr()
    K.sum_duplicates()
    return GlobalAssemblyResult(K=K, node_ids=node_ids, node_to_base=node_to_base, bs=bs_global)

