"""read_new1.py

ANSYS *.cdb (ASCII) reader for pipe/elbow elements.

This module is intended to generate (most of) the inputs required by your
`element_stiffness.py` stiffness calculator.

It parses the following records (when present):
- NUMOFF  : numbering offsets applied while reading the input
- ET      : element type definitions (e.g., ET,1,290)
- NBLOCK  : node ids and coordinates
- EBLOCK  : elements (attributes + connectivity)
- MPDATA  : material properties (EX, NUXY, ...)
- SECTYPE / SECDATA : section data for PIPE (outside diameter, wall thickness)

It also derives per-element geometric values needed for your PipeElem/BeamElemProp:
- Straight pipes: element length = distance between end nodes
- Elbows (3-node arcs): radiusElbow and thetaElbow from the circle through the 3 nodes,
  elemLength = radius * theta, and a default tk consistent with your mapping.

Limitations (important)
-----------------------
Some inputs required by your solver are NOT stored in a CDB and therefore cannot be
read directly:
- nb_fourier           : your Fourier expansion order (a modeling choice)
- npg, nb_layer, nb_sect : integration controls (a numerical choice)
- omega_elbow          : section angle zero-offset in your shell/Fourier formulation
- l_modi_metric        : Code_Aster-specific metric modification flag
- pgl_cell / pgl_nodes : base-change rotation matrices (can be derived from geometry,
  but they are not explicitly stored; this reader does not derive them by default)

You can still set these in your main program (use defaults if you want).

Usage sketch
------------
from read import read_cdb, build_element_inputs
model = read_cdb('ELBOW290_PLAST.cdb')
inputs = build_element_inputs(model, default_nb_fourier=3)
# inputs is a dict: elem_id -> ElementInput
# Later you can convert ElementInput to your PipeElem and call pipe_element_stiffness.

"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import math
import re

import numpy as np


# -------------------------------
# Data containers
# -------------------------------


@dataclass(frozen=True)
class NumOff:
    node: int = 0
    elem: int = 0
    mat: int = 0
    secn: int = 0
    etype: int = 0
    real: int = 0


@dataclass
class SectionPipe:
    sec_id: int
    outside_diameter: float
    thickness: float
    raw: List[float]

    @property
    def radius_ext(self) -> float:
        return 0.5 * float(self.outside_diameter)


@dataclass
class Material:
    mat_id: int
    props: Dict[str, float]

    @property
    def E(self) -> Optional[float]:
        return self.props.get("EX")

    @property
    def nu(self) -> Optional[float]:
        # NUXY is the common Poisson ratio key.
        return self.props.get("NUXY")


@dataclass
class Element:
    elem_id: int
    mat_id: int
    type_id: int
    real_id: int
    sec_id: int
    nodes: List[int]
    esys: int = 0

# 常用 6 自由度（你后续装配也基本按这个来）
DOF6 = ("UX", "UY", "UZ", "ROTX", "ROTY", "ROTZ")


@dataclass
class SurfaceLoad:
    """Element face load from SFE (e.g. PRES).

    For internal pressure (label == 'PRES'), ANSYS typically writes 4 real
    numbers after the SFE header. In many models only the first one is used
    (uniform pressure); the rest are 0.

    We keep the raw `values` list, and also store `pressure = values[0]` as a
    convenience when label=='PRES'.
    """
    elem_id: int
    face: int
    label: str              # e.g. 'PRES'
    values: List[float]     # the numeric payload following SFE (often 4 floats)
    kcn: Optional[int] = None
    pressure: Optional[float] = None  # main magnitude for PRES (values[0])






@dataclass
class CDBModel:
    path: str
    numoff: NumOff
    etypes: Dict[int, int]
    nodes: Dict[int, np.ndarray]
    elements: Dict[int, Element]
    materials: Dict[int, Material]
    sections: Dict[int, SectionPipe]
    # --- NEW ---
    bcs: Dict[int, Dict[str, float]]              # node -> dof -> value
    nodal_loads: Dict[int, Dict[str, float]]      # node -> comp -> value (sum)
    surface_loads: List[SurfaceLoad]              # SFE records
    pressure_loads: Dict[int, Dict[int, float]]   # elem_id -> face -> pressure (PRES)


@dataclass
class ElementInput:
    """Per-element data sufficient to build your PipeElem/BeamElemProp inputs."""

    elem_id: int
    ansys_elem_code: int  # 288 / 290 / etc.
    nodes: List[int]
    xyz: np.ndarray  # (nnode, 3)

    mat_id: int
    E: float
    nu: float

    sec_id: int
    outside_diameter: float
    thickness: float

    # Derived geometry for your BeamElemProp
    # Straight: elem_length only
    elem_length: float

    # Elbow-only derived
    radius_elbow: Optional[float] = None
    theta_elbow: Optional[float] = None
    tk: Optional[np.ndarray] = None
    omega_elbow: Optional[float] = None
    pgl_cell: Optional[np.ndarray] = None  # (3,3) global->local
    pgl_nodes: Optional[np.ndarray] = None  # (nb_node,3,3) global->local


# -------------------------------
# Helpers
# -------------------------------
def _build_node_to_elems(model: CDBModel) -> Dict[int, List[int]]:
    node2e: Dict[int, List[int]] = {}
    for eid, e in model.elements.items():
        code = model.etypes.get(e.type_id)
        if code not in (288, 290):
            continue
        # 约定：288/290 的“端点”在前两个节点
        for nid in e.nodes[:2]:
            node2e.setdefault(nid, []).append(eid)
    return node2e


def _compute_ref_dir_transport(
    model: CDBModel,
    *,
    seed_up: Sequence[float] = (0.0, 0.0, 1.0),
) -> Dict[int, np.ndarray]:
    """
    为每个单元生成 ref_dir（定义直管 φ=0 的 +ez，亦用于弯头 b 的符号对齐）。
    思路：从每个连通分量的端点（度=1）出发，沿管线传播 ez：
      - 直管：ez_next = normalize(project(ez_in, plane normal to ex_next))
      - 弯头：用几何得到 b（弯头平面法向），并强制 b·ez_in>0，然后把 ez_out=b 继续传播
    注意：这是“最小扭转”的一个约定；在分支处会依赖遍历顺序（但仍确定）。
    """
    node2e = _build_node_to_elems(model)
    seed_up = _normalize(np.asarray(seed_up, dtype=float))

    ref_map: Dict[int, np.ndarray] = {}
    visited: set[int] = set()

    # 找每个连通分量的起点：优先度=1的端点；若没有就随便挑一个
    starts = sorted([n for n, es in node2e.items() if len(es) == 1])
    if not starts and node2e:
        starts = [min(node2e.keys())]

    for start in starts:
        # 这个分量可能已被覆盖
        if all(eid in visited for eid in node2e.get(start, [])):
            continue

        stack: List[Tuple[int, Optional[int], np.ndarray]] = [(start, None, seed_up)]
        while stack:
            node, prev_eid, ez_in = stack.pop()

            for eid in sorted(node2e.get(node, [])):

                if eid == prev_eid or eid in visited:
                    continue

                e = model.elements[eid]
                code = model.etypes.get(e.type_id)
                if code not in (288, 290):
                    visited.add(eid)
                    continue

                # 取端点（假设 e.nodes[:2] 是端点）
                nA, nB = e.nodes[0], e.nodes[1]
                if node == nA:
                    n_start, n_end = nA, nB
                elif node == nB:
                    n_start, n_end = nB, nA
                else:
                    # 如果从中间节点撞上来（理论上不该发生），跳过
                    continue

                p_start = model.nodes[n_start]
                p_end = model.nodes[n_end]

                if code == 288:
                    # 直管
                    # NOTE:
                    # 仅靠两端点无法唯一确定截面“扭转角”，这里只是给出一个
                    # **确定且连续(尽量最小扭转)** 的参考方向传播规则。
                    # 旧版实现当管轴 ex 与 seed_up 平行(例如竖直管)时会出现
                    # 投影为零向量导致 normalize 失败。
                    try:
                        ex = _normalize(p_end - p_start)
                    except ValueError:
                        # 退化单元(长度≈0)，跳过避免整个读入崩溃
                        visited.add(eid)
                        continue

                    # 1) 优先沿用上游 ez_in 在法平面内的投影
                    ez = _project_to_normal_plane(np.asarray(ez_in, dtype=float), ex)

                    # 2) 若退化：优先做“并行运输/最小旋转”修复
                    #    旧版(以及上一版 hotfix)在 ex 与 ez_in (或 seed_up) 平行时只能
                    #    选一个任意 up 向量，可能引入不必要的 "phi=0" 跳变。
                    #    这里利用上一个单元的轴向 ex_prev，把 ez_in 随同最小旋转
                    #    从 ex_prev 运输到 ex，然后再投影到法平面内。
                    if float(np.linalg.norm(ez)) < 1e-10 and prev_eid is not None:
                        try:
                            # prev element axis along the traversal direction (prev -> node)
                            eprev = model.elements.get(prev_eid)
                            if eprev is not None and len(eprev.nodes) >= 2:
                                pnode = model.nodes[node]
                                a0, a1 = eprev.nodes[0], eprev.nodes[1]
                                other = a1 if node == a0 else (a0 if node == a1 else None)
                                if other is not None:
                                    ex_prev = _normalize(pnode - model.nodes[other])

                                    # Rotation matrix that maps ex_prev -> ex (minimal rotation)
                                    u = _normalize(ex_prev)
                                    v = _normalize(ex)
                                    c = float(np.dot(u, v))
                                    # clamp for safety
                                    c = max(-1.0, min(1.0, c))
                                    if c > 1.0 - 1e-12:
                                        R = np.eye(3, dtype=float)
                                    elif c < -1.0 + 1e-12:
                                        # 180° turn: choose any axis perpendicular to u
                                        axis = _normalize(np.cross(u, _pick_up_vector(u)))
                                        ang = math.pi
                                        K = np.array(
                                            [
                                                [0.0, -axis[2], axis[1]],
                                                [axis[2], 0.0, -axis[0]],
                                                [-axis[1], axis[0], 0.0],
                                            ],
                                            dtype=float,
                                        )
                                        R = (
                                            np.eye(3, dtype=float)
                                            + math.sin(ang) * K
                                            + (1.0 - math.cos(ang)) * (K @ K)
                                        )
                                    else:
                                        axis = np.cross(u, v)
                                        s = float(np.linalg.norm(axis))
                                        axis = axis / s
                                        ang = math.atan2(s, c)
                                        K = np.array(
                                            [
                                                [0.0, -axis[2], axis[1]],
                                                [axis[2], 0.0, -axis[0]],
                                                [-axis[1], axis[0], 0.0],
                                            ],
                                            dtype=float,
                                        )
                                        R = (
                                            np.eye(3, dtype=float)
                                            + math.sin(ang) * K
                                            + (1.0 - math.cos(ang)) * (K @ K)
                                        )

                                    ez_rot = R @ _normalize(np.asarray(ez_in, dtype=float))
                                    ez = _project_to_normal_plane(ez_rot, ex)
                        except Exception:
                            # fall back to other strategies below
                            pass

                    # 3) 若仍退化：改用 seed_up
                    if float(np.linalg.norm(ez)) < 1e-10:
                        ez = _project_to_normal_plane(seed_up, ex)

                    # 4) 若仍退化(例如 ex 平行 seed_up)，用与 ex 不平行的 up
                    if float(np.linalg.norm(ez)) < 1e-10:
                        up = _pick_up_vector(ex)
                        ez = _project_to_normal_plane(up, ex)

                    # 4) 最后兜底：用叉乘构造任意垂直向量
                    if float(np.linalg.norm(ez)) < 1e-12:
                        tmp = np.array([1.0, 0.0, 0.0], dtype=float)
                        if abs(float(np.dot(tmp, ex))) > 0.9:
                            tmp = np.array([0.0, 1.0, 0.0], dtype=float)
                        ez = np.cross(ex, tmp)

                    ez = _normalize(ez)

                    ref_map[eid] = ez
                    visited.add(eid)
                    stack.append((n_end, eid, ez))

                elif code == 290:
                    # 弯头（假设第三个节点是中点）
                    if len(e.nodes) != 3:
                        visited.add(eid)
                        continue

                    mid = e.nodes[2]
                    p_mid = model.nodes[mid]

                    # 以 (start,end,mid) 排列传入几何
                    try:
                        # 先用你的弯头函数来判断是否需要 swap
                        _ = _derive_pgl_elbow_seg3(
                            p_start, p_end, p_mid, center=None, ref_dir=ez_in
                        )
                        # 若不抛异常则 OK
                        # 对弯头来说：沿弯头传播时，用 b 作为下游 ez_out
                        b = _normalize(np.cross(p_mid - p_start, p_end - p_start))
                        if float(np.dot(b, _normalize(ez_in))) < 0.0:
                            b = -b

                        ref_map[eid] = _normalize(ez_in)  # 用于弯头内 b 符号判定
                        visited.add(eid)
                        stack.append((n_end, eid, b))
                    except ValueError:
                        # 需要 swap 端点：交换 start/end 再试
                        try:
                            _ = _derive_pgl_elbow_seg3(
                                p_end, p_start, p_mid, center=None, ref_dir=ez_in
                            )
                            b = _normalize(np.cross(p_mid - p_end, p_start - p_end))
                            if float(np.dot(b, _normalize(ez_in))) < 0.0:
                                b = -b

                            ref_map[eid] = _normalize(ez_in)
                            visited.add(eid)
                            stack.append((n_end, eid, b))
                        except Exception:
                            visited.add(eid)
                            continue

    return ref_map


_RE_NUMOFF = re.compile(r"^NUMOFF\s*,\s*([A-Z]+)\s*,\s*([+-]?\d+)")
_RE_ET = re.compile(r"^ET\s*,\s*(\d+)\s*,\s*(\d+)")
_RE_NBLOCK = re.compile(r"^NBLOCK\s*,")
_RE_EBLOCK = re.compile(r"^EBLOCK\s*,")
_RE_MPDATA = re.compile(r"^MPDATA\s*,")
_RE_SECTYPE = re.compile(r"^SECTYPE\s*,")
_RE_SECDATA = re.compile(r"^SECDATA\s*,")
_RE_D = re.compile(r"^D\s*,", re.IGNORECASE)
_RE_F = re.compile(r"^F\s*,", re.IGNORECASE)
_RE_SFE = re.compile(r"^SFE\s*,", re.IGNORECASE)
_RE_TB = re.compile(r"^TB\s*,", re.IGNORECASE)
_RE_TBDAT = re.compile(r"^TBDAT\s*,", re.IGNORECASE)


def _split_tokens(line: str) -> List[str]:
    """Split a CDB data line into tokens.

    Works for both comma-separated and fixed-width-with-spaces lines.
    """
    # Replace commas with spaces, then split.
    return [t for t in re.split(r"[\s,]+", line.strip()) if t]


def _parse_ints_from_line(line: str) -> List[int]:
    toks = _split_tokens(line)
    out: List[int] = []
    for t in toks:
        # ignore non-integer tokens
        if re.fullmatch(r"[+-]?\d+", t):
            out.append(int(t))
    return out


def _parse_floats_from_line(line: str) -> List[float]:
    toks = _split_tokens(line)
    out: List[float] = []
    for t in toks:
        # Keep floats and ints (as floats) for sections/materials.
        if re.fullmatch(r"[+-]?(\d+(\.\d*)?|\.\d+)([Ee][+-]?\d+)?", t):
            out.append(float(t))
    return out


def _default_tk(nb_node: int, theta_elbow: float) -> np.ndarray:
    """Default tk consistent with your mapping theta(xi)=(1+xi)*theta/2."""
    if nb_node == 3:
        xi_nodes = np.array([-1.0, 1.0, 0.0], dtype=float)
    elif nb_node == 4:
        xi_nodes = np.array([-1.0, 1.0, -1.0 / 3.0, 1.0 / 3.0], dtype=float)
    else:
        raise ValueError("nb_node must be 3 or 4")
    return ((1.0 + xi_nodes) * float(theta_elbow) / 2.0).astype(float)

# --- Base/orientation helpers -------------------------------------------------

def _normalize(v: np.ndarray, eps: float = 1e-14) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < eps:
        raise ValueError(f"Cannot normalize near-zero vector (norm={n:g}).")
    return v / n
def _project_to_normal_plane(v: np.ndarray, ex: np.ndarray) -> np.ndarray:
    """Project vector v onto the plane normal to ex."""
    return v - float(np.dot(v, ex)) * ex
def _estimate_model_plane_normal(nodes: Dict[int, np.ndarray]) -> np.ndarray:
    """
    若模型基本共面，用最小二乘拟合平面法向作为全局 ref_dir。
    返回单位向量 n（方向正负无所谓，但必须全模型一致）。
    """
    pts = np.vstack(list(nodes.values())).astype(float)
    c = pts.mean(axis=0)
    A = pts - c
    # SVD 最小奇异向量对应法向
    _, _, vt = np.linalg.svd(A, full_matrices=False)
    n = vt[-1]
    # Fix sign deterministically to avoid random flip from SVD
    # Prefer n·Z >= 0, otherwise use Y, otherwise X
    if abs(n[2]) > 1e-12:
        if n[2] < 0.0:
            n = -n
    elif abs(n[1]) > 1e-12:
        if n[1] < 0.0:
            n = -n
    else:
        if n[0] < 0.0:
            n = -n

    return _normalize(n)


def _pick_up_vector(ex: np.ndarray) -> np.ndarray:
    # Choose a reference 'up' that is not (almost) parallel to ex.
    up = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(ex, up))) > 0.9:
        up = np.array([0.0, 1.0, 0.0])
    return up


def _axes_to_pgl(ex: np.ndarray, ey: np.ndarray, ez: np.ndarray) -> np.ndarray:
    # R = [ex ey ez] maps local -> global (columns are local axes in global coords)
    # pgl = R^T maps global -> local (what Code_Aster stores in PCAORIE)
    R = np.column_stack([ex, ey, ez])
    return R.T


def _derive_pgl_straight(
    p1: np.ndarray,
    p2: np.ndarray,
    ref_dir: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Straight pipe local basis consistent with your B-matrix convention.

    axis0 (ex): pipe axis
    axis2 (ez): phi=0 direction (projection of ref_dir onto cross-section plane)
    axis1 (ey): completes RH frame, ey = ez x ex
    """
    ex = _normalize(p2 - p1)

    if ref_dir is None:
        ref_dir = np.array([0.0, 0.0, 1.0], dtype=float)
    else:
        ref_dir = _normalize(np.asarray(ref_dir, dtype=float))

    # phi=0 direction = projection of ref_dir onto plane normal to ex
    ez = _project_to_normal_plane(ref_dir, ex)

    # Degenerate only if ex parallel ref_dir (shouldn't happen for planar ref_dir)
    if float(np.linalg.norm(ez)) < 1e-10:
        cands = [
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
        ]
        dots = [abs(float(np.dot(_normalize(c), ex))) for c in cands]
        c = cands[int(np.argmin(dots))]
        ez = _project_to_normal_plane(c, ex)

    ez = _normalize(ez)
    ey = _normalize(np.cross(ez, ex))
    ez = _normalize(np.cross(ex, ey))  # re-orthonormalize

    return _axes_to_pgl(ex, ey, ez)





def _derive_pgl_elbow_seg3(
    p1: np.ndarray,
    p2: np.ndarray,
    p3: np.ndarray,
    *,
    center: Optional[np.ndarray] = None,
    ref_dir: Optional[np.ndarray] = None,
) -> np.ndarray:

    """
    Build pgl_nodes for elbow (SEG3) with axis order consistent with beamB_new.py:
      axis0: tangent t (theta increases)
      axis1: in-plane normal n (points to curvature center)
      axis2: binormal b (plane normal, constant along arc)
    pgl = R^T where R=[t n b] columns in global.
    """
    if center is None:
        center, _ = _circumcenter_3d(p1, p2, p3)

    # plane normal (binormal candidate)
    b = _normalize(np.cross(p3 - p1, p2 - p1))
    # --- NEW: force b aligned with ref_dir to ensure phi=0 continuity ---
    if ref_dir is not None:
        ref = _normalize(np.asarray(ref_dir, dtype=float))
        if float(np.dot(b, ref)) < 0.0:
            b = -b

    # choose sign of b so that tangent at node1 points towards mid node p3
    n1 = _normalize(p1 - center)  # OUTWARD
    t1 = _normalize(np.cross(n1, b))
    if float(np.dot(t1, p3 - p1)) < 0.0:
        # b 不能再翻（否则破坏与 ref_dir 的一致），交给外层交换端点
        raise ValueError("Elbow tangent opposite to node order: swap end nodes.")


    def pgl_at(p: np.ndarray) -> np.ndarray:
        n = _normalize(p - center)  # axis1: OUTWARD (matches R + r*sin(phi))
        t = _normalize(np.cross(n, b))  # axis0: tangent

        bb = _normalize(b)                 # axis2: plane normal
        return _axes_to_pgl(t, n, bb)

    return np.stack([pgl_at(p1), pgl_at(p2), pgl_at(p3)], axis=0)




def _circumcenter_3d(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> Tuple[np.ndarray, float]:
    """Circumcenter of the circle through 3 non-collinear points in 3D.

    Returns (center, radius).
    Raises ValueError if points are nearly collinear.
    """
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)
    p3 = np.asarray(p3, dtype=float)

    v1 = p2 - p1
    v2 = p3 - p1
    n = np.cross(v1, v2)
    nn = float(np.linalg.norm(n))
    if nn < 1e-12:
        raise ValueError("points are collinear or too close")

    e1 = v1 / float(np.linalg.norm(v1))
    e3 = n / nn
    e2 = np.cross(e3, e1)

    # 2D coordinates in the plane basis (e1,e2)
    b = np.array([np.dot(v1, e1), np.dot(v1, e2)], dtype=float)
    c = np.array([np.dot(v2, e1), np.dot(v2, e2)], dtype=float)

    bx, by = float(b[0]), float(b[1])
    cx, cy = float(c[0]), float(c[1])

    d = 2.0 * (bx * cy - by * cx)
    if abs(d) < 1e-14:
        raise ValueError("degenerate triangle")

    b2 = bx * bx + by * by
    c2 = cx * cx + cy * cy

    ux = (b2 * cy - c2 * by) / d
    uy = (c2 * bx - b2 * cx) / d

    center = p1 + ux * e1 + uy * e2
    radius = float(np.linalg.norm(center - p1))
    return center, radius


def _arc_theta(p1: np.ndarray, p2: np.ndarray, center: np.ndarray) -> float:
    """Angle between radii (center->p1) and (center->p2), in [0,pi]."""
    u = p1 - center
    v = p2 - center
    du = float(np.linalg.norm(u))
    dv = float(np.linalg.norm(v))
    if du < 1e-14 or dv < 1e-14:
        return 0.0
    dot = float(np.dot(u, v) / (du * dv))
    dot = max(-1.0, min(1.0, dot))
    # More stable than acos alone:
    cr = np.cross(u, v)
    s = float(np.linalg.norm(cr) / (du * dv))
    return float(math.atan2(s, dot))


# -------------------------------
# Main parser
# -------------------------------


def read_cdb(path: str) -> CDBModel:
    """Read an ANSYS ASCII CDB file and return a parsed model."""

    numoff = NumOff()
    etypes: Dict[int, int] = {}
    nodes: Dict[int, np.ndarray] = {}
    elements: Dict[int, Element] = {}
    materials: Dict[int, Material] = {}
    sections: Dict[int, SectionPipe] = {}
    bcs: Dict[int, Dict[str, float]] = {}
    nodal_loads: Dict[int, Dict[str, float]] = {}
    surface_loads: List[SurfaceLoad] = []
    pending_sfe: Optional[Tuple[int, int, str, Optional[int]]] = None  # (eid, face, label, kcn)

    current_section_id: Optional[int] = None

    # Track active TB material model blocks (e.g. TB,BISO ... followed by TBDAT ...)
    # We only parse the simplest bilinear isotropic hardening (BISO) case for now.
    current_tb_type: Optional[str] = None
    current_tb_mat_id: Optional[int] = None

    in_nblock = False
    in_eblock = False
    skip_next_format_line = False
    ebuf: List[int] = []

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip("\n")
            s = line.strip()
            if not s:
                continue
            # If previous line was SFE header, the next non-empty line is its numeric payload
            if pending_sfe is not None:
                if s.startswith("!"):  # comment line
                    continue
                fvals = _parse_floats_from_line(s)
                if fvals:
                    eid, face, lab, kcn = pending_sfe
                    pmain = float(fvals[0]) if (lab.upper() == "PRES" and len(fvals) > 0) else None
                    surface_loads.append(
                        SurfaceLoad(
                            elem_id=eid,
                            face=face,
                            label=lab,
                            values=[float(v) for v in fvals],
                            kcn=kcn,
                            pressure=pmain,
                        )
                    )
                    pending_sfe = None
                    continue

                # if the line isn't numeric, fall through (and keep pending_sfe)

            # NUMOFF
            m = _RE_NUMOFF.match(s)
            if m:
                what = m.group(1).upper()
                off = int(m.group(2))
                if what == "NODE":
                    numoff = NumOff(node=off, elem=numoff.elem, mat=numoff.mat, secn=numoff.secn, etype=numoff.etype, real=numoff.real)
                elif what == "ELEM":
                    numoff = NumOff(node=numoff.node, elem=off, mat=numoff.mat, secn=numoff.secn, etype=numoff.etype, real=numoff.real)
                elif what == "MAT":
                    numoff = NumOff(node=numoff.node, elem=numoff.elem, mat=off, secn=numoff.secn, etype=numoff.etype, real=numoff.real)
                elif what == "SECN":
                    numoff = NumOff(node=numoff.node, elem=numoff.elem, mat=numoff.mat, secn=off, etype=numoff.etype, real=numoff.real)
                elif what == "TYPE":
                    numoff = NumOff(node=numoff.node, elem=numoff.elem, mat=numoff.mat, secn=numoff.secn, etype=off, real=numoff.real)
                elif what == "REAL":
                    numoff = NumOff(node=numoff.node, elem=numoff.elem, mat=numoff.mat, secn=numoff.secn, etype=numoff.etype, real=off)
                continue

            # Element type table
            m = _RE_ET.match(s)
            if m:
                tid = int(m.group(1)) + numoff.etype
                code = int(m.group(2))
                etypes[tid] = code
                continue

            # Section
            if _RE_SECTYPE.match(s):
                toks = _split_tokens(s)
                # SECTYPE, secid, PIPE, , BEND/STRAI...
                if len(toks) >= 2:
                    current_section_id = int(toks[1]) + numoff.secn
                continue

            if _RE_SECDATA.match(s) and current_section_id is not None:
                vals = _parse_floats_from_line(s)
                if len(vals) >= 2:
                    do = float(vals[0])
                    tw = float(vals[1])
                    sections[current_section_id] = SectionPipe(
                        sec_id=current_section_id,
                        outside_diameter=do,
                        thickness=tw,
                        raw=[float(v) for v in vals],
                    )
                continue

            # Material properties
            if _RE_MPDATA.match(s):
                toks = _split_tokens(s)
                # Typical:
                # MPDATA, R5.0, 1, EX, 1, 1, 200000.0,
                # Find the property token (EX/NUXY/ALPX...) and the material id token.
                # This is robust enough for your files.
                prop = None
                mat_id = None
                val = None
                # prop is often the 4th token
                if len(toks) >= 4:
                    prop = toks[3].upper()
                # mat id is often the 5th token
                if len(toks) >= 5 and re.fullmatch(r"[+-]?\d+", toks[4]):
                    mat_id = int(toks[4]) + numoff.mat
                # value is the last numeric token
                fvals = _parse_floats_from_line(s)
                if fvals:
                    val = float(fvals[-1])
                if prop and (mat_id is not None) and (val is not None):
                    if mat_id not in materials:
                        materials[mat_id] = Material(mat_id=mat_id, props={})
                    materials[mat_id].props[prop] = val
                continue

            # ----------------------------------------------------
            # Plasticity (basic): TB,BISO + TBDAT (bilinear isotropic)
            # ----------------------------------------------------
            # Example in CDB:
            #   TB,BISO,       1,   1
            #   TBTEM,  0.0,   1
            #   TBDAT,  1,  25.0,  100000.0,
            # We store:
            #   SIGY0 = yield stress
            #   ETAN  = tangent modulus (uniaxial) after yield
            if _RE_TB.match(s):
                toks = _split_tokens(s)
                # TB, BISO, MAT, ...
                if len(toks) >= 3:
                    tb_type = toks[1].upper()
                    if tb_type == "BISO" and re.fullmatch(r"[+-]?\d+", toks[2]):
                        current_tb_type = "BISO"
                        current_tb_mat_id = int(toks[2]) + numoff.mat
                    else:
                        current_tb_type = None
                        current_tb_mat_id = None
                continue

            if _RE_TBDAT.match(s) and current_tb_type == "BISO" and (current_tb_mat_id is not None):
                fvals = _parse_floats_from_line(s)
                # Usually: [index, sigy, Etan, ...]
                if len(fvals) >= 3:
                    sigy0 = float(fvals[1])
                    etan = float(fvals[2])
                    mid = int(current_tb_mat_id)
                    if mid not in materials:
                        materials[mid] = Material(mat_id=mid, props={})
                    materials[mid].props["SIGY0"] = sigy0
                    materials[mid].props["ETAN"] = etan
                continue
            # -------------------------
            # Constraints: D, node, DOF, value, ...
            # -------------------------
            if _RE_D.match(s):
                toks = _split_tokens(s)
                # D, NODE, LAB, VALUE, ...
                if len(toks) >= 4 and re.fullmatch(r"[+-]?\d+", toks[1]):
                    nid = int(toks[1]) + numoff.node
                    lab = toks[2].upper()
                    try:
                        val = float(toks[3])
                    except Exception:
                        val = 0.0

                    if nid not in bcs:
                        bcs[nid] = {}

                    if lab == "ALL":
                        for dof in DOF6:
                            bcs[nid][dof] = val
                    else:
                        bcs[nid][lab] = val
                continue

            # -------------------------
            # Nodal loads: F, node, Lab, value, ...
            # -------------------------
            if _RE_F.match(s):
                toks = _split_tokens(s)
                # F, NODE, LAB, VALUE, ...
                if len(toks) >= 4 and re.fullmatch(r"[+-]?\d+", toks[1]):
                    nid = int(toks[1]) + numoff.node
                    lab = toks[2].upper()
                    try:
                        val = float(toks[3])
                    except Exception:
                        val = 0.0

                    if nid not in nodal_loads:
                        nodal_loads[nid] = {}
                    nodal_loads[nid][lab] = nodal_loads[nid].get(lab, 0.0) + val
                continue
            # -------------------------
            # Element face loads: SFE, EID, FACE, LAB, KCN, ...
            # Followed by a numeric line (often 4 floats) in CDB exports.
            # -------------------------
            if _RE_SFE.match(s):
                toks = _split_tokens(s)
                # SFE, EID, FACE, LAB, (optional) KCN, ...
                if len(toks) >= 4 and re.fullmatch(r"[+-]?\d+", toks[1]) and re.fullmatch(r"[+-]?\d+", toks[2]):
                    eid = int(toks[1]) + numoff.elem
                    face = int(toks[2])
                    lab = toks[3].upper()

                    kcn = None
                    if len(toks) >= 5 and re.fullmatch(r"[+-]?\d+", toks[4]):
                        kcn = int(toks[4])

                    # Try payload already present on the same line (rare in your models)
                    payload: List[float] = []
                    for t in toks[5:]:
                        if re.fullmatch(r"[+-]?(\d+(\.\d*)?|\.\d+)([Ee][+-]?\d+)?", t):
                            payload.append(float(t))

                    if payload:
                        pmain = float(payload[0]) if (lab == "PRES" and len(payload) > 0) else None
                        surface_loads.append(
                            SurfaceLoad(
                                elem_id=eid,
                                face=face,
                                label=lab,
                                values=payload,
                                kcn=kcn,
                                pressure=pmain,
                            )
                        )
                        pending_sfe = None
                    else:
                        # Most common: numeric payload in the next line(s)
                        pending_sfe = (eid, face, lab, kcn)
                continue

            # NBLOCK start
            if _RE_NBLOCK.match(s):
                in_nblock = True
                skip_next_format_line = True
                continue

            # EBLOCK start
            if _RE_EBLOCK.match(s):
                in_eblock = True
                ebuf = []
                skip_next_format_line = True
                continue

            # Inside NBLOCK
            if in_nblock:
                if skip_next_format_line:
                    # format line like (3i9,6e21.13e3)
                    skip_next_format_line = False
                    continue
                # NBLOCK ends either with a -1 line or with a control line like N,R5.3,...
                if s.startswith("-1") or s.startswith("N,"):
                    in_nblock = False
                    continue

                toks = _split_tokens(s)
                if len(toks) < 4:
                    continue

                # Node id is first integer
                if not re.fullmatch(r"[+-]?\d+", toks[0]):
                    continue
                nid = int(toks[0]) + numoff.node

                # After the 3 integer columns, remaining are coordinates (may omit trailing zeros)
                coords = []
                for t in toks[3:]:
                    if re.fullmatch(r"[+-]?(\d+(\.\d*)?|\.\d+)([Ee][+-]?\d+)?", t):
                        coords.append(float(t))

                # Some exports omit 0 values; pad to xyz
                x = coords[0] if len(coords) >= 1 else 0.0
                y = coords[1] if len(coords) >= 2 else 0.0
                z = coords[2] if len(coords) >= 3 else 0.0
                nodes[nid] = np.array([x, y, z], dtype=float)
                continue

            # Inside EBLOCK
            if in_eblock:
                if skip_next_format_line:
                    # sometimes format line present, sometimes not
                    if s.startswith("("):
                        skip_next_format_line = False
                        continue
                    skip_next_format_line = False
                    # fallthrough to parse this line as data

                if s.startswith("-1"):
                    # flush any leftover buffer (should be empty)
                    in_eblock = False
                    ebuf = []
                    continue

                # Accumulate ints and parse records from buffer
                ebuf.extend(_parse_ints_from_line(s))

                # Record structure used by your files:
                # [mat, type, real, sec, esys, 0,0,0, nn, 0, eid, n1..n_nn]
                while len(ebuf) >= 11:
                    nn = int(ebuf[8])
                    rec_len = 11 + nn
                    if len(ebuf) < rec_len:
                        break
                    rec = ebuf[:rec_len]
                    ebuf = ebuf[rec_len:]

                    mat_id = int(rec[0]) + numoff.mat
                    type_id = int(rec[1]) + numoff.etype
                    real_id = int(rec[2]) + numoff.real
                    sec_id = int(rec[3]) + numoff.secn
                    elem_id = int(rec[10]) + numoff.elem
                    conn = [int(n) + numoff.node for n in rec[11:11 + nn]]

                    elements[elem_id] = Element(
                        elem_id=elem_id,
                        mat_id=mat_id,
                        type_id=type_id,
                        real_id=real_id,
                        sec_id=sec_id,
                        nodes=conn,
                        esys=int(rec[4]),
                    )
                continue
    # --- Derive a compact map for internal pressure (PRES) ---
    # element -> face -> p (scalar). Use the first payload value as main magnitude.
    # If multiple SFE(PRES) exist for same (elem, face), the last one wins.
    pressure_loads: Dict[int, Dict[int, float]] = {}
    for sl in surface_loads:
        if sl.label.upper() != "PRES":
            continue
        if not sl.values:
            continue
        pressure_loads.setdefault(int(sl.elem_id), {})[int(sl.face)] = float(sl.values[0])

    return CDBModel(
        path=path,
        numoff=numoff,
        etypes=etypes,
        nodes=nodes,
        elements=elements,
        materials=materials,
        sections=sections,
        bcs=bcs,
        nodal_loads=nodal_loads,
        surface_loads=surface_loads,
        pressure_loads=pressure_loads,
    )


# -------------------------------
# Build per-element inputs for element_stiffness.py
# -------------------------------


def build_element_inputs(
    model: CDBModel,
    *,
    default_nb_fourier: int = 3,
    default_omega_elbow: float = 0.0,
    assume_seg3_for_290: bool = True,
    straight_ref_dir: Optional[Sequence[float]] = None,
    auto_plane_ref_for_straight: bool = False,
) -> Dict[int, ElementInput]:


    """Create ElementInput for every element in the model.

    Notes
    -----
    - For ELBOW290, this assumes 3-node quadratic arc elements (SEG3) and will
      derive (radiusElbow, thetaElbow) from the circle through its 3 nodes.
    - For PIPE288, it treats the element as straight with 2 nodes.

    The returned ElementInput objects are sufficient to build your `PipeElem`
    except for the inputs listed in this module docstring limitations.

    Parameters
    ----------
    model : CDBModel
        Parsed CDB.
    default_nb_fourier : int
        Not stored in CDB. Kept here for downstream use (not embedded).
    default_omega_elbow : float
        Not stored in CDB. Kept here for downstream use (not embedded).
    assume_seg3_for_290 : bool
        If True, interpret ELBOW290 as 3-node (I,J,K) with the mid node as the
        third connectivity entry.

    Returns
    -------
    Dict[int, ElementInput]
        elem_id -> ElementInput
    """

    out: Dict[int, ElementInput] = {}

    # -------------------------
    # Choose ref_dir strategy
    # -------------------------
    seed_up = np.array([0.0, 0.0, 1.0], dtype=float)

    ref_dir_global: Optional[np.ndarray] = None  # used in coplanar / user-specified mode
    ref_dir_map: Optional[Dict[int, np.ndarray]] = None  # used in 3D transport mode

    if straight_ref_dir is not None:
        # 用户强制给一个全局参考方向（所有单元都用它投影）
        ref_dir_global = _normalize(np.asarray(straight_ref_dir, dtype=float))
    elif auto_plane_ref_for_straight:
        # 共面假设：用全局拟合平面法向（你原来的做法）
        ref_dir_global = _estimate_model_plane_normal(model.nodes)
    else:
        # 3D 非共面：沿管线传播得到每个单元自己的 ref_dir（推荐）
        ref_dir_map = _compute_ref_dir_transport(model, seed_up=seed_up)

    for eid, e in model.elements.items():
        code = model.etypes.get(e.type_id)
        # per-element ref_dir
        if ref_dir_map is not None:
            ref_dir_e = ref_dir_map.get(eid, seed_up)
        else:
            ref_dir_e = ref_dir_global if ref_dir_global is not None else seed_up

        if code is None:
            # Unknown element code; skip.
            continue

        # Material
        mat = model.materials.get(e.mat_id)
        if mat is None or mat.E is None or mat.nu is None:
            # Not enough material data for stiffness
            continue

        # Section
        sec = model.sections.get(e.sec_id)
        if sec is None:
            continue

        # Node coordinates
        xyz_list: List[np.ndarray] = []
        ok = True
        for nid in e.nodes:
            p = model.nodes.get(nid)
            if p is None:
                ok = False
                break
            xyz_list.append(p)
        if not ok:
            continue

        xyz = np.vstack(xyz_list).astype(float)

        # Derive geometry
        if code == 290:  # ELBOW290
            if len(e.nodes) != 3:
                # unexpected
                continue

            p1, p2, p3 = xyz[0], xyz[1], xyz[2]

            # Derive circle geometry; if degenerate, fall back to straight
            try:
                center, radius = _circumcenter_3d(p1, p2, p3)
                theta = _arc_theta(p1, p2, center)
                elem_length = float(radius * theta)
                tk = _default_tk(3, theta) if assume_seg3_for_290 else None
                try:
                    pgl_nodes = _derive_pgl_elbow_seg3(
                        p1, p2, p3, center=center, ref_dir=ref_dir_e
                    )
                    nodes_used = list(e.nodes)
                    xyz_used = xyz
                except ValueError:
                    # swap end nodes (keep mid node as the 3rd one)
                    nodes_used = [e.nodes[1], e.nodes[0], e.nodes[2]]
                    xyz_used = xyz[[1, 0, 2], :]
                    p1s, p2s, p3s = xyz_used[0], xyz_used[1], xyz_used[2]

                    center, radius = _circumcenter_3d(p1s, p2s, p3s)
                    theta = _arc_theta(p1s, p2s, center)
                    elem_length = float(radius * theta)
                    tk = _default_tk(3, theta) if assume_seg3_for_290 else None

                    pgl_nodes = _derive_pgl_elbow_seg3(
                        p1s, p2s, p3s, center=center, ref_dir=ref_dir_e
                    )

                out[eid] = ElementInput(
                    elem_id=eid,
                    ansys_elem_code=code,
                    nodes=nodes_used,
                    xyz=xyz_used,
                    mat_id=e.mat_id,
                    E=float(mat.E),
                    nu=float(mat.nu),
                    sec_id=e.sec_id,
                    outside_diameter=float(sec.outside_diameter),
                    thickness=float(sec.thickness),
                    elem_length=elem_length,
                    radius_elbow=float(radius),
                    theta_elbow=float(theta),
                    tk=tk,
                omega_elbow=float(default_omega_elbow),
                pgl_nodes=pgl_nodes,
                )
            except Exception:
                # treat as straight segment between end nodes
                elem_length = float(np.linalg.norm(p2 - p1))
                pgl_cell = _derive_pgl_straight(p1, p2, ref_dir=ref_dir_e)

                out[eid] = ElementInput(
                    elem_id=eid,
                    ansys_elem_code=code,
                    nodes=list(e.nodes),
                    xyz=xyz,
                    mat_id=e.mat_id,
                    E=float(mat.E),
                    nu=float(mat.nu),
                    sec_id=e.sec_id,
                    outside_diameter=float(sec.outside_diameter),
                    thickness=float(sec.thickness),
                    elem_length=elem_length,
                    pgl_cell=pgl_cell,
                )

        elif code == 288:  # PIPE288
            if len(e.nodes) < 2:
                continue
            p1, p2 = xyz[0], xyz[1]
            elem_length = float(np.linalg.norm(p2 - p1))
            pgl_cell = _derive_pgl_straight(p1, p2, ref_dir=ref_dir_e)

            out[eid] = ElementInput(
                elem_id=eid,
                ansys_elem_code=code,
                nodes=list(e.nodes),
                xyz=xyz,
                mat_id=e.mat_id,
                E=float(mat.E),
                nu=float(mat.nu),
                sec_id=e.sec_id,
                outside_diameter=float(sec.outside_diameter),
                thickness=float(sec.thickness),
                elem_length=elem_length,
                pgl_cell=pgl_cell,
            )

        else:
            # Other element codes: still store what we can (geometry may not match)
            # For now, only store basic connectivity and length between first two nodes.
            if len(e.nodes) >= 2:
                p1, p2 = xyz[0], xyz[1]
                elem_length = float(np.linalg.norm(p2 - p1))
                pgl_cell = _derive_pgl_straight(p1, p2, ref_dir=ref_dir_e)

            else:
                elem_length = 0.0
                pgl_cell = None
            out[eid] = ElementInput(
                elem_id=eid,
                ansys_elem_code=code,
                nodes=list(e.nodes),
                xyz=xyz,
                mat_id=e.mat_id,
                E=float(mat.E),
                nu=float(mat.nu),
                sec_id=e.sec_id,
                outside_diameter=float(sec.outside_diameter),
                thickness=float(sec.thickness),
                elem_length=elem_length,
                pgl_cell=pgl_cell,
            )

    return out


def summarize_unreadable_inputs() -> List[str]:
    """Return a human-readable list of inputs that cannot be read from a CDB."""

    return [
        "nb_fourier (Fourier expansion order): not stored in CDB; choose in your model.",
        "npg, nb_layer, nb_sect (integration controls): not stored in CDB; choose numerically.",
        "Material density, thermal expansion, creep/plastic parameters: only E/nu are read here; extend if needed.",
        "Element/local bases (pgl_cell/pgl_nodes): the CDB may not explicitly store them; this reader derives bases from node coordinates.",
        "  - Straight elements: twist about the pipe axis is not uniquely determined by just two nodes; we pick a default reference up-vector.",
        "  - Elbow290 (SEG3): bases are derived from the arc plane defined by the 3 nodes; extra twist about the tangent (if any) cannot be inferred.",
        "omega_elbow (phi zero-offset): not stored explicitly; default is 0.0 unless you define a convention.",
        "MODI_METRIQUE flag (thickness metric option in Code_Aster terms): not stored in CDB.",
    ]

