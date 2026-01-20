"""csv_to_paraview.py
python csv_to_paraview.py --cdb ELBOW290_PLAST.cdb --csv ELBOW290_PLAST_nodal_ur.csv --out ELBOW290_PLAST_nodal_ur.vtu

Convert a nodal CSV (node_id,x,y,z,UX,UY,UZ,ROTX,ROTY,ROTZ,...) into a
ParaView-readable VTK UnstructuredGrid (*.vtu), reusing element connectivity
from an ANSYS ASCII *.cdb via read_new1.py.

CSV format
----------
This script expects the first 10 columns to be:
    node_id, x, y, z, UX, UY, UZ, ROTX, ROTY, ROTZ
Extra columns (often empty) are ignored.

Output
------
- Geometry: 1D line/polyline cells from the CDB element connectivity.
- PointData arrays:
    U    (3 comps): UX, UY, UZ
    UR   (3 comps): ROTX, ROTY, ROTZ
    U_mag (1 comp): displacement magnitude

ParaView tip
------------
Open the output .vtu in ParaView and use:
    Filters -> Warp By Vector
with vector array "U".

Example
-------
python csv_to_paraview.py --cdb ELBOW290_PLAST.cdb --csv ELBOW290_PLAST_nodal_ur.csv
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Dict, List, Tuple
import xml.etree.ElementTree as ET

import numpy as np

try:
    from read_new1 import read_cdb  # type: ignore
except Exception as exc:  # pragma: no cover
    raise ImportError(
        "Cannot import read_new1.read_cdb. Put this script in the same folder as read_new1.py "+
        "(or ensure your project is on PYTHONPATH)."
    ) from exc


VTK_LINE = 3
VTK_POLY_LINE = 4


def read_nodal_csv(csv_path: Path) -> Dict[int, Tuple[float, float, float, float, float, float]]:
    """Return node_id -> (UX, UY, UZ, ROTX, ROTY, ROTZ)."""
    out: Dict[int, Tuple[float, float, float, float, float, float]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header is None:
            return out
        for row in reader:
            if not row:
                continue
            try:
                nid = int(float(row[0]))
            except Exception:
                continue
            # The file may contain trailing empty columns; only take first 10
            # columns if present.
            def _get(i: int, default: float = 0.0) -> float:
                if i >= len(row) or row[i] == "":
                    return default
                try:
                    return float(row[i])
                except Exception:
                    return default

            ux = _get(4)
            uy = _get(5)
            uz = _get(6)
            rx = _get(7)
            ry = _get(8)
            rz = _get(9)
            out[nid] = (ux, uy, uz, rx, ry, rz)
    return out


def build_points_and_cells(model) -> Tuple[np.ndarray, List[List[int]], List[int], List[int]]:
    """Build (points, cell_point_ids, cell_types, cell_elem_ids).

    points: (N,3)
    cell_point_ids: list of per-cell lists of point indices (0-based)
    cell_types: list of VTK cell type codes (len = nCells)
    cell_elem_ids: element ids (len = nCells)
    """
    node_ids_sorted = sorted(int(n) for n in model.nodes.keys())
    node_id_to_idx = {nid: i for i, nid in enumerate(node_ids_sorted)}

    pts = np.vstack([np.asarray(model.nodes[nid], dtype=float) for nid in node_ids_sorted])

    cell_conn: List[List[int]] = []
    cell_types: List[int] = []
    cell_elem_ids: List[int] = []

    for eid, e in model.elements.items():
        conn = [int(n) for n in e.nodes]
        # Skip elements whose nodes are missing from nodes table
        if any(nid not in node_id_to_idx for nid in conn):
            continue

        # For 3/4-node quadratic/cubic line elements, make a polyline with
        # a consistent geometric order.
        if len(conn) == 2:
            ordered = conn
            ctype = VTK_LINE
        elif len(conn) == 3:
            # ANSYS quadratic line typically stores [end1, end2, mid]
            ordered = [conn[0], conn[2], conn[1]]
            ctype = VTK_POLY_LINE
        elif len(conn) == 4:
            # Typical order: [end1, end2, inner1, inner2]
            ordered = [conn[0], conn[2], conn[3], conn[1]]
            ctype = VTK_POLY_LINE
        else:
            ordered = conn
            ctype = VTK_POLY_LINE if len(conn) > 2 else VTK_LINE

        cell_conn.append([node_id_to_idx[nid] for nid in ordered])
        cell_types.append(ctype)
        cell_elem_ids.append(int(eid))

    return pts, cell_conn, cell_types, cell_elem_ids


def _set_text_da(parent: ET.Element, *, name: str, dtype: str, ncomp: int, data: np.ndarray) -> None:
    """Create a DataArray under parent with ASCII data."""
    da = ET.SubElement(parent, "DataArray")
    da.set("type", dtype)
    da.set("Name", name)
    if ncomp != 1:
        da.set("NumberOfComponents", str(ncomp))
    da.set("format", "ascii")

    flat = data.reshape(-1)
    # IMPORTANT: for integer DataArrays, VTK expects integer tokens (e.g. "21"),
    # not float-like tokens (e.g. "21.0"). Writing "21.0" with type Int32 can
    # make ParaView stop reading early and complain that the array is too short.
    is_int = str(dtype).lower().startswith("int") or str(dtype).lower().startswith("uint")

    parts: List[str] = []
    if is_int:
        for v in flat.tolist():
            parts.append(str(int(v)))
    else:
        for v in flat.tolist():
            parts.append(repr(float(v)))
    da.text = " ".join(parts)


def write_vtu(
    out_path: Path,
    points: np.ndarray,
    cell_conn: List[List[int]],
    cell_types: List[int],
    point_data: Dict[str, Tuple[np.ndarray, int]],
    cell_data: Dict[str, Tuple[np.ndarray, int]] | None = None,
) -> None:
    """Write an ASCII .vtu unstructured grid."""
    n_points = int(points.shape[0])
    n_cells = int(len(cell_conn))

    # Cells: connectivity + offsets
    connectivity: List[int] = []
    offsets: List[int] = []
    cursor = 0
    for pts in cell_conn:
        connectivity.extend(int(i) for i in pts)
        cursor += len(pts)
        offsets.append(cursor)

    vtk_file = ET.Element("VTKFile")
    vtk_file.set("type", "UnstructuredGrid")
    vtk_file.set("version", "0.1")
    vtk_file.set("byte_order", "LittleEndian")

    ug = ET.SubElement(vtk_file, "UnstructuredGrid")
    piece = ET.SubElement(ug, "Piece")
    piece.set("NumberOfPoints", str(n_points))
    piece.set("NumberOfCells", str(n_cells))

    # Points
    points_el = ET.SubElement(piece, "Points")
    _set_text_da(points_el, name="Points", dtype="Float64", ncomp=3, data=np.asarray(points, dtype=float))

    # Cells
    cells_el = ET.SubElement(piece, "Cells")
    _set_text_da(cells_el, name="connectivity", dtype="Int32", ncomp=1, data=np.asarray(connectivity, dtype=np.int32))
    _set_text_da(cells_el, name="offsets", dtype="Int32", ncomp=1, data=np.asarray(offsets, dtype=np.int32))
    _set_text_da(cells_el, name="types", dtype="UInt8", ncomp=1, data=np.asarray(cell_types, dtype=np.uint8))

    # PointData
    pd_el = ET.SubElement(piece, "PointData")
    for name, (arr, ncomp) in point_data.items():
        _set_text_da(pd_el, name=name, dtype="Float64", ncomp=ncomp, data=np.asarray(arr, dtype=float))

    # CellData
    if cell_data:
        cd_el = ET.SubElement(piece, "CellData")
        for name, (arr, ncomp) in cell_data.items():
            _set_text_da(cd_el, name=name, dtype="Int32" if arr.dtype.kind in "iu" else "Float64", ncomp=ncomp, data=arr)

    tree = ET.ElementTree(vtk_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(out_path, encoding="utf-8", xml_declaration=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert nodal CSV to ParaView VTU using CDB connectivity")
    ap.add_argument("--cdb", required=True, help="ANSYS ASCII *.cdb")
    ap.add_argument("--csv", required=True, help="nodal CSV with UX..ROTZ")
    ap.add_argument("--out", default=None, help="output .vtu path (default: <csv_stem>.vtu)")
    ap.add_argument("--deformed", action="store_true", help="write deformed coordinates (Points + scale*U)")
    ap.add_argument("--scale", type=float, default=1.0, help="scale for --deformed (default 1.0)")
    args = ap.parse_args()

    cdb_path = Path(args.cdb)
    csv_path = Path(args.csv)
    out_path = Path(args.out) if args.out else csv_path.with_suffix(".vtu")

    model = read_cdb(str(cdb_path))
    nodal = read_nodal_csv(csv_path)

    points, cell_conn, cell_types, cell_elem_ids = build_points_and_cells(model)

    # Build point arrays aligned with points ordering (sorted node ids)
    node_ids_sorted = sorted(int(n) for n in model.nodes.keys())
    n_points = len(node_ids_sorted)

    U = np.zeros((n_points, 3), dtype=float)
    UR = np.zeros((n_points, 3), dtype=float)

    missing = 0
    for i, nid in enumerate(node_ids_sorted):
        v = nodal.get(nid)
        if v is None:
            missing += 1
            continue
        ux, uy, uz, rx, ry, rz = v
        U[i, :] = (ux, uy, uz)
        UR[i, :] = (rx, ry, rz)

    U_mag = np.sqrt((U ** 2).sum(axis=1)).reshape((-1, 1))

    if args.deformed:
        points = points + float(args.scale) * U

    point_data = {
        "U": (U, 3),
        "UR": (UR, 3),
        "U_mag": (U_mag, 1),
    }
    cell_data = {
        # 1 scalar per cell
        "elem_id": (np.asarray(cell_elem_ids, dtype=np.int32), 1),
    }

    write_vtu(out_path, points, cell_conn, cell_types, point_data, cell_data)

    print("Wrote:", out_path)
    print("Points:", n_points, "Cells:", len(cell_conn))
    if missing:
        print(f"[WARN] {missing} nodes in CDB had no row in CSV; filled with zeros.")


if __name__ == "__main__":
    main()
