"""bc_load.py

Build global load vectors and Dirichlet boundary conditions.

This project assembles a global stiffness matrix K where each *node* owns a
contiguous DOF block of size ``bs = 9 + 6*(nb_fourier-1)``.

ANSYS CDB nodal constraints (D) and nodal loads (F) generally refer to the
classic 6 beam DOFs only. Therefore, by default this module maps:

  Constraints labels: UX UY UZ ROTX ROTY ROTZ (and ALL)
  Load labels       : FX FY FZ MX MY MZ

onto the first 6 DOFs of each node block:

  0 UX, 1 UY, 2 UZ, 3 ROTX, 4 ROTY, 5 ROTZ

If you later decide to constrain or load additional (shell/Fourier) DOFs,
extend `DOF_INDEX_IN_BLOCK` accordingly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

# First-6 DOFs in the per-node block.
DOF_INDEX_IN_BLOCK: Dict[str, int] = {
    "UX": 0,
    "UY": 1,
    "UZ": 2,
    "ROTX": 3,
    "ROTY": 4,
    "ROTZ": 5,
}

# ANSYS nodal load labels -> displacement DOF name.
LOAD_LABEL_TO_DOF: Dict[str, str] = {
    "FX": "UX",
    "FY": "UY",
    "FZ": "UZ",
    "MX": "ROTX",
    "MY": "ROTY",
    "MZ": "ROTZ",
}


def dof_id(node_id: int, dof_label: str, *, node_to_base: Mapping[int, int]) -> int:
    """Return global dof index for a given node and dof label.

    Parameters
    ----------
    node_id:
        Physical node id (same as in CDB after NUMOFF offsets have been applied
        by the reader).
    dof_label:
        One of UX/UY/UZ/ROTX/ROTY/ROTZ.
    node_to_base:
        Mapping `node_id -> base_dof` as returned by `assemble_from_cdb`.
    """
    lab = dof_label.upper()
    if lab not in DOF_INDEX_IN_BLOCK:
        raise KeyError(f"Unsupported DOF label '{dof_label}'. Supported: {sorted(DOF_INDEX_IN_BLOCK)}")
    if node_id not in node_to_base:
        raise KeyError(f"Unknown node_id {node_id} (not present in node_to_base mapping).")
    return int(node_to_base[node_id] + DOF_INDEX_IN_BLOCK[lab])


@dataclass(frozen=True)
class DirichletBC:
    """A single Dirichlet boundary condition: u[dof] = value."""

    dof: int
    value: float = 0.0


def build_dirichlet_bcs(
    bcs: Mapping[int, Mapping[str, float]],
    *,
    node_to_base: Mapping[int, int],
) -> List[DirichletBC]:
    """Convert the `model.bcs` dict (node -> label -> value) to DirichletBC list."""
    out: List[DirichletBC] = []
    for nid, dof_map in bcs.items():
        for lab, val in dof_map.items():
            lab_u = lab.upper()
            if lab_u == "ALL":
                for dl in ("UX", "UY", "UZ", "ROTX", "ROTY", "ROTZ"):
                    out.append(DirichletBC(dof=dof_id(nid, dl, node_to_base=node_to_base), value=float(val)))
                continue
            # Standard 6-DOF labels
            if lab_u in DOF_INDEX_IN_BLOCK:
                out.append(DirichletBC(dof=dof_id(nid, lab_u, node_to_base=node_to_base), value=float(val)))
                continue
            # Unknown label -> ignore silently? Better to raise so mistakes are caught early.
            raise KeyError(
                f"Unsupported BC label '{lab}'. Only {sorted(DOF_INDEX_IN_BLOCK)} and 'ALL' are supported for now."
            )
    # Deduplicate: if same dof appears multiple times, keep the last one.
    # (ANSYS can repeat records; user may also add BCs manually.)
    dedup: Dict[int, float] = {}
    for bc in out:
        dedup[int(bc.dof)] = float(bc.value)
    return [DirichletBC(dof=k, value=v) for k, v in sorted(dedup.items(), key=lambda kv: kv[0])]


def build_nodal_load_vector(
    nodal_loads: Mapping[int, Mapping[str, float]],
    *,
    node_to_base: Mapping[int, int],
    ndof: int,
) -> np.ndarray:
    """Convert the `model.nodal_loads` dict (node -> label -> value) to global F."""
    f = np.zeros(int(ndof), dtype=float)
    for nid, comp_map in nodal_loads.items():
        for lab, val in comp_map.items():
            lab_u = lab.upper()
            if lab_u not in LOAD_LABEL_TO_DOF:
                raise KeyError(
                    f"Unsupported nodal load label '{lab}'. Supported: {sorted(LOAD_LABEL_TO_DOF)}"
                )
            dof_lab = LOAD_LABEL_TO_DOF[lab_u]
            gid = dof_id(nid, dof_lab, node_to_base=node_to_base)
            f[gid] += float(val)
    return f


def add_fixed_node(
    bcs: Dict[int, Dict[str, float]],
    node_id: int,
    *,
    value: float = 0.0,
    dofs: Sequence[str] = ("UX", "UY", "UZ", "ROTX", "ROTY", "ROTZ"),
) -> None:
    """Helper to manually add a fully (or partially) fixed node into `bcs` dict."""
    if node_id not in bcs:
        bcs[node_id] = {}
    for d in dofs:
        bcs[node_id][d.upper()] = float(value)


def add_nodal_load(
    nodal_loads: Dict[int, Dict[str, float]],
    node_id: int,
    *,
    label: str,
    value: float,
) -> None:
    """Helper to manually add a nodal load (FX/FY/FZ/MX/MY/MZ) into `nodal_loads` dict."""
    lab = label.upper()
    if lab not in LOAD_LABEL_TO_DOF:
        raise KeyError(f"Unsupported load label '{label}'. Supported: {sorted(LOAD_LABEL_TO_DOF)}")
    if node_id not in nodal_loads:
        nodal_loads[node_id] = {}
    nodal_loads[node_id][lab] = nodal_loads[node_id].get(lab, 0.0) + float(value)


def pack_bcs(bcs_list: Sequence[DirichletBC]) -> Tuple[np.ndarray, np.ndarray]:
    """Convert a list of DirichletBC into (bc_dofs, bc_values) arrays."""
    if not bcs_list:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=float)
    dofs = np.array([bc.dof for bc in bcs_list], dtype=np.int64)
    vals = np.array([bc.value for bc in bcs_list], dtype=float)
    return dofs, vals
