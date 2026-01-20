"""
main_solve_manual.py

Right-click friendly:
- If launched WITHOUT CLI args: read settings from ./input.json and run, then pause.
- If launched WITH CLI args: behave like a normal command-line tool.

Default behavior (updated)
--------------------------
- Uses BC/LOAD parsed by `read_new1.py`.
- Only adds *manual* BC/LOAD if you pass them (via CLI or input.json).

Notes on Fourier DOFs
---------------------
Your K contains Fourier DOFs.
Optionally, if a node is clamped in 6 beam DOFs (UX,UY,UZ,ROTX,ROTY,ROTZ),
we can also clamp all remaining DOFs in that node-block to 0 to avoid singular K.
This can be turned off by:
- CLI: --no-extend-clamp
- input.json: "extend_clamp_full_block": false
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Dict, Tuple, Any

import numpy as np

from assemble_global import assemble_from_cdb, assemble_from_cdb_beam_elbow
from read_new1 import read_cdb, build_element_inputs
from bc_load import (
    add_fixed_node,
    add_nodal_load,
    build_dirichlet_bcs,
    build_nodal_load_vector,
    pack_bcs,
)
from solver import solve_linear

DOF6 = ("UX", "UY", "UZ", "ROTX", "ROTY", "ROTZ")
DEFAULT_INPUT_JSON = "input.json"


def _print_material_and_section_summary(model) -> None:
    """Print a compact summary of material + section data parsed by read_new1.py."""

    used_mats = sorted({int(e.mat_id) for e in model.elements.values()})
    used_secs = sorted({int(e.sec_id) for e in model.elements.values()})

    print("Materials (from MPDATA):")
    if not used_mats:
        print("  (none)")
    for mid in used_mats:
        m = model.materials.get(mid)
        if m is None:
            print(f"  MAT {mid}: (not found in model.materials)")
            continue
        # Common keys: EX, NUXY (but we print full props for transparency)
        e_val = m.E
        nu_val = m.nu
        print(f"  MAT {mid}: E={e_val}  nu={nu_val}  props={m.props}")

    print("Sections (from SECTYPE/SECDATA):")
    if not used_secs:
        print("  (none)")
    for sid in used_secs:
        s = model.sections.get(sid)
        if s is None:
            print(f"  SEC {sid}: (not found in model.sections)")
            continue
        print(
            f"  SEC {sid}: outside_diameter={s.outside_diameter}  thickness={s.thickness}  "
            f"radius_ext={s.radius_ext}  raw={s.raw}"
        )


def _write_nodal_ur_csv(
    *,
    csv_path: Path,
    model,
    node_ids: list[int],
    node_to_base: Dict[int, int],
    u: np.ndarray,
    bs: int,
) -> None:
    """Write nodal (UX,UY,UZ,ROTX,ROTY,ROTZ) to CSV for *all* nodes.

    We always take the first 6 DOFs in each node block as (UX..ROTZ), consistent
    with bc_load.py's mapping.
    """
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["node_id", "x", "y", "z", "UX", "UY", "UZ", "ROTX", "ROTY", "ROTZ"])
        for nid in node_ids:
            base = int(node_to_base[int(nid)])
            blk = u[base : base + bs]
            ux, uy, uz, rx, ry, rz = (float(blk[i]) for i in range(6))
            xyz = model.nodes.get(int(nid))
            if xyz is None:
                x = y = z = float("nan")
            else:
                x, y, z = (float(xyz[0]), float(xyz[1]), float(xyz[2]))
            w.writerow([int(nid), x, y, z, ux, uy, uz, rx, ry, rz])


def _has_manual_load_vals(vals: Dict[str, float]) -> bool:
    return any(abs(float(v)) > 0.0 for v in vals.values())


def _infer_clamped_nodes_from_6dof(bcs: Dict[int, Dict[str, float]]) -> Tuple[int, ...]:
    """Heuristic: if a node has all 6 beam DOFs constrained, treat it as a clamp."""
    out = []
    for nid, d in bcs.items():
        if all(k in d for k in DOF6):
            out.append(int(nid))
    return tuple(sorted(set(out)))


def _load_json_config(cfg_path: Path) -> Dict[str, Any]:
    if not cfg_path.exists():
        raise FileNotFoundError(
            f"Missing config file: {cfg_path}\n"
            f"Create it (same folder as this script) with at least:\n"
            f'{{"cdb": "your_model.cdb"}}\n'
        )
    with cfg_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _resolve_path(p: str, base_dir: Path) -> str:
    # Allow relative path (relative to script dir)
    pp = Path(p)
    if pp.is_absolute():
        return str(pp)
    return str((base_dir / pp).resolve())

def _parse_straight_ref_dir(cfg: Dict[str, Any]) -> Any:
    """Parse optional straight_ref_dir from config.

    Accepts:
      - null / missing -> None
      - [x,y,z] list/tuple -> list[float]
    """
    v = cfg.get("straight_ref_dir", None)
    if v is None:
        return None
    if isinstance(v, (list, tuple)) and len(v) == 3:
        try:
            return [float(v[0]), float(v[1]), float(v[2])]
        except Exception:
            return None
    return None


def _infer_model_mode(
    model,
    *,
    nb_fourier: int,
    straight_ref_dir,
    coplanar: bool,
    theta_tol: float = 1e-12,
) -> tuple[str, int, int]:
    """Infer which assembly route to use.

    Returns
    -------
    mode : str
        "fourier"    -> use original assemble_from_cdb (global has Fourier DOFs)
        "beam_elbow" -> straight=beam, elbow=Fourier(condensed) (global 6 DOF/node)
    n_elbow : int
        number of true elbows detected (curved ELBOW290)
    n_pipe : int
        number of straight segments/elements detected
    """
    # Use read_new1's geometry inference to decide if a 290 is truly curved.
    elem_inputs = build_element_inputs(
        model,
        default_nb_fourier=int(nb_fourier),
        default_omega_elbow=0.0,
        straight_ref_dir=straight_ref_dir,
        auto_plane_ref_for_straight=bool(coplanar),
    )
    n_elbow = 0
    n_pipe = 0
    for inp in elem_inputs.values():
        code = int(inp.ansys_elem_code)
        if code == 290:
            is_elbow = (inp.radius_elbow is not None) and (inp.theta_elbow is not None) and (abs(float(inp.theta_elbow)) > float(theta_tol))
            if is_elbow:
                n_elbow += 1
            else:
                n_pipe += 1
        elif code == 288:
            n_pipe += 1
        else:
            # unknown: treat as pipe-like (won't happen normally)
            n_pipe += 1

    if (n_elbow > 0) and (n_pipe == 0):
        return "fourier", n_elbow, n_pipe
    return "beam_elbow", n_elbow, n_pipe



def main() -> None:
    script_dir = Path(__file__).resolve().parent
    right_click_mode = (len(sys.argv) == 1)  # no CLI args

    if right_click_mode:
        # Read ./input.json
        cfg = _load_json_config(script_dir / DEFAULT_INPUT_JSON)

        cdb = cfg.get("cdb", None)
        if not cdb:
            raise RuntimeError('input.json must contain key "cdb".')

        cdb = _resolve_path(str(cdb), script_dir)

        nb_fourier = int(cfg.get("nb_fourier", 3))
        npg = int(cfg.get("npg", 2))
        nb_layer = int(cfg.get("nb_layer", 2))
        nb_sect = int(cfg.get("nb_sect", 15))

        # Reference-direction strategy for straight segments
        #   coplanar=false (default): 3D transport along the pipe network
        #   coplanar=true: use a global fitted plane normal (legacy / planar models)
        coplanar = bool(cfg.get("coplanar", cfg.get("auto_plane_ref_for_straight", False)))
        straight_ref_dir = _parse_straight_ref_dir(cfg)

        # If a node is clamped in the 6 beam DOFs, optionally also clamp all remaining
        # Fourier DOFs in that node-block (only relevant in Fourier mode).
        extend_clamp_full_block = bool(cfg.get("extend_clamp_full_block", cfg.get("fix_fourier_at_fixed_nodes", True)))

        manual = cfg.get("manual", {}) or {}
        fix_node = manual.get("fix_node", None)
        load_node = manual.get("load_node", None)
        loads = manual.get("loads", {}) or {}
        # Normalize label keys
        loads = {str(k).upper(): float(v) for k, v in loads.items()}

    else:
        ap = argparse.ArgumentParser()
        ap.add_argument("--cdb", required=True, help="ANSYS ASCII *.cdb")

        # Assembly/integration settings (NOT in CDB)
        ap.add_argument("--nb-fourier", type=int, default=3)
        ap.add_argument("--npg", type=int, default=2)
        ap.add_argument("--nb-layer", type=int, default=2)
        ap.add_argument("--nb-sect", type=int, default=15)

        ap.add_argument("--coplanar", action="store_true", help="assume straight segments are coplanar; use global fitted plane normal for ref_dir")

        # Optional manual overrides (added on top of file data)
        ap.add_argument("--fix-node", type=int, default=None, help="node id to fully fix (manual override)")
        ap.add_argument("--load-node", type=int, default=None, help="node id to apply nodal load (manual override)")
        ap.add_argument("--fx", type=float, default=0.0)
        ap.add_argument("--fy", type=float, default=0.0)
        ap.add_argument("--fz", type=float, default=0.0)
        ap.add_argument("--mx", type=float, default=0.0)
        ap.add_argument("--my", type=float, default=0.0)
        ap.add_argument("--mz", type=float, default=0.0)

        ap.add_argument(
            "--no-extend-clamp",
            action="store_true",
            help="disable: if a node has 6 DOF clamped then clamp full node-block (Fourier DOFs).",
        )

        args = ap.parse_args()

        cdb = _resolve_path(args.cdb, Path.cwd())

        nb_fourier = int(args.nb_fourier)
        npg = int(args.npg)
        nb_layer = int(args.nb_layer)
        nb_sect = int(args.nb_sect)

        coplanar = bool(args.coplanar)
        straight_ref_dir = None

        extend_clamp_full_block = (not bool(args.no_extend_clamp))

        fix_node = args.fix_node
        load_node = args.load_node
        loads = {
            "FX": float(args.fx),
            "FY": float(args.fy),
            "FZ": float(args.fz),
            "MX": float(args.mx),
            "MY": float(args.my),
            "MZ": float(args.mz),
        }

    # Read model (BC/load dictionaries)
    model = read_cdb(cdb)

    # Print what we actually parsed from the CDB (materials + sections)
    print("\n=== Parsed material / section data ===")
    _print_material_and_section_summary(model)
    print("=== End parsed data ===\n")


    # Decide modelling route based on element types:
    #   - pure elbow (only curved ELBOW290)  -> original Fourier global DOFs
    #   - pure straight pipe (PIPE288/straight290) or mixed -> straight=beam, elbows=Fourier(condensed)
    mode, n_elbow, n_pipe = _infer_model_mode(
        model,
        nb_fourier=int(nb_fourier),
        straight_ref_dir=straight_ref_dir,
        coplanar=bool(coplanar),
    )

    # Assemble
    if mode == "fourier":
        res = assemble_from_cdb(
            cdb,
            nb_fourier=nb_fourier,
            npg=npg,
            nb_layer=nb_layer,
            nb_sect=nb_sect,
            apply_base_change=True,
            straight_ref_dir=straight_ref_dir,
            auto_plane_ref_for_straight=bool(coplanar),
        )
    else:
        res = assemble_from_cdb_beam_elbow(
            cdb,
            nb_fourier_elbow=int(nb_fourier),
            npg=int(npg),
            nb_layer=int(nb_layer),
            nb_sect=int(nb_sect),
            apply_base_change=True,
            straight_ref_dir=straight_ref_dir,
            auto_plane_ref_for_straight=bool(coplanar),
        )

    K = res.K
    node_ids = res.node_ids
    node_to_base = res.node_to_base
    bs = int(res.bs)
    ndof = int(K.shape[0])

    if len(node_ids) == 0:
        raise RuntimeError("No nodes found in model.")

    # Start from whatever `read_new1.py` parsed.
    bcs: Dict[int, Dict[str, float]] = {int(nid): dict(d) for nid, d in model.bcs.items()}
    nodal_loads: Dict[int, Dict[str, float]] = {int(nid): dict(d) for nid, d in model.nodal_loads.items()}

    # Optional: manual clamp
    if fix_node is not None:
        add_fixed_node(bcs, int(fix_node), value=0.0)

    # Optional: manual nodal loads
    if _has_manual_load_vals(loads):
        target_load_node = int(load_node) if load_node is not None else int(node_ids[-1])
        for lab, val in loads.items():
            if abs(val) > 0.0:
                add_nodal_load(nodal_loads, target_load_node, label=lab, value=val)

    # Build BC dofs/values (beam DOFs only)
    bc_list = build_dirichlet_bcs(bcs, node_to_base=node_to_base)
    bc_dofs, bc_vals = pack_bcs(bc_list)

    # Expand clamp BCs to FULL node-block (including Fourier DOFs) if enabled
    clamp_nodes = _infer_clamped_nodes_from_6dof(bcs)
    if extend_clamp_full_block and (bs > 6) and (len(clamp_nodes) > 0):
        bc_map = {int(d): float(v) for d, v in zip(bc_dofs.tolist(), bc_vals.tolist())}
        for nid in clamp_nodes:
            if nid not in node_to_base:
                continue
            base = int(node_to_base[nid])
            for j in range(bs):
                bc_map.setdefault(base + j, 0.0)
        bc_dofs = np.array(sorted(bc_map.keys()), dtype=int)
        bc_vals = np.array([bc_map[i] for i in bc_dofs], dtype=float)

    # Build global load vector
    f = build_nodal_load_vector(nodal_loads, node_to_base=node_to_base, ndof=ndof)

    # Solve
    sol = solve_linear(K, f, bc_dofs=bc_dofs, bc_values=bc_vals, solver="auto")

    # Report
    nnz = str(K.nnz) if hasattr(K, "nnz") else "dense"
    print("CDB:", cdb)
    print("Assembled K:", K.shape, "nnz=" + nnz)
    print("Settings: nb_fourier=", nb_fourier, "npg=", npg, "nb_layer=", nb_layer, "nb_sect=", nb_sect)
    print("coplanar:", bool(coplanar), " | straight_ref_dir:", straight_ref_dir)
    print("assembly_mode:", mode, " | detected elbows:", n_elbow, " pipes/straight:", n_pipe, " | dof_per_node:", bs)
    print("extend_clamp_full_block:", extend_clamp_full_block)
    print("BC nodes (from file + manual):", len(bcs), " | clamp-expanded nodes:", clamp_nodes)
    print("BC dofs:", int(bc_dofs.size), "/", ndof)
    print("Load nodes:", len(nodal_loads), " | ||f||:", float(np.linalg.norm(f)))
    print("||u||:", float(np.linalg.norm(sol.u)))
    print("||reactions||:", float(np.linalg.norm(sol.reactions)))
    if sol.info:
        print("solver info:", sol.info)

    # Write nodal displacements/rotations (6 DOF) for ALL nodes
    out_csv = Path(cdb).with_name(Path(cdb).stem + "_nodal_ur.csv")
    try:
        _write_nodal_ur_csv(
            csv_path=out_csv,
            model=model,
            node_ids=[int(n) for n in node_ids],
            node_to_base=node_to_base,
            u=np.asarray(sol.u, dtype=float),
            bs=bs,
        )
        print("Wrote nodal results CSV:", str(out_csv))
    except Exception as exc:
        print("[WARN] Failed to write nodal results CSV:", str(out_csv))
        print("       ", repr(exc))

    # Keep console open when right-click running on Windows
    if right_click_mode and os.name == "nt":
        input("\nDone. Press Enter to exit...")


if __name__ == "__main__":
    main()
