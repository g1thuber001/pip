"""main_solve_plastic.py
python main_solve_plastic.py \
  --cdb ELBOW290_PLAST.cdb \
  --nb-fourier 2 --npg 2 --nb-layer 2 --nb-sect 15 \
    --n-steps 10 --max-iter 25
Elasto-plastic (J2 + linear isotropic hardening) solver driver.

What it does
------------
- Reads an ANSYS ASCII *.cdb using read_new1.py
- Builds BCs and nodal loads (same mapping as main_solve_manual.py)
- Runs incremental Newton-Raphson (with optional cutback) using plane-stress
  integration point update (sigma_zz=0)
- Writes nodal (UX,UY,UZ,ROTX,ROTY,ROTZ) results to CSV

Usage
-----
Right-click mode (no args): reads ./input.json next to this script.
CLI mode: use --cdb and other options.

"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

from bc_load import (
    add_fixed_node,
    add_nodal_load,
    build_dirichlet_bcs,
    build_nodal_load_vector,
    pack_bcs,
)

from plastic_solver import (
    build_element_caches_from_cdb,
    solve_elastoplastic_incremental,
)

DOF6 = ("UX", "UY", "UZ", "ROTX", "ROTY", "ROTZ")
DEFAULT_INPUT_JSON = "input.json"


def _write_nodal_ur_csv(
    *,
    csv_path: Path,
    model,
    node_ids: list[int],
    node_to_base: Dict[int, int],
    u: np.ndarray,
    bs: int,
) -> None:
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
    out = []
    for nid, d in bcs.items():
        if all(k in d for k in DOF6):
            out.append(int(nid))
    return tuple(sorted(set(out)))


def _load_json_config(cfg_path: Path) -> Dict[str, Any]:
    if not cfg_path.exists():
        raise FileNotFoundError(
            f"Missing config file: {cfg_path}\n"
            f"Create it with at least: {{\"cdb\": \"your_model.cdb\"}}\n"
        )
    with cfg_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _resolve_path(p: str, base_dir: Path) -> str:
    pp = Path(p)
    if pp.is_absolute():
        return str(pp)
    return str((base_dir / pp).resolve())


def _parse_straight_ref_dir(cfg: Dict[str, Any]):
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


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    right_click_mode = (len(sys.argv) == 1)

    if right_click_mode:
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
        coplanar = bool(cfg.get("coplanar", cfg.get("auto_plane_ref_for_straight", False)))
        straight_ref_dir = _parse_straight_ref_dir(cfg)
        # plastic controls (material parameters are read from CDB TB,BISO)
        plastic = cfg.get("plastic", {}) or {}

        n_steps = int(plastic.get("n_steps", 20))
        load_factor_final = float(plastic.get("load_factor_final", 1.0))
        max_iter = int(plastic.get("max_iter", 25))
        tol_res = float(plastic.get("tol_res", 1e-6))
        tol_du = float(plastic.get("tol_du", 1e-9))
        use_cutback = bool(plastic.get("use_cutback", True))
        max_cutbacks = int(plastic.get("max_cutbacks", 8))

        plane_stress_tol = float(plastic.get("plane_stress_tol", 1e-8))
        plane_stress_max_iter = int(plastic.get("plane_stress_max_iter", 25))

        extend_clamp_full_block = bool(cfg.get("extend_clamp_full_block", cfg.get("fix_fourier_at_fixed_nodes", True)))

        manual = cfg.get("manual", {}) or {}
        fix_node = manual.get("fix_node", None)
        load_node = manual.get("load_node", None)
        loads = manual.get("loads", {}) or {}
        loads = {str(k).upper(): float(v) for k, v in loads.items()}

    else:
        ap = argparse.ArgumentParser()
        ap.add_argument("--cdb", required=True)

        ap.add_argument("--nb-fourier", type=int, default=3)
        ap.add_argument("--npg", type=int, default=2)
        ap.add_argument("--nb-layer", type=int, default=2)
        ap.add_argument("--nb-sect", type=int, default=15)

        ap.add_argument("--coplanar", action="store_true", help="assume straight segments are coplanar; use global fitted plane normal for ref_dir")

        ap.add_argument("--n-steps", type=int, default=10)
        ap.add_argument("--load-factor-final", type=float, default=1.0)
        ap.add_argument("--max-iter", type=int, default=25)
        ap.add_argument("--tol-res", type=float, default=1e-6)
        ap.add_argument("--tol-du", type=float, default=1e-9)

        ap.add_argument("--no-cutback", action="store_true")
        ap.add_argument("--max-cutbacks", type=int, default=8)

        ap.add_argument("--plane-stress-tol", type=float, default=1e-8)
        ap.add_argument("--plane-stress-max-iter", type=int, default=25)

        ap.add_argument("--fix-node", type=int, default=None)
        ap.add_argument("--load-node", type=int, default=None)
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

        n_steps = int(args.n_steps)
        load_factor_final = float(args.load_factor_final)
        max_iter = int(args.max_iter)
        tol_res = float(args.tol_res)
        tol_du = float(args.tol_du)
        use_cutback = (not bool(args.no_cutback))
        max_cutbacks = int(args.max_cutbacks)

        plane_stress_tol = float(args.plane_stress_tol)
        plane_stress_max_iter = int(args.plane_stress_max_iter)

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

    # Build element caches (also reads the model)
    model, caches, node_ids, node_to_base, bs = build_element_caches_from_cdb(
        cdb,
        nb_fourier=nb_fourier,
        npg=npg,
        nb_layer=nb_layer,
        nb_sect=nb_sect,
        default_sigy0=None,
        default_H=None,
        plane_stress_tol=plane_stress_tol,
        plane_stress_max_iter=plane_stress_max_iter,
        straight_ref_dir=straight_ref_dir,
        auto_plane_ref_for_straight=bool(coplanar),
    )

    ndof_total = int(bs * len(node_ids))

    # Start from what CDB provides
    bcs: Dict[int, Dict[str, float]] = {int(nid): dict(d) for nid, d in model.bcs.items()}
    nodal_loads: Dict[int, Dict[str, float]] = {int(nid): dict(d) for nid, d in model.nodal_loads.items()}

    # manual overrides
    if fix_node is not None:
        add_fixed_node(bcs, int(fix_node), value=0.0)

    if _has_manual_load_vals(loads):
        target_load_node = int(load_node) if load_node is not None else int(node_ids[-1])
        for lab, val in loads.items():
            if abs(val) > 0.0:
                add_nodal_load(nodal_loads, target_load_node, label=lab, value=val)

    # Build BC arrays (beam DOFs)
    bc_list = build_dirichlet_bcs(bcs, node_to_base=node_to_base)
    bc_dofs, bc_vals = pack_bcs(bc_list)

    # Optionally clamp full node-block
    clamp_nodes = _infer_clamped_nodes_from_6dof(bcs)
    if extend_clamp_full_block and (len(clamp_nodes) > 0):
        bc_map = {int(d): float(v) for d, v in zip(bc_dofs.tolist(), bc_vals.tolist())}
        for nid in clamp_nodes:
            if nid not in node_to_base:
                continue
            base = int(node_to_base[nid])
            for j in range(int(bs)):
                bc_map.setdefault(base + j, 0.0)
        bc_dofs = np.array(sorted(bc_map.keys()), dtype=int)
        bc_vals = np.array([bc_map[i] for i in bc_dofs], dtype=float)

    # Reference nodal load vector
    f_ref = build_nodal_load_vector(nodal_loads, node_to_base=node_to_base, ndof=ndof_total)

    print("\n=== Nonlinear setup ===")
    print("CDB:", cdb)
    print("nodes:", len(node_ids), "  nelem:", len(caches))
    print("ndof:", ndof_total, "  block size:", bs)
    print("integration: npg=", npg, "nb_layer=", nb_layer, "nb_sect=", nb_sect)
    print("plastic: material params are read from CDB (TB,BISO)")
    print("||f_ref||:", float(np.linalg.norm(f_ref)))
    print("BC dofs:", int(np.asarray(bc_dofs).size))
    print("extend_clamp_full_block:", extend_clamp_full_block, " clamp_nodes:", clamp_nodes)
    print("use_cutback:", use_cutback, " max_cutbacks:", max_cutbacks)
    print("=== End setup ===\n")

    # Solve
    sol = solve_elastoplastic_incremental(
        caches,
        bc_dofs=bc_dofs,
        f_ref=f_ref,
        ndof_total=ndof_total,
        n_steps=n_steps,
        load_factor_final=load_factor_final,
        use_cutback=use_cutback,
        max_cutbacks=max_cutbacks,
        max_iter=max_iter,
        tol_res=tol_res,
        tol_du=tol_du,
        solver="auto",
        plane_stress_tol=plane_stress_tol,
        plane_stress_max_iter=plane_stress_max_iter,
        verbose=True,
    )

    print("\n=== Nonlinear solve summary ===")
    print("final load factor:", sol.load_factor)
    print("||u||:", float(np.linalg.norm(sol.u)))
    if sol.history:
        print("last record:", sol.history[-1])
    print("=== End summary ===\n")

    out_csv = Path(cdb).with_name(Path(cdb).stem + "_plastic_nodal_ur.csv")
    _write_nodal_ur_csv(
        csv_path=out_csv,
        model=model,
        node_ids=[int(n) for n in node_ids],
        node_to_base=node_to_base,
        u=np.asarray(sol.u, dtype=float),
        bs=int(bs),
    )
    print("Wrote nodal results CSV:", str(out_csv))

    if right_click_mode and os.name == "nt":
        input("\nDone. Press Enter to exit...")


if __name__ == "__main__":
    main()
