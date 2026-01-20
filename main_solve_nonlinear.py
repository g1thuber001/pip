"""main_solve_nonlinear.py

基于 2000.zip 代码包：
- 用 read_new1.py 读取 CDB
- 用 assemble_nonlinear.py + element_nonlinear.py 进行材料非线性装配 (J2 + 线性强化, plane-stress)
- 外层用 nonlinear_solver.solve_load_steps_j2_plane_stress 做增量加载 + 全局牛顿

说明
----
1) 这里只做材料非线性（小变形）。
2) 外载目前沿用原来的 nodal loads (F/M)。
   如果你希望把 SFE(PRES) 内压也变成等效节点力，需要再补一层“面力 -> 等效结点力”的
   积分实现（目前代码包里还没有）。

运行方式
--------
CLI:
    python main_solve_nonlinear.py --cdb your.cdb --sigy0 250 --H 1000 --n-steps 10

右键运行:
    在同目录放 input_nonlinear.json，然后直接运行本脚本。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Dict, Any, Tuple

import numpy as np

from read_new1 import read_cdb
from bc_load import (
    add_fixed_node,
    add_nodal_load,
    build_dirichlet_bcs,
    build_nodal_load_vector,
    pack_bcs,
)
from assemble_nonlinear import build_context_from_cdb
from j2_update import J2LinHardMat
from nonlinear_solver import solve_load_steps_j2_plane_stress

DOF6 = ("UX", "UY", "UZ", "ROTX", "ROTY", "ROTZ")
DEFAULT_INPUT_JSON = "input_nonlinear.json"


def _infer_clamped_nodes_from_6dof(bcs: Dict[int, Dict[str, float]]) -> Tuple[int, ...]:
    out = []
    for nid, d in bcs.items():
        if all(k in d for k in DOF6):
            out.append(int(nid))
    return tuple(sorted(set(out)))


def _resolve_path(p: str, base_dir: Path) -> str:
    pp = Path(p)
    if pp.is_absolute():
        return str(pp)
    return str((base_dir / pp).resolve())


def _load_json_config(cfg_path: Path) -> Dict[str, Any]:
    if not cfg_path.exists():
        raise FileNotFoundError(
            f"Missing config file: {cfg_path}\n"
            f"Create it with at least: {{\"cdb\": \"your_model.cdb\"}}"
        )
    with cfg_path.open("r", encoding="utf-8") as f:
        return json.load(f)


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


def _write_history_csv(out_path: Path, records) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["step", "load_factor", "n_iter", "converged", "res_rel", "du_rel"])
        for r in records:
            w.writerow([r.step, r.load_factor, r.n_iter, int(r.converged), r.res_rel, r.du_rel])


def _write_newton_csv(out_path: Path, records) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["step", "it", "load_factor", "res_norm", "res_rel", "du_norm", "du_rel"])
        for r in records:
            w.writerow([r.step, r.it, r.load_factor, r.res_norm, r.res_rel, r.du_norm, r.du_rel])


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    right_click_mode = (len(sys.argv) == 1)

    if right_click_mode:
        cfg = _load_json_config(script_dir / DEFAULT_INPUT_JSON)

        cdb = cfg.get("cdb", None)
        if not cdb:
            raise RuntimeError('input_nonlinear.json must contain key "cdb".')
        cdb = _resolve_path(str(cdb), script_dir)

        nb_fourier = int(cfg.get("nb_fourier", 3))
        npg = int(cfg.get("npg", 2))
        nb_layer = int(cfg.get("nb_layer", 2))
        nb_sect = int(cfg.get("nb_sect", 15))

        # plastic params (global)
        sigy0 = float(cfg.get("sigy0", 250.0))
        H = float(cfg.get("H", 1000.0))

        n_steps = int(cfg.get("n_steps", 10))
        max_iter = int(cfg.get("max_iter", 25))
        tol_res = float(cfg.get("tol_res", 1e-6))
        tol_du = float(cfg.get("tol_du", 1e-8))

        extend_clamp_full_block = bool(cfg.get("extend_clamp_full_block", True))

        manual = cfg.get("manual", {}) or {}
        fix_node = manual.get("fix_node", None)
        load_node = manual.get("load_node", None)
        loads = {str(k).upper(): float(v) for k, v in (manual.get("loads", {}) or {}).items()}

    else:
        ap = argparse.ArgumentParser()
        ap.add_argument("--cdb", required=True, help="ANSYS ASCII *.cdb")

        ap.add_argument("--nb-fourier", type=int, default=3)
        ap.add_argument("--npg", type=int, default=2)
        ap.add_argument("--nb-layer", type=int, default=2)
        ap.add_argument("--nb-sect", type=int, default=15)

        ap.add_argument("--sigy0", type=float, required=True, help="initial yield stress")
        ap.add_argument("--H", type=float, required=True, help="isotropic linear hardening modulus")

        ap.add_argument("--n-steps", type=int, default=10)
        ap.add_argument("--max-iter", type=int, default=25)
        ap.add_argument("--tol-res", type=float, default=1e-6)
        ap.add_argument("--tol-du", type=float, default=1e-8)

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

        sigy0 = float(args.sigy0)
        H = float(args.H)

        n_steps = int(args.n_steps)
        max_iter = int(args.max_iter)
        tol_res = float(args.tol_res)
        tol_du = float(args.tol_du)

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

    # --- read model (BC/loads) ---
    model = read_cdb(cdb)

    # --- build context (mesh, element geometry, integration arrays...) ---
    ctx = build_context_from_cdb(
        cdb,
        nb_fourier=nb_fourier,
        npg=npg,
        nb_layer=nb_layer,
        nb_sect=nb_sect,
        apply_base_change=True,
    )

    bs = int(ctx.bs)
    ndof = int(ctx.ndof_total)

    # Start from file parsed BC/loads
    bcs: Dict[int, Dict[str, float]] = {int(nid): dict(d) for nid, d in model.bcs.items()}
    nodal_loads: Dict[int, Dict[str, float]] = {int(nid): dict(d) for nid, d in model.nodal_loads.items()}

    # Optional manual clamp/load
    if fix_node is not None:
        add_fixed_node(bcs, int(fix_node), value=0.0)

    if any(abs(float(v)) > 0.0 for v in loads.values()):
        target_load_node = int(load_node) if load_node is not None else int(ctx.node_ids[-1])
        for lab, val in loads.items():
            if abs(val) > 0.0:
                add_nodal_load(nodal_loads, target_load_node, label=lab, value=val)

    # Dirichlet BCs (beam 6 DOF)
    bc_list = build_dirichlet_bcs(bcs, node_to_base=ctx.node_to_base)
    bc_dofs, bc_vals = pack_bcs(bc_list)

    # Expand clamp to FULL node block if needed
    clamp_nodes = _infer_clamped_nodes_from_6dof(bcs)
    if extend_clamp_full_block and clamp_nodes:
        bc_map = {int(d): float(v) for d, v in zip(bc_dofs.tolist(), bc_vals.tolist())}
        for nid in clamp_nodes:
            if nid not in ctx.node_to_base:
                continue
            base = int(ctx.node_to_base[nid])
            for j in range(bs):
                bc_map.setdefault(base + j, 0.0)
        bc_dofs = np.array(sorted(bc_map.keys()), dtype=int)
        bc_vals = np.array([bc_map[i] for i in bc_dofs], dtype=float)

    # total load vector
    f_total = build_nodal_load_vector(nodal_loads, node_to_base=ctx.node_to_base, ndof=ndof)

    print("CDB:", cdb)
    print("ndof:", ndof, " bs:", bs, "nElem:", len(ctx.elements))
    print("n_steps:", n_steps, " max_iter:", max_iter, " tol_res:", tol_res, " tol_du:", tol_du)
    print("Plastic: sigy0=", sigy0, " H=", H)
    print("||f_total||:", float(np.linalg.norm(f_total)))
    print("BC dofs:", int(bc_dofs.size), " clamp-expanded nodes:", clamp_nodes)

    # material map: by mat_id
    mats_by_mid: Dict[int, J2LinHardMat] = {}
    for mid in sorted({int(ec.inp.mat_id) for ec in ctx.elements}):
        mats_by_mid[mid] = J2LinHardMat(E=float(ctx.model.materials[mid].E), nu=float(ctx.model.materials[mid].nu), sigy0=sigy0, H=H)

    # solve
    res = solve_load_steps_j2_plane_stress(
        ctx,
        f_total=f_total,
        bc_dofs=bc_dofs,
        bc_vals=bc_vals,
        mats_by_mid=mats_by_mid,
        default_mat=None,
        n_steps=n_steps,
        max_iter=max_iter,
        tol_res=tol_res,
        tol_du=tol_du,
        verbose=True,
    )

    u = np.asarray(res.u, dtype=float)

    # report
    print("\n=== Nonlinear solve done ===")
    print("Final ||u||:", float(np.linalg.norm(u)))

    # max eqp
    max_eqp = 0.0
    for st_list in res.states.values():
        for st in st_list:
            if float(st.eqp) > max_eqp:
                max_eqp = float(st.eqp)
    print("Max eqp:", max_eqp)

    # write results
    out_csv = Path(cdb).with_name(Path(cdb).stem + "_nl_nodal_ur.csv")
    _write_nodal_ur_csv(
        csv_path=out_csv,
        model=model,
        node_ids=[int(n) for n in ctx.node_ids],
        node_to_base=ctx.node_to_base,
        u=u,
        bs=bs,
    )
    print("Wrote nodal results CSV:", str(out_csv))

    hist_csv = Path(cdb).with_name(Path(cdb).stem + "_nl_history.csv")
    _write_history_csv(hist_csv, res.load_steps)
    print("Wrote load-step history CSV:", str(hist_csv))

    newton_csv = Path(cdb).with_name(Path(cdb).stem + "_nl_newton.csv")
    _write_newton_csv(newton_csv, res.newton_iters)
    print("Wrote Newton iteration log CSV:", str(newton_csv))

    if right_click_mode and os.name == "nt":
        input("\nDone. Press Enter to exit...")


if __name__ == "__main__":
    main()
