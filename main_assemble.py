import argparse

import numpy as np
from scipy.sparse import csr_matrix

from assemble_global import assemble_from_cdb


def _symmetry_error(K: csr_matrix) -> float:
    """Return ||K-K^T||_F for sparse CSR."""
    # Frobenius norm for sparse: sqrt(sum(abs(A_ij)^2))
    D = K - K.T
    return float(np.sqrt((D.data * D.data).sum()))


def main():
    ap = argparse.ArgumentParser(description="Assemble global stiffness from an ANSYS ASCII CDB")
    ap.add_argument("--cdb", default="ELBOW290_PLAST.cdb", help="Path to ANSYS ASCII .cdb")
    ap.add_argument("--nb-fourier", type=int, default=2)
    ap.add_argument("--npg", type=int, default=2)
    ap.add_argument("--nb-layer", type=int, default=2)
    ap.add_argument("--nb-sect", type=int, default=15) # 直管改10
    ap.add_argument("--out", default="K_global.npz", help="Output .npz for scipy.sparse.save_npz")
    args = ap.parse_args()

    res = assemble_from_cdb(
        args.cdb,
        nb_fourier=args.nb_fourier,
        npg=args.npg,
        nb_layer=args.nb_layer,
        nb_sect=args.nb_sect,
        apply_base_change=True,
    )

    K = res.K
    ndof = K.shape[0]
    print("CDB:", args.cdb)
    print(f"nb_fourier={args.nb_fourier}, bs(per node)={res.bs}")
    print("#nodes:", len(res.node_ids))
    print("K shape:", K.shape)
    print("nnz:", K.nnz, "sparsity:", float(K.nnz) / (ndof * ndof))
    print("symmetry ||K-K^T||_F:", _symmetry_error(K))

    # save
    from scipy.sparse import save_npz

    save_npz(args.out, K)
    np.savez(
        args.out.replace(".npz", "_meta.npz"),
        node_ids=np.array(res.node_ids, dtype=np.int64),
        node_to_base=np.array([[nid, base] for nid, base in res.node_to_base.items()], dtype=np.int64),
        bs=np.array([res.bs], dtype=np.int64),
    )
    print("Saved:", args.out)


if __name__ == "__main__":
    main()
