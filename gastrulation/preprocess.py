import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import numpy as np
import scanpy as sc

CELLTYPE_COL = "celltype"
STAGE_COL = "stage"

STAGE_ORDER = ["E6.5", "E6.75", "E7.0", "E7.25", "E7.5", "E7.75", "E8.0", "E8.25", "E8.5"]
MIN_CELLS_PER_CELLTYPE = 50


def load_adata(h5ad_path):
    if not os.path.isfile(h5ad_path):
        raise FileNotFoundError(
            f"h5ad not found: {h5ad_path}\n"
            "Download from the Marioni lab or cellxgene (Pijuan-Sala 2019 gastrulation atlas)."
        )
    print(f"[preprocess] Loading {h5ad_path} ...")
    adata = sc.read_h5ad(h5ad_path, backed="r")
    print(f"  cells={adata.n_obs:,}  genes={adata.n_vars:,}")

    global CELLTYPE_COL, STAGE_COL
    for c in ["celltype", "cell_type", "CellType", "Celltype", "cluster"]:
        if c in adata.obs.columns:
            CELLTYPE_COL = c; break
    for c in ["stage", "Stage", "timepoint", "time", "embryo_day"]:
        if c in adata.obs.columns:
            STAGE_COL = c; break

    obs = adata.obs.copy()
    mask = (obs[CELLTYPE_COL].notna() & obs[STAGE_COL].notna() &
            (obs[CELLTYPE_COL].astype(str) != "Unknown") &
            (obs[CELLTYPE_COL].astype(str) != "unknown") &
            (obs[CELLTYPE_COL].astype(str) != "nan"))
    obs = obs[mask]
    return adata, obs


def filter_stages(obs):
    present = set(obs[STAGE_COL].astype(str).unique())
    stages = [s for s in STAGE_ORDER if s in present]
    if not stages:
        stages = sorted(present, key=lambda s: float(s.replace("E", "").replace("e", "")))
    obs = obs[obs[STAGE_COL].isin(stages)]
    print(f"  Stages: {stages}")
    return stages, obs


def filter_cell_types(obs, min_cells=MIN_CELLS_PER_CELLTYPE):
    counts = obs[CELLTYPE_COL].astype(str).value_counts()
    kept = sorted(counts[counts >= min_cells].index.tolist())
    print(f"  Cell types kept ({len(kept)}): {kept[:5]} ...")
    return kept


def compute_distributions(obs, stages, celltypes, smoothing=0.5):
    K, n = len(stages), len(celltypes)
    ct_idx = {ct: i for i, ct in enumerate(celltypes)}
    cell_counts = np.zeros((K, n), dtype=np.int32)
    for k, stage in enumerate(stages):
        for ct in obs.loc[obs[STAGE_COL].astype(str) == stage, CELLTYPE_COL].astype(str):
            if ct in ct_idx:
                cell_counts[k, ct_idx[ct]] += 1
    p = cell_counts.astype(float) + smoothing
    distributions = p / p.sum(axis=1, keepdims=True)
    return distributions, cell_counts


def compute_knn_celltype_adjacency(adata, obs, celltypes, stages, n_pcs=50,
                                    n_neighbors=30, max_cells=15_000):
    n = len(celltypes)
    ct_idx = {ct: i for i, ct in enumerate(celltypes)}
    cell_mask = obs[STAGE_COL].isin(stages) & obs[CELLTYPE_COL].isin(celltypes)
    selected_obs = obs[cell_mask]
    if len(selected_obs) > max_cells:
        selected_obs = selected_obs.sample(n=max_cells, random_state=42)

    cell_indices = np.where(adata.obs.index.isin(selected_obs.index))[0]
    sub_backed = adata[cell_indices]

    if "X_pca" in sub_backed.obsm:
        import anndata as ad
        pca_coords = np.array(sub_backed.obsm["X_pca"])[:, :n_pcs].astype(np.float32)
        sub = ad.AnnData(obs=selected_obs.copy())
        sub.obsm["X_pca"] = pca_coords
        sc.pp.neighbors(sub, n_neighbors=n_neighbors, n_pcs=n_pcs, use_rep="X_pca")
    else:
        sub = sub_backed.copy()
        sc.pp.normalize_total(sub, target_sum=1e4)
        sc.pp.log1p(sub)
        sc.pp.highly_variable_genes(sub, n_top_genes=3000, flavor="seurat", subset=True)
        sc.pp.scale(sub, max_value=10)
        sc.tl.pca(sub, n_comps=n_pcs, svd_solver="arpack")
        pca_coords = sub.obsm["X_pca"].astype(np.float32)
        sc.pp.neighbors(sub, n_neighbors=n_neighbors, n_pcs=n_pcs)

    from scipy.sparse import issparse
    conn = sub.obsp["connectivities"]
    ct_labels = sub.obs[CELLTYPE_COL].astype(str).values
    ct_indices = np.array([ct_idx.get(ct, -1) for ct in ct_labels], dtype=np.int32)
    knn_adj = np.zeros((n, n), dtype=np.float64)

    if issparse(conn):
        cx = conn.tocoo()
        rows, cols, vals = cx.row, cx.col, cx.data
    else:
        rows, cols = np.nonzero(conn)
        vals = conn[rows, cols]

    for r, c, v in zip(rows, cols, vals):
        ci, cj = ct_indices[r], ct_indices[c]
        if ci >= 0 and cj >= 0:
            knn_adj[ci, cj] += float(v)
    return 0.5 * (knn_adj + knn_adj.T), pca_coords


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--h5ad_path", type=str, default="data/gastrulation/raw/atlas.h5ad")
    p.add_argument("--out_dir", type=str, default="data/gastrulation/preprocessed")
    p.add_argument("--min_cells", type=int, default=50)
    p.add_argument("--n_pcs", type=int, default=50)
    p.add_argument("--n_neighbors", type=int, default=30)
    p.add_argument("--smoothing", type=float, default=0.5)
    p.add_argument("--skip_knn", action="store_true")
    p.add_argument("--max_knn_cells", type=int, default=15_000)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    adata, obs = load_adata(args.h5ad_path)
    stages, obs = filter_stages(obs)
    celltypes = filter_cell_types(obs, args.min_cells)
    obs = obs[obs[CELLTYPE_COL].isin(celltypes)]
    distributions, cell_counts = compute_distributions(obs, stages, celltypes, args.smoothing)

    if not args.skip_knn:
        knn_adj, pca_coords = compute_knn_celltype_adjacency(
            adata, obs, celltypes, stages,
            n_pcs=args.n_pcs, n_neighbors=args.n_neighbors, max_cells=args.max_knn_cells,
        )
        np.save(os.path.join(args.out_dir, "knn_celltype_adj.npy"), knn_adj)
        np.save(os.path.join(args.out_dir, "pca_coords.npy"), pca_coords)

    with open(os.path.join(args.out_dir, "cell_types.json"), "w") as f:
        json.dump(celltypes, f, indent=2)
    with open(os.path.join(args.out_dir, "stage_list.json"), "w") as f:
        json.dump(stages, f, indent=2)
    np.save(os.path.join(args.out_dir, "distributions.npy"), distributions)
    np.save(os.path.join(args.out_dir, "cell_counts.npy"), cell_counts)
    print(f"[preprocess] Done. {args.out_dir}")


if __name__ == "__main__":
    main()
