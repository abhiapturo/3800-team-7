"""Build data/zhengmix8eq_scanpy_umap.h5ad (the file used by all scripts).

Already done: the file is in data/. Only rerun this if it is lost.

Input : data/zhengmix8eq_pca.h5ad        (counts, 2,000 HVGs -> 30 PCs, own kNN graph)
Output: data/zhengmix8eq_scanpy_umap.h5ad (same cells and identical X_pca, plus a
        Scanpy kNN graph and UMAP)

Only the kNN graph (used by Leiden) and the UMAP (used for plots) are new;
X_pca, which K-means and SC3s use, is copied unchanged.

Run from the repository root:
    python scripts/compute_umap_scanpy.py
After rerunning, rerun src/run_leiden.py (its graph comes from this file).
"""
from pathlib import Path
import importlib.metadata

import numpy as np
import scanpy as sc
import yaml

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "zhengmix8eq_pca.h5ad"
OUTPUT = ROOT / "data" / "zhengmix8eq_scanpy_umap.h5ad"

with open(ROOT / "config.yaml", encoding="utf-8") as file:
    cfg = yaml.safe_load(file)
if not SOURCE.is_file():
    raise FileNotFoundError(SOURCE)

adata = sc.read_h5ad(SOURCE)
assert adata.n_obs == 3994
assert cfg["label_column"] == "cell_annotation"
assert "X_pca" in adata.obsm and adata.obsm["X_pca"].shape[1] >= cfg["n_pcs"]
pca_before = adata.obsm["X_pca"].copy()

sc.pp.neighbors(adata, n_neighbors=cfg["n_neighbors"], use_rep="X_pca",
                random_state=cfg["random_state"])
sc.tl.umap(adata, random_state=cfg["random_state"])
assert np.array_equal(pca_before, adata.obsm["X_pca"])

# Keep the provenance notes in the file correct
notes = dict(adata.uns.get("group7_preprocessing", {}))
notes.update({
    "neighbor_graph": f"scanpy.pp.neighbors(n_neighbors={cfg['n_neighbors']}, "
                      f"use_rep='X_pca', random_state={cfg['random_state']})",
    "umap_status": f"scanpy.tl.umap(random_state={cfg['random_state']})",
    "scanpy_version": importlib.metadata.version("scanpy"),
    "source_file": SOURCE.name,
})
adata.uns["group7_preprocessing"] = notes

adata.write_h5ad(OUTPUT, compression="gzip")
print("Saved:", OUTPUT)
print("UMAP:", adata.obsm["X_umap"].shape)
print("PCA:", adata.obsm["X_pca"].shape)
print("Labels:", adata.obs["cell_annotation"].value_counts().to_dict())
