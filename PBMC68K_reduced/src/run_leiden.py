"""Run Leiden for EVERY resolution and seed, preserving all predictions.

Run from the repository root:
    python src/run_leiden.py

Inputs: config.yaml and an H5AD containing X_pca + Scanpy-compatible neighbors.
Outputs:
    results/clusters_leiden.csv       (all cells for all runs)
    results/runtime_leiden.csv        (one row per run)
    results/leiden_resolution_search.csv (summary for all runs)
    figures/leiden_res*_seed*_umap.png (at most two seed-0 examples)
"""
from pathlib import Path
import time

import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt
import yaml

ROOT = Path(__file__).resolve().parent.parent
with (ROOT / "config.yaml").open(encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

path = ROOT / cfg["data_path"]
if not path.is_file():
    raise FileNotFoundError(f"Missing {path}; see the data preparation steps in README.md")
adata = sc.read_h5ad(path)
if "X_pca" not in adata.obsm or adata.obsm["X_pca"].shape[1] < cfg["n_pcs"]:
    raise ValueError("Missing or insufficient X_pca representation")
if "neighbors" not in adata.uns:
    raise ValueError("Missing neighbors graph; use the Scanpy UMAP preparation script")
graph_key = adata.uns["neighbors"].get("connectivities_key", "connectivities")
if graph_key not in adata.obsp:
    raise ValueError(f"Missing adjacency matrix {graph_key}")
label_key = cfg["label_column"]
if label_key not in adata.obs or adata.obs[label_key].isna().any():
    raise ValueError(f"Missing/incomplete reference annotation {label_key}")
reference_k = int(adata.obs[label_key].nunique())
seeds = [int(v) for v in cfg["seeds"]]
resolutions = sorted(set(map(float, cfg["leiden_resolutions"])) | {1.0})
if not seeds or not resolutions:
    raise ValueError("Need at least one seed and one Leiden resolution")

clusters_all = []
runtime_all = []
for seed in seeds:
    for resolution in resolutions:
        t0 = time.perf_counter()
        sc.tl.leiden(
            adata, resolution=resolution, random_state=seed,
            key_added="leiden", flavor="igraph", n_iterations=2,
            directed=False,
        )
        elapsed = time.perf_counter() - t0
        labels = adata.obs["leiden"].astype(str).to_numpy()
        count = int(np.unique(labels).size)
        run_id = f"lr[{resolution}]seed[{seed}]"
        clusters_all.append(pd.DataFrame({
            "cell_id": adata.obs_names.to_numpy(), "cluster": labels,
            "method": "leiden", "seed": seed,
            "parameter": "resolution", "parameter_value": resolution,
            "run_id": run_id,
        }))
        runtime_all.append({
            "run_id": run_id, "method": "leiden", "seed": seed,
            "parameter": "resolution", "parameter_value": resolution,
            "runtime_seconds": round(elapsed, 6), "n_clusters": count,
        })
        print(f"Leiden seed={seed} resolution={resolution:g}: {count} clusters, {elapsed:.3f}s")

results_dir = ROOT / "results"
results_dir.mkdir(parents=True, exist_ok=True)
cluster_table = pd.concat(clusters_all, ignore_index=True)
runtime_table = pd.DataFrame(runtime_all)
cluster_table.to_csv(results_dir / "clusters_leiden.csv", index=False)
runtime_table.to_csv(results_dir / "runtime_leiden.csv", index=False)
runtime_table.to_csv(results_dir / "leiden_resolution_search.csv", index=False)

# Representative UMAP panels only: seed 0 (or the first available seed).
seed0 = seeds[0]
rows = runtime_table[runtime_table.seed == seed0].copy()
rows["cluster_distance"] = (rows.n_clusters - reference_k).abs()
rows["resolution_distance"] = (rows.parameter_value - 1.0).abs()
closest = rows.sort_values(["cluster_distance", "resolution_distance"]).iloc[0]
selected = [1.0, float(closest.parameter_value)]
figures_dir = ROOT / "figures"
figures_dir.mkdir(parents=True, exist_ok=True)
if "X_umap" not in adata.obsm:
    sc.tl.umap(adata, random_state=cfg["random_state"])

for resolution in dict.fromkeys(selected):
    idx = cluster_table[(cluster_table.seed == seed0) &
                        np.isclose(cluster_table.parameter_value, resolution)]
    labels = idx.set_index("cell_id").loc[adata.obs_names, "cluster"]
    adata.obs["plot_cluster"] = pd.Categorical(labels.to_numpy())
    sc.pl.umap(adata, color="plot_cluster", show=False,
               title=f"Leiden, resolution={resolution:g}, seed={seed0}")
    plt.savefig(figures_dir / f"leiden_res{resolution:g}_seed{seed0}_umap.png",
                dpi=250, bbox_inches="tight")
    plt.close("all")

print(f"Saved {len(runtime_table)} Leiden runs and {len(cluster_table):,} cell labels")
print(f"Reference populations: {reference_k}; baseline resolution 1.0 yields "
      f"{int(rows.loc[np.isclose(rows.parameter_value, 1.0), 'n_clusters'].iloc[0])} clusters")
