'''
Run SC3s for every k and every seed in config.yaml

SC3s (single-cell consensus clustering with speed, Quah & Hemberg 2022)
runs streaming K-means several times and combines the runs into one
consensus clustering. We use the official package (pip install sc3s,
https://github.com/hemberg-lab/sc3s).

Run from anywhere (paths are relative to the repository root):
    python src/run_sc3s.py

Reads the shared PCA input given by data_path in config.yaml
(Zhengmix8eq: data/zhengmix8eq_scanpy_umap.h5ad, 30 PCs) and outputs:
    results/clusters_sc3s.csv   one row per cell per run (60 runs = 6 K x 10 seeds)
    results/runtime_sc3s.csv    one row per run (clustering time only)

Reproducibility note: with the same machine and package versions a seed
always gives the same labels, but SC3s works on float32 PCA values with
mini-batch K-means, so results can differ between machines/BLAS libraries.
Official results should be produced on one machine (the team VM).

Optional settings in config.yaml (defaults are used if they are missing):
    sc3s_n_runs: 5        # K-means realisations combined in each consensus (SC3s default)
    sc3s_d_range: null    # numbers of PCs used by SC3s; null = all n_pcs, so SC3s
                          # gets the same PCA representation as K-means and Leiden
'''

import logging
import time
from pathlib import Path

import anndata as ad
import pandas as pd
import scanpy as sc
import sc3s
import yaml

ROOT = Path(__file__).resolve().parent.parent

with open(ROOT / "config.yaml", encoding="utf-8") as file:
    config = yaml.safe_load(file)

data_path = ROOT / config["data_path"]

if not data_path.exists():
    raise SystemExit(f"{data_path} NOT FOUND!!! Check data_path in config.yaml")

adata = sc.read_h5ad(data_path)

X = adata.obsm["X_pca"][:, :config["n_pcs"]]

n_runs = config.get("sc3s_n_runs", 5)
d_range = config.get("sc3s_d_range") or [config["n_pcs"]]

print(f"Loaded {adata.n_obs} cells, PCA input {X.shape}")
print(f"SC3s settings: n_runs={n_runs}, d_range={d_range}")

# SC3s prints many INFO/WARNING messages for every run; hide them (errors still show)
logging.disable(logging.WARNING)

cluster_tables = []
timings = []

for k in config["k_values"]:
    for seed in config["seeds"]:
        # small AnnData that holds only the shared PCA matrix;
        # SC3s reads obsm["X_pca"] and writes its result to obs["sc3s_<k>"]
        tmp = ad.AnnData(obs=pd.DataFrame(index=adata.obs_names.copy()),
                         obsm={"X_pca": X.copy()})

        start = time.perf_counter()
        sc3s.tl.consensus(tmp, n_clusters=[k], d_range=d_range,
                          n_runs=n_runs, random_state=seed)
        runtime = time.perf_counter() - start

        labels = tmp.obs[f"sc3s_{k}"].astype(int).to_numpy()

        cluster_tables.append(
            pd.DataFrame({
                "cell_id": adata.obs_names,
                "cluster": labels,
                "method": "SC3s",
                "seed": seed,
                "parameter": "K",
                "parameter_value": k,
            })
        )

        timings.append({
            "method":"SC3s",
            "parameter":"K",
            "parameter_value":k,
            "seed": seed,
            "runtime_seconds": round(runtime, 4)
        })

    print(f"k={k}: {len(config['seeds'])} seeds done")


output_dir = ROOT / "results"

output_dir.mkdir(exist_ok=True)

clusters = pd.concat(cluster_tables, ignore_index=True)
clusters.to_csv(output_dir/"clusters_sc3s.csv", index=False)
pd.DataFrame(timings).to_csv(output_dir/"runtime_sc3s.csv", index=False)

n_runs_done = len(timings)
print(f"Saved {n_runs_done} runs ({len(clusters)} rows) to {output_dir/'clusters_sc3s.csv'}")

print(f"Saved runtime to {output_dir/'runtime_sc3s.csv'}")
