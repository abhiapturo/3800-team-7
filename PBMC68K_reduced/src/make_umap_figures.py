"""UMAP figures for all three methods on the SAME UMAP layout.

Run from the repository root, after src/finalize_results.py
(it reads results/main_comparison.csv to know which Leiden resolution
was used in the main comparison):
    python src/evaluate.py
    python src/finalize_results.py
    python src/make_umap_figures.py

The UMAP coordinates are taken from the dataset (adata.obsm["X_umap"]);
they are only used for drawing, never for clustering.

Outputs:
    figures/umap_main_comparison.png  reference labels + K-means (K=8),
                                      Leiden (chosen resolution) and
                                      SC3s (K=8), all with the first seed
    figures/umap_kmeans_grid.png      K-means for every K (first seed)
    figures/umap_sc3s_grid.png        SC3s for every K (first seed)
    figures/umap_leiden_grid.png      Leiden for every resolution (first seed)
    results/cluster_composition.csv   how many cells of each reference type
                                      fall in each cluster, for the runs in
                                      umap_main_comparison.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import yaml

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)

PRETTY = {"kmeans": "K-means", "leiden": "Leiden", "sc3s": "SC3s"}

with open(ROOT / "config.yaml", encoding="utf-8") as f:
    config = yaml.safe_load(f)

adata = sc.read_h5ad(ROOT / config["data_path"])
if "X_umap" not in adata.obsm:
    raise SystemExit("The dataset has no X_umap; run scripts/compute_umap_scanpy.py "
                     "and point data_path to its output")
label_column = config["label_column"]
dataset_name = config.get("dataset_name", Path(config["data_path"]).stem)
seed = int(config["seeds"][0])

main_file = RESULTS / "main_comparison.csv"
if not main_file.is_file():
    raise SystemExit("results/main_comparison.csv not found: run src/finalize_results.py first")
main = pd.read_csv(main_file)


def load_clusters(method):
    """Cluster table of one method, with lower-case keys like metrics.csv."""
    path = RESULTS / f"clusters_{method}.csv"
    table = pd.read_csv(path, dtype={"cell_id": str})
    table["parameter_value"] = table["parameter_value"].astype(float).round(6)
    return table


def run_labels(table, value, run_seed):
    """Cluster label of every cell (in dataset order) for one run."""
    run = table[np.isclose(table.parameter_value, value) & (table.seed == run_seed)]
    if run.empty:
        raise ValueError(f"No run with parameter {value} and seed {run_seed}")
    labels = run.set_index("cell_id").loc[adata.obs_names, "cluster"]
    # sort clusters numerically in the legend
    order = sorted(labels.unique(), key=lambda v: (len(str(v)), str(v)))
    return pd.Categorical(labels.astype(str), [str(v) for v in order])


def draw(ax, column, title, legend_on_data=False):
    sc.pl.umap(adata, color=column, ax=ax, show=False, title=title,
               frameon=False, size=8,
               legend_loc="on data" if legend_on_data else "right margin",
               legend_fontsize=7 if legend_on_data else 8,
               legend_fontoutline=2)


clusters = {m: load_clusters(m) for m in PRETTY}

# --------------------------------------------- main comparison panel (2x2)
settings = (main[["method", "parameter_value", "comparison_setting"]]
            .drop_duplicates().set_index("method"))

composition = []
panels = [(label_column, f"Reference labels ({adata.obs[label_column].nunique()} types)")]
for method in PRETTY:
    if method not in settings.index:
        continue
    value = float(settings.loc[method, "parameter_value"])
    column = f"plot_{method}"
    adata.obs[column] = run_labels(clusters[method], value, seed)
    n_found = adata.obs[column].nunique()
    panels.append((column, f"{PRETTY[method]} ({settings.loc[method, 'comparison_setting']}, "
                           f"seed {seed}): {n_found} clusters"))
    table = pd.crosstab(adata.obs[column], adata.obs[label_column])
    long = table.stack().rename("n_cells").reset_index()
    long.columns = ["cluster", "reference_label", "n_cells"]
    long.insert(0, "comparison_setting", settings.loc[method, "comparison_setting"])
    long.insert(0, "seed", seed)
    long.insert(0, "method", method)
    composition.append(long[long.n_cells > 0])

fig, axes = plt.subplots(2, 2, figsize=(14, 11), constrained_layout=True)
for ax, (column, title) in zip(axes.flat, panels):
    draw(ax, column, title)
for ax in list(axes.flat)[len(panels):]:
    ax.axis("off")
fig.suptitle(f"{dataset_name}: clusters of each method on the same UMAP", fontsize=13)
fig.savefig(FIGURES / "umap_main_comparison.png", dpi=180, bbox_inches="tight")
plt.close(fig)

pd.concat(composition, ignore_index=True).to_csv(
    RESULTS / "cluster_composition.csv", index=False)

# --------------------------------------------- parameter grids per method
grids = [
    ("kmeans", config["k_values"], "K"),
    ("sc3s", config["k_values"], "K"),
    ("leiden", sorted(set(map(float, config["leiden_resolutions"]))), "resolution"),
]
for method, values, name in grids:
    n_cols = 4
    n_rows = int(np.ceil((len(values) + 1) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.6 * n_cols, 4.3 * n_rows),
                             constrained_layout=True)
    axes = axes.flat
    draw(axes[0], label_column, "Reference labels", legend_on_data=True)
    for ax, value in zip(axes[1:], values):
        column = f"grid_{method}_{value}"
        adata.obs[column] = run_labels(clusters[method], float(value), seed)
        draw(ax, column, f"{name}={value:g}: {adata.obs[column].nunique()} clusters",
             legend_on_data=True)
    for ax in list(axes)[len(values) + 1:]:
        ax.axis("off")
    fig.suptitle(f"{dataset_name}: {PRETTY[method]} for every {name} (seed {seed})",
                 fontsize=13)
    fig.savefig(FIGURES / f"umap_{method}_grid.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

print("Saved figures/umap_main_comparison.png, umap_kmeans_grid.png, "
      "umap_sc3s_grid.png, umap_leiden_grid.png")
print("Saved results/cluster_composition.csv")
