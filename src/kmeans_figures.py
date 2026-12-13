'''
Choose k for K-means without reference labels
'''
from pathlib import Path
from itertools import combinations
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import yaml
import scanpy as sc
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

ROOT = Path(__file__).resolve().parent.parent

config = yaml.safe_load(open(ROOT/"config.yaml"))

adata = sc.read_h5ad(ROOT/config["data_path"])

X = adata.obsm["X_pca"][:,:config["n_pcs"]]
label_col = config["label_column"]
y = adata.obs[label_col]

k_range = config["k_values"]
seeds = config["seeds"]

clusters = pd.read_csv(ROOT/"results"/"clusters_kmeans.csv")
runtime = pd.read_csv(ROOT/"results"/"runtime_kmeans.csv")


def labels_for(k, seed):
    run = clusters[(clusters.parameter_value ==k) & (clusters.seed == seed)]
    return run.set_index("cell_id").loc[adata.obs_names, "cluster"].to_numpy()

# score for every run
rows = []

for k in k_range:
    for seed in seeds:
        pred = labels_for(k, seed)
        rows.append({
            "k": k,
            "seed": seed,
            "ari":adjusted_rand_score(y, pred),
            "nmi":normalized_mutual_info_score(y, pred)
        })

scores = pd.DataFrame(rows)


# Seed stability
stability = []

for k in k_range:
    runs = [labels_for(k, s) for s in config["seeds"]]
    pair_ari = [adjusted_rand_score(a, b) for a, b in combinations(runs, 2)]
    stability.append({"k": k, "stability_mean": np.mean(pair_ari),
                      "stability_std": np.std(pair_ari)})

stability = pd.DataFrame(stability)

summary = (scores.groupby("k")[["ari","nmi"]].agg(["mean", "std"]))

summary.columns = [f"{m}_{s}" for m, s in summary.columns]

summary = (summary.reset_index().merge(stability, on = "k")
               .merge(runtime.groupby("parameter_value").runtime_seconds.mean()
                      .rename("runtime_mean_s"), left_on="k",
                      right_index = True))

summary.to_csv(ROOT/"results"/"kmeans_summary.csv", index=False)
print(summary.round(3).to_string(index = False))

best_k = int(summary.loc[summary.ari_mean.idxmax(), "k"])
print(f"\nBest k by mean ARI: {best_k}")

#Figure: ARI and NMIvs k

fig, ax = plt.subplots(figsize = (6, 4))
    
for metric, name in [("ari","ARI"),("nmi","NMI")]:
    ax.errorbar(summary.index, summary[(f"{metric}_mean")], 
                        yerr= summary[(f"{metric}_std")],
                        marker = "o", capsize=3, label = name)
ax.axvline(y.nunique(), ls = "--", c ="grey", lw=1, label="10 reference types")
ax.set(xlabel = "k (number of clusters)", ylabel = "Score vs reference labels",
           title = "K-means: agreement with reference", xticks = summary.k)

ax.legend()

fig.tight_layout()
fig.savefig(ROOT/"figures"/"kmeans_scores_vs_k.png", dpi= 300)
plt.close(fig)

# Fig: Seed stability vs k
fig, ax = plt.subplots(figsize = (6,4))
ax.errorbar(summary.k, summary.stability_mean, yerr = summary.stability_std,
            marker = "o", capsize = 3, color = "tab:green")
ax.set(xlabel = "k (number of clusters)", ylabel = "Mean ARI between seed pairs",
       title = "K-Means: stability across 10 seeds", xticks = summary.k, ylim = (0, 1.05))
fig.tight_layout()
fig.savefig(ROOT/"figures"/"kmeans_seed_stability.png", dpi=300)
plt.close(fig)

# Figure: cell type heatmap at best k
pred = labels_for(best_k, config["seeds"][0])
table = pd.crosstab(y.to_numpy(), pred)
table.index.name, table.columns.name = "Reference cell type","K-means cluster"
share = table.div(table.sum(axis = 1), axis = 0)
fig, ax = plt.subplots(figsize = (7, 5))
im =  ax.imshow(share, cmap = "Blues", vmin = 0, vmax = 1)
ax.set_xticks(range(share.shape[1]), share.columns)
ax.set_yticks(range(share.shape[0]), share.index)
for i in range(table.shape[0]):
    for j in range(table.shape[1]):
        if table.iat[i, j]:
            ax.text(j, i, table.iat[i, j], ha="center", va="center", fontsize = 7,
                    color = "white" if share.iat[i, j]>0.5 else "black")
ax.set(xlabel = "Kmeans cluster", title = f"Reference cell types vs kmeans clusters (k={best_k})")
fig.colorbar(im, ax=ax, label="Share of cell type")
fig.tight_layout()
fig.savefig(ROOT/"figures"/"kmeans_celltype_heatmap.png", dpi = 300)
plt.close(fig)

#Figure: UMAP reference vs K-means at best k
adata.obs[f"kmeans_k{best_k}"] = pd.Categorical(pred.astype(str))
fig, axes = plt.subplots(1, 2, figsize = (12, 5))
sc.pl.umap (adata, color = label_col, ax = axes[0], show = False, title = "Reference labels")
sc.pl.umap(adata, color = f"kmeans_k{best_k}", ax = axes[1], show = False,
legend_loc = "on data", title = f"K-means (k = {best_k}, seed 0)")
fig.tight_layout()
fig.savefig(ROOT/"figures"/"kmeans_umap_best_k.png", dpi = 300, bbox_inches = "tight")
plt.close(fig)
print("Saved results/kmeans_summary.csv and 4 figures in figures/")