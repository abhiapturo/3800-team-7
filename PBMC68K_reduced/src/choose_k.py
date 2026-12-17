'''
Choose k for K-means without reference labels
'''
from pathlib import Path
import yaml
import scanpy as sc
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (silhouette_score, adjusted_rand_score, normalized_mutual_info_score)
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent

config = yaml.safe_load(open(ROOT/"config.yaml"))

adata = sc.read_h5ad(ROOT/config["data_path"])

X = np.asarray(adata.obsm["X_pca"][:,:config["n_pcs"]])
y = adata.obs[config["label_column"]].to_numpy()

reference_k = int(pd.Series(y).nunique())

dataset_name =  config.get("dataset_name", Path(config["data_path"]).stem)

k_range = list(config.get("choose_k", config["k_values"]))

seeds = config["seeds"]

rows = []

for k in k_range:
    for seed in seeds:
        km = KMeans(n_clusters = k, n_init = config["kmeans_n_init"], random_state = seed).fit(X)
        labels = km.labels_
        rows.append({
            "k": k,
            "seed": seed,
            "inertia": km.inertia_,
            "silhouette": silhouette_score(X, labels),
            "ari":adjusted_rand_score(y, labels),
            "nmi": normalized_mutual_info_score(y, labels),
        })
    print(f"K={k}: {len(seeds)} seeds done")


def elbow(ks, values):
    '''
    Elbow of a decreasing curve
    '''
    ks = np.asarray(ks, dtype = float)
    v = np.asarray(values, dtype = float)
    x = (ks -ks[0])/(ks[-1]-ks[0])
    yv = (v - v.min())/(v.max()- v.min())
    line = yv[0] + (yv[-1]- yv[0])*x
    return int(ks[np.argmax(line-yv)])



scores = pd.DataFrame(rows)
results_dir = ROOT/"results"
figures_dir = ROOT/"figures"

# make dir if not existing
results_dir.mkdir(exist_ok= True)
figures_dir.mkdir(exist_ok = True)

scores.to_csv(results_dir/"choose_k.csv", index=False)

# metrics table
metrics = ["inertia", "silhouette", "ari", "nmi"]
summary =  scores.groupby("k")[metrics].agg(["mean", "std"])
summary.columns = [f"{m}_{s}" for m, s in summary.columns]
summary = summary.reset_index()


best_k = int(summary.loc[summary.silhouette_mean.idxmax(), "k"])
elbow_k = elbow(summary.k, summary.inertia_mean)
summary["chosen_k_silhouette"] = best_k
summary["elbow_k"] = elbow_k
summary.round(4).to_csv(results_dir/"choose_k_summary.csv", index = False)

# Figure
panels = [("inertia", "Inertia(within-cluster SS)", "Elbow method"),
          ("silhouette", "Silhouette score", "Silhouette(higher - better)")]

fig, axes = plt.subplots(1, 3, figsize = (13, 4), constrained_layout = True)

for ax, (col, ylabel, title) in zip(axes, panels):
    ax.errorbar(summary.k, summary[f"{col}_mean"],
                yerr = summary[f"{col}_std"],
                marker = "o", capsize = 3)
    ax.set(xlabel = "K (number of clusters)",
           ylabel = ylabel,
           title =  title)

ax = axes[2]

for col, name in [("ari", "ARI"), ("nmi", "NMI")]:
    ax.errorbar(summary.k, summary[f"{col}_mean"],
                yerr = summary[f"{col}_std"],
                marker = "o", capsize = 3, label = name)
    ax.set(xlabel = "K (number of clusters)",
           ylabel = "Score vs reference labels",
           title = "Agreement with labels (reference only)")

ax.legend(frameon = False, loc = "lower right")

for ax in axes:
    ax.set_xticks(k_range)
    ax.axvline(best_k, color = "tab:red", lw =1.5)
    ax.axvline(elbow_k, color = "tab:purple", ls="--", lw= 1.5)
    ax.axvline(reference_k, color="grey", ls=":", lw = 1.5)
    ax.grid(color="#e6dedb", linewidth = 0.8)
    ax.set_axisbelow(True)

handles = [Line2D([],[], color = "tab:red", lw=1.5,
                  label= f"Highest silhouette: K= {best_k}"),
            Line2D([],[], color = "tab:purple", ls="--", lw=1.5,
                  label= f"Elbow: K= {elbow_k}"),
            Line2D([],[], color = "tab:grey", ls=":", lw=1.5,
                  label= f"{reference_k} reference cell types")]

fig.legend(handles = handles, loc="lower center", ncol=3, frameon = False,
           bbox_to_anchor = (0.5, -0.1))
fig.suptitle(f"{dataset_name}: choosing K for K-means without labels "
             f"(mean +/- SD over {len(seeds)} seeds)")
fig.savefig(figures_dir/"choose_k.png", dpi=200,
            bbox_inches = "tight")
plt.close(fig)

print(summary.round(4).to_string(index= False))
print(f"\nChosen K(highest mean silhouette): {best_k}")
print(f"Elbow of inertia: {elbow_k}")
print(f"Reference cell types: {reference_k}")
print("Saved results/choose_k.csv, results/choose_k_summary.csv, figures/choose_k.png")