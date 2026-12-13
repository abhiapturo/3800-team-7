'''
Choose k for K-means without reference labels
'''
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import scanpy as sc
import yaml
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

ROOT = Path(__file__).resolve().parent.parent

config = yaml.safe_load(open(ROOT/"config.yaml"))

adata = sc.read_h5ad(ROOT/config["data_path"])

X = adata.obsm["X_pca"][:,:config["n_pcs"]]
y = adata.obs[config["label_column"]]

k_range = config["k_values"]

rows = []

for k in k_range:
    for seed in config["seeds"]:
        km = KMeans(n_clusters = k, n_init = config["kmeans_n_init"], random_state = seed).fit(X)
        rows.append({
            "k": k,
            "seed": seed,
            "inertia": km.inertia_,
            "silhouette": silhouette_score(X, km.labels_),
            "ari":adjusted_rand_score(y, km.labels_),
        })

        df = pd.DataFrame(rows)
        df.to_csv(ROOT/"results"/"kmeans_choose_k.csv", index=False)

        summary = df.groupby("k")[["inertia","silhouette","ari"]].agg(["mean","std"])
        print(summary.round(3))

        fig, axes = plt.subplots(1, 3, figsize = (13, 3.8))
        panels = [("inertia", "Inertia(within-cluster SS)", "Elbow method"),
        ("silhouette","Silhouette score","Silhouette(no labels)"),
("ari","ARI vs reference", "Agreement with labels")]
        for ax, (col, ylabel, title) in zip(axes, panels):
            ax.errorbar(summary.index, summary[(col, "mean")], 
                        yerr= summary[(col, "std")],
                        marker = "o", capsize=3)
            ax.set(xlabel = "k (number of clusters)", ylabel = ylabel, title = title)
            ax.set_xticks(list(k_range))


        ax.axvline(adata.obs[config["label_column"]].nunique(), ls="--", c="grey", lw=1)

        fig.tight_layout()
        fig.savefig(ROOT/"figures"/"kmeans_choose_k.png", dpi= 300)
        print("Save results/kmeans_choose_k.csv and figures/kmeans_choose_k.png")