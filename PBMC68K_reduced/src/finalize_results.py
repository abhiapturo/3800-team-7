"""Combine the three methods into the final comparison tables and figures.

Run from the repository root, after src/evaluate.py:
    python src/evaluate.py
    python src/finalize_results.py

Input:
    results/metrics.csv  one row per run (190 runs), with ARI, NMI,
                         silhouette, n_clusters and runtime_seconds

Outputs:
    results/main_comparison.csv      the runs used for the head-to-head
                                     comparison (10 seeds per method):
                                       K-means and SC3s at K = number of
                                       reference cell types (8), and Leiden
                                       at the resolution whose median number
                                       of clusters is closest to 8
    results/summary_main.csv         mean and SD per method of those runs
    results/sensitivity_summary.csv  mean and SD for every method and every
                                     K / resolution (all seeds)
    figures/comparison_quality.png   ARI, NMI, silhouette (main comparison)
    figures/comparison_runtime.png   clustering runtime (main comparison)
    figures/sensitivity.png          how the metrics change with K and with
                                     the Leiden resolution

The Leiden resolution is chosen from cluster counts only, never from ARI or
NMI, so the reference labels are not used to tune Leiden.
"""
from pathlib import Path

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)

METHODS = ["kmeans", "leiden", "sc3s"]
PRETTY = {"kmeans": "K-means", "leiden": "Leiden", "sc3s": "SC3s"}
# Fixed colour per method (same in every figure); checked for colour-blind
# separation. Methods are also told apart by marker shape and by labels.
COLORS = {"kmeans": "#257de0", "leiden": "#f47230", "sc3s": "#00b894"}
MARKERS = {"kmeans": "o", "leiden": "s", "sc3s": "^"}
METRICS = ["ari", "nmi", "silhouette", "n_clusters", "runtime_seconds"]
REQUIRED = ["method", "seed", "parameter", "parameter_value"] + METRICS

plt.rcParams.update({
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#9c9c9c",
    "axes.labelcolor": "#333333",
    "xtick.color": "#555555",
    "ytick.color": "#555555",
    "font.size": 10,
})

# ---------------------------------------------------------------- load
with open(ROOT / "config.yaml", encoding="utf-8") as f:
    config = yaml.safe_load(f)

metrics_file = RESULTS / "metrics.csv"
if not metrics_file.is_file():
    raise SystemExit("results/metrics.csv not found: first run python src/evaluate.py")

metrics = pd.read_csv(metrics_file)
missing = set(REQUIRED) - set(metrics.columns)
if missing:
    raise SystemExit(f"metrics.csv is missing {missing}: rerun python src/evaluate.py")
if metrics["runtime_seconds"].isna().any():
    raise SystemExit("Some runs have no runtime: rerun python src/evaluate.py")
for column in ("method", "parameter"):
    metrics[column] = metrics[column].astype(str).str.lower()
metrics["parameter_value"] = metrics["parameter_value"].astype(float).round(6)

# Number of reference cell types (8 for Zhengmix8eq), read from the data
obs = ad.read_h5ad(ROOT / config["data_path"], backed="r").obs
reference_k = int(obs[config["label_column"]].nunique())
dataset_name = config.get("dataset_name", Path(config["data_path"]).stem)

# ------------------------------------------------- main comparison runs
parts = []
for method in ("kmeans", "sc3s"):
    sub = metrics[(metrics.method == method)
                  & np.isclose(metrics.parameter_value, reference_k)].copy()
    if sub.empty:
        print(f"Warning: no K={reference_k} runs for {method}")
        continue
    sub["comparison_setting"] = f"K={reference_k}"
    parts.append(sub)

leiden = metrics[metrics.method == "leiden"]
leiden_resolution = None
if not leiden.empty:
    # Resolution whose MEDIAN number of clusters (over seeds) is closest to
    # reference_k; ties go to the resolution closest to the default 1.0.
    counts = (leiden.groupby("parameter_value")["n_clusters"].median()
              .rename("median_clusters").reset_index())
    counts["distance_to_k"] = (counts.median_clusters - reference_k).abs()
    counts["distance_to_default"] = (counts.parameter_value - 1.0).abs()
    chosen = counts.sort_values(["distance_to_k", "distance_to_default"]).iloc[0]
    leiden_resolution = float(chosen.parameter_value)
    sub = leiden[np.isclose(leiden.parameter_value, leiden_resolution)].copy()
    sub["comparison_setting"] = f"resolution={leiden_resolution:g}"
    parts.append(sub)
    print(f"Leiden resolution for the main comparison: {leiden_resolution:g} "
          f"(median {chosen.median_clusters:g} clusters; reference has {reference_k})")

if not parts:
    raise SystemExit("No runs available for the main comparison")

main = pd.concat(parts, ignore_index=True)
main = main[["method", "comparison_setting"] + REQUIRED[1:]]
main = main.sort_values(["method", "seed"]).reset_index(drop=True)
main.to_csv(RESULTS / "main_comparison.csv", index=False)

labels = [m for m in METHODS if (main.method == m).any()]


def mean_sd(frame, by):
    """Mean and sample SD of every metric, one row per group."""
    table = frame.groupby(by)[METRICS].agg(["mean", "std"])
    table.columns = [f"{metric}_{stat}" for metric, stat in table.columns]
    table.insert(0, "runs", frame.groupby(by).size())
    return table.reset_index()


summary = mean_sd(main, ["method", "comparison_setting"])
summary["method"] = pd.Categorical(summary["method"], METHODS, ordered=True)
summary = summary.sort_values("method").reset_index(drop=True)
summary.round(4).to_csv(RESULTS / "summary_main.csv", index=False)

sensitivity = mean_sd(metrics, ["method", "parameter", "parameter_value"])
sensitivity.round(4).to_csv(RESULTS / "sensitivity_summary.csv", index=False)

# --------------------------------------------------------------- figures
subtitle = (f"{dataset_name}: K-means and SC3s at K={reference_k}; "
            f"Leiden at resolution {leiden_resolution:g}; mean ± SD over "
            f"{main.groupby('method').size().min()} seeds")


def bar_panel(ax, key, title, fmt):
    stats = summary.set_index("method")
    for i, m in enumerate(labels):
        mean = stats.loc[m, f"{key}_mean"]
        sd = 0.0 if pd.isna(stats.loc[m, f"{key}_std"]) else stats.loc[m, f"{key}_std"]
        ax.bar(i, mean, width=0.6, color=COLORS[m], yerr=sd, capsize=4,
               error_kw={"ecolor": "#333333", "elinewidth": 1})
        ax.annotate(fmt.format(mean), (i, mean + sd), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom",
                    fontsize=9, color="#333333")
    ax.set_xticks(range(len(labels)), [PRETTY[m] for m in labels])
    ax.set_title(title)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.margins(y=0.12)


fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), constrained_layout=True)
for ax, key, title in zip(axes, ("ari", "nmi", "silhouette"),
                          ("ARI vs reference", "NMI vs reference",
                           "Silhouette (PCA space)")):
    bar_panel(ax, key, title, "{:.3f}")
fig.suptitle(subtitle, fontsize=10)
fig.savefig(FIGURES / "comparison_quality.png", dpi=180, bbox_inches="tight")
plt.close(fig)

fig, ax = plt.subplots(figsize=(6.5, 4.2), constrained_layout=True)
bar_panel(ax, "runtime_seconds", "Clustering runtime per run", "{:.3f} s")
ax.set_ylabel("Seconds (clustering step only;\nPCA and kNN graph not timed)")
fig.suptitle(subtitle, fontsize=9)
fig.savefig(FIGURES / "comparison_runtime.png", dpi=180, bbox_inches="tight")
plt.close(fig)


def sweep(ax, method, key):
    tab = sensitivity[sensitivity.method == method].sort_values("parameter_value")
    ax.errorbar(tab.parameter_value, tab[f"{key}_mean"],
                yerr=tab[f"{key}_std"].fillna(0), color=COLORS[method],
                marker=MARKERS[method], markersize=6, linewidth=2, capsize=3,
                label=PRETTY[method])


panels = [("ari", "ARI"), ("nmi", "NMI"), ("silhouette", "Silhouette")]
fig, axes = plt.subplots(2, 4, figsize=(16, 7.5), constrained_layout=True)
# Row 1: methods with a fixed number of clusters K
for ax, (key, title) in zip(axes[0, :3], panels):
    for m in ("kmeans", "sc3s"):
        sweep(ax, m, key)
    ax.set_title(f"{title} vs K")
    ax.set_xlabel("K (number of clusters)")
ax = axes[0, 3]
for m in ("kmeans", "sc3s"):
    sweep(ax, m, "runtime_seconds")
ax.set_title("Runtime vs K")
ax.set_ylim(bottom=0)
ax.set_xlabel("K (number of clusters)")
ax.set_ylabel("Seconds")
axes[0, 0].legend(frameon=False)
for ax in axes[0, :3]:
    ax.axvline(reference_k, color="#9c9c9c", linestyle=":", linewidth=1)
# Row 2: Leiden resolution sweep
for ax, (key, title) in zip(axes[1, :3], panels):
    sweep(ax, "leiden", key)
    ax.set_title(f"Leiden: {title} vs resolution")
    ax.set_xlabel("Leiden resolution")
ax = axes[1, 3]
sweep(ax, "leiden", "n_clusters")
ax.axhline(reference_k, color="#9c9c9c", linestyle=":", linewidth=1)
ax.text(ax.get_xlim()[0], reference_k, f" {reference_k} reference types",
        va="bottom", fontsize=8, color="#555555")
ax.set_title("Leiden: clusters found vs resolution")
ax.set_xlabel("Leiden resolution")
ax.set_ylabel("Number of clusters")
for ax in axes.flat:
    ax.grid(color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
fig.suptitle(f"{dataset_name}: parameter sensitivity (mean ± SD over seeds; "
             f"dotted line = {reference_k} reference cell types)", fontsize=11)
fig.savefig(FIGURES / "sensitivity.png", dpi=180, bbox_inches="tight")
plt.close(fig)

print("Saved main_comparison.csv, summary_main.csv, sensitivity_summary.csv")
print("Saved figures/comparison_quality.png, comparison_runtime.png, sensitivity.png")
print(summary[["method", "comparison_setting", "runs", "n_clusters_mean",
               "ari_mean", "nmi_mean", "silhouette_mean",
               "runtime_seconds_mean"]].round(4).to_string(index=False))
