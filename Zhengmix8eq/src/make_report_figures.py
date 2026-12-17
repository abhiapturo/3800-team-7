"""Figures and numbers for the final report (report/main.tex).

Run from the repository root, after src/finalize_results.py:
    python src/evaluate.py
    python src/finalize_results.py
    python src/make_report_figures.py
    cd report && pdflatex main.tex && pdflatex main.tex

Inputs: results/*.csv and the dataset in config.yaml (for labels and UMAP).
Outputs (report-sized PDFs, 6.3 in wide):
    report/figures/fig_main_metrics.pdf      ARI, NMI, silhouette (main comparison)
    report/figures/fig_umap_strip.pdf        reference labels + one run of each method
    report/figures/fig_agreement_vs_k.pdf    ARI / NMI against number of clusters found
    report/figures/fig_seed_stability.pdf    agreement between runs with different seeds
    report/figures/fig_celltype_recovery.pdf best-match F1 of each cell type
    report/results_numbers.tex               every number quoted in the report, as
                                             LaTeX macros, so the report updates
                                             itself after a rerun
"""
from itertools import combinations
from pathlib import Path

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.lines
import matplotlib.ticker
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

METHODS = ["kmeans", "leiden", "sc3s"]
PRETTY = {"kmeans": "K-means", "leiden": "Leiden", "sc3s": "SC3s"}
COLORS = {"kmeans": "#257de0", "leiden": "#f47230", "sc3s": "#00b894"}
MARKERS = {"kmeans": "o", "leiden": "s", "sc3s": "^"}
# 8-slot categorical palette (validated for colour-blind separation); used for
# the 8 reference cell types, which are also labelled directly on the plot
TYPE_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600",
               "#ee7fac", "#008a17", "#6a4ce2", "#ec4647", "#c24bb0", "#17becf"]
EXTRA_COLORS = ["#4d4d4d", "#9c9c9c", "#1a1a1a", "#c7c7c7"]  # unmatched clusters
INK, MUTED, GRID = "#222222", "#666666", "#e3e3e3"
WIDTH = 6.3  # inches, one-column text width

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#9c9c9c", "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def tidy(ax, grid_axis="y"):
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


# ------------------------------------------------------------------ inputs
with open(ROOT / "config.yaml", encoding="utf-8") as f:
    config = yaml.safe_load(f)
adata = ad.read_h5ad(ROOT / config["data_path"])
label_column = config["label_column"]
truth = adata.obs[label_column].astype(str)
types = sorted(truth.unique())
reference_k = len(types)

metrics = pd.read_csv(RESULTS / "metrics.csv")
summary = pd.read_csv(RESULTS / "summary_main.csv").set_index("method")
sens = pd.read_csv(RESULTS / "sensitivity_summary.csv")
main = pd.read_csv(RESULTS / "main_comparison.csv")
setting = main.drop_duplicates("method").set_index("method")["parameter_value"].to_dict()

clusters = {}
for m in METHODS:
    tab = pd.read_csv(RESULTS / f"clusters_{m}.csv", dtype={"cell_id": str})
    tab["parameter_value"] = tab["parameter_value"].astype(float).round(6)
    clusters[m] = tab


def labels_of(method, value, seed):
    t = clusters[method]
    run = t[np.isclose(t.parameter_value, value) & (t.seed == seed)]
    return run.set_index("cell_id").loc[adata.obs_names, "cluster"].astype(str).to_numpy()


seeds = sorted(clusters["kmeans"].seed.unique())
main_runs = {m: {s: labels_of(m, setting[m], s) for s in seeds} for m in METHODS}

# --------------------------------------------- Fig: main comparison bars
fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.1), constrained_layout=True)
for ax, key, title in zip(axes, ("ari", "nmi", "silhouette"),
                          ("ARI vs reference", "NMI vs reference", "Silhouette (PCA space)")):
    for i, m in enumerate(METHODS):
        mean, sd = summary.loc[m, f"{key}_mean"], summary.loc[m, f"{key}_std"]
        ax.bar(i, mean, width=0.62, color=COLORS[m], yerr=sd, capsize=2.5,
               error_kw={"elinewidth": 0.8, "ecolor": INK, "capthick": 0.8})
        ax.annotate(f"{mean:.3f}", (i, mean + sd), xytext=(0, 2),
                    textcoords="offset points", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(range(3), [PRETTY[m] for m in METHODS])
    ax.set_title(title)
    ax.margins(y=0.15)
    tidy(ax)
fig.savefig(OUT / "fig_main_metrics.pdf")
plt.close(fig)

# --------------------------------------------- Fig: UMAP strip (seed 0)
umap = adata.obsm["X_umap"]
type_color = dict(zip(types, TYPE_COLORS))


def cluster_colors(pred):
    """Colour each cluster like the reference type it overlaps most (one-to-one);
    clusters left over (splits) get greys."""
    table = pd.crosstab(pred, truth.to_numpy())
    pairs = table.stack().sort_values(ascending=False)
    used_c, used_t, colour = set(), set(), {}
    for (c, t), n in pairs.items():
        if n == 0 or c in used_c or t in used_t:
            continue
        colour[c] = type_color[t]
        used_c.add(c)
        used_t.add(t)
    extra = iter(EXTRA_COLORS * 5)
    for c in table.index:
        colour.setdefault(c, next(extra))
    return np.array([colour[c] for c in pred]), table.shape[0], table.shape[0] - len(used_t)


order = np.random.default_rng(0).permutation(adata.n_obs)  # no colour drawn on top
fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 2.55), constrained_layout=True)
axes[0].scatter(umap[order, 0], umap[order, 1], s=0.6, linewidths=0,
                c=[type_color[t] for t in truth.to_numpy()[order]], rasterized=True)
axes[0].set_title("Reference labels")
umap_counts = {}
for ax, m in zip(axes[1:], METHODS):
    colours, n, n_extra = cluster_colors(main_runs[m][seeds[0]])
    umap_counts[m] = (n, n_extra)
    ax.scatter(umap[order, 0], umap[order, 1], s=0.6, linewidths=0,
               c=colours[order], rasterized=True)
    ax.set_title(f"{PRETTY[m]} ({n} clusters)")
for ax in axes:
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_aspect("equal", adjustable="datalim")
handles = [matplotlib.lines.Line2D([], [], marker="o", linestyle="", markersize=4,
                                  color=type_color[t], label=t) for t in types]
fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False,
           fontsize=7, handletextpad=0.2, columnspacing=1.2)
fig.savefig(OUT / "fig_umap_strip.pdf", dpi=400)
plt.close(fig)

# --------------------------------------------- Fig: agreement vs clusters found
fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.4), constrained_layout=True)
for ax, key, name in zip(axes, ("ari", "nmi"), ("ARI", "NMI")):
    for m in METHODS:
        t = sens[sens.method == m].sort_values("n_clusters_mean")
        ax.errorbar(t.n_clusters_mean, t[f"{key}_mean"], yerr=t[f"{key}_std"],
                    xerr=t.n_clusters_std if m == "leiden" else None,
                    color=COLORS[m], marker=MARKERS[m], markersize=4, linewidth=1.4,
                    capsize=2, elinewidth=0.7, label=PRETTY[m])
    ax.axvline(reference_k, color="#9c9c9c", linestyle=":", linewidth=0.9)
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(2))
    ax.set_xlabel("Number of clusters found")
    ax.set_ylabel(name)
    tidy(ax, "both")
axes[0].legend(frameon=False, loc="lower right")
fig.savefig(OUT / "fig_agreement_vs_k.pdf")
plt.close(fig)

# --------------------------------------------- Fig: seed stability
pair_rows = []
for m in METHODS:
    t = clusters[m]
    for value in sorted(t.parameter_value.unique()):
        runs = {s: labels_of(m, value, s) for s in seeds}
        for a, b in combinations(seeds, 2):
            pair_rows.append((m, value, adjusted_rand_score(runs[a], runs[b])))
pairs = pd.DataFrame(pair_rows, columns=["method", "parameter_value", "ari"])
pairs.to_csv(RESULTS / "seed_stability_pairs.csv", index=False)
main_pairs = pd.concat([pairs[(pairs.method == m) & np.isclose(pairs.parameter_value, setting[m])]
                        for m in METHODS])

fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.4), constrained_layout=True,
                         gridspec_kw={"width_ratios": [1, 1.35]})
ax = axes[0]
rng = np.random.default_rng(1)
for i, m in enumerate(METHODS):
    v = main_pairs[main_pairs.method == m].ari.to_numpy()
    ax.boxplot(v, positions=[i], widths=0.5, showfliers=False,
               medianprops={"color": INK, "linewidth": 1},
               boxprops={"color": "#9c9c9c"}, whiskerprops={"color": "#9c9c9c"},
               capprops={"color": "#9c9c9c"})
    ax.scatter(i + rng.uniform(-0.17, 0.17, len(v)), v, s=9, color=COLORS[m],
               marker=MARKERS[m], linewidths=0, alpha=0.85, zorder=3)
ax.set_xticks(range(3), [f"{PRETTY[m]}\n({main.loc[main.method == m, 'comparison_setting'].iloc[0]})"
                         for m in METHODS])
ax.set_ylabel("ARI between two seeds")
ax.set_ylim(0, 1.02)
ax.set_title("Main comparison setting (45 seed pairs)")
tidy(ax)
ax = axes[1]
stab = (pairs.groupby(["method", "parameter_value"]).ari.mean().rename("stability")
        .reset_index().merge(sens[["method", "parameter_value", "n_clusters_mean"]],
                             on=["method", "parameter_value"]))
for m in METHODS:
    t = stab[stab.method == m].sort_values("n_clusters_mean")
    ax.plot(t.n_clusters_mean, t.stability, color=COLORS[m], marker=MARKERS[m],
            markersize=4, linewidth=1.4, label=PRETTY[m])
ax.axvline(reference_k, color="#9c9c9c", linestyle=":", linewidth=0.9)
ax.set_xlabel("Number of clusters found")
ax.set_ylabel("Mean ARI between seeds")
ax.set_ylim(0, 1.02)
ax.set_title("All K values / resolutions")
ax.legend(frameon=False, loc="lower left")
tidy(ax, "both")
fig.savefig(OUT / "fig_seed_stability.pdf")
plt.close(fig)

# --------------------------------------------- Fig: cell-type recovery (best-match F1)
def best_f1(pred):
    table = pd.crosstab(truth.to_numpy(), pred)
    size_t = table.sum(axis=1).to_numpy()[:, None]
    size_c = table.sum(axis=0).to_numpy()[None, :]
    f1 = 2 * table.to_numpy() / (size_t + size_c)
    return pd.Series(f1.max(axis=1), index=table.index)


recovery = pd.DataFrame({m: pd.concat([best_f1(p) for p in main_runs[m].values()], axis=1).mean(axis=1)
                         for m in METHODS}).loc[types]
recovery.to_csv(RESULTS / "celltype_recovery_f1.csv")
fig, ax = plt.subplots(figsize=(3.6, 2.7), constrained_layout=True)
ramp = matplotlib.colors.LinearSegmentedColormap.from_list(
    "blue", ["#eaf2fd", "#9dc8f7", "#338ced", "#1b64be", "#0e3d7e"])
ax.imshow(recovery.to_numpy(), cmap=ramp, vmin=0, vmax=1, aspect="auto")
for (i, j), v in np.ndenumerate(recovery.to_numpy()):
    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
            color="white" if v > 0.62 else INK)
ax.set_xticks(range(3), [PRETTY[m] for m in METHODS])
ax.set_yticks(range(len(types)), types)
ax.tick_params(length=0)
for side in ax.spines.values():
    side.set_visible(False)
ax.xaxis.tick_top()
fig.savefig(OUT / "fig_celltype_recovery.pdf")
plt.close(fig)

# --------------------------------------------- numbers for the LaTeX text
between = {}
for a, b in combinations(METHODS, 2):
    between[(a, b)] = np.mean([adjusted_rand_score(main_runs[a][s], main_runs[b][t])
                               for s in seeds for t in seeds])
best = metrics.groupby(["method", "parameter_value"])[["ari", "nmi"]].mean().reset_index()
short = {"kmeans": "Km", "leiden": "Le", "sc3s": "Sc"}
# LaTeX macro names may contain letters only
TYPE_KEY = {"b.cells": "Bcell", "cd14.monocytes": "Mono", "cd4.t.helper": "Thelper",
            "cd56.nk": "NK", "memory.t": "MemT", "naive.cytotoxic": "NaiveCyto",
            "naive.t": "NaiveT", "regulatory.t": "RegT"}


def type_key(t):
    return TYPE_KEY.get(t) or "".join(ch for ch in t.title() if ch.isalpha())
counts = truth.value_counts()
macros = {
    "nCells": f"{adata.n_obs:,}", "nGenes": f"{adata.n_vars:,}",
    "nTypes": str(reference_k), "nSeeds": str(len(seeds)),
    "nRuns": str(len(metrics)),
    "leidenRes": f"{setting['leiden']:g}",
}
for m in METHODS:
    p = short[m]
    for key, name, d in [("ari", "ARI", 3), ("nmi", "NMI", 3), ("silhouette", "Sil", 3),
                         ("n_clusters", "Clu", 1), ("runtime_seconds", "Time", 3)]:
        macros[f"{p}{name}"] = f"{summary.loc[m, f'{key}_mean']:.{d}f}"
        macros[f"{p}{name}Sd"] = f"{summary.loc[m, f'{key}_std']:.{d}f}"
    v = main_pairs[main_pairs.method == m].ari
    macros[f"{p}SeedARI"] = f"{v.mean():.2f}"
    macros[f"{p}SeedARIMin"] = f"{v.min():.2f}"
    b = best[best.method == m]
    top = b.loc[b.ari.idxmax()]
    macros[f"{p}BestARI"] = f"{top.ari:.3f}"
    macros[f"{p}BestARIAt"] = f"{top.parameter_value:g}"
    topn = b.loc[b.nmi.idxmax()]
    macros[f"{p}BestNMI"] = f"{topn.nmi:.3f}"
    macros[f"{p}BestNMIAt"] = f"{topn.parameter_value:g}"
    macros[f"{p}UmapClu"] = str(umap_counts[m][0])
    sm = sens[sens.method == m].set_index("parameter_value")
    macros[f"{p}BestARIClu"] = f"{sm.loc[top.parameter_value, 'n_clusters_mean']:.0f}"
    macros[f"{p}BestNMIClu"] = f"{sm.loc[topn.parameter_value, 'n_clusters_mean']:.0f}"
    macros[f"{p}SilLow"] = f"{sm.silhouette_mean.iloc[0]:.2f}"
    macros[f"{p}SilLowAt"] = f"{sm.index[0]:g}"
    macros[f"{p}AriLow"] = f"{sm.ari_mean.iloc[0]:.3f}"
    macros[f"{p}SdMax"] = f"{sm.ari_std.max():.3f}"
    macros[f"{p}AriMin"] = f"{metrics[metrics.method == m].ari.min():.3f}"
    macros[f"{p}AriMax"] = f"{metrics[metrics.method == m].ari.max():.3f}"
    for t in types:
        macros[f"{p}Rec{type_key(t)}"] = f"{recovery.loc[t, m]:.2f}"
for (a, b), v in between.items():
    macros[f"Agree{short[a]}{short[b]}"] = f"{v:.2f}"
for t in types:
    macros[f"Count{type_key(t)}"] = str(int(counts[t]))
# Leiden cluster counts along the resolution sweep
le = sens[sens.method == "leiden"].set_index("parameter_value")
macros["LeCluLow"] = f"{le.n_clusters_mean.min():.0f}"
macros["LeCluHigh"] = f"{le.n_clusters_mean.max():.1f}"
macros["LeResLow"] = f"{le.index.min():g}"
macros["LeResHigh"] = f"{le.index.max():g}"

with open(ROOT / "report" / "results_numbers.tex", "w", encoding="utf-8") as f:
    f.write("% Generated by src/make_report_figures.py from results/*.csv. Do not edit by hand.\n")
    for k, v in macros.items():
        assert k.isalpha(), k
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

print(f"Saved 5 figures to {OUT.relative_to(ROOT)} and report/results_numbers.tex "
      f"({len(macros)} numbers)")
print(recovery.round(2).to_string())
print({f"{a}-{b}": round(v, 3) for (a, b), v in between.items()})
print(main_pairs.groupby("method").ari.agg(["mean", "min"]).round(3).to_string())
