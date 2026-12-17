# Clustering Methods for Single-Cell RNA-Sequencing Data

CSE 3800 / BME 4800 / CSE 5800 Bioinformatics, Fall 2026, Group 7

A reproducible comparison of three clustering methods, **K-means**, **Leiden** and **SC3s**, on the same single-cell RNA-seq dataset. For each method we measure:

- how well its clusters recover known cell types
- how well separated its clusters are
- how many clusters it finds
- how long it takes
- how much its results change with key parameters and random seeds

## Contents

- [Methods compared](#methods-compared)
- [Dataset](#dataset)
- [Repository structure](#repository-structure)
- [Setup](#setup)
- [How to run](#how-to-run)
- [Results files](#results-files)
- [Current results](#current-results)
- [Evaluation and fair-comparison rules](#evaluation-and-fair-comparison-rules)
- [Reproducibility notes and limitations](#reproducibility-notes-and-limitations)
- [Shared settings](#shared-settings)
- [Best practices (Git)](#best-practices-git)
- [Team and timeline](#team-and-timeline)
- [References](#references)

## Methods compared

| Method  | Description                                                       | Key parameter          | Script              |
| :------ | :---------------------------------------------------------------- | :--------------------- | :------------------ |
| K-means | Classical centroid-based baseline, run in PCA space               | K (number of clusters) | `src/run_kmeans.py` |
| Leiden  | Graph-based community detection on a k-nearest-neighbour graph    | resolution             | `src/run_leiden.py` |
| SC3s    | Consensus clustering designed for scRNA-seq (Quah & Hemberg 2022) | K (number of clusters) | `src/run_sc3s.py`   |

All methods receive the same 30-component PCA representation. Leiden also uses the kNN graph built from those PCs. Reference labels are used **only for evaluation**, never as features or for tuning.

## Dataset

**Zhengmix8eq**: an equal-proportion mixture of eight FACS-purified peripheral blood mononuclear cell populations from Zheng et al. (2017), as used in the DuoClustering2018 benchmark (Duò et al. 2018).

**Source.** We downloaded the dataset in AnnData (`.h5ad`) format from the Open Science Framework: <https://osf.io/download/mbs6t/>. The downloaded file has 3,994 cells, 15,716 genes, raw UMI counts, and eight experimentally derived cell-population labels.

| Property              | Value                                                                                                                            |
| :-------------------- | :------------------------------------------------------------------------------------------------------------------------------- |
| Cells                 | 3,994                                                                                                                            |
| Genes                 | 15,716 (`X` keeps the original raw UMI counts)                                                                                   |
| Reference labels      | `obs["cell_annotation"]`, 8 types, none missing                                                                                  |
| Cells per type        | 600 cd56.nk, 600 cd14.monocytes, 500 memory.t, 499 b.cells, 499 naive.t, 498 regulatory.t, 400 cd4.t.helper, 398 naive.cytotoxic |
| Shared representation | `obsm["X_pca"]`, 30 PCs                                                                                                          |

### Data preparation

The dataset was already in AnnData format, but it still needed preprocessing before clustering. Two scripts do this; their outputs are already in `data/`, so **you only need to rerun them to rebuild the data from scratch**.

**Step A: `scripts/build_zhengmix8eq_pca.py`**

- Input: `data/Zhengmix8eq.h5ad` (the download).
- Output: `data/zhengmix8eq_pca.h5ad`.
- What it does. `X` keeps the raw UMI counts; the processed values are stored separately, and the settings are recorded in `adata.uns["group7_preprocessing"]`:
  1. Library-size normalisation to 10,000 counts per cell, then log1p (genes detected in ≥ 3 cells are used for gene selection).
  2. Selection of 2,000 highly variable genes: log(variance/mean), z-scored within 20 bins of mean expression.
  3. Gene-wise scaling (z-score) of those genes, with values clipped at 10.
  4. PCA to 30 components (scikit-learn randomized PCA, random_state 0), stored in `obsm["X_pca"]`.
  5. A 15-nearest-neighbour graph on the PCA features (UMAP-style fuzzy graph), stored in `obsp`.
- Uses only scipy, scikit-learn and h5py.
- Side files, in `data/` and ignored by Git: reference labels, label counts, PCA coordinates (CSV) and a JSON summary.
- Rerunning it on another machine gave identical genes and HVGs, and PCs equal up to float32 rounding (max relative difference 0.03%; 8 of 105,772 kNN edges differ).

**Step B: `scripts/compute_umap_scanpy.py`**

- Input: `data/zhengmix8eq_pca.h5ad`.
- Output: `data/zhengmix8eq_scanpy_umap.h5ad`.
- What it does: rebuilds the 15-neighbour graph with Scanpy (`sc.pp.neighbors`) and adds a Scanpy UMAP (`sc.tl.umap`), both with random_state 0. `X_pca` is copied unchanged.

| File in `data/`                | Contents                                                   | Used by                                                 |
| :----------------------------- | :--------------------------------------------------------- | :------------------------------------------------------ |
| `zhengmix8eq_scanpy_umap.h5ad` | raw counts + `X_pca` + Scanpy kNN graph + `X_umap`         | **All analysis scripts** (`data_path` in `config.yaml`) |
| `zhengmix8eq_pca.h5ad`         | raw counts + identical `X_pca` + Step A kNN graph; no UMAP | Input of Step B only                                    |
| `Zhengmix8eq.h5ad`             | the OSF download (not in Git; download it to rebuild)      | Input of Step A only                                    |

The two processed files have **identical** `X_pca` matrices and cell order. K-means and SC3s therefore get the same input from either file. Only Leiden depends on the graph, and its saved results use the Scanpy graph. `data/*.h5ad` is in `.gitignore`, so the two processed files were added to Git on purpose.

## Repository structure

```text
Zhengmix8eq/
├── README.md
├── config.yaml                 # Shared settings: data file, PCs, seeds, K values, resolutions
├── .gitignore
│
├── data/
│   ├── zhengmix8eq_scanpy_umap.h5ad   # used by every analysis script
│   └── zhengmix8eq_pca.h5ad           # PCA-ready data (source of the file above)
│
├── scripts/                    # Data preparation (already done; outputs are in data/)
│   ├── build_zhengmix8eq_pca.py   # A: OSF download -> normalise, HVGs, scale, PCA, kNN graph
│   └── compute_umap_scanpy.py     # B: Scanpy kNN graph + UMAP
│
├── src/
│   ├── inspect_dataset.py      # Dataset summary (cells, genes, label counts)
|   ├── choose_k.py             # Choose k for K-means without reference labels
│   ├── run_kmeans.py           # K-means: every K x every seed
│   ├── run_leiden.py           # Leiden: every resolution x every seed
│   ├── run_sc3s.py             # SC3s: every K x every seed
│   ├── evaluate.py             # ARI, NMI, silhouette, n_clusters + runtime -> results/metrics.csv
│   ├── finalize_results.py     # Main comparison, summary tables, comparison/sensitivity figures
│   ├── make_umap_figures.py    # UMAP figures for all methods + cluster composition table
│   └── make_report_figures.py  # Report figures (PDF) + report/results_numbers.tex
│
├── results/                    # CSV outputs (see "Results files")
├── figures/                    # Final figures for the report and slides
├── notebooks/                  # Exploration only; final results come from src/
└── report/                     # Final report: main.tex, results_numbers.tex, figures/, main.pdf
```

## Setup

See the root README

## How to run

Run from inside Zhengmix8eq/. All settings are read from `config.yaml`.

```bash
conda activate 3800-team-7

# (Only to rebuild the data from scratch: download https://osf.io/download/mbs6t/
#  as data/Zhengmix8eq.h5ad, then run
#      python scripts/build_zhengmix8eq_pca.py
#      python scripts/compute_umap_scanpy.py
#  and rerun ALL of steps 1-4 below.)

# 0. Check the dataset
python src/inspect_dataset.py

# 1. Cluster (each saves every run: 10 seeds x every K / resolution)
python src/run_kmeans.py      # 60 runs
python src/run_leiden.py      # 70 runs
python src/run_sc3s.py        # 60 runs

# 2. Score every run (one complete metrics.csv, runtimes included)
python src/evaluate.py

# 3. Combine the three methods: tables + comparison and sensitivity figures
python src/finalize_results.py

# 4. UMAP figures for all three methods on the same layout
python src/make_umap_figures.py

# 5. Report figures + numbers, then compile the LaTeX report
python src/make_report_figures.py
cd report && pdflatex main.tex && pdflatex main.tex && cd ..
```

- Every number in `report/main.tex` comes from `report/results_numbers.tex`, which step 5 writes from `results/*.csv`, so after a rerun the tables and numbers in the report update on recompiling. Reread the Results and Discussion sentences after a rerun, in case a ranking changes.
- Steps 2–5 only read the CSVs in `results/`, so they can be rerun at any time in a few seconds without re-clustering.
- Each step needs only the output of the previous step.
- **Official results** (the numbers and figures in the report) are produced on the team VM. Laptops are for writing and testing code.
- The data preparation scripts in `scripts/` do not need to be run: their outputs are already in `data/`. If you rebuild the data, rerun **all** clustering steps. Rebuilding changes the PCs slightly (float32 rounding) and the Scanpy UMAP layout, and Leiden's graph comes from `zhengmix8eq_scanpy_umap.h5ad`.

### Running on the team VM

```bash
tmux new -s work               # or: tmux attach -t work   (resume a session)
cd ~/3800-team-7
conda activate 3800-team-7
git checkout main && git pull
python src/run_kmeans.py       # etc.
```

tmux keeps jobs running if your connection drops (Ctrl+B then D to detach).

## Results files

### Cluster assignments: `results/clusters_<method>.csv`

One row per cell per run, so 3,994 cells × number of runs.

| Column            | Description                                                  |
| :---------------- | :----------------------------------------------------------- |
| `cell_id`         | Cell barcode from `adata.obs_names`                          |
| `cluster`         | Cluster assigned by the method                               |
| `method`          | `Kmeans`, `leiden` or `SC3s` (as written by each run script) |
| `seed`            | Random seed used                                             |
| `parameter`       | `K` or `resolution`                                          |
| `parameter_value` | Value of K or of the Leiden resolution                       |
| `run_id`          | Leiden only, e.g. `lr[1.0]seed[0]`                           |

| File                  | Runs |    Rows |
| :-------------------- | ---: | ------: |
| `clusters_kmeans.csv` |   60 | 239,640 |
| `clusters_leiden.csv` |   70 | 279,580 |
| `clusters_sc3s.csv`   |   60 | 239,640 |

### Runtimes: `results/runtime_<method>.csv`

One row per run (`method, seed, parameter, parameter_value, runtime_seconds`; Leiden also has `run_id`, `n_clusters`).

### Metrics: `results/metrics.csv` (190 rows, one per run)

Written by `src/evaluate.py`. This is the **single, complete** metrics table for all three methods. Method and parameter names are lower case (`kmeans`/`leiden`/`sc3s`, `k`/`resolution`), so the methods can be combined directly.

| Column            | Description                                                             |
| :---------------- | :---------------------------------------------------------------------- |
| `method`          | `kmeans`, `leiden` or `sc3s`                                            |
| `seed`            | Random seed used                                                        |
| `parameter`       | `k` or `resolution`                                                     |
| `parameter_value` | Value of K or of the Leiden resolution                                  |
| `ari`             | Adjusted Rand Index vs reference labels                                 |
| `nmi`             | Normalized Mutual Information vs reference labels                       |
| `silhouette`      | Silhouette score in 30-PC PCA space (2,000-cell sample, random_state 0) |
| `n_clusters`      | Number of clusters found                                                |
| `runtime_seconds` | Clustering time of the run (from `runtime_<method>.csv`)                |

`evaluate.py` stops with an error if any run is missing a runtime or appears twice.

### Combined outputs (`src/finalize_results.py`, `src/make_umap_figures.py`)

| File                                                                         | What it holds                                                                                                       |
| :--------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------ |
| `results/main_comparison.csv`                                                | The 30 runs of the head-to-head comparison (10 seeds × 3 methods)                                                   |
| `results/summary_main.csv`                                                   | Mean and SD per method of those runs (the main results table)                                                       |
| `results/sensitivity_summary.csv`                                            | Mean and SD for every method and every K / resolution                                                               |
| `results/seed_stability_pairs.csv`                                           | ARI between every pair of seeds, for every method and K / resolution                                                |
| `results/celltype_recovery_f1.csv`                                           | Best-match F1 of each reference cell type (main comparison, mean over seeds)                                        |
| `report/figures/*.pdf`                                                       | The five report figures (main metrics, UMAP strip, agreement vs clusters found, seed stability, cell-type recovery) |
| `results/cluster_composition.csv`                                            | Cells of each reference type in each cluster (seed 0 runs of the main comparison)                                   |
| `figures/comparison_quality.png`                                             | ARI, NMI, silhouette, main comparison                                                                               |
| `figures/comparison_runtime.png`                                             | Clustering runtime, main comparison                                                                                 |
| `figures/sensitivity.png`                                                    | Metrics vs K (K-means, SC3s) and vs resolution (Leiden), plus Leiden cluster counts                                 |
| `figures/umap_main_comparison.png`                                           | Reference labels, K-means, Leiden and SC3s on the same UMAP                                                         |
| `figures/umap_kmeans_grid.png`, `umap_sc3s_grid.png`, `umap_leiden_grid.png` | Each method for every K / resolution (seed 0)                                                                       |
| `figures/leiden_res1_seed0_umap.png`                                         | Leiden at resolution 1.0, seed 0 (made by `run_leiden.py`)                                                          |
| `figures/umap_kmeans_k_by_seed.png`, `umap_sc3s_k_by_seed.png`               | Seed-stability views (K = 4, 8, 12 × seeds 0, 3, 6, 9), made by the notebooks                                       |

## Current results

Main comparison: mean ± SD over 10 seeds (`results/summary_main.csv`; full pipeline rerun from the OSF download).

| Method  | Setting        | Clusters found |           ARI |           NMI |    Silhouette |   Runtime (s) |
| :------ | :------------- | -------------: | ------------: | ------------: | ------------: | ------------: |
| K-means | K = 8          |              8 | 0.415 ± 0.007 | 0.639 ± 0.001 | 0.168 ± 0.003 | 0.163 ± 0.037 |
| Leiden  | resolution 1.0 |      7.2 ± 0.6 | 0.540 ± 0.011 | 0.693 ± 0.005 | 0.138 ± 0.008 | 0.161 ± 0.045 |
| SC3s    | K = 8          |              8 | 0.488 ± 0.044 | 0.650 ± 0.022 | 0.086 ± 0.021 | 0.115 ± 0.011 |

Observations (details and figures in `report/main.pdf`):

- **Agreement with the reference:** Leiden agrees best with the reference labels (highest ARI and NMI), then SC3s, then K-means. This holds at every comparable number of clusters.
- **Seed stability** (ARI between runs with different seeds, main setting): K-means 0.93, Leiden 0.90, but SC3s only 0.57 (minimum 0.43). SC3s becomes less stable as K grows. With the default `n_runs = 5`, its mini-batch consensus still depends strongly on the seed.
- **Silhouette:** K-means has the highest silhouette, as expected, because it optimises compact clusters in the same PCA space. Silhouette is highest (≈ 0.41) for the coarsest partitions (K = 4–6, resolution 0.1), exactly where ARI is lowest, so silhouette and ARI rank the methods and settings differently.
- **Parameter sensitivity:**
  - Leiden's ARI peaks at resolution 1.5 (0.572, about 11 clusters), while its NMI peaks at 0.5 (0.732, 5 clusters).
  - K-means ARI is best at K = 8–10.
  - SC3s ARI is best at K = 8 (0.488), with large seed variation.
- **Cell types** (best-match F1, `results/celltype_recovery_f1.csv`):
  - B cells and NK cells are recovered by every method (F1 ≥ 0.9).
  - CD14 monocytes are recovered by Leiden and SC3s (0.96, 0.93), but K-means splits them into four clusters in every seed (F1 0.56).
  - The CD4 T-cell populations (T helper, memory, naive, regulatory) are poorly recovered by all methods (F1 0.26–0.52).

## Evaluation and fair-comparison rules

- **ARI and NMI** compare predicted clusters to `cell_annotation`. The **silhouette** score is computed on the 30-PC representation.
- **K for K-means and SC3s:** the main comparison uses K = 8, the number of reference cell types. This is the same for both methods and is stated in every figure.
- **Leiden resolution:** Leiden cannot be given K. For the main comparison we use the resolution whose **median cluster count over seeds is closest to 8**; ties go to the resolution closest to the default 1.0. On Zhengmix8eq this is resolution 1.0 (median 7 clusters). The choice uses cluster counts only, never ARI/NMI, so the reference labels are not used for tuning.
- **Full sweeps:** all K values and resolutions, with all 10 seeds, are kept in `metrics.csv` and shown in the sensitivity figure.

## Reproducibility notes and limitations

- **Runtime** is the clustering step only. Shared PCA and kNN-graph construction are not timed, and Leiden's graph is precomputed. Sub-second timings include warm-up effects (e.g. the first run of a script is slower), so compare methods by mean ± SD, not single runs.
- **Same machine, same results:** on one machine with the same package versions, every seed gives the same labels.
- **Different machines:** Leiden reproduces exactly. K-means and especially SC3s (mini-batch K-means on float32 PCA values) can give different labels on a different machine or BLAS library. A test rerun on another Linux machine with the same input and package versions reproduced all Leiden runs exactly and 57/60 K-means runs, but none of the 60 SC3s runs (SC3s K = 8 gave ARI 0.554 there vs 0.478 on the team machine at that time). The SC3s-vs-Leiden ARI ranking is therefore machine-sensitive, and this should be reported as a limitation. The saved results were produced by the team. If you re-cluster, rerun **all** methods on the same machine and then rerun steps 2–4.
- **Data provenance:** every step from the OSF download to the shared representation is scripted (`scripts/build_zhengmix8eq_pca.py`, then `scripts/compute_umap_scanpy.py`), and the settings are stored in each file's `uns["group7_preprocessing"]`. One caveat: the copy of that note inside the current `zhengmix8eq_scanpy_umap.h5ad` still describes the Step A graph and says UMAP was "not computed". It was written before Step B updated the note, so trust Step B's description above. Rerunning Step B corrects it.
- **Scanpy versions:** `sc.tl.leiden(..., flavor="igraph", random_state=...)` was run with Scanpy 1.11.5. Newer Scanpy versions may change the Leiden defaults.

## Shared settings

All members use the values in `config.yaml`. Change them only after the group agrees.

```yaml
dataset_name: Zhengmix8eq
data_path: data/zhengmix8eq_scanpy_umap.h5ad
label_column: cell_annotation
n_pcs: 30
n_neighbors: 15
random_state: 0
seeds: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
k_values: [4, 6, 8, 10, 12, 14]
leiden_resolutions: [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
kmeans_n_init: 10
sc3s_n_runs: 5
sc3s_d_range: null # = all 30 PCs
```

## Best practices (Git)

Make a branch for each task, not one per member. Start each one from the latest `main` and merge it back with a pull request when the task is done.

```bash
git checkout main
git pull                          # get everyone's latest work first
git checkout -b sc3s-k-sweep      # new branch for this task
git add .
git commit -m "Run SC3s K sweep (#6)"
git push -u origin sc3s-k-sweep
```

Then open a pull request into `main` (with `Closes #6`), review, merge and delete the branch.

- Name branches after the task (`kmeans-first-run`, `evaluate-script`, `sc3s-k-sweep`).
- Keep branches short (a few days at most).
- Don't edit someone else's method script on your branch unless you've agreed to.
- Coordinate edits to shared files (`config.yaml`, `environment.yml`, `src/evaluate.py`, `src/finalize_results.py`).
- Run `git status` before every commit.

## Team and timeline

| Name              | NetID    |
| :---------------- | :------- |
| Anupama Rajendran | whw24002 |
| Abhi Kamal        | yem24001 |
| Md Mahbub Hasan   | mmh23011 |

- Initial implementation and literature review: November 5, 2026
- Preliminary results presented: November 17/19, 2026
- Final analysis, presentation and written report: December 19/20, 2026

## References

1. F. A. Wolf, P. Angerer, F. J. Theis. SCANPY: large-scale single-cell gene expression data analysis. _Genome Biology_ 19:15, 2018.
2. G. X. Y. Zheng et al. Massively parallel digital transcriptional profiling of single cells. _Nature Communications_ 8:14049, 2017.
3. V. A. Traag, L. Waltman, N. J. van Eck. From Louvain to Leiden: guaranteeing well-connected communities. _Scientific Reports_ 9:5233, 2019.
4. F. X. Quah, M. Hemberg. SC3s: efficient scaling of single cell consensus clustering to millions of cells. _BMC Bioinformatics_ 23:536, 2022.
5. A. Duò, M. D. Robinson, C. Soneson. A systematic performance evaluation of clustering methods for single-cell RNA-seq data. _F1000Research_ 7:1141, 2018. (Source of the Zhengmix8eq mixture.)
6. P. Xu et al. scCluBench: Comprehensive Benchmarking of Clustering Algorithms for Single-Cell RNA Sequencing. _Proc. AAAI_ 40(2):1364–1372, 2026.
