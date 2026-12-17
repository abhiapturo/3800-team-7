# Clustering Methods for Single Cell RNA-Sequencing Data

A reproducible comparison of three clustering methods (K-means, Leiden, and SC3s) on the same single-cell RNA seq dataset. We measure how well each method recovers known cell types, how well separated its clusters are, how many clusters it finds, how long it takes, and how much its results change with key parameters and random seeds.

## Contents

- Background
- Methods compared
- Dataset
- Repository Structure
- Setup
- How to run
- Shared file formats
- Evaluation
- Team and responsibilities
- Timeline
- References

### Background

scRNA-seq measures gene expression in individual cells. Clustering groups cells with similar expression profiles, and these groups are then interpreted as cell types. Different clustering methods make different assumptions, so they can produce different groupings, with different stability and computational cost.

Aim

1. Compare agreement between each method's clusters and the reference cell-type labels.
2. Compare cluster separation, runtime and the number of clusters each method finds
3. Examine how results change the key parameters (number of cluster K, Leiden resolution) and random seeds.

### Methods compared

| Column  | Description                                                    |         Key Parameters |
| :------ | -------------------------------------------------------------- | ---------------------: |
| K-means | Classical centroid-based baseline, run in PCA space            | k (number of clusters) |
| Leiden  | Graph-based community detection on a k-nearest neighbour graph |             Resolution |
| SC3s    | Consensus clustering designed for scRNA-seq                    | k (number of clusters) |

All methods receive the same PCA representation.

### Dataset

PBMC68k reduced, bundled with Scanpy:

```Python
import scanpy as sc
adata = sc.datasets.pbmc68k_reduced()
```

- 700 cells × 765 genes; already normalized and scaled (do not normalize or scale again)

### Repository Structure

```text
3800-team-7 (scrna-clustering-comparison)/
├── README.md
├── config.yaml                 # Shared settings: data file, PCs, seeds, K values, resolutions
├── .gitignore
│
├── data/
│   └── pbmc_pca.h5ad           # PCA-ready data (source of the file above)
│
├── scripts/                    # Data preparation (already done; outputs are in data/)
│   └── build_pbmc68k_pca.py    # Preprocess PBMC68K reduced data
│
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

### How to run

Run the steps in order from the PBMC68K_reduced/. All settings are read from config.yaml

```bash
conda activate 3800-team-7

# 1. Preprocess: load data, PCA, neighbour graph, UMAP
python scripts/build_pbmc68k_pca.py

# 2. Run each clustering method (default runs, parameter sweeps and seed repeats)
python src/run_leiden.py
python src/run_kmeans.py
python src/run_sc3s.py

# 3. Score every run
python src/evaluate.py

# 4. Make all figures
python src/make_figures.py
```

Run step 1 first. data/ is not in Git, so after cloning, everyone generates data/pbmc_pca.h5ad locally with preprocess.py. With the same config.yaml, everyone gets the same file.
Each later step can be run on its own once the previous step's output exists.
The dataset is small: each step takes seconds to a few minutes on a laptop.
Laptops are for writing and testing code. Official results (the numbers and figures in the report) are produced on the team VM.
Running on the team VM

Each member uses their own account on the VM and their own clone of the repository.

One-time setup:

```bash
# Install Miniforge in your home folder
cd ~
wget https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash Miniforge3-Linux-x86_64.sh -b
~/miniforge3/bin/conda init bash
source ~/.bashrc

# Set your Git identity, add an SSH key to GitHub (Setup step 3), then clone and create the environment
git config --global user.name "Your Name"
git config --global user.email "your-email@uconn.edu"
git clone git@github.com:<owner>/3800-team-7.git
cd 3800-team-7
conda env create -f environment.yml
```

Each session:

```bash
tmux new -s work               # or: tmux attach -t work   (resume a session)
cd ~/3800-team-7
conda activate 3800-team-7
git checkout main && git pull
python src/preprocess.py       # Run Once (if data/pbmc_pca.h5ad doesn't exist yet)
python src/run_kmeans.py       # etc.
```

tmux keeps jobs running if your connection drops (Ctrl+B then D to detach).
Use sudo apt only for system tools; Python packages go in environment.yml.

### Shared settings

All members use these values. Change them only after the group agrees.

```yaml
n_pcs: 30
n_neighbors: 15
seeds: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
k_values: [4, 6, 8, 10, 12, 14]
leiden_resolutions: [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
label_column: bulk_labels
data_path: data/pbmc_pca.h5ad
```

### Shared file formats

Every method saves result in the same format, so one script can evaluate all of them.

** Cluster assignments **: `results/clusters_<method>.csv` one row per cell per run:

| Column          |                       Description |
| :-------------- | --------------------------------: |
| cell_id         | Cell barcode from adata.obs_names |
| Cluster         |    Cluster assigned by the method |
| method          |            Kmeans, Leiden or SC3S |
| seed            |                  Random seed used |
| parameter       |            k or Leiden resolution |
| parameter_value |   Value of k or Leiden resolution |

** Metrics **: `results/metrics.csv` one row per cell per run:

| Column          |                                        Description |
| :-------------- | -------------------------------------------------: |
| method          |                             kmeans, leiden or sc3s |
| seed            |                                   Random seed used |
| parameter       |                             k or leiden resolution |
| parameter_value |                    value of k or leiden resolution |
| n_clusters      |                           Number of clusters found |
| ARI             |            Adjusted Rand Index vs reference labels |
| NMI             | Normalized mutual informations vs reference labels |
| Silhouette      |                      Silhouette score in PCA space |
| runtime         |                                 runtime in seconds |
