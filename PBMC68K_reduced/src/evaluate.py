""" This python script is a shared clustering evaluation between
K-means, Leiden, and SC3s. Measurements are in:
Adjusted Rand Index
Normalized Mutual Information
Silhouette Score
Number of clusters
Runtime

Run from the repository root (after the three run_*.py scripts):
    python src/evaluate.py

Inputs:
    results/clusters_<method>.csv   cluster label of every cell in every run
    results/runtime_<method>.csv    clustering time of every run
Output:
    results/metrics.csv             ONE row per run (method, seed, parameter),
                                    with ARI, NMI, silhouette, n_clusters and
                                    runtime_seconds all in the same file

Method and parameter names are written in lower case
(kmeans / leiden / sc3s, and k / resolution), whatever spelling the
run scripts used, so the three methods can be combined directly.
"""

from pathlib import Path
import argparse

import numpy as np
import pandas as pd
import scanpy as sc
import yaml

from sklearn.metrics import (
    adjusted_rand_score, # ARI
    normalized_mutual_info_score, # NMI
    silhouette_score,
)

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.yaml"
RESULTS_DIR = ROOT / "results"

# Keys that identify one clustering run
RUN_KEY = ["method", "seed", "parameter", "parameter_value"]

# Final column order of results/metrics.csv
METRIC_COLUMNS = RUN_KEY + [
    "ari", "nmi", "silhouette", "n_clusters", "runtime_seconds",
]


def normalize_run_keys(df):
    """Use one spelling for run keys in every table:
    method/parameter in lower case (Kmeans -> kmeans, SC3s -> sc3s,
    K -> k), integer seeds and parameter values rounded to 6 decimals,
    so cluster files and runtime files can be matched exactly."""
    df = df.copy()
    for column in ("method", "parameter"):
        df[column] = df[column].astype(str).str.strip().str.lower()
    df["seed"] = pd.to_numeric(df["seed"], errors="raise").astype(int)
    df["parameter_value"] = pd.to_numeric(
        df["parameter_value"], errors="raise"
    ).astype(float).round(6)
    return df


def load_runtimes(methods):
    """Read results/runtime_<method>.csv for every evaluated method.
    Each file must have one row per run (method, seed, parameter,
    parameter_value) with a runtime_seconds column."""
    tables = []
    for method in methods:
        path = RESULTS_DIR / f"runtime_{method}.csv"
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path.name}; rerun src/run_{method}.py"
            )
        tab = pd.read_csv(path)
        missing = set(RUN_KEY + ["runtime_seconds"]) - set(tab.columns)
        if missing:
            raise ValueError(f"{path.name} is missing columns {missing}")
        tables.append(normalize_run_keys(tab)[RUN_KEY + ["runtime_seconds"]])

    runtimes = pd.concat(tables, ignore_index=True)
    if runtimes.duplicated(RUN_KEY).any():
        raise ValueError("Duplicate runs found in the runtime files")
    return runtimes


def add_runtimes(metrics, methods):
    """Attach runtime_seconds to every run in metrics (one-to-one).
    Stops with an error if any run has no runtime, or if a runtime
    row has no matching clustering run."""
    runtimes = load_runtimes(methods)
    merged = metrics.drop(columns=["runtime_seconds"]).merge(
        runtimes, on=RUN_KEY, how="outer",
        validate="one_to_one", indicator=True,
    )
    unmatched = merged[merged["_merge"] != "both"]
    if not unmatched.empty:
        raise ValueError(
            "Clustering runs and runtime rows do not match:\n"
            + unmatched[RUN_KEY + ["_merge"]].to_string(index=False)
        )
    return merged.drop(columns="_merge")


def load_config():
    """Load shared experimental settings"""
    with open(CONFIG_PATH, "r") as file:
        return yaml.safe_load(file)


def load_dataset(config):
    """Load PCA features and reference cell labels"""

    data_path = ROOT / config["data_path"]

    # Store single cell measurements
    adata = sc.read_h5ad(data_path)

    label_column = config["label_column"]

    # Expecting the reference column from config.yaml
    # (cell_annotation for Zhengmix8eq); if it is missing return error
    if label_column not in adata.obs.columns:
        raise ValueError(
            f"Missing reference column: {label_column}"
        )

    if "X_pca" not in adata.obsm:
        raise ValueError("Dataset has no X_pca representation")

    n_pcs = config["n_pcs"]

    if adata.obsm["X_pca"].shape[1] < n_pcs:
        raise ValueError("Insufficient PCA components")

    X = np.asarray(
        adata.obsm["X_pca"][:, :n_pcs]
    )

    true_labels = adata.obs[label_column]

    if true_labels.isna().any():
        raise ValueError(
            "Reference labels contain missing values"
        )

    return adata.obs_names, X, true_labels.to_numpy()


def evaluate_clustering(
    X,
    true_labels,
    pred_labels,
    method,
    runtime_seconds=np.nan,
    seed=None,
    parameter=None,
    parameter_value=None,
):
    """For one clustering run"""

    X = np.asarray(X)
    true_labels = np.asarray(true_labels)
    pred_labels = np.asarray(pred_labels)

    if X.ndim != 2:
        raise ValueError("X must be a 2D matrix")

    #The number of elements in true_labels MUST be the same as
    #the number of elements in pred_labels, otherwise this is invalid
    if (
        len(X) != len(true_labels)
        or len(X) != len(pred_labels)
    ):
        raise ValueError("Input lengths do not match")

    if not np.isfinite(X).all():
        raise ValueError("PCA features contain invalid values")

    if pd.isna(pred_labels).any():
        raise ValueError("Predicted labels contain missing values")

    # External clustering agreement
    ari = adjusted_rand_score(
        true_labels, pred_labels
    )

    nmi = normalized_mutual_info_score(
        true_labels, pred_labels
    )

    # Number of predicted clusters
    n_clusters = len(np.unique(pred_labels))

    # Silhouette requires 2 <= clusters < samples
    if 2 <= n_clusters < len(X):
        silhouette = silhouette_score(
            X,
            pred_labels,
            sample_size=min(2000, len(X)),
            random_state=0,
        )
    else:
        silhouette = np.nan

    return {
        "method": method,
        "seed": seed,
        "parameter": parameter,
        "parameter_value": parameter_value,
        "ari": ari,
        "nmi": nmi,
        "silhouette": silhouette,
        "runtime_seconds": runtime_seconds,
        "n_clusters": n_clusters,
    }


def evaluate_file(csv_path, cell_ids, X, true_labels):
    """
    Evaluate a CSV containing clustering assignments

    Required columns:
        cell_id, cluster

    Optional columns:
        method, seed, parameter,
        parameter_value, runtime_seconds

    Multiple runs can be stored in one CSV
    """

    df = pd.read_csv(csv_path, dtype={"cell_id": str})

    required = {"cell_id", "cluster"}

    if not required.issubset(df.columns):
        raise ValueError(
            f"{csv_path.name} must contain "
            "'cell_id' and 'cluster' columns"
        )

    # Default method from filename
    default_method = (
        csv_path.stem.replace("clusters_", "")
    )

    # Assign metadata defaults
    if "method" not in df.columns:
        df["method"] = default_method

    for column in [
        "seed",
        "parameter",
        "parameter_value",
        "runtime_seconds",
    ]:
        if column not in df.columns:
            df[column] = np.nan

    group_columns = [
        "method",
        "seed",
        "parameter",
        "parameter_value",
    ]

    results = []

    for keys, group in df.groupby(
        group_columns, dropna=False
    ):

        method, seed, parameter, parameter_value = keys

        # Ensure exactly one prediction per cell
        if group["cell_id"].duplicated().any():
            raise ValueError(
                f"Duplicate cell IDs in {csv_path.name}"
            )

        indexed = group.set_index("cell_id")

        # Check cell IDs match the dataset
        expected = pd.Index(cell_ids.astype(str))

        if (
            len(indexed) != len(expected)
            or set(indexed.index) != set(expected)
        ):
            raise ValueError(
                f"Cell IDs do not match dataset "
                f"in {csv_path.name}"
            )

        # Align predicted labels to dataset order
        pred_labels = indexed.loc[
            expected, "cluster"
        ].to_numpy()

        runtimes = group[
            "runtime_seconds"
        ].dropna().unique()

        if len(runtimes) > 1:
            raise ValueError(
                "Multiple runtimes found for one run"
            )

        runtime = (
            float(runtimes[0])
            if len(runtimes) == 1
            else np.nan
        )

        result = evaluate_clustering(
            X=X,
            true_labels=true_labels,
            pred_labels=pred_labels,
            method=method,
            runtime_seconds=runtime,
            seed=seed,
            parameter=parameter,
            parameter_value=parameter_value,
        )

        results.append(result)

    return results


def main():

    parser = argparse.ArgumentParser(
        description="Evaluate scRNA-seq clustering"
    )

    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Optional clustering CSV file",
    )

    args = parser.parse_args()

    config = load_config()

    cell_ids, X, true_labels = load_dataset(config)

    RESULTS_DIR.mkdir(
        parents=True, exist_ok=True
    )

    if args.input:
        input_files = [Path(args.input)]
    else:
        input_files = sorted(
            RESULTS_DIR.glob("clusters_*.csv")
        )

    if not input_files:
        raise FileNotFoundError(
            "No clustering CSV files found"
        )

    all_results = []

    for csv_path in input_files:

        print(f"Evaluating {csv_path.name}...")

        results = evaluate_file(
            csv_path,
            cell_ids,
            X,
            true_labels,
        )

        all_results.extend(results)

    metrics = normalize_run_keys(pd.DataFrame(all_results))

    if metrics.duplicated(RUN_KEY).any():
        raise ValueError("The same run appears more than once")

    # Add the clustering time of every run (from runtime_<method>.csv)
    metrics = add_runtimes(metrics, sorted(metrics["method"].unique()))

    metrics = (
        metrics[METRIC_COLUMNS]
        .sort_values(RUN_KEY)
        .reset_index(drop=True)
    )

    output_path = RESULTS_DIR / "metrics.csv"

    metrics.to_csv(output_path, index=False)

    print("\nEvaluation complete!\n")
    print(
        metrics.groupby(["method", "parameter"])
        .agg(runs=("ari", "size"),
             mean_ari=("ari", "mean"),
             mean_nmi=("nmi", "mean"),
             mean_runtime=("runtime_seconds", "mean"))
        .round(4)
        .to_string()
    )
    print(f"\nSaved to: {output_path}")


if __name__ == "__main__":
    main()
