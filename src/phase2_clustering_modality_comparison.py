"""
Phase 2: compare unsupervised clustering in review-text, product-metadata,
and the previously analyzed combined representation.

Run from the project root:
    python src/phase2_clustering_modality_comparison.py

Inputs are the train-fitted, L2-normalized SVD arrays created by
phase2_dimensionality_reduction.py. No rating or target is used.

Text and metadata:
    choose k on Train by sampled silhouette with a >=1% cluster-size rule;
    assess seed stability using ARI; assign Validation without fitting.

Combined:
    reuse the previously saved phase2_clustering_combined.py audit, which
    used the identical k candidates, seeds, sample size and clustering settings.

Test data are never loaded.
"""

import json
from itertools import combinations
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports" / "phase2"
FIGURE_DIR = ROOT / "figures" / "phase2"

SEED = 42
SEEDS = (42, 52, 62)
CANDIDATE_K = (2, 3, 4, 5, 6, 8)
SAMPLE_SIZE = 1000
PLOT_SAMPLE_SIZE = 1600
MIN_CLUSTER_PERCENT = 1.0

MODALITIES = {
    "text": ("phase2_text_reduced_train.npy", "phase2_text_reduced_val.npy"),
    "metadata": ("phase2_metadata_reduced_train.npy", "phase2_metadata_reduced_val.npy"),
}


def load_array(name):
    path = DATA_DIR / name
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing file: {path}\n"
            "Run phase2_dimensionality_reduction.py first."
        )
    arr = np.load(path, allow_pickle=False)
    if arr.ndim != 2 or not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"Not a 2D numeric array: {name} shape={arr.shape}")
    arr = np.asarray(arr, dtype=np.float32)
    if not np.isfinite(arr).all():
        raise ValueError(f"Non-finite values in {name}")
    return arr


def new_model(k, seed):
    # Same clustering parameters as phase2_clustering_combined.py.
    return MiniBatchKMeans(
        n_clusters=int(k),
        random_state=int(seed),
        batch_size=1024,
        n_init=3,
        max_iter=150,
        reassignment_ratio=0.01,
    )


def cluster_counts(labels, k):
    return np.bincount(np.asarray(labels, dtype=int), minlength=k).astype(int)


def choose_k(table):
    valid = table.loc[
        (table["actual_clusters"] == table["k"])
        & (table["smallest_cluster_pct"] >= MIN_CLUSTER_PERCENT)
        & table["silhouette_sample"].notna()
    ]
    fallback = valid.empty
    if fallback:
        valid = table.loc[
            (table["actual_clusters"] == table["k"])
            & table["silhouette_sample"].notna()
        ]
    if valid.empty:
        raise RuntimeError("No valid k. Inspect data and k-search output.")
    chosen_row = valid.sort_values(
        ["silhouette_sample", "k"], ascending=[False, True]
    ).iloc[0]
    return int(chosen_row["k"]), bool(fallback)


def save_plot(x, labels, modality, k, path):
    # First two coordinates of a 64-/32-D SVD representation:
    # a visualization only, not the clustering input.
    count = min(PLOT_SAMPLE_SIZE, len(x))
    ids = np.random.default_rng(SEED).choice(len(x), size=count, replace=False)
    fig, ax = plt.subplots(figsize=(9, 6))

    for cluster in range(k):
        loc = ids[labels[ids] == cluster]
        if len(loc):
            ax.scatter(
                x[loc, 0],
                x[loc, 1],
                s=11, alpha=0.55,
                label=f"Cluster {cluster} (sample n={len(loc)})"
            )

    ax.set_title(f"{modality.title()} SVD representation: MiniBatchKMeans k={k} (Train)")
    ax.set_xlabel("Reduced component 1 (plot only)")
    ax.set_ylabel("Reduced component 2 (plot only)")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fit_one(modality, train_name, val_name):
    print(f"\n--- {modality.upper()} ---")
    x_train = load_array(train_name)
    x_val = load_array(val_name)

    if x_train.shape[1] != x_val.shape[1]:
        raise ValueError(f"{modality}: train/validation dimensions differ")
    if len(x_train) < 100:
        raise ValueError(f"{modality}: fewer than 100 Train observations")

    sample_ids = np.random.default_rng(SEED).choice(
        len(x_train), size=min(SAMPLE_SIZE, len(x_train)), replace=False
    )
    sample_vectors = x_train[sample_ids]

    rows = []
    models = {}
    fitted_labels = {}

    for k in CANDIDATE_K:
        model = new_model(k, SEED)
        labels = model.fit_predict(x_train)
        sizes = cluster_counts(labels, k)
        sample_labels = labels[sample_ids]
        unique_in_sample = np.unique(sample_labels).size

        score = (
            float(silhouette_score(sample_vectors, sample_labels))
            if 2 <= unique_in_sample < len(sample_ids)
            else float("nan")
        )

        rows.append({
            "modality": modality,
            "k": int(k),
            "actual_clusters": int(np.count_nonzero(sizes)),
            "silhouette_sample": score,
            "smallest_cluster": int(sizes.min()),
            "smallest_cluster_pct": round(100 * int(sizes.min()) / len(labels), 3),
            "largest_cluster": int(sizes.max()),
            "largest_cluster_pct": round(100 * int(sizes.max()) / len(labels), 3),
            "inertia": float(model.inertia_),
        })
        models[k] = model
        fitted_labels[k] = labels
        print(
            f"k={k:<2} silhouette={score:.4f} "
            f"smallest={sizes.min()} ({100*sizes.min()/len(labels):.2f}%)"
        )

    table = pd.DataFrame(rows)
    k, fallback = choose_k(table)
    train_labels = fitted_labels[k]
    val_labels = models[k].predict(x_val)

    seed_labels = {SEED: train_labels}
    for seed in SEEDS:
        if seed != SEED:
            seed_labels[seed] = new_model(k, seed).fit_predict(x_train)
    pairwise = []
    for a, b in combinations(SEEDS, 2):
        pairwise.append({
            "seed_a": a,
            "seed_b": b,
            "adjusted_rand_index": float(
                adjusted_rand_score(seed_labels[a], seed_labels[b])
            ),
        })

    train_sizes = cluster_counts(train_labels, k).tolist()
    val_sizes = cluster_counts(val_labels, k).tolist()
    mean_ari = float(np.mean([p["adjusted_rand_index"] for p in pairwise]))
    chosen_score = float(
        table.loc[table["k"].eq(k), "silhouette_sample"].iloc[0]
    )

    np.save(DATA_DIR / f"phase2_{modality}_cluster_train_labels.npy", train_labels)
    np.save(DATA_DIR / f"phase2_{modality}_cluster_val_labels.npy", val_labels)
    joblib.dump(models[k], DATA_DIR / f"phase2_{modality}_cluster_model.joblib")
    save_plot(
        x_train, train_labels, modality, k,
        FIGURE_DIR / f"{'13' if modality == 'text' else '14'}_train_{modality}_clusters.png"
    )

    print(f"CHOSEN k={k} | silhouette={chosen_score:.4f} | mean ARI={mean_ari:.4f}")
    print("Train cluster sizes:", train_sizes)
    print("Validation cluster sizes:", val_sizes)

    return table, {
        "representation": modality,
        "chosen_k": k,
        "silhouette_sample": chosen_score,
        "mean_seed_stability_ari": mean_ari,
        "seed_stability_pairwise_ari": pairwise,
        "train_cluster_sizes": train_sizes,
        "validation_cluster_sizes": val_sizes,
        "selection_fallback": fallback,
        "train_shape": list(x_train.shape),
        "val_shape": list(x_val.shape),
    }


def load_combined_reference():
    path = REPORT_DIR / "combined_clustering_summary.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing combined clustering results: {path}\n"
            "Run phase2_clustering_combined.py first."
        )
    with path.open("r", encoding="utf-8") as file:
        summary = json.load(file)

    return {
        "representation": "combined",
        "chosen_k": int(summary["chosen_k"]),
        "mean_seed_stability_ari": float(summary["mean_seed_stability_ari"]),
        "train_cluster_sizes": summary["train_cluster_sizes"],
        "validation_cluster_sizes": summary["validation_cluster_sizes"],
        "train_shape": summary["train_shape"],
        "val_shape": summary["validation_shape"],
    }


def main():
    print("=== PHASE 2: TEXT vs METADATA vs COMBINED CLUSTERING ===")
    print("Fit/tuning: Train only | Validation: predict only | Test: NOT LOADED")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    comparison_tables = []
    summary = {
        "fit_only_on": "train",
        "validation_used_for": "predict_only",
        "test_used_for": "not_loaded",
        "seed": SEED,
        "candidate_k": list(CANDIDATE_K),
        "silhouette_sample_size": SAMPLE_SIZE,
        "min_cluster_size_pct": MIN_CLUSTER_PERCENT,
        "per_modality": {},
        "warnings": [
            "Silhouette scores across distinct feature spaces are not automatically comparable as a measure of semantic quality.",
            "Low silhouette or ARI means clusters may be weak or initialization-sensitive; interpret cautiously.",
            "Labels are not used to choose k; no test data are loaded.",
            "2D scatter plots are projections for illustration, not clustering inputs.",
        ],
    }

    combined_table_path = REPORT_DIR / "combined_clustering_k_search.csv"
    if not combined_table_path.is_file():
        raise FileNotFoundError(
            f"Missing {combined_table_path}; run phase2_clustering_combined.py first."
        )
    combined_table = pd.read_csv(combined_table_path)
    combined_table.insert(0, "modality", "combined")
    comparison_tables.append(combined_table)

    combined = load_combined_reference()
    chosen_combined_row = combined_table.loc[
        combined_table["k"].eq(combined["chosen_k"])
    ]
    if len(chosen_combined_row) != 1:
        raise ValueError("Combined chosen k not present in combined search CSV")
    combined["silhouette_sample"] = float(
        chosen_combined_row["silhouette_sample"].iloc[0]
    )
    summary["per_modality"]["combined"] = combined

    for modality, names in MODALITIES.items():
        table, detail = fit_one(modality, *names)
        comparison_tables.append(table)
        summary["per_modality"][modality] = detail

    search_table = pd.concat(comparison_tables, ignore_index=True)
    search_table.to_csv(
        REPORT_DIR / "modality_clustering_k_search.csv", index=False
    )

    overview_rows = []
    for name in ("text", "metadata", "combined"):
        data = summary["per_modality"][name]
        overview_rows.append({
            "modality": name,
            "chosen_k": data["chosen_k"],
            "silhouette_sample": data["silhouette_sample"],
            "mean_seed_stability_ari": data["mean_seed_stability_ari"],
            "train_largest_cluster_pct": round(
                100 * max(data["train_cluster_sizes"]) /
                sum(data["train_cluster_sizes"]), 3
            ),
            "train_cluster_sizes": ";".join(str(x) for x in data["train_cluster_sizes"]),
        })
    overview = pd.DataFrame(overview_rows)
    overview.to_csv(REPORT_DIR / "modality_clustering_comparison.csv", index=False)

    with (REPORT_DIR / "modality_clustering_comparison_summary.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=2, ensure_ascii=False, allow_nan=False)

    print("\n=== COMPARISON ===")
    print(overview.to_string(index=False))
    print("\nSaved:")
    print(" - reports/phase2/modality_clustering_k_search.csv")
    print(" - reports/phase2/modality_clustering_comparison.csv")
    print(" - reports/phase2/modality_clustering_comparison_summary.json")
    print(" - figures/phase2/13_train_text_clusters.png")
    print(" - figures/phase2/14_train_metadata_clusters.png")
    print("SUCCESS: no test data loaded.")


if __name__ == "__main__":
    main()
