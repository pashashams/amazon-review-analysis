r"""Phase 2: train-only MiniBatchKMeans clustering of the combined representation.

Run from the project root:
    python .\src\phase2_clustering_combined.py

Requires outputs of phase2_dimensionality_reduction.py.
- Cluster count is chosen using only the TRAIN data.
- Validation data are assigned to the chosen trained model, without fitting.
- Test data are never loaded.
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
CANDIDATE_K = (2, 3, 4, 5, 6, 8)
STABILITY_SEEDS = (42, 52, 62)
SILHOUETTE_SAMPLE = 1000
PLOT_SAMPLE = 1600
MIN_CLUSTER_FRACTION = 0.01  # Exclude choices with clusters smaller than 1% of Train.


def load_array(filename):
    path = DATA_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run phase2_dimensionality_reduction.py first."
        )
    arr = np.load(path, allow_pickle=False)
    if arr.ndim != 2 or not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"Expected numeric 2D array for {path}: {arr.shape}")
    arr = np.asarray(arr, dtype=np.float32)
    if not np.isfinite(arr).all():
        raise ValueError(f"Non-finite values in {path}")
    return arr


def new_model(k, seed):
    return MiniBatchKMeans(
        n_clusters=int(k),
        random_state=int(seed),
        batch_size=1024,
        n_init=3,
        max_iter=150,
        reassignment_ratio=0.01,
    )


def count_labels(labels, k):
    return np.bincount(labels, minlength=k).astype(int)


def choose_k(table):
    good = table.loc[
        (table["actual_clusters"] == table["k"])
        & (table["smallest_cluster_pct"] >= MIN_CLUSTER_FRACTION * 100)
        & table["silhouette_sample"].notna()
    ]
    used_fallback = good.empty
    if used_fallback:
        good = table.loc[
            (table["actual_clusters"] == table["k"])
            & table["silhouette_sample"].notna()
        ]
    if good.empty:
        raise RuntimeError("No valid cluster count. Inspect the matrices and clustering results.")
    # Best sampled silhouette; deterministic tie-break goes to fewer clusters.
    selected = good.sort_values(
        ["silhouette_sample", "k"], ascending=[False, True]
    ).iloc[0]
    return int(selected["k"]), bool(used_fallback)


def save_cluster_plot(x_train, labels, k):
    models_path = DATA_DIR / "phase2_dimensionality_models.joblib"
    if not models_path.is_file():
        raise FileNotFoundError(f"Missing fitted plotting PCA: {models_path}")
    transforms = joblib.load(models_path)
    plot_pca = transforms["plot_pca"]
    projection = np.asarray(plot_pca.transform(x_train), dtype=np.float32)
    if projection.shape != (len(labels), 2):
        raise ValueError("2D PCA projection shape is incorrect.")

    rng = np.random.default_rng(SEED)
    sample = rng.choice(len(labels), min(PLOT_SAMPLE, len(labels)), replace=False)
    fig, ax = plt.subplots(figsize=(9, 6))
    dots = ax.scatter(
        projection[sample, 0], projection[sample, 1],
        c=labels[sample], s=10, alpha=0.7,
    )
    fig.colorbar(dots, ax=ax, label="Cluster ID")
    ax.set_title(f"Combined representation: MiniBatchKMeans k={k} (Train)")
    ax.set_xlabel("PCA component 1 (visualization only)")
    ax.set_ylabel("PCA component 2 (visualization only)")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "12_train_combined_clusters.png", dpi=160)
    plt.close(fig)


def main():
    print("=== PHASE 2: COMBINED MODALITY CLUSTERING (TRAIN ONLY) ===")
    x_train = load_array("phase2_combined_train.npy")
    x_val = load_array("phase2_combined_val.npy")
    if x_train.shape[1] != x_val.shape[1] or x_train.shape[0] < 100:
        raise ValueError("Unexpected training/validation shapes")

    print("Combined Train shape:", list(x_train.shape))
    print("Combined Validation shape:", list(x_val.shape))
    print("Test data: NOT LOADED")

    rng = np.random.default_rng(SEED)
    sample_indices = rng.choice(
        len(x_train), min(SILHOUETTE_SAMPLE, len(x_train)), replace=False
    )
    metrics_rows = []
    models = {}
    train_labels = {}

    print("\nSelecting k using TRAIN sampled silhouette only...")
    for k in CANDIDATE_K:
        model = new_model(k, SEED)
        labels = model.fit_predict(x_train)
        cluster_sizes = count_labels(labels, k)
        actual = int(np.count_nonzero(cluster_sizes))
        sample_labels = labels[sample_indices]
        sample_unique = len(np.unique(sample_labels))
        score = (
            float(silhouette_score(x_train[sample_indices], sample_labels))
            if 2 <= sample_unique < len(sample_indices)
            else float("nan")
        )
        min_pct = 100.0 * int(cluster_sizes.min()) / len(x_train)
        row = {
            "k": int(k),
            "actual_clusters": actual,
            "silhouette_sample": score,
            "smallest_cluster": int(cluster_sizes.min()),
            "smallest_cluster_pct": round(min_pct, 3),
            "largest_cluster": int(cluster_sizes.max()),
            "largest_cluster_pct": round(100 * int(cluster_sizes.max()) / len(x_train), 3),
            "inertia": float(model.inertia_),
        }
        metrics_rows.append(row)
        models[k] = model
        train_labels[k] = labels
        print(
            f"k={k:<2} silhouette={score:.4f} "
            f"min_cluster={row['smallest_cluster']} ({min_pct:.2f}%)"
        )

    table = pd.DataFrame(metrics_rows)
    best_k, fallback = choose_k(table)
    best_model = models[best_k]
    best_labels = train_labels[best_k]
    val_labels = best_model.predict(x_val)
    best_sizes = count_labels(best_labels, best_k)
    val_sizes = count_labels(val_labels, best_k)

    print(f"\nSelected k={best_k}")
    if fallback:
        print("WARNING: no k met the minimum 1% cluster-size rule; selection used silhouette only.")

    # Agreement measures partition similarity despite arbitrary cluster numbering.
    print("Testing random-seed stability for selected k...")
    stability_labels = {SEED: best_labels}
    for seed in STABILITY_SEEDS:
        if seed != SEED:
            stability_labels[seed] = new_model(best_k, seed).fit_predict(x_train)
    pairwise = []
    for a, b in combinations(STABILITY_SEEDS, 2):
        ari = float(adjusted_rand_score(stability_labels[a], stability_labels[b]))
        pairwise.append({"seed_a": int(a), "seed_b": int(b), "adjusted_rand_index": ari})
        print(f"ARI seeds {a}/{b}: {ari:.4f}")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    table.to_csv(REPORT_DIR / "combined_clustering_k_search.csv", index=False)
    np.save(DATA_DIR / "phase2_combined_cluster_train_labels.npy", best_labels)
    np.save(DATA_DIR / "phase2_combined_cluster_val_labels.npy", val_labels)
    joblib.dump(best_model, DATA_DIR / "phase2_combined_cluster_model.joblib")
    save_cluster_plot(x_train, best_labels, best_k)

    summary = {
        "representation": "combined (64 text SVD + 32 metadata SVD), block L2 normalized",
        "clustering_algorithm": "MiniBatchKMeans",
        "fit_only_on": "train",
        "selection_uses": "train-only sampled silhouette; cluster-size constraint >= 1%",
        "test_used_for": "not_loaded",
        "validation_used_for": "predict_only_after_k_selection",
        "seed": SEED,
        "candidate_k": list(CANDIDATE_K),
        "silhouette_sample_size": int(len(sample_indices)),
        "train_shape": list(x_train.shape),
        "validation_shape": list(x_val.shape),
        "chosen_k": int(best_k),
        "cluster_size_rule_fallback": fallback,
        "train_cluster_sizes": best_sizes.tolist(),
        "validation_cluster_sizes": val_sizes.tolist(),
        "seed_stability_pairwise_ari": pairwise,
        "mean_seed_stability_ari": float(np.mean([p["adjusted_rand_index"] for p in pairwise])),
        "note": (
            "Silhouette is calculated on a fixed random TRAIN sample in the 96-D representation. "
            "The PCA scatter is illustrative, not the clustering input. "
            "Validation labels are assignments only, not used to choose k. "
            "No rating or target labels enter clustering."
        ),
    }
    with open(REPORT_DIR / "combined_clustering_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, allow_nan=False)

    print("\nTrain cluster sizes:", summary["train_cluster_sizes"])
    print("Validation cluster sizes:", summary["validation_cluster_sizes"])
    print("Mean pairwise ARI:", f"{summary['mean_seed_stability_ari']:.4f}")
    print("Saved report:", REPORT_DIR / "combined_clustering_summary.json")
    print("Saved search table:", REPORT_DIR / "combined_clustering_k_search.csv")
    print("Saved plot:", FIGURE_DIR / "12_train_combined_clusters.png")
    print("SUCCESS: training-only k selection; test not loaded.")


if __name__ == "__main__":
    main()
