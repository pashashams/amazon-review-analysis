"""Final Phase 2 pattern discovery on feature-engineered representations.

Run from the repository root after ``phase2_fe_dimensionality_reduction.py``::

    python src/phase2_fe_pattern_discovery.py

The script keeps model selection, dimensional representations, clustering,
stability checks, sensitivity analysis, and interpretation confined to Train.
Validation is loaded and assigned only after all Train-only fits are complete.
Test observations are never used for fitting, tuning, clustering, metrics, or
interpretation. ``prepare_features()`` reads the audited source join (including
split labels) and is immediately filtered to Train for post-hoc interpretation.

Ratings are used only after clustering for descriptive profiles. ``rating``,
``target_high_rating``, ``average_rating``, ``rating_number``, and
``helpful_vote`` never enter a representation or a clustering fit.

Product-side clustering is deliberately review-row weighted: every review row
inherits its product representation, so products with more reviews receive more
weight during fitting. Reports therefore include both review counts and unique
product counts, and this limitation must be retained in the written report.
"""

from __future__ import annotations

import json
import math
from itertools import combinations
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.preprocessing import normalize

from phase2_feature_engineering import prepare_features


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports" / "phase2"
FIGURE_DIR = ROOT / "figures" / "phase2"

SEED = 42
SEEDS = (42, 52, 62)
SUBSAMPLE_SEEDS = (142, 152, 162)
CANDIDATE_K = (2, 3, 4, 5, 6, 8, 10, 12)
SILHOUETTE_SAMPLE_SIZE = 1200
PLOT_SAMPLE_SIZE = 2200
MIN_CLUSTER_PERCENT = 1.0
MIN_NORMALIZED_ENTROPY = 0.70
SILHOUETTE_GATE_ABSOLUTE = 0.01
SILHOUETTE_GATE_RELATIVE = 0.10
STABILITY_TOLERANCE = 0.02
SUBSAMPLE_FRACTION = 0.80
REVIEW_WEIGHT_SHARES = (0.35, 0.50, 0.65)
TOP_TERMS = 10
EXAMPLES_PER_CLUSTER = 3

FORBIDDEN_INPUTS = (
    "rating",
    "target_high_rating",
    "average_rating",
    "rating_number",
    "helpful_vote",
)

ARRAY_NAMES = {
    "review_side": {
        "train": "phase2_fe_review_side_train.npy",
        "val": "phase2_fe_review_side_val.npy",
    },
    "product_side": {
        "train": "phase2_fe_product_side_train.npy",
        "val": "phase2_fe_product_side_val.npy",
    },
    "combined": {
        "train": "phase2_fe_combined_train.npy",
        "val": "phase2_fe_combined_val.npy",
    },
}


def load_array(modality: str, split: str) -> tuple[np.ndarray, Path]:
    path = DATA_DIR / ARRAY_NAMES[modality][split]
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing reduced {modality} {split} array: {path}\n"
            "Run src/phase2_fe_dimensionality_reduction.py first."
        )
    x = np.load(path, allow_pickle=False)
    if x.ndim != 2 or not np.issubdtype(x.dtype, np.number):
        raise ValueError(f"Expected a numeric 2-D array: {path} shape={x.shape}")
    x = np.asarray(x, dtype=np.float32)
    if x.shape[0] == 0 or x.shape[1] < 2:
        raise ValueError(f"Degenerate representation: {path} shape={x.shape}")
    if not np.isfinite(x).all():
        raise ValueError(f"Non-finite values in {path}")
    return x, path


def new_model(k: int, seed: int) -> MiniBatchKMeans:
    return MiniBatchKMeans(
        n_clusters=int(k),
        random_state=int(seed),
        batch_size=1024,
        n_init=3,
        max_iter=180,
        reassignment_ratio=0.01,
    )


def cluster_metrics(labels: np.ndarray, k: int) -> dict[str, float | int]:
    counts = np.bincount(np.asarray(labels, dtype=int), minlength=int(k))
    proportions = counts / counts.sum()
    positive = proportions[proportions > 0]
    entropy = -float(np.sum(positive * np.log(positive)))
    normalized_entropy = entropy / math.log(k) if k > 1 else 0.0
    return {
        "actual_clusters": int(np.count_nonzero(counts)),
        "smallest_cluster": int(counts.min()),
        "smallest_cluster_pct": float(100 * counts.min() / counts.sum()),
        "largest_cluster": int(counts.max()),
        "largest_cluster_pct": float(100 * counts.max() / counts.sum()),
        "normalized_cluster_entropy": float(normalized_entropy),
    }


def pairwise_seed_stability(
    labels_by_seed: dict[int, np.ndarray],
) -> tuple[list[dict[str, float | int]], float, float]:
    rows: list[dict[str, float | int]] = []
    for seed_a, seed_b in combinations(sorted(labels_by_seed), 2):
        ari = float(
            adjusted_rand_score(labels_by_seed[seed_a], labels_by_seed[seed_b])
        )
        rows.append(
            {
                "seed_a": int(seed_a),
                "seed_b": int(seed_b),
                "adjusted_rand_index": ari,
            }
        )
    values = [float(row["adjusted_rand_index"]) for row in rows]
    return rows, float(np.mean(values)), float(np.min(values))


def choose_k(table: pd.DataFrame) -> tuple[int, dict[str, object], pd.DataFrame]:
    """Choose a parsimonious, stable k inside a near-best silhouette gate.

    Stage 1 requires complete clusters, >=1% minimum size, and normalized size
    entropy >=0.70. If empty, entropy is relaxed; if still empty, the size rule
    is relaxed. Candidates within max(0.01, 10% of the best silhouette) form a
    gate. Within it, solutions within 0.02 ARI of the best stability are treated
    as practically tied and the smallest k is chosen. No label is consulted.
    """

    base = table.loc[
        table["silhouette_sample"].notna()
        & table["mean_seed_ari"].notna()
        & table["actual_clusters"].eq(table["k"])
    ].copy()
    stages = (
        (
            "strict_size_and_entropy",
            base.loc[
                base["smallest_cluster_pct"].ge(MIN_CLUSTER_PERCENT)
                & base["normalized_cluster_entropy"].ge(MIN_NORMALIZED_ENTROPY)
            ],
        ),
        (
            "entropy_relaxed",
            base.loc[base["smallest_cluster_pct"].ge(MIN_CLUSTER_PERCENT)],
        ),
        ("size_and_entropy_relaxed", base),
    )
    stage_name = ""
    eligible = pd.DataFrame()
    for name, candidates in stages:
        if not candidates.empty:
            stage_name = name
            eligible = candidates.copy()
            break
    if eligible.empty:
        raise RuntimeError("No valid clustering candidate produced all requested clusters")

    best_silhouette = float(eligible["silhouette_sample"].max())
    gate_width = max(
        SILHOUETTE_GATE_ABSOLUTE,
        SILHOUETTE_GATE_RELATIVE * abs(best_silhouette),
    )
    gated = eligible.loc[
        eligible["silhouette_sample"].ge(best_silhouette - gate_width)
    ].copy()
    best_stability = float(gated["mean_seed_ari"].max())
    stable_tie = gated.loc[
        gated["mean_seed_ari"].ge(best_stability - STABILITY_TOLERANCE)
    ].copy()
    chosen_k = int(stable_tie["k"].min())

    annotated = table.copy()
    annotated["selection_eligible"] = annotated["k"].isin(eligible["k"])
    annotated["near_best_silhouette"] = annotated["k"].isin(gated["k"])
    annotated["near_best_stability"] = annotated["k"].isin(stable_tie["k"])
    annotated["selected"] = annotated["k"].eq(chosen_k)

    details: dict[str, object] = {
        "eligibility_stage": stage_name,
        "best_eligible_silhouette": best_silhouette,
        "silhouette_gate_width": float(gate_width),
        "best_gated_mean_seed_ari": best_stability,
        "stability_tolerance": STABILITY_TOLERANCE,
        "eligible_k": [int(value) for value in eligible["k"]],
        "silhouette_gated_k": [int(value) for value in gated["k"]],
        "stability_tied_k": [int(value) for value in stable_tie["k"]],
        "selected_at_search_boundary": chosen_k in (min(CANDIDATE_K), max(CANDIDATE_K)),
    }
    return chosen_k, details, annotated


def search_modality(
    modality: str,
    x_train: np.ndarray,
    sample_ids: np.ndarray,
) -> dict[str, object]:
    rows: list[dict[str, object]] = []
    models_by_k: dict[int, MiniBatchKMeans] = {}
    labels_by_k_seed: dict[int, dict[int, np.ndarray]] = {}

    print(f"\n--- k search: {modality} shape={list(x_train.shape)} ---")
    for k in CANDIDATE_K:
        labels_by_seed: dict[int, np.ndarray] = {}
        primary_model: MiniBatchKMeans | None = None
        for seed in SEEDS:
            model = new_model(k, seed)
            labels = model.fit_predict(x_train)
            labels_by_seed[int(seed)] = labels.astype(np.int32, copy=False)
            if seed == SEED:
                primary_model = model
        if primary_model is None:
            raise AssertionError("Primary clustering seed was not fitted")

        primary_labels = labels_by_seed[SEED]
        sampled_labels = primary_labels[sample_ids]
        score = float("nan")
        if 2 <= np.unique(sampled_labels).size < len(sample_ids):
            score = float(
                silhouette_score(x_train[sample_ids], sampled_labels, metric="euclidean")
            )
        _, mean_ari, min_ari = pairwise_seed_stability(labels_by_seed)
        metrics = cluster_metrics(primary_labels, k)
        row: dict[str, object] = {
            "modality": modality,
            "k": int(k),
            "silhouette_sample": score,
            "silhouette_sample_n": int(len(sample_ids)),
            "mean_seed_ari": mean_ari,
            "min_seed_ari": min_ari,
            "inertia": float(primary_model.inertia_),
            "inertia_per_row": float(primary_model.inertia_ / len(x_train)),
            **metrics,
        }
        rows.append(row)
        models_by_k[int(k)] = primary_model
        labels_by_k_seed[int(k)] = labels_by_seed
        print(
            f"k={k:>2} silhouette={score: .4f} seed_ARI={mean_ari: .4f} "
            f"min={metrics['smallest_cluster_pct']:5.2f}% "
            f"entropy={metrics['normalized_cluster_entropy']:.3f}"
        )

    raw_table = pd.DataFrame(rows)
    chosen_k, selection, table = choose_k(raw_table)
    chosen_row = table.loc[table["k"].eq(chosen_k)].iloc[0]
    chosen_seed_labels = labels_by_k_seed[chosen_k]
    seed_pairs, mean_ari, min_ari = pairwise_seed_stability(chosen_seed_labels)
    print(
        f"CHOSEN {modality}: k={chosen_k}, "
        f"silhouette={chosen_row['silhouette_sample']:.4f}, "
        f"mean seed ARI={mean_ari:.4f}, stage={selection['eligibility_stage']}"
    )
    return {
        "table": table,
        "chosen_k": chosen_k,
        "selection": selection,
        "model": models_by_k[chosen_k],
        "labels": chosen_seed_labels[SEED],
        "labels_by_seed": chosen_seed_labels,
        "seed_pairs": seed_pairs,
        "mean_seed_ari": mean_ari,
        "min_seed_ari": min_ari,
        "chosen_silhouette": float(chosen_row["silhouette_sample"]),
        "cluster_metrics": cluster_metrics(chosen_seed_labels[SEED], chosen_k),
    }


def run_subsample_stability(
    modality: str,
    x_train: np.ndarray,
    k: int,
    reference_labels: np.ndarray,
) -> list[dict[str, object]]:
    sample_n = int(math.floor(SUBSAMPLE_FRACTION * len(x_train)))
    rows: list[dict[str, object]] = []
    for sample_seed in SUBSAMPLE_SEEDS:
        ids = np.random.default_rng(sample_seed).choice(
            len(x_train), size=sample_n, replace=False
        )
        model = new_model(k, sample_seed)
        model.fit(x_train[ids])
        predicted_all = model.predict(x_train)
        rows.append(
            {
                "modality": modality,
                "check": "80pct_subsample_vs_full_reference",
                "seed_a": SEED,
                "seed_b": int(sample_seed),
                "train_fraction": SUBSAMPLE_FRACTION,
                "sample_rows": sample_n,
                "adjusted_rand_index": float(
                    adjusted_rand_score(reference_labels, predicted_all)
                ),
                **cluster_metrics(predicted_all, k),
            }
        )
    return rows


def make_weighted_combined(
    review_side: np.ndarray,
    product_side: np.ndarray,
    review_share: float,
) -> np.ndarray:
    if not 0 < review_share < 1:
        raise ValueError("review_share must be strictly between zero and one")
    review_norm = normalize(review_side, norm="l2", axis=1, copy=True)
    product_norm = normalize(product_side, norm="l2", axis=1, copy=True)
    combined = np.hstack(
        [
            np.asarray(review_norm, dtype=np.float32) * math.sqrt(review_share),
            np.asarray(product_norm, dtype=np.float32) * math.sqrt(1 - review_share),
        ]
    )
    if not np.isfinite(combined).all():
        raise ValueError("Non-finite weighted combined representation")
    return combined.astype(np.float32, copy=False)


def run_weight_sensitivity(
    review_side: np.ndarray,
    product_side: np.ndarray,
    saved_combined: np.ndarray,
    combined_k: int,
    sample_ids: np.ndarray,
    combined_reference_labels: np.ndarray,
) -> tuple[pd.DataFrame, float]:
    equal_combined = make_weighted_combined(review_side, product_side, 0.50)
    if equal_combined.shape != saved_combined.shape:
        raise ValueError(
            "Saved Combined dimensions do not equal Review-side + Product-side"
        )
    max_equal_delta = float(np.max(np.abs(equal_combined - saved_combined)))
    if max_equal_delta > 5e-5:
        raise ValueError(
            "Saved Combined representation violates the documented equal-block "
            f"weighting contract (max abs delta={max_equal_delta:.6g})"
        )

    rows: list[dict[str, object]] = []
    for review_share in REVIEW_WEIGHT_SHARES:
        x = make_weighted_combined(review_side, product_side, review_share)
        labels_by_seed: dict[int, np.ndarray] = {}
        for seed in SEEDS:
            labels_by_seed[int(seed)] = new_model(combined_k, seed).fit_predict(x)
        primary = labels_by_seed[SEED]
        sampled = primary[sample_ids]
        silhouette = float(
            silhouette_score(x[sample_ids], sampled, metric="euclidean")
        )
        _, mean_ari, min_ari = pairwise_seed_stability(labels_by_seed)
        rows.append(
            {
                "review_squared_norm_share": float(review_share),
                "product_squared_norm_share": float(1 - review_share),
                "fixed_k_from_equal_weight_selection": int(combined_k),
                "silhouette_sample": silhouette,
                "mean_seed_ari": mean_ari,
                "min_seed_ari": min_ari,
                "ari_vs_equal_weight_reference": float(
                    adjusted_rand_score(combined_reference_labels, primary)
                ),
                **cluster_metrics(primary, combined_k),
            }
        )
    return pd.DataFrame(rows), max_equal_delta


def is_missing_category(series: pd.Series) -> pd.Series:
    text = series.fillna("").astype(str).str.strip().str.casefold()
    return text.isin({"", "unknown", "missing", "nan", "none", "null", "n/a"})


def format_counts(series: pd.Series, n: int = 4) -> str:
    clean = series.fillna("Unknown").astype(str).str.strip().replace("", "Unknown")
    return "; ".join(
        f"{label}:{int(count)}" for label, count in clean.value_counts().head(n).items()
    )


def distinctive_terms(
    matrix: sparse.csr_matrix,
    labels: np.ndarray,
    cluster: int,
    feature_names: np.ndarray,
    *,
    item_ids: np.ndarray | None = None,
) -> list[tuple[str, float]]:
    group_ids = np.flatnonzero(labels == cluster)
    other_ids = np.flatnonzero(labels != cluster)
    if item_ids is not None:
        # De-duplicate independently inside the cluster and its complement. In a
        # review-aware partition, one product may legitimately contribute once
        # to both sides if its reviews span this particular cluster boundary.
        group_ids = group_ids[
            ~pd.Series(item_ids[group_ids]).duplicated().to_numpy()
        ]
        other_ids = other_ids[
            ~pd.Series(item_ids[other_ids]).duplicated().to_numpy()
        ]
    if len(group_ids) == 0 or len(other_ids) == 0 or matrix.shape[1] == 0:
        return []
    group_mean = np.asarray(matrix[group_ids].mean(axis=0)).ravel()
    other_mean = np.asarray(matrix[other_ids].mean(axis=0)).ravel()
    contrast = group_mean - other_mean
    order = np.argsort(contrast)[::-1]
    result: list[tuple[str, float]] = []
    for index in order:
        if contrast[index] <= 0 or len(result) >= TOP_TERMS:
            break
        result.append((str(feature_names[index]), float(contrast[index])))
    return result


def representative_examples(
    modality: str,
    cluster: int,
    labels: np.ndarray,
    x: np.ndarray,
    center: np.ndarray,
    train: pd.DataFrame,
) -> list[dict[str, object]]:
    group_ids = np.flatnonzero(labels == cluster)
    distances = np.linalg.norm(x[group_ids] - center, axis=1)
    ordered = group_ids[np.argsort(distances)]
    rows: list[dict[str, object]] = []
    used_products: set[str] = set()
    for row_id in ordered:
        item_id = str(train.iloc[row_id]["item_id"])
        if item_id in used_products:
            continue
        used_products.add(item_id)
        row = train.iloc[row_id]
        clean_text = str(row.get("clean_review_text", ""))
        rows.append(
            {
                "modality": modality,
                "cluster": int(cluster),
                "rank": len(rows) + 1,
                "train_row_index": int(row_id),
                "item_id": item_id,
                "distance_to_centroid": float(
                    np.linalg.norm(x[row_id] - center)
                ),
                "rating_posthoc": float(row["rating"]),
                "brand": str(row.get("brand", "Unknown")),
                "main_category": str(row.get("main_category", "Unknown")),
                "product_title": str(row.get("product_title_clean", "")).strip()[
                    :220
                ].rstrip(),
                "review_excerpt": clean_text.strip()[:420].rstrip(),
            }
        )
        if len(rows) >= EXAMPLES_PER_CLUSTER:
            break
    return rows


def interpret_clusters(
    train: pd.DataFrame,
    representations: dict[str, np.ndarray],
    results: dict[str, dict[str, object]],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    ratings = pd.to_numeric(train["rating"], errors="coerce")
    if ratings.isna().any() or not ratings.between(1, 5).all():
        raise ValueError("Invalid Train ratings; cannot create post-hoc profiles")

    transformers_path = DATA_DIR / "phase2_fe_transformers.joblib"
    if not transformers_path.is_file():
        raise FileNotFoundError(f"Missing feature transformers: {transformers_path}")
    transformers = joblib.load(transformers_path)
    review_vectorizer = transformers.get("review_tfidf")
    product_vectorizer = transformers.get("product_text_tfidf")
    if review_vectorizer is None or product_vectorizer is None:
        raise ValueError("Expected fitted review and product TF-IDF vectorizers")

    review_matrix = sparse.load_npz(
        DATA_DIR / "phase2_fe_review_text_train.npz"
    ).tocsr()
    product_matrix = sparse.load_npz(
        DATA_DIR / "phase2_fe_product_text_train.npz"
    ).tocsr()
    if review_matrix.shape[0] != len(train) or product_matrix.shape[0] != len(train):
        raise ValueError("TF-IDF caches do not align with Train rows")
    review_names = review_vectorizer.get_feature_names_out()
    product_names = product_vectorizer.get_feature_names_out()
    item_ids = train["item_id"].astype(str).to_numpy()

    profile_rows: list[dict[str, object]] = []
    term_rows: list[dict[str, object]] = []
    example_rows: list[dict[str, object]] = []
    multi_cluster_products: dict[str, int] = {}

    for modality in ("review_side", "product_side", "combined"):
        x = representations[modality]
        result = results[modality]
        labels = np.asarray(result["labels"], dtype=int)
        model = result["model"]
        k = int(result["chosen_k"])
        if len(labels) != len(train):
            raise ValueError(f"{modality} labels do not align with Train rows")
        product_cluster_counts = (
            pd.DataFrame({"item_id": train["item_id"], "cluster": labels})
            .drop_duplicates()
            .groupby("item_id")["cluster"]
            .nunique()
        )
        multi_cluster_products[modality] = int(product_cluster_counts.gt(1).sum())

        for cluster in range(k):
            ids = np.flatnonzero(labels == cluster)
            if len(ids) == 0:
                raise ValueError(f"Empty selected cluster: {modality}/{cluster}")
            group = train.iloc[ids]
            unique_products = group.drop_duplicates("item_id")
            cluster_ratings = ratings.iloc[ids]
            price_missing = pd.to_numeric(
                unique_products["price_missing"], errors="coerce"
            )
            profile: dict[str, object] = {
                "modality": modality,
                "cluster": int(cluster),
                "reviews": int(len(group)),
                "pct_train_reviews": float(100 * len(group) / len(train)),
                "unique_products": int(unique_products["item_id"].nunique()),
                "reviews_per_unique_product": float(
                    len(group) / unique_products["item_id"].nunique()
                ),
                "posthoc_mean_rating": float(cluster_ratings.mean()),
                "posthoc_high_rating_pct": float(100 * cluster_ratings.ge(4).mean()),
                "median_review_words": float(
                    group["clean_review_text"].fillna("").astype(str).str.split().str.len().median()
                ),
                "price_missing_pct_distinct_products": float(
                    100 * price_missing.eq(1).mean()
                ),
                "brand_missing_pct_distinct_products": float(
                    100 * is_missing_category(unique_products["brand"]).mean()
                ),
                "store_missing_pct_distinct_products": float(
                    100 * is_missing_category(unique_products["store"]).mean()
                ),
                "top_categories_distinct_products": format_counts(
                    unique_products["main_category"]
                ),
                "top_brands_distinct_products": format_counts(
                    unique_products["brand"]
                ),
            }
            for rating in range(1, 6):
                profile[f"posthoc_rating_{rating}_pct"] = float(
                    100 * cluster_ratings.eq(rating).mean()
                )
            profile_rows.append(profile)

            if modality in {"review_side", "combined"}:
                for rank, (term, contrast) in enumerate(
                    distinctive_terms(
                        review_matrix, labels, cluster, review_names
                    ),
                    start=1,
                ):
                    term_rows.append(
                        {
                            "modality": modality,
                            "cluster": int(cluster),
                            "term_source": "clean_review_tfidf",
                            "rank": rank,
                            "term": term,
                            "mean_tfidf_contrast": contrast,
                        }
                    )
            if modality in {"product_side", "combined"}:
                for rank, (term, contrast) in enumerate(
                    distinctive_terms(
                        product_matrix,
                        labels,
                        cluster,
                        product_names,
                        item_ids=item_ids,
                    ),
                    start=1,
                ):
                    term_rows.append(
                        {
                            "modality": modality,
                            "cluster": int(cluster),
                            "term_source": "product_text_tfidf_distinct_products",
                            "rank": rank,
                            "term": term,
                            "mean_tfidf_contrast": contrast,
                        }
                    )
            example_rows.extend(
                representative_examples(
                    modality,
                    cluster,
                    labels,
                    x,
                    model.cluster_centers_[cluster],
                    train,
                )
            )

    interpretation_meta = {
        "rating_usage": "post-hoc Train-only description; never clustering input or selection criterion",
        "product_side_fit_unit": "review rows carrying product features",
        "product_side_weighting": "review-frequency weighted; products with more Train reviews contribute more rows",
        "profile_product_statistics": "distinct products within each cluster",
        "products_assigned_to_multiple_clusters": multi_cluster_products,
        "term_contrast": "cluster mean TF-IDF minus all-other Train mean TF-IDF",
        "product_term_deduplication": (
            "Products are de-duplicated separately within each cluster and its "
            "complement. In Review-side/Combined clusters, a product may appear "
            "once in both groups if its reviews span that cluster boundary."
        ),
        "representatives": "nearest distinct-product review rows to fitted centroid",
    }
    return (
        pd.DataFrame(profile_rows),
        pd.DataFrame(term_rows),
        pd.DataFrame(example_rows),
        interpretation_meta,
    )


def missingness_diagnostics(
    train: pd.DataFrame,
    profiles: pd.DataFrame,
    results: dict[str, dict[str, object]],
) -> pd.DataFrame:
    """Quantify post-hoc alignment between clusters and missingness partitions.

    NMI and ARI use review rows, matching the clustering fit unit. The min-max
    spread comes from distinct-product profiles. The qualitative label is an
    explicit descriptive heuristic, not a hypothesis test or causal claim.
    """

    price_missing = (
        pd.to_numeric(train["price_missing"], errors="coerce")
        .fillna(1)
        .eq(1)
        .astype(int)
        .to_numpy()
    )
    brand_missing = is_missing_category(train["brand"]).astype(int).to_numpy()
    features = {
        "price_missing": (
            price_missing,
            "price_missing_pct_distinct_products",
        ),
        "brand_missing": (
            brand_missing,
            "brand_missing_pct_distinct_products",
        ),
    }
    rows: list[dict[str, object]] = []
    for modality in ("review_side", "product_side", "combined"):
        labels = np.asarray(results[modality]["labels"], dtype=int)
        modality_profiles = profiles.loc[profiles["modality"].eq(modality)]
        for feature, (binary, profile_column) in features.items():
            percentages = pd.to_numeric(
                modality_profiles[profile_column], errors="raise"
            )
            nmi = float(
                normalized_mutual_info_score(
                    labels, binary, average_method="arithmetic"
                )
            )
            ari = float(adjusted_rand_score(labels, binary))
            spread = float(percentages.max() - percentages.min())
            if nmi >= 0.50 and spread >= 80:
                alignment = "strong_alignment"
            elif nmi >= 0.20 or spread >= 50:
                alignment = "material_alignment"
            else:
                alignment = "limited_alignment"
            rows.append(
                {
                    "modality": modality,
                    "missingness_feature": feature,
                    "review_row_missing_pct": float(100 * np.mean(binary)),
                    "normalized_mutual_information": nmi,
                    "adjusted_rand_index": ari,
                    "min_cluster_missing_pct_distinct_products": float(
                        percentages.min()
                    ),
                    "max_cluster_missing_pct_distinct_products": float(
                        percentages.max()
                    ),
                    "cluster_missingness_spread_percentage_points": spread,
                    "alignment_heuristic": alignment,
                }
            )
    return pd.DataFrame(rows)


def save_k_plot(search: pd.DataFrame, selections: dict[str, int]) -> None:
    modalities = ("review_side", "product_side", "combined")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharex=False)
    for ax, modality in zip(axes, modalities):
        group = search.loc[search["modality"].eq(modality)].sort_values("k")
        ax.plot(group["k"], group["silhouette_sample"], marker="o", color="#2266aa")
        ax.set_title(modality.replace("_", " ").title())
        ax.set_xlabel("Candidate k")
        ax.set_ylabel("Sampled silhouette", color="#2266aa")
        ax.tick_params(axis="y", labelcolor="#2266aa")
        ax.grid(alpha=0.22)
        second = ax.twinx()
        second.plot(group["k"], group["mean_seed_ari"], marker="s", color="#c45a17")
        second.set_ylabel("Mean pairwise seed ARI", color="#c45a17")
        second.tick_params(axis="y", labelcolor="#c45a17")
        chosen = selections[modality]
        ax.axvline(chosen, color="#333333", linestyle="--", alpha=0.65)
        ax.text(
            chosen,
            ax.get_ylim()[1],
            f" chosen k={chosen}",
            va="top",
            ha="left",
            fontsize=8,
        )
    fig.suptitle("Feature-engineered Train-only k selection (silhouette + seed stability)")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "17_fe_k_selection.png", dpi=170)
    plt.close(fig)


def save_projection_plot(
    representations: dict[str, np.ndarray],
    results: dict[str, dict[str, object]],
) -> None:
    modalities = ("review_side", "product_side", "combined")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    for ax, modality in zip(axes, modalities):
        x = representations[modality]
        count = min(PLOT_SAMPLE_SIZE, len(x))
        ids = np.random.default_rng(SEED).choice(len(x), size=count, replace=False)
        projected = PCA(
            n_components=2, svd_solver="randomized", random_state=SEED
        ).fit_transform(x[ids])
        labels = np.asarray(results[modality]["labels"])[ids]
        scatter = ax.scatter(
            projected[:, 0],
            projected[:, 1],
            c=labels,
            cmap="tab20",
            s=10,
            alpha=0.58,
            linewidths=0,
        )
        ax.set_title(
            f"{modality.replace('_', ' ').title()} (k={results[modality]['chosen_k']})"
        )
        ax.set_xlabel("Sample-PCA component 1")
        ax.set_ylabel("Sample-PCA component 2")
        colorbar = fig.colorbar(scatter, ax=ax, fraction=0.046, pad=0.04)
        colorbar.set_label("Cluster ID")
    fig.suptitle("Train clusters in 2-D projections (visualization only)")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "18_fe_cluster_projection.png", dpi=170)
    plt.close(fig)


def save_sensitivity_plot(table: pd.DataFrame) -> None:
    x = table["review_squared_norm_share"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    axes[0].plot(x, table["silhouette_sample"], marker="o", color="#2266aa")
    axes[0].set_xlabel("Review-side squared-norm share")
    axes[0].set_ylabel("Sampled silhouette")
    axes[0].set_title("Fixed-k separation")
    axes[0].grid(alpha=0.25)
    axes[1].plot(x, table["mean_seed_ari"], marker="s", label="Mean seed ARI")
    axes[1].plot(
        x,
        table["ari_vs_equal_weight_reference"],
        marker="^",
        label="ARI vs 0.50 partition",
    )
    axes[1].set_xlabel("Review-side squared-norm share")
    axes[1].set_ylabel("Adjusted Rand index")
    axes[1].set_title("Stability and partition sensitivity")
    axes[1].legend()
    axes[1].grid(alpha=0.25)
    fig.suptitle("Combined representation weight sensitivity (Train only)")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "19_fe_weight_sensitivity.png", dpi=170)
    plt.close(fig)


def save_rating_plot(profiles: pd.DataFrame, overall_high_pct: float) -> None:
    modalities = ("review_side", "product_side", "combined")
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), sharey=True)
    for ax, modality in zip(axes, modalities):
        group = profiles.loc[profiles["modality"].eq(modality)].sort_values("cluster")
        ax.bar(
            group["cluster"].astype(str),
            group["posthoc_high_rating_pct"],
            color="#4c78a8",
        )
        ax.axhline(
            overall_high_pct,
            color="#d1495b",
            linestyle="--",
            label=f"Train overall {overall_high_pct:.1f}%",
        )
        ax.set_title(modality.replace("_", " ").title())
        ax.set_xlabel("Cluster ID")
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=0.22)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("4-5 star reviews (%) - post-hoc only")
    fig.suptitle("Post-hoc rating composition by Train cluster (ratings not clustering inputs)")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "20_fe_posthoc_rating_profiles.png", dpi=170)
    plt.close(fig)


def main() -> None:
    print("=== PHASE 2: FEATURE-ENGINEERED PATTERN DISCOVERY ===")
    print("Selection/fits/metrics: Train only | Validation: final predict only")
    print("Test: no fitting, tuning, clustering, metrics, or interpretation")
    print("Ratings: post-hoc Train interpretation only")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    reduction_summary_path = REPORT_DIR / "fe_dimensionality_reduction_summary.json"
    if not reduction_summary_path.is_file():
        raise FileNotFoundError(
            f"Missing reduction audit: {reduction_summary_path}\n"
            "Run src/phase2_fe_dimensionality_reduction.py first."
        )

    # Load Train representations only. Validation remains unopened until every
    # Train-only search, stability fit, and sensitivity fit has finished.
    representations: dict[str, np.ndarray] = {}
    train_paths: dict[str, str] = {}
    for modality in ("review_side", "product_side", "combined"):
        x, path = load_array(modality, "train")
        representations[modality] = x
        train_paths[modality] = str(path.relative_to(ROOT))
    train_rows = {len(x) for x in representations.values()}
    if len(train_rows) != 1:
        raise ValueError(f"Train row mismatch across representations: {train_rows}")
    n_train = train_rows.pop()
    if n_train < max(CANDIDATE_K) * 10:
        raise ValueError("Insufficient Train rows for requested candidate k search")
    if representations["combined"].shape[1] != (
        representations["review_side"].shape[1]
        + representations["product_side"].shape[1]
    ):
        raise ValueError("Combined dimension must equal Review-side + Product-side")

    sample_ids = np.random.default_rng(SEED).choice(
        n_train,
        size=min(SILHOUETTE_SAMPLE_SIZE, n_train),
        replace=False,
    )
    results: dict[str, dict[str, object]] = {}
    search_tables: list[pd.DataFrame] = []
    stability_rows: list[dict[str, object]] = []

    for modality in ("review_side", "product_side", "combined"):
        result = search_modality(modality, representations[modality], sample_ids)
        results[modality] = result
        search_tables.append(result["table"])
        for pair in result["seed_pairs"]:
            stability_rows.append(
                {
                    "modality": modality,
                    "check": "full_train_seed_pair",
                    "train_fraction": 1.0,
                    "sample_rows": n_train,
                    **pair,
                }
            )
        stability_rows.extend(
            run_subsample_stability(
                modality,
                representations[modality],
                int(result["chosen_k"]),
                np.asarray(result["labels"]),
            )
        )

    weight_table, combined_equal_delta = run_weight_sensitivity(
        representations["review_side"],
        representations["product_side"],
        representations["combined"],
        int(results["combined"]["chosen_k"]),
        sample_ids,
        np.asarray(results["combined"]["labels"]),
    )

    # Only now, after every Train-only fit and selection, open Validation arrays
    # and assign them with the frozen final models. No Validation metric is used.
    validation_sizes: dict[str, list[int]] = {}
    validation_paths: dict[str, str] = {}
    for modality in ("review_side", "product_side", "combined"):
        x_val, path = load_array(modality, "val")
        x_train = representations[modality]
        if x_val.shape[1] != x_train.shape[1]:
            raise ValueError(f"{modality}: Train/Validation dimensions differ")
        model = results[modality]["model"]
        val_labels = model.predict(x_val).astype(np.int32, copy=False)
        train_labels = np.asarray(results[modality]["labels"], dtype=np.int32)
        k = int(results[modality]["chosen_k"])
        validation_sizes[modality] = np.bincount(
            val_labels, minlength=k
        ).astype(int).tolist()
        validation_paths[modality] = str(path.relative_to(ROOT))
        np.save(DATA_DIR / f"phase2_fe_{modality}_cluster_train_labels.npy", train_labels)
        np.save(DATA_DIR / f"phase2_fe_{modality}_cluster_val_labels.npy", val_labels)
        joblib.dump(
            model,
            DATA_DIR / f"phase2_fe_{modality}_cluster_model.joblib",
        )

    # prepare_features uses the shared source join; filter immediately to Train.
    prepared = prepare_features()
    train = prepared.loc[prepared["split"].eq("train")].reset_index(drop=True)
    if len(train) != n_train:
        raise ValueError(
            f"Prepared Train rows ({len(train)}) != reduced rows ({n_train})"
        )
    if train["item_id"].isna().any():
        raise ValueError("Missing Train item_id during interpretation")

    profiles, terms, examples, interpretation_meta = interpret_clusters(
        train, representations, results
    )
    missingness = missingness_diagnostics(train, profiles, results)
    search = pd.concat(search_tables, ignore_index=True)
    stability = pd.DataFrame(stability_rows)

    selections = {
        modality: int(results[modality]["chosen_k"])
        for modality in ("review_side", "product_side", "combined")
    }
    save_k_plot(search, selections)
    save_projection_plot(representations, results)
    save_sensitivity_plot(weight_table)
    overall_high_pct = float(100 * pd.to_numeric(train["rating"]).ge(4).mean())
    save_rating_plot(profiles, overall_high_pct)

    search.to_csv(REPORT_DIR / "final_clustering_k_search.csv", index=False)
    stability.to_csv(REPORT_DIR / "final_clustering_stability.csv", index=False)
    weight_table.to_csv(
        REPORT_DIR / "final_clustering_weight_sensitivity.csv", index=False
    )
    profiles.to_csv(REPORT_DIR / "final_clustering_profiles.csv", index=False)
    missingness.to_csv(
        REPORT_DIR / "final_clustering_missingness_diagnostics.csv", index=False
    )
    terms.to_csv(REPORT_DIR / "final_clustering_top_terms.csv", index=False)
    # Review excerpts stay local. The public table keeps the product and the distance.
    examples.to_csv(DATA_DIR / "final_clustering_examples_private.csv", index=False)
    examples.drop(columns="review_excerpt").to_csv(
        REPORT_DIR / "final_clustering_examples.csv", index=False)

    modality_summary: dict[str, object] = {}
    for modality in ("review_side", "product_side", "combined"):
        result = results[modality]
        labels = np.asarray(result["labels"], dtype=int)
        k = int(result["chosen_k"])
        subsample_values = stability.loc[
            stability["modality"].eq(modality)
            & stability["check"].eq("80pct_subsample_vs_full_reference"),
            "adjusted_rand_index",
        ]
        modality_summary[modality] = {
            "train_shape": list(representations[modality].shape),
            "chosen_k": k,
            "selection": result["selection"],
            "sampled_silhouette": float(result["chosen_silhouette"]),
            "mean_pairwise_seed_ari": float(result["mean_seed_ari"]),
            "minimum_pairwise_seed_ari": float(result["min_seed_ari"]),
            "mean_80pct_subsample_ari_vs_full": float(subsample_values.mean()),
            "minimum_80pct_subsample_ari_vs_full": float(subsample_values.min()),
            "train_cluster_sizes": np.bincount(labels, minlength=k).astype(int).tolist(),
            "validation_cluster_sizes_predict_only": validation_sizes[modality],
            **result["cluster_metrics"],
        }

    missingness_records = json.loads(missingness.to_json(orient="records"))
    alignment_levels = set(missingness["alignment_heuristic"].astype(str))
    if "strong_alignment" in alignment_levels:
        missingness_conclusion = (
            "At least one representation has strong heuristic alignment with a "
            "price/brand missingness partition; inspect the detailed rows before "
            "assigning semantic meaning to its clusters."
        )
    elif "material_alignment" in alignment_levels:
        missingness_conclusion = (
            "No strong heuristic dominance was found, but at least one material "
            "price/brand missingness alignment remains."
        )
    else:
        missingness_conclusion = (
            "Price/brand missingness alignment is limited under the stated "
            "heuristic for all three final representations."
        )

    summary = {
        "status": "PASS",
        "test_usage": "integrity_only source join, then Train filtering; not_used for clustering, selection, metrics, or interpretation",
        "protocol": {
            "fit_and_selection": "Train only",
            "validation": "loaded and predicted only after all Train selection/fits; no metric or tuning",
            "test": "no fitting, tuning, clustering, metrics, or interpretation; shared source loader only establishes split membership before Train filtering",
            "rating": "Train-only post-hoc description after clusters were frozen",
        },
        "explicitly_excluded_from_all_clustering_inputs": list(FORBIDDEN_INPUTS),
        "algorithm": {
            "name": "MiniBatchKMeans",
            "random_seed": SEED,
            "stability_seeds": list(SEEDS),
            "candidate_k": list(CANDIDATE_K),
            "silhouette_sample_size": int(len(sample_ids)),
            "minimum_cluster_percent": MIN_CLUSTER_PERCENT,
            "minimum_normalized_cluster_entropy": MIN_NORMALIZED_ENTROPY,
            "selection_rule": (
                "Require complete/non-tiny/balanced-enough clusters where possible; "
                "retain k within max(0.01,10%) of best sampled silhouette; among "
                "solutions within 0.02 mean seed ARI, choose the smallest k."
            ),
        },
        "input_paths": {
            "reduction_summary": str(reduction_summary_path.relative_to(ROOT)),
            "train": train_paths,
            "validation": validation_paths,
        },
        "train_rows": int(n_train),
        "validation_rows": int(sum(validation_sizes["combined"])),
        "train_unique_products": int(train["item_id"].nunique()),
        "modalities": modality_summary,
        "subsample_stability": {
            "fraction": SUBSAMPLE_FRACTION,
            "seeds": list(SUBSAMPLE_SEEDS),
            "method": "fit on 80% Train rows, predict all Train rows, ARI against full-Train seed-42 partition",
        },
        "combined_weight_sensitivity": {
            "shares": list(REVIEW_WEIGHT_SHARES),
            "weight_definition": "squared L2 norm share after separate row L2 normalization",
            "fixed_k": int(results["combined"]["chosen_k"]),
            "saved_equal_weight_max_abs_delta": combined_equal_delta,
            "purpose": "isolate representation weighting without reselecting k",
        },
        "interpretation": {
            **interpretation_meta,
            "overall_train_high_rating_pct_posthoc": overall_high_pct,
            "price_and_brand_missingness": "reported per cluster over distinct products",
        },
        "missingness_dominance_diagnostic": {
            "scope": "post-hoc Train only",
            "review_row_metrics": "normalized mutual information and adjusted Rand index",
            "product_profile_metric": "min-max missingness percentage-point spread over distinct products",
            "heuristic_thresholds": {
                "strong_alignment": "NMI >= 0.50 and spread >= 80 percentage points",
                "material_alignment": "NMI >= 0.20 or spread >= 50 percentage points",
                "limited_alignment": "otherwise",
            },
            "warning": "The heuristic is descriptive, not a hypothesis test or proof of causality.",
            "conclusion": missingness_conclusion,
            "results": missingness_records,
        },
        "limitations": [
            "Candidate k values are a finite grid; a boundary choice is not a global optimum.",
            "Silhouette in different feature spaces is not a direct measure of semantic quality.",
            "MiniBatchKMeans assumes centroid-shaped groups in Euclidean reduced space.",
            "Product-side fitting is review-frequency weighted rather than one-row-per-product.",
            "Cluster IDs are arbitrary and cannot be matched across modalities by number.",
            "Post-hoc rating differences are descriptive and do not imply prediction or causality.",
            "Third-party prefiltering and extensive metadata missingness limit generalization.",
        ],
        "outputs": {
            "reports": [
                "reports/phase2/final_clustering_k_search.csv",
                "reports/phase2/final_clustering_stability.csv",
                "reports/phase2/final_clustering_weight_sensitivity.csv",
                "reports/phase2/final_clustering_profiles.csv",
                "reports/phase2/final_clustering_missingness_diagnostics.csv",
                "reports/phase2/final_clustering_top_terms.csv",
                "reports/phase2/final_clustering_examples.csv",
                "reports/phase2/final_clustering_summary.json",
            ],
            "figures": [
                "figures/phase2/17_fe_k_selection.png",
                "figures/phase2/18_fe_cluster_projection.png",
                "figures/phase2/19_fe_weight_sensitivity.png",
                "figures/phase2/20_fe_posthoc_rating_profiles.png",
            ],
            "ignored_models_and_labels": {
                modality: {
                    "model": f"data/processed/phase2_fe_{modality}_cluster_model.joblib",
                    "train_labels": f"data/processed/phase2_fe_{modality}_cluster_train_labels.npy",
                    "validation_labels": f"data/processed/phase2_fe_{modality}_cluster_val_labels.npy",
                }
                for modality in ("review_side", "product_side", "combined")
            },
        },
    }
    with (REPORT_DIR / "final_clustering_summary.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False, allow_nan=False)

    print("\n=== FINAL FEATURE-ENGINEERED CLUSTERING RESULTS ===")
    for modality, detail in modality_summary.items():
        print(
            f"{modality:12s} k={detail['chosen_k']:>2} "
            f"silhouette={detail['sampled_silhouette']:.4f} "
            f"seed_ARI={detail['mean_pairwise_seed_ari']:.4f} "
            f"subsample_ARI={detail['mean_80pct_subsample_ari_vs_full']:.4f}"
        )
    print("Saved detailed final_clustering_* reports and figures 17-20.")
    print("SUCCESS: Phase 2 pattern discovery complete; no supervised model fitted.")


if __name__ == "__main__":
    main()
