r"""Phase 2: interpret the previously fitted Text, Metadata, and Combined clusters.

Run from the project root:
    python .\src\phase2_cluster_interpretation.py

The clustering models and k are NOT retrained or changed here. All analyses
are on TRAIN records, using saved train cluster assignments. Star ratings are
read ONLY for post-hoc interpretation, never for model fitting or k selection.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from phase2_preprocessing import META_PATH, load_and_join

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports" / "phase2"

MODALITIES = {
    "text": "phase2_text_reduced_train.npy",
    "metadata": "phase2_metadata_reduced_train.npy",
    "combined": "phase2_combined_train.npy",
}
MAX_TERMS = 8
EXAMPLE_PER_CLUSTER = 2


def format_top(series, count=3):
    """Return top category values and counts among distinct products."""
    values = series.fillna("UNKNOWN").astype(str).str.strip()
    values = values.replace({"": "UNKNOWN", "nan": "UNKNOWN", "None": "UNKNOWN"})
    counts = values.value_counts(dropna=False).head(count)
    return " | ".join(f"{k} ({int(v)})" for k, v in counts.items())


def check_saved_row_order(train, text_matrix, vectorizer):
    """Catch accidental data reorder between preprocessing and interpretation."""
    if len(train) != text_matrix.shape[0]:
        raise ValueError("Train row count does not match the saved TF-IDF matrix")
    ids = np.unique(np.linspace(0, len(train) - 1, num=min(40, len(train)), dtype=int))
    actual = vectorizer.transform(train.iloc[ids]["review_text"])
    diff = actual - text_matrix[ids]
    max_difference = float(np.max(np.abs(diff.data))) if diff.nnz else 0.0
    if max_difference > 2e-5:
        raise ValueError(
            "Train rows do not align with saved TF-IDF vectors. "
            f"Maximum checked difference: {max_difference:.6g}. "
            "Do not interpret cluster labels until this is resolved."
        )


def top_distinctive_terms(text_matrix, labels, cluster, vocabulary):
    """Rank terms by average cluster TF-IDF minus the rest of Train."""
    mask = labels == cluster
    n_in = int(mask.sum())
    n_out = len(labels) - n_in
    if not n_in or not n_out:
        return []

    in_mean = np.asarray(text_matrix[mask].mean(axis=0)).ravel()
    out_mean = np.asarray(text_matrix[~mask].mean(axis=0)).ravel()
    contrast = in_mean - out_mean
    indices = np.argsort(contrast)[::-1]
    indices = [int(i) for i in indices if contrast[i] > 0][:MAX_TERMS]
    return [str(vocabulary[i]) for i in indices]


def choose_representatives(group_indices, x, center, train, title_map):
    """Pick reviews nearest the fitted centroid, avoiding repeated products."""
    distances = np.sum((x[group_indices] - center) ** 2, axis=1)
    sort_order = np.argsort(distances)
    output = []
    products_seen = set()
    for pos in sort_order:
        idx = int(group_indices[pos])
        row = train.iloc[idx]
        product = str(row["item_id"])
        if product in products_seen:
            continue
        products_seen.add(product)
        review = str(row["review_text"])
        review = " ".join(review.split())
        output.append({
            "row_index_train": idx,
            "product_title": str(title_map.get(product, ""))[:120],
            "review_excerpt": review[:200],
            "distance_to_centroid": round(float(np.sqrt(distances[pos])), 6),
        })
        if len(output) == EXAMPLE_PER_CLUSTER:
            break
    return output


def main():
    print("=== PHASE 2: TRAIN CLUSTER INTERPRETATION ===")
    print("Clusters: existing fitted models | Target: post-hoc analysis only")
    print("Validation/Test: excluded from interpretation")

    # Exactly the same merge and train-row order as the preprocessing script.
    joined = load_and_join()
    train = joined.loc[joined["split"] == "train"].reset_index(drop=True)
    with (REPORT_DIR / "preprocessing_summary.json").open("r", encoding="utf-8") as handle:
        preprocessing_summary = json.load(handle)
    expected_n = int(preprocessing_summary["train_reviews"])
    if len(train) != expected_n:
        raise ValueError(
            f"Unexpected train count: {len(train)} (expected {expected_n} from saved preprocessing)"
        )

    preprocessing = joblib.load(DATA_DIR / "phase2_preprocessing.joblib")
    vectorizer = preprocessing["text_vectorizer"]
    vocabulary = vectorizer.get_feature_names_out()
    text_matrix = sparse.load_npz(DATA_DIR / "phase2_text_train.npz").tocsr()
    if text_matrix.shape[1] != len(vocabulary):
        raise ValueError("Saved text matrix and vocabulary sizes differ")
    check_saved_row_order(train, text_matrix, vectorizer)
    print("PASS: Train review order matches cached TF-IDF rows")

    meta = pd.read_json(META_PATH, lines=True, compression="gzip", dtype=False)
    meta["item_id"] = meta["item_id"].astype("string").str.strip()
    if meta["item_id"].duplicated().any():
        raise ValueError("Duplicate metadata IDs")
    if "title" in meta:
        title_map = dict(zip(meta["item_id"].astype(str), meta["title"].fillna("").astype(str)))
    else:
        title_map = {}

    ratings = pd.to_numeric(train["rating"], errors="coerce")
    if ratings.isna().any() or not ratings.between(1, 5).all():
        raise ValueError("Invalid TRAIN rating values")

    summary_rows = []
    term_rows = []
    example_rows = []

    for modality, reduced_filename in MODALITIES.items():
        labels_path = DATA_DIR / f"phase2_{modality}_cluster_train_labels.npy"
        model_path = DATA_DIR / f"phase2_{modality}_cluster_model.joblib"
        labels = np.load(labels_path, allow_pickle=False)
        x = np.load(DATA_DIR / reduced_filename, allow_pickle=False)
        model = joblib.load(model_path)
        labels = np.asarray(labels, dtype=np.int64)
        x = np.asarray(x, dtype=np.float32)

        if labels.ndim != 1 or len(labels) != len(train) or x.shape[0] != len(train):
            raise ValueError(f"{modality}: row-count mismatch; cannot interpret")
        k = int(model.n_clusters)
        if np.any(labels < 0) or np.any(labels >= k):
            raise ValueError(f"{modality}: unexpected cluster IDs")
        if model.cluster_centers_.shape[1] != x.shape[1]:
            raise ValueError(f"{modality}: model and SVD feature counts differ")

        # Additional guard: labels must correspond to the saved model assignments.
        if not np.array_equal(model.predict(x), labels):
            raise ValueError(
                f"{modality}: saved train labels do not match the fitted model. "
                "Do not interpret until aligned."
            )

        print(f"\n--- {modality.upper()} (k={k}) ---")
        for cluster in range(k):
            group_indices = np.flatnonzero(labels == cluster)
            if not len(group_indices):
                raise ValueError(f"Empty {modality} cluster {cluster}")
            group = train.iloc[group_indices]
            unique_products = group.drop_duplicates("item_id")
            group_rating = ratings.iloc[group_indices]
            word_counts = group["review_text"].fillna("").astype(str).str.split().str.len()
            price = pd.to_numeric(unique_products["log_price"], errors="coerce")
            available_price = price.dropna()
            med_price = (
                float(np.expm1(available_price.median()))
                if not available_price.empty else None
            )
            top_terms = top_distinctive_terms(text_matrix, labels, cluster, vocabulary)
            representatives = choose_representatives(
                group_indices, x, model.cluster_centers_[cluster], train, title_map
            )

            result = {
                "modality": modality,
                "cluster": cluster,
                "reviews": int(len(group)),
                "pct_reviews": round(100.0 * len(group) / len(train), 2),
                "unique_products": int(group["item_id"].nunique()),
                "posthoc_mean_rating": round(float(group_rating.mean()), 3),
                "posthoc_high_rating_pct": round(100 * float(group_rating.ge(4).mean()), 2),
                "median_review_words": round(float(word_counts.median()), 1),
                "price_coverage_products_pct": round(100 * float(price.notna().mean()), 2),
                "median_known_product_price": (
                    round(med_price, 2) if med_price is not None else None
                ),
                "top_main_categories_products": format_top(unique_products["main_category"]),
                "top_brands_products": format_top(unique_products["brand"]),
                "top_item_forms_products": format_top(unique_products["item_form"]),
                "distinctive_review_terms": ", ".join(top_terms),
            }
            summary_rows.append(result)
            for rank, word in enumerate(top_terms, start=1):
                term_rows.append({"modality": modality, "cluster": cluster, "rank": rank, "term": word})
            for rank, item in enumerate(representatives, start=1):
                example_rows.append({
                    "modality": modality, "cluster": cluster,
                    "rank": rank, **item
                })
            print(
                f"cluster={cluster} n={len(group):4d} "
                f"products={len(unique_products):3d} "
                f"high_rating={result['posthoc_high_rating_pct']:5.1f}% "
                f"top_terms={', '.join(top_terms[:5])}"
            )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    summary_frame = pd.DataFrame(summary_rows)
    terms_frame = pd.DataFrame(term_rows)
    examples_frame = pd.DataFrame(example_rows)
    summary_frame.to_csv(REPORT_DIR / "cluster_interpretation_summary.csv", index=False)
    terms_frame.to_csv(REPORT_DIR / "cluster_interpretation_top_terms.csv", index=False)
    # Review excerpts stay local. The public table keeps the product and the distance.
    examples_frame.to_csv(DATA_DIR / "cluster_interpretation_examples_private.csv", index=False)
    examples_frame.drop(columns="review_excerpt").to_csv(
        REPORT_DIR / "cluster_interpretation_examples.csv", index=False)

    report = {
        "scope": "train only",
        "method": "Post-hoc cluster profiling with distinct-product metadata summaries, contrastive TF-IDF terms, and centroid-nearest review examples",
        "fit_or_retraining": "none",
        "rating_usage": "post-hoc analysis only; never an input to the fitted clusters or k selection",
        "validation_and_test_used": "no",
        "num_train_reviews": int(len(train)),
        "per_modality_clusters": {name: int(sum(r["modality"] == name for r in summary_rows)) for name in MODALITIES},
        "interpretation_limits": [
            "Metadata categories and brands are summarized across unique products within each cluster; other row statistics are review-level.",
            "Distinctive words are diagnostic, not proof of a semantic category.",
            "Rating relationships are descriptive and do not establish causality.",
            "Cluster IDs are arbitrary and not comparable across modalities.",
            "Cluster content is exploratory and may change with seed, k, and representation.",
        ],
    }
    with (REPORT_DIR / "cluster_interpretation_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)

    print("\nSaved:")
    print(" - reports/phase2/cluster_interpretation_summary.csv")
    print(" - reports/phase2/cluster_interpretation_top_terms.csv")
    print(" - reports/phase2/cluster_interpretation_examples.csv")
    print(" - reports/phase2/cluster_interpretation_summary.json")
    print("SUCCESS: Train-only post-hoc cluster interpretation; Test not analyzed.")


if __name__ == "__main__":
    main()
