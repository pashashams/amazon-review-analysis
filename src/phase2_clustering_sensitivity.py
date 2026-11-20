"""Phase 2 controlled clustering sensitivity: HTML cleanup and price ablation.

Run from repository root:
    python .\\src\\phase2_clustering_sensitivity.py

Never replaces the existing preprocessing, SVD, clustering models or reports.
Fixed k per modality (text=8, metadata=8, combined=3) isolates feature
changes from k selection. All new learned transformations are fitted on Train.
Validation and Test observations are not used in sensitivity analyses.

The existing project's load_and_join() does read the review source prior to
filtering; only the Train subset is passed into any fitting or metric code.
"""

import html
import json
import re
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
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import OneHotEncoder, normalize

from phase2_preprocessing import CATEGORICAL, load_and_join
from phase2_cluster_interpretation import check_saved_row_order

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports" / "phase2"
FIGURE_DIR = ROOT / "figures" / "phase2"

SEED = 42
SEEDS = (42, 52, 62)
SAMPLE_SIZE = 1000
FIXED_K = {"text": 8, "metadata": 8, "combined": 3}
WEIGHT = np.float32(1.0 / np.sqrt(2.0))

# Specific review line-break markup observed in the diagnostics.
# Avoid stripping ordinary words such as 'br' from legitimate prose.
BR_HTML = re.compile(r"<\s*/?\s*br\b[^>]*>", re.IGNORECASE)
HTML_TAG = re.compile(r"</?[A-Za-z][^>]{0,200}>")
ZERO_WIDTH = re.compile("[\u200b\u200c\u200d\ufeff]")
SPACE = re.compile(r"\s+")


def clean_html_review(value):
    """Decode entities, remove markup and zero-width format characters."""
    text = "" if pd.isna(value) else str(value)
    text = html.unescape(html.unescape(text))
    text = BR_HTML.sub(" ", text)
    text = HTML_TAG.sub(" ", text)
    text = ZERO_WIDTH.sub("", text)
    return SPACE.sub(" ", text).strip()


def read_npy(name, rows):
    path = DATA_DIR / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}; run prior phase2 scripts.")
    x = np.load(path, allow_pickle=False)
    if x.ndim != 2 or x.shape[0] != rows or not np.isfinite(x).all():
        raise ValueError(f"Unexpected stored representation: {name}, shape={x.shape}")
    return np.asarray(x, dtype=np.float32)


def model_for(k, seed):
    return MiniBatchKMeans(
        n_clusters=int(k), random_state=int(seed),
        batch_size=1024, n_init=3, max_iter=150,
        reassignment_ratio=0.01,
    )


def svd_fit(x, requested_dims, label):
    dims = min(requested_dims, x.shape[0] - 1, x.shape[1] - 1)
    if dims < 2:
        raise ValueError(f"Not enough rows/features for {label}: {x.shape}")
    svd = TruncatedSVD(n_components=dims, n_iter=5, random_state=SEED)
    reduced = normalize(svd.fit_transform(x)).astype(np.float32)
    if not np.isfinite(reduced).all():
        raise ValueError(f"Non-finite projection for {label}")
    return svd, reduced


def as_pct(mask):
    return round(float(np.mean(mask)) * 100, 2) if len(mask) else 0.0


def examine_clusters(labels, k, price_missing, markup_mask, label):
    diagnostics = []
    for i in range(k):
        sub = labels == i
        count = int(sub.sum())
        diagnostics.append({
            "variant": label,
            "cluster": int(i),
            "reviews": count,
            "share_pct": round(100 * count / len(labels), 2),
            # Deliberately review-weighted; original diagnostics already report
            # distinct-product rates separately.
            "price_missing_review_pct": as_pct(price_missing[sub]),
            "original_br_markup_review_pct": as_pct(markup_mask[sub]),
        })
    # Fraction correctly guessed if one predicts whether price was missing
    # using the majority price-availability state within each cluster.
    # 1.0 means perfect partitioning by availability; 0.5 is typical for an
    # evenly balanced presence/absence attribute, though class imbalance
    # affects the lower bound.
    purity = sum(
        max(int(np.sum(price_missing[labels == i])),
            int(np.sum(~price_missing[labels == i])))
        for i in range(k)
    ) / len(labels)
    return diagnostics, round(float(purity), 6)


def run_variant(name, modality, x, base_labels, fixed_k, sample_ids,
                price_missing, markup_mask, rows):
    assert x.shape[0] == rows
    k = fixed_k
    pred = {}
    for seed in SEEDS:
        pred[seed] = model_for(k, seed).fit_predict(x)
    labels = pred[SEED]
    counts = np.bincount(labels, minlength=k)
    actual = int(np.count_nonzero(counts))
    sample_labels = labels[sample_ids]
    sample_k = len(np.unique(sample_labels))
    if 2 <= sample_k < len(sample_ids):
        silhouette = float(silhouette_score(x[sample_ids], sample_labels))
    else:
        silhouette = None
    stability = [float(adjusted_rand_score(pred[a], pred[b]))
                 for a, b in combinations(SEEDS, 2)]
    ari_to_baseline = float(adjusted_rand_score(base_labels, labels))
    cluster_rows, price_purity = examine_clusters(
        labels, k, price_missing, markup_mask, name
    )
    record = {
        "variant": name,
        "modality": modality,
        "fixed_k": k,
        "actual_clusters": actual,
        "silhouette_sample": round(silhouette, 6) if silhouette is not None else None,
        "mean_seed_stability_ari": round(float(np.mean(stability)), 6),
        "ari_vs_original_partition": round(ari_to_baseline, 6),
        "largest_cluster_pct": round(100 * int(counts.max()) / rows, 3),
        "price_missing_partition_purity": price_purity,
        "cluster_sizes": ";".join(str(n) for n in counts),
    }
    np.save(DATA_DIR / f"phase2_sensitivity_{name}_train_labels.npy", labels)
    print(
        f"{name}: k={k} silhouette={record['silhouette_sample']} "
        f"seed_ARI={record['mean_seed_stability_ari']:.4f} "
        f"vs_original_ARI={record['ari_vs_original_partition']:.4f} "
        f"price_purity={price_purity:.4f} sizes={counts.tolist()}"
    )
    return record, cluster_rows


def original_stats(name, modality, x, labels, sample_ids,
                   price_missing, markup_mask, rows):
    k = FIXED_K[modality]
    if labels.shape != (rows,) or not np.array_equal(labels, labels.astype(int)):
        raise ValueError(f"Invalid original labels: {name}")
    diag, purity = examine_clusters(labels, k, price_missing, markup_mask, name)
    sample_labels = labels[sample_ids]
    score = float(silhouette_score(x[sample_ids], sample_labels))
    # Existing seed-stability estimates were computed before this experiment.
    summary_name = (
        "combined_clustering_summary.json" if modality == "combined"
        else "modality_clustering_comparison_summary.json"
    )
    with (REPORT_DIR / summary_name).open("r", encoding="utf-8") as f:
        summary = json.load(f)
    if modality != "combined":
        summary = summary["per_modality"][modality]
    if int(summary["chosen_k"]) != k:
        raise ValueError(f"The earlier {modality} chosen_k differs from {k}; stop.")
    record = {
        "variant": name,
        "modality": modality,
        "fixed_k": k,
        "actual_clusters": int(len(np.unique(labels))),
        "silhouette_sample": round(score, 6),
        "mean_seed_stability_ari": round(float(summary["mean_seed_stability_ari"]), 6),
        "ari_vs_original_partition": 1.0,
        "largest_cluster_pct": round(100 * np.bincount(labels, minlength=k).max()/rows, 3),
        "price_missing_partition_purity": purity,
        "cluster_sizes": ";".join(str(n) for n in np.bincount(labels, minlength=k)),
    }
    return record, diag


def main():
    print("=== PHASE 2: CONTROLLED CLUSTERING SENSITIVITY (TRAIN ONLY) ===")
    print("Existing models/results: UNCHANGED | k: FIXED | Test: NOT ANALYZED")

    for path in (DATA_DIR, REPORT_DIR):
        if not path.is_dir():
            raise FileNotFoundError(f"Missing prior phase2 directory: {path}")
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    # The helper loads source records and joins split labels, but all fitted
    # transformers and metrics below use ONLY filtered Train rows.
    joined = load_and_join()
    train = joined.loc[joined["split"].eq("train")].reset_index(drop=True)
    n = len(train)
    if n < 100:
        raise ValueError("Too few training reviews")
    text_stored = sparse.load_npz(DATA_DIR / "phase2_text_train.npz").tocsr()
    fitted = joblib.load(DATA_DIR / "phase2_preprocessing.joblib")
    check_saved_row_order(train, text_stored, fitted["text_vectorizer"])
    print(f"PASS: review row order matches cached text features; Train={n}")

    raw_text = train["review_text"].fillna("").astype(str)
    clean_text = raw_text.map(clean_html_review)
    markup_before = raw_text.str.contains(BR_HTML).to_numpy(dtype=bool)
    markup_after = clean_text.str.contains(BR_HTML).to_numpy(dtype=bool)
    if int(markup_after.sum()) != 0:
        raise ValueError("HTML BR markup remained after cleanup")
    modified_pct = as_pct((raw_text != clean_text).to_numpy())
    print(
        f"Original <br> markup: {as_pct(markup_before):.2f}% of Train; "
        f"after cleanup: {as_pct(markup_after):.2f}%; "
        f"any text modified: {modified_pct:.2f}%"
    )

    price_missing = train["price_missing"].eq(1).to_numpy(dtype=bool)
    sample_ids = np.random.default_rng(SEED).choice(
        n, size=min(SAMPLE_SIZE, n), replace=False
    )

    originals = {
        modality: (
            read_npy(f"phase2_{modality}_reduced_train.npy", n)
            if modality != "combined" else read_npy("phase2_combined_train.npy", n)
        )
        for modality in ("text", "metadata", "combined")
    }
    old_labels = {
        m: np.load(DATA_DIR / f"phase2_{m}_cluster_train_labels.npy", allow_pickle=False)
        for m in ("text", "metadata", "combined")
    }
    for m in originals:
        if old_labels[m].shape[0] != n:
            raise ValueError(f"Original label order mismatch for {m}")

    records = []
    diagnostic_rows = []
    for m in ("text", "metadata", "combined"):
        record, diagnostics = original_stats(
            f"original_{m}", m, originals[m], old_labels[m],
            sample_ids, price_missing, markup_before, n
        )
        records.append(record)
        diagnostic_rows.extend(diagnostics)

    # Ablation A: remove HTML markup before TF-IDF. Relearn TF-IDF/SVD on Train.
    print("\nRefitting cleaned-text TF-IDF and SVD (Train only)...")
    text_vectorizer = TfidfVectorizer(
        lowercase=True, stop_words="english", ngram_range=(1, 2),
        min_df=3, max_df=0.95, max_features=8000,
        sublinear_tf=True, dtype=np.float32
    )
    x_clean_tfidf = text_vectorizer.fit_transform(clean_text)
    svd_text, text_clean = svd_fit(x_clean_tfidf, 64, "clean text")
    joblib.dump(
        {"vectorizer": text_vectorizer, "svd": svd_text,
         "cleanup": "html.unescape twice, remove HTML tags and zero-width characters"},
        DATA_DIR / "phase2_sensitivity_clean_text_transformers.joblib"
    )
    record, diagnostics = run_variant(
        "clean_text", "text", text_clean, old_labels["text"],
        FIXED_K["text"], sample_ids, price_missing, markup_before, n
    )
    records.append(record)
    diagnostic_rows.extend(diagnostics)

    # Ablation B: remove BOTH log_price and price_missing from metadata.
    # 'UNKNOWN' categorical values are retained: this isolates price effect.
    print("\nRefitting metadata WITHOUT any price features (Train only)...")
    cat_only = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(
                handle_unknown="infrequent_if_exist", min_frequency=15,
                sparse_output=True, dtype=np.float32,
            ), CATEGORICAL)
        ],
        sparse_threshold=1.0,
    )
    x_no_price = sparse.csr_matrix(cat_only.fit_transform(train))
    svd_meta, meta_no_price = svd_fit(x_no_price, 32, "metadata without price")
    joblib.dump(
        {"metadata_transformer": cat_only, "svd": svd_meta,
         "excluded_fields": ["log_price", "price_missing"],
         "categorical_columns": CATEGORICAL},
        DATA_DIR / "phase2_sensitivity_no_price_transformers.joblib"
    )
    record, diagnostics = run_variant(
        "no_price_metadata", "metadata", meta_no_price, old_labels["metadata"],
        FIXED_K["metadata"], sample_ids, price_missing, markup_before, n
    )
    records.append(record)
    diagnostic_rows.extend(diagnostics)

    # Independent and joint modality perturbations, SAME original block weighting.
    original_text = originals["text"]
    original_meta = originals["metadata"]
    variants = {
        "combined_clean_text_only": np.hstack((text_clean * WEIGHT, original_meta * WEIGHT)),
        "combined_no_price_only": np.hstack((original_text * WEIGHT, meta_no_price * WEIGHT)),
        "combined_clean_and_no_price": np.hstack((text_clean * WEIGHT, meta_no_price * WEIGHT)),
    }
    print("\nCombined representation controlled variants...")
    for name, x in variants.items():
        record, diagnostics = run_variant(
            name, "combined", np.asarray(x, dtype=np.float32),
            old_labels["combined"], FIXED_K["combined"],
            sample_ids, price_missing, markup_before, n
        )
        records.append(record)
        diagnostic_rows.extend(diagnostics)

    table = pd.DataFrame(records)
    diagnostics_table = pd.DataFrame(diagnostic_rows)
    table.to_csv(REPORT_DIR / "cluster_sensitivity_comparison.csv", index=False)
    diagnostics_table.to_csv(
        REPORT_DIR / "cluster_sensitivity_cluster_diagnostics.csv", index=False
    )
    summary = {
        "protocol": "Fixed k from original models; same clustering seeds and sampled train IDs; each new transform fitted only on Train.",
        "original_k": FIXED_K,
        "train_rows": n,
        "train_markup_before_count": int(markup_before.sum()),
        "train_markup_after_count": int(markup_after.sum()),
        "train_modified_text_count": int((raw_text != clean_text).sum()),
        "train_price_missing_review_pct": as_pct(price_missing),
        "validation_usage": "none",
        "test_usage": "no Test observations used for fitting, tuning or metrics; join source loader reads raw records before Train filtering",
        "results": records,
        "limitations": [
            "These are controlled feature ablations at the original k, not a new k optimization.",
            "Cluster IDs have no correspondence between variants; use ARI, not label equality.",
            "Distinct-product percentages from earlier diagnostics and review-weighted percentages here use different denominators.",
            "Ablation does not prove causality; removing price can reveal other missingness effects.",
            "TruncatedSVD captures sparse linear variation, not necessarily semantic information.",
            "No prior baseline files are overwritten.",
        ],
    }
    with (REPORT_DIR / "cluster_sensitivity_summary.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, allow_nan=False)

    # One comparison chart: stability of original and controlled-variant partitions.
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].barh(table["variant"], table["mean_seed_stability_ari"])
    axes[0].set_xlim(0, 1)
    axes[0].set_xlabel("Mean pairwise seed ARI (higher = more stable)")
    axes[0].set_title("Clustering stability: fixed k")
    axes[1].barh(table["variant"], table["price_missing_partition_purity"])
    axes[1].set_xlim(0, 1)
    axes[1].set_xlabel("Review-weighted price-availability partition purity")
    axes[1].set_title("How strongly clusters separate price availability")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "15_train_cluster_sensitivity.png", dpi=170)
    plt.close(fig)

    print("\n=== SENSITIVITY SUMMARY ===")
    print(table[[
        "variant", "fixed_k", "silhouette_sample", "mean_seed_stability_ari",
        "ari_vs_original_partition", "price_missing_partition_purity"
    ]].to_string(index=False))
    print("\nSaved new reports:")
    print(" - reports/phase2/cluster_sensitivity_comparison.csv")
    print(" - reports/phase2/cluster_sensitivity_cluster_diagnostics.csv")
    print(" - reports/phase2/cluster_sensitivity_summary.json")
    print(" - figures/phase2/15_train_cluster_sensitivity.png")
    print("SUCCESS: original models preserved; only Train used for learning and metrics.")


if __name__ == "__main__":
    main()
