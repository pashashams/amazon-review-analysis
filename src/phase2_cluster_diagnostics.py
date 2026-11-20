r"""Diagnose HTML line-break artifacts and metadata missingness in saved Phase-2 clusters.

From the repository root:
    python .\src\phase2_cluster_diagnostics.py

Uses the EXISTING Train cluster labels and unchanged preprocessing features.
It does not refit any model, change any saved matrix or evaluate Test.
"""

import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from phase2_preprocessing import load_and_join
from phase2_cluster_interpretation import check_saved_row_order

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports" / "phase2"

MODALITIES = {
    "text": "phase2_text_reduced_train.npy",
    "metadata": "phase2_metadata_reduced_train.npy",
    "combined": "phase2_combined_train.npy",
}

# Keep these two signals distinct: a standalone 'br' is only a possible
# tokenization artifact, while actual <br> markup is stronger evidence.
BR_TOKEN = re.compile(r"\bbr\b", flags=re.IGNORECASE)
BR_MARKUP = re.compile(
    r"<\s*/?\s*br\b[^>]*>|&lt;\s*/?\s*br\b.*?&gt;",
    flags=re.IGNORECASE,
)


def pct(mask):
    """Percentage of True values in an ordinary Boolean Series."""
    return round(100.0 * float(mask.mean()), 2) if len(mask) else 0.0


def missing_category(series):
    values = series.fillna("UNKNOWN").astype(str).str.strip().str.lower()
    return values.isin({"", "unknown", "none", "null", "nan"})


def top_values(series, limit=3):
    values = series.fillna("UNKNOWN").astype(str).str.strip().replace("", "UNKNOWN")
    counts = values.value_counts().head(limit)
    return " | ".join(f"{k} ({int(v)})" for k, v in counts.items())


def load_checked_train():
    df = load_and_join()
    train = df.loc[df["split"].eq("train")].reset_index(drop=True)

    report_path = REPORT_DIR / "preprocessing_summary.json"
    with report_path.open("r", encoding="utf-8") as f:
        previous = json.load(f)
    expected = int(previous["train_reviews"])
    if len(train) != expected:
        raise ValueError(f"Train has {len(train)} rows, expected {expected}")

    preprocessing = joblib.load(DATA_DIR / "phase2_preprocessing.joblib")
    matrix = sparse.load_npz(DATA_DIR / "phase2_text_train.npz").tocsr()
    check_saved_row_order(train, matrix, preprocessing["text_vectorizer"])
    print("PASS: Train review order matches saved TF-IDF matrix")

    train["has_br_token"] = train["review_text"].fillna("").astype(str).map(
        lambda s: BR_TOKEN.search(s) is not None
    )
    train["has_br_markup"] = train["review_text"].fillna("").astype(str).map(
        lambda s: BR_MARKUP.search(s) is not None
    )
    return train


def main():
    print("=== PHASE 2: CLUSTER QUALITY DIAGNOSTICS (TRAIN ONLY) ===")
    print("Saved clusters only; no fitting or k selection; Test not analyzed.")

    train = load_checked_train()
    overall = {
        "train_reviews": int(len(train)),
        "train_unique_products": int(train["item_id"].nunique()),
        "review_br_token_pct": pct(train["has_br_token"]),
        "review_br_markup_pct": pct(train["has_br_markup"]),
        "train_brand_unknown_pct_distinct_products": pct(
            missing_category(train.drop_duplicates("item_id")["brand"])
        ),
    }
    print("Overall Train:", json.dumps(overall, ensure_ascii=False))

    rows = []
    for modality, reduced_filename in MODALITIES.items():
        label_path = DATA_DIR / f"phase2_{modality}_cluster_train_labels.npy"
        model_path = DATA_DIR / f"phase2_{modality}_cluster_model.joblib"
        x_path = DATA_DIR / reduced_filename
        for path in (label_path, model_path, x_path):
            if not path.is_file():
                raise FileNotFoundError(f"Missing input: {path}")

        labels = np.load(label_path, allow_pickle=False)
        x = np.load(x_path, allow_pickle=False)
        model = joblib.load(model_path)
        k = int(model.n_clusters)
        if labels.shape != (len(train),) or x.shape[0] != len(train):
            raise ValueError(f"{modality}: row count mismatch")
        if not np.array_equal(model.predict(x), labels):
            raise ValueError(f"{modality}: model predictions disagree with saved labels")
        print(f"\n{modality.upper()} (k={k}):")

        for cluster in range(k):
            sub = train.loc[labels == cluster]
            if sub.empty:
                raise ValueError(f"{modality}: empty cluster {cluster}")
            products = sub.drop_duplicates("item_id")
            record = {
                "modality": modality,
                "cluster": int(cluster),
                "reviews": int(len(sub)),
                "distinct_products": int(len(products)),
                "review_br_token_pct": pct(sub["has_br_token"]),
                "review_br_markup_pct": pct(sub["has_br_markup"]),
                "brand_unknown_pct_products": pct(missing_category(products["brand"])),
                "store_unknown_pct_products": pct(missing_category(products["store"])),
                "item_form_unknown_pct_products": pct(missing_category(products["item_form"])),
                "skin_type_unknown_pct_products": pct(missing_category(products["skin_type"])),
                "hair_type_unknown_pct_products": pct(missing_category(products["hair_type"])),
                "price_missing_pct_products": pct(products["price_missing"].eq(1)),
                "top_item_forms_products": top_values(products["item_form"]),
                "top_main_categories_products": top_values(products["main_category"]),
            }
            rows.append(record)
            print(
                f"cluster={cluster} reviews={len(sub):4d} "
                f"br_token={record['review_br_token_pct']:5.1f}% "
                f"html_br={record['review_br_markup_pct']:5.1f}% "
                f"brand_UNKNOWN={record['brand_unknown_pct_products']:5.1f}% "
                f"price_missing={record['price_missing_pct_products']:5.1f}%"
            )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    output_csv = REPORT_DIR / "cluster_quality_diagnostics.csv"
    output_json = REPORT_DIR / "cluster_quality_diagnostics_summary.json"
    pd.DataFrame(rows).to_csv(output_csv, index=False)

    summary = {
        "scope": "Train only",
        "model_fitting": "none; existing cluster models and labels reused",
        "rating_usage": "none",
        "validation_usage": "none",
        "test_usage": "no diagnostic analysis (the shared join loader reads all review records before filtering)",
        "overall_train": overall,
        "warnings": [
            "Standalone 'br' tokens may be legitimate text; presence alone does not prove HTML markup.",
            "Clustered metadata rows are review-weighted; missingness percentages here use distinct products within each cluster.",
            "Different cluster IDs across modalities have no intrinsic correspondence.",
            "These diagnostics do not establish why a model formed its clusters; a controlled preprocessing ablation is needed.",
        ],
    }
    with output_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, allow_nan=False)

    print("\nSaved:")
    print(" -", output_csv)
    print(" -", output_json)
    print("SUCCESS: cluster quality diagnostics completed without retraining.")


if __name__ == "__main__":
    main()
