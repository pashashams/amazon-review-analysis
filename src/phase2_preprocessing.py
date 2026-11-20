r"""Phase 2: reproducible train-fitted review-text and product-metadata preprocessing.

Run from the project root:
    python .\src\phase2_preprocessing.py

Only TRAIN data is used to fit the TF-IDF vocabulary, imputers, scalers and
categorical encoders. Validation is transform-only; test is intentionally unused.
"""

import ast
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
REVIEWS_PATH = ROOT / "data/processed/reviews_deduplicated.jsonl.gz"
META_PATH = ROOT / "data/meta_sample.jsonl.gz"
SPLIT_PATH = ROOT / "configs/product_group_split_v1.csv"
DATA_OUT = ROOT / "data/processed"
REPORT_OUT = ROOT / "reports/phase2"

CATEGORICAL = [
    "main_category", "store", "brand", "item_form", "skin_type", "hair_type"
]
NUMERIC = ["log_price", "price_missing"]


def clean_category(value):
    if value is None:
        return "UNKNOWN"
    if isinstance(value, (list, dict)):
        return "UNKNOWN"
    try:
        if pd.isna(value):
            return "UNKNOWN"
    except (TypeError, ValueError):
        return "UNKNOWN"
    text = str(value).strip()
    return "UNKNOWN" if text.lower() in {"", "none", "null", "nan"} else text


def parse_details(value):
    if isinstance(value, dict):
        return value
    if not isinstance(value, str) or not value.strip().startswith("{"):
        return {}
    try:
        parsed = json.loads(value)
    except (ValueError, TypeError):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            try:
                parsed = ast.literal_eval(value)
            except (ValueError, SyntaxError, TypeError):
                return {}
    return parsed if isinstance(parsed, dict) else {}


def parse_price(value):
    try:
        value = str(value).strip().replace("$", "").replace(",", "")
        number = float(value)
        return number if np.isfinite(number) and number >= 0 else np.nan
    except (TypeError, ValueError):
        return np.nan


def load_and_join():
    for path in (REVIEWS_PATH, META_PATH, SPLIT_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Missing required file: {path}")

    # dtype=False prevents pandas from silently parsing timestamps as dates.
    reviews = pd.read_json(REVIEWS_PATH, lines=True, compression="gzip", dtype=False)
    metadata = pd.read_json(META_PATH, lines=True, compression="gzip", dtype=False)
    split = pd.read_csv(SPLIT_PATH, dtype={"item_id": "string", "split": "string"})

    for label, frame, needed in [
        ("reviews", reviews, {"item_id", "title", "text", "rating"}),
        ("metadata", metadata, {"item_id", "main_category", "store", "price", "details"}),
        ("split", split, {"item_id", "split"}),
    ]:
        missing = needed - set(frame.columns)
        if missing:
            raise ValueError(f"{label} missing columns: {sorted(missing)}")
        frame["item_id"] = frame["item_id"].astype("string").str.strip()
        if frame["item_id"].isna().any() or frame["item_id"].eq("").any():
            raise ValueError(f"{label} contains a missing item_id")

    if metadata["item_id"].duplicated().any():
        raise ValueError("Duplicate product IDs in metadata")
    if split["item_id"].duplicated().any():
        raise ValueError("Duplicate product IDs in split file")

    split["split"] = split["split"].str.strip().str.lower()
    if split["split"].isna().any() or set(split["split"]) != {"train", "val", "test"}:
        raise ValueError("Expected train, val, test splits")
    if set(reviews["item_id"]) != set(metadata["item_id"]) or set(metadata["item_id"]) != set(split["item_id"]):
        raise ValueError("Product IDs must match across reviews, metadata and split")

    details = metadata["details"].apply(parse_details)
    metadata["brand"] = details.map(lambda d: d.get("Brand"))
    metadata["item_form"] = details.map(lambda d: d.get("Item Form"))
    metadata["skin_type"] = details.map(lambda d: d.get("Skin Type"))
    metadata["hair_type"] = details.map(lambda d: d.get("Hair Type"))
    metadata["price_numeric"] = metadata["price"].map(parse_price)

    # Missingness is meaningful: keep it as a separate explicit feature.
    metadata["price_missing"] = metadata["price_numeric"].isna().astype(np.float32)
    metadata["log_price"] = np.log1p(metadata["price_numeric"])
    for name in CATEGORICAL:
        metadata[name] = metadata[name].map(clean_category)

    joined = reviews.merge(
        metadata[["item_id", *CATEGORICAL, *NUMERIC]],
        on="item_id", how="left", validate="many_to_one"
    )
    joined = joined.merge(
        split, on="item_id", how="left", validate="many_to_one"
    )
    if len(joined) != len(reviews) or joined["split"].isna().any():
        raise ValueError("Join changed row count or left unmatched reviews")

    title = joined["title"].fillna("").astype(str).str.strip()
    body = joined["text"].fillna("").astype(str).str.strip()
    joined["review_text"] = (title + " " + body).str.replace(r"\s+", " ", regex=True).str.strip()
    return joined


def main():
    print("=== PHASE 2: TRAIN-FITTED PREPROCESSING ===")
    df = load_and_join()
    train = df.loc[df["split"] == "train"].copy()
    val = df.loc[df["split"] == "val"].copy()
    test_count = int(df["split"].eq("test").sum())

    if train.empty or val.empty or not test_count:
        raise ValueError("Train/validation/test must all be nonempty")
    if set(train["item_id"]) & set(val["item_id"]):
        raise ValueError("Product overlap between train and validation")

    # TEXT MODALITY: review title and body only. Never use ratings as inputs.
    text_vectorizer = TfidfVectorizer(
        lowercase=True, stop_words="english",
        ngram_range=(1, 2), min_df=3, max_df=0.95,
        max_features=8000, sublinear_tf=True, dtype=np.float32
    )
    x_text_train = text_vectorizer.fit_transform(train["review_text"])
    x_text_val = text_vectorizer.transform(val["review_text"])

    # STRUCTURED PRODUCT METADATA: only product attributes, not review text.
    # Rare categorical values are pooled based on TRAIN frequencies only.
    structured = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(
                handle_unknown="infrequent_if_exist",
                min_frequency=15, sparse_output=True,
                dtype=np.float32
            ), CATEGORICAL),
            ("num", Pipeline([
                ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scale", StandardScaler())
            ]), NUMERIC),
        ],
        sparse_threshold=1.0,
    )
    x_meta_train = sparse.csr_matrix(structured.fit_transform(train))
    x_meta_val = sparse.csr_matrix(structured.transform(val))

    for label, x in [
        ("text train", x_text_train), ("text val", x_text_val),
        ("metadata train", x_meta_train), ("metadata val", x_meta_val),
    ]:
        if x.data.size and not np.isfinite(x.data).all():
            raise ValueError(f"Non-finite values in {label}")

    DATA_OUT.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(DATA_OUT / "phase2_text_train.npz", x_text_train)
    sparse.save_npz(DATA_OUT / "phase2_text_val.npz", x_text_val)
    sparse.save_npz(DATA_OUT / "phase2_metadata_train.npz", x_meta_train)
    sparse.save_npz(DATA_OUT / "phase2_metadata_val.npz", x_meta_val)
    joblib.dump(
        {"text_vectorizer": text_vectorizer, "metadata_transformer": structured,
         "categorical_columns": CATEGORICAL, "numeric_columns": NUMERIC},
        DATA_OUT / "phase2_preprocessing.joblib"
    )

    summary = {
        "train_reviews": len(train), "validation_reviews": len(val),
        "test_reviews_untouched": test_count,
        "train_products": int(train["item_id"].nunique()),
        "validation_products": int(val["item_id"].nunique()),
        "test_products_untouched": int(df.loc[df["split"] == "test", "item_id"].nunique()),
        "text_train_shape": list(x_text_train.shape),
        "text_validation_shape": list(x_text_val.shape),
        "metadata_train_shape": list(x_meta_train.shape),
        "metadata_validation_shape": list(x_meta_val.shape),
        "text_vocabulary_size": len(text_vectorizer.vocabulary_),
        "categorical_columns": CATEGORICAL,
        "numeric_columns": NUMERIC,
        "excluded_from_inputs": ["rating", "average_rating", "rating_number", "helpful_vote", "user_id", "item_id"],
        "fit_only_on": "train",
        "validation_used_for": "transform_only",
        "test_used_for": "split_integrity_counts_only",
        "note": "Products are disjoint; third-party prefiltered dataset; images not downloaded."
    }
    with open(REPORT_OUT / "preprocessing_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    for key in [
        "train_reviews", "validation_reviews", "test_reviews_untouched",
        "train_products", "validation_products", "test_products_untouched",
        "text_train_shape", "text_validation_shape",
        "metadata_train_shape", "metadata_validation_shape",
    ]:
        print(f"{key}: {summary[key]}")
    print("Saved summary:", REPORT_OUT / "preprocessing_summary.json")
    print("Saved fitted transformers and matrices in:", DATA_OUT)
    print("SUCCESS: all learned transformations were fitted on Train only.")


if __name__ == "__main__":
    main()
