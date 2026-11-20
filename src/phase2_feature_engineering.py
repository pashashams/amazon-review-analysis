"""Phase 2 feature engineering for Amazon Beauty (train-fitted, non-destructive).

Run from the repository root:
    python .\\src\\phase2_feature_engineering.py

This script ADDS new features in separate files prefixed phase2_fe_ and does not
replace the original TF-IDF, SVD, clustering, sensitivity, or EDA outputs.

- Review text: clean HTML/zero-width artifacts; train-only TF-IDF.
- Product metadata: train-only TF-IDF of product title/features/description.
- Product structured: original categories + product-only numeric/missingness.
- Review context: review-level length/punctuation/date/verified indicators.

Review metadata and text are separate modalities to enable honest ablations.
Only train is used to fit vocabulary, imputers, scalers and categorical encoders.
Validation is transform-only. Test is read by the shared join helper only to
check split integrity; it is never passed to a learned transform/evaluation.
No rating, helpful_vote, average_rating or rating_number enters any input.
"""

import ast
import html
import json
import re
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

from phase2_preprocessing import (
    ROOT, DATA_OUT, REPORT_OUT, META_PATH,
    CATEGORICAL, load_and_join, parse_details,
)

SEED = 42
WORD = re.compile(r"\b[\w']+\b", flags=re.UNICODE)
BR_HTML = re.compile(r"<\s*/?\s*br\b[^>]*>", flags=re.IGNORECASE)
HTML_TAG = re.compile(r"</?[A-Za-z][^>]{0,200}>")
ZERO_WIDTH = re.compile("[\u200b\u200c\u200d\ufeff]")
SPACE = re.compile(r"\s+")

PRODUCT_NUMERIC = [
    "log_price", "price_missing", "product_title_log_words",
    "product_features_log_count", "product_description_log_words",
    "product_details_log_count", "product_title_missing",
    "product_features_missing", "product_description_missing",
]
REVIEW_NUMERIC = [
    "review_body_log_words", "review_title_log_words", "review_body_log_chars",
    "review_exclamation_log_count", "review_question_log_count",
    "review_has_body", "review_has_title", "review_year",
    "review_age_days_from_train_max",
    "review_month_sin", "review_month_cos",
    "verified_purchase", "verified_purchase_missing",
]


def scalar_text(value):
    if value is None or isinstance(value, (list, dict, tuple)):
        return ""
    try:
        if bool(pd.isna(value)):
            return ""
    except (TypeError, ValueError):
        return ""
    text = str(value).strip()
    return "" if text.lower() in {"nan", "none", "null"} else text


def clean_html_review(value):
    # Same cleanup rules as the earlier controlled sensitivity experiment.
    text = scalar_text(value)
    text = html.unescape(html.unescape(text))
    text = BR_HTML.sub(" ", text)
    text = HTML_TAG.sub(" ", text)
    text = ZERO_WIDTH.sub("", text)
    return SPACE.sub(" ", text).strip()


def parse_list(value):
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if not isinstance(value, str) or not value.strip().startswith("["):
        return []
    try:
        obj = json.loads(value)
    except (TypeError, ValueError):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            try:
                obj = ast.literal_eval(value)
            except (TypeError, ValueError, SyntaxError):
                return []
    return obj if isinstance(obj, list) else []


def to_product_text(value):
    # Convert list fields to natural text; do not stringify Python repr markup.
    if isinstance(value, (list, tuple)):
        return " ".join(scalar_text(part) for part in value if scalar_text(part))
    parsed = parse_list(value)
    if parsed:
        return " ".join(scalar_text(part) for part in parsed if scalar_text(part))
    if isinstance(value, str) and value.strip().startswith("["):
        return ""  # empty/malformed list: no invented text
    return scalar_text(value)


def word_count(text):
    return len(WORD.findall(text))


def boolean_value(value):
    if value is None:
        return np.nan
    if isinstance(value, (bool, np.bool_)):
        return float(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value) if float(value) in (0.0, 1.0) else np.nan
    text = scalar_text(value).lower()
    if text in {"true", "yes", "y", "1"}:
        return 1.0
    if text in {"false", "no", "n", "0"}:
        return 0.0
    return np.nan


def prepare_features():
    # The shared loader checks the all-source join and split manifest.  Discard
    # locked Test rows immediately afterwards, before any engineered feature is
    # constructed or any transformer can see them.
    joined_all = load_and_join()
    if not joined_all["split"].eq("test").any():
        raise ValueError("Locked Test split is missing from the source integrity join")
    joined = joined_all.loc[joined_all["split"].isin(["train", "val"])].reset_index(drop=True)
    del joined_all
    n_before = len(joined)
    if joined["item_id"].isna().any():
        raise ValueError("Review rows with missing item_id")

    # Product text exists in metadata, not in the existing structured-only join.
    meta = pd.read_json(META_PATH, lines=True, compression="gzip", dtype=False)
    if "item_id" not in meta:
        raise ValueError("Metadata missing item_id")
    meta["item_id"] = meta["item_id"].astype("string").str.strip()
    if meta["item_id"].duplicated().any():
        raise ValueError("Duplicate metadata item_id")
    for column in ("title", "features", "description", "details"):
        if column not in meta:
            meta[column] = None

    meta["product_title_clean"] = meta["title"].map(clean_html_review)
    meta["product_features_clean"] = meta["features"].map(to_product_text).map(clean_html_review)
    meta["product_description_clean"] = meta["description"].map(to_product_text).map(clean_html_review)
    meta["product_details_count"] = meta["details"].map(
        lambda d: len(parse_details(d))
    )
    for name, col in (
        ("product_title", "product_title_clean"),
        ("product_features", "product_features_clean"),
        ("product_description", "product_description_clean"),
    ):
        meta[f"{name}_missing"] = meta[col].eq("").astype(np.float32)

    meta["product_title_log_words"] = np.log1p(meta["product_title_clean"].map(word_count))
    meta["product_features_log_count"] = np.log1p(
        meta["features"].map(lambda v: len(parse_list(v)) or int(bool(to_product_text(v))))
    )
    meta["product_description_log_words"] = np.log1p(
        meta["product_description_clean"].map(word_count)
    )
    meta["product_details_log_count"] = np.log1p(meta["product_details_count"])
    meta["product_text"] = (
        meta["product_title_clean"] + " " +
        meta["product_features_clean"] + " " +
        meta["product_description_clean"]
    ).str.replace(SPACE, " ", regex=True).str.strip()

    added_cols = [
        "item_id", "product_text", "product_title_clean",
        "product_title_log_words", "product_features_log_count",
        "product_description_log_words", "product_details_log_count",
        "product_title_missing", "product_features_missing",
        "product_description_missing",
    ]
    df = joined.merge(meta[added_cols], on="item_id", how="left", validate="many_to_one", sort=False)
    if len(df) != n_before or not df["item_id"].reset_index(drop=True).equals(
        joined["item_id"].reset_index(drop=True)
    ):
        raise ValueError("Metadata join changed the number/order of review rows")
    if df["product_text"].isna().any():
        raise ValueError("Unmatched product metadata text")

    review_title = df["title"].map(clean_html_review)
    review_body = df["text"].map(clean_html_review)
    df["clean_review_text"] = (
        review_title + " " + review_body
    ).str.replace(SPACE, " ", regex=True).str.strip()

    df["review_body_log_words"] = np.log1p(review_body.map(word_count))
    df["review_title_log_words"] = np.log1p(review_title.map(word_count))
    df["review_body_log_chars"] = np.log1p(review_body.str.len())
    df["review_exclamation_log_count"] = np.log1p(review_body.str.count("!"))
    df["review_question_log_count"] = np.log1p(review_body.str.count(r"\?"))
    df["review_has_body"] = review_body.ne("").astype(np.float32)
    df["review_has_title"] = review_title.ne("").astype(np.float32)

    if "timestamp" not in df:
        raise ValueError("Reviews missing timestamp")
    raw_timestamp = df["timestamp"]
    # pandas.read_json() may silently convert timestamp to datetime64[ns]
    # before this script sees it. Never interpret datetime nanoseconds as UNIX seconds.
    if pd.api.types.is_datetime64_any_dtype(raw_timestamp):
        dates = pd.to_datetime(raw_timestamp, utc=True, errors="coerce")
        detected_timestamp_representation = "pandas_datetime"
    else:
        stamp = pd.to_numeric(raw_timestamp, errors="coerce")
        median_stamp = stamp.dropna().median()
        if pd.isna(median_stamp):
            raise ValueError("All review timestamps are missing")
        if median_stamp > 1e14:
            raise ValueError("Timestamp units appear to be ns/us; inspect source manually")
        unit = "ms" if median_stamp >= 1e11 else "s"
        dates = pd.to_datetime(stamp, unit=unit, utc=True, errors="coerce")
        detected_timestamp_representation = unit
    if dates.isna().sum():
        raise ValueError(f"Invalid review timestamps: {int(dates.isna().sum())}")
    df.attrs["timestamp_representation"] = detected_timestamp_representation
    df["review_year"] = dates.dt.year.astype(np.float32)
    # The assignment asks for review age. Its reference date must not be
    # learned from Validation or Test, so use the latest Train timestamp only.
    # Validation dates after that reference legitimately receive a negative age;
    # clipping them would silently distort chronology.
    train_date_mask = df["split"].eq("train")
    age_reference = dates.loc[train_date_mask].max()
    if pd.isna(age_reference):
        raise ValueError("Cannot derive review-age reference from Train timestamps")
    df.attrs["review_age_reference_utc"] = age_reference.isoformat()
    df["review_age_days_from_train_max"] = (
        (age_reference - dates).dt.total_seconds() / 86_400.0
    ).astype(np.float32)
    month = dates.dt.month.to_numpy(dtype=np.float32)
    df["review_month_sin"] = np.sin(2 * np.pi * month / 12)
    df["review_month_cos"] = np.cos(2 * np.pi * month / 12)

    if "verified_purchase" in df:
        verified = df["verified_purchase"].map(boolean_value)
    else:
        verified = pd.Series(np.nan, index=df.index)
    df["verified_purchase_missing"] = verified.isna().astype(np.float32)
    df["verified_purchase"] = verified.fillna(0).astype(np.float32)

    for column in PRODUCT_NUMERIC + REVIEW_NUMERIC:
        if column not in df:
            raise ValueError(f"Missing engineered feature: {column}")
        df[column] = pd.to_numeric(df[column], errors="coerce")

    return df


def make_numeric_pipeline():
    return Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
    ])


def make_vectorizer(max_features, min_df):
    return TfidfVectorizer(
        lowercase=True, stop_words="english", ngram_range=(1, 2),
        min_df=min_df, max_df=0.95, max_features=max_features,
        sublinear_tf=True, dtype=np.float32,
    )


def assert_finite_sparse(label, x):
    if not sparse.issparse(x):
        raise ValueError(f"Expected sparse matrix: {label}")
    if x.data.size and not np.isfinite(x.data).all():
        raise ValueError(f"Nonfinite features: {label}")


def check_old_cache_row_order(train):
    # A non-destructive alignment test against the already generated baseline.
    old_path = DATA_OUT / "phase2_text_train.npz"
    old_transformers_path = DATA_OUT / "phase2_preprocessing.joblib"
    if not (old_path.is_file() and old_transformers_path.is_file()):
        print("NOTE: baseline cache not present; row-order cross-check skipped")
        return
    old = sparse.load_npz(old_path).tocsr()
    fitted = joblib.load(old_transformers_path)
    if old.shape[0] != len(train):
        raise ValueError("Current training size does not match original TF-IDF cache")
    ids = np.linspace(0, len(train) - 1, num=min(33, len(train)), dtype=int)
    current = fitted["text_vectorizer"].transform(train["review_text"].iloc[ids])
    delta = (old[ids] - current).tocsr()
    if delta.nnz and float(np.max(np.abs(delta.data))) > 2e-5:
        raise ValueError("Row alignment to baseline cache failed; stop before writing")
    print("PASS: new Train rows align with original TF-IDF cache")


def main():
    print("=== PHASE 2: NON-DESTRUCTIVE FEATURE ENGINEERING ===")
    print("Old preprocessing, clustering, plots: PRESERVED")
    print("Fit: Train | Validation: transform only | Test: not used for learned steps")
    df = prepare_features()
    train = df.loc[df["split"].eq("train")].reset_index(drop=True)
    val = df.loc[df["split"].eq("val")].reset_index(drop=True)
    if train.empty or val.empty:
        raise ValueError("Train/validation must be nonempty")
    if set(train["item_id"]) & set(val["item_id"]):
        raise ValueError("Product overlap between Train and Validation")

    check_old_cache_row_order(train)

    print("Fitting cleaned Review TF-IDF on Train...")
    review_tfidf = make_vectorizer(max_features=8000, min_df=3)
    x_review_train = review_tfidf.fit_transform(train["clean_review_text"])
    x_review_val = review_tfidf.transform(val["clean_review_text"])

    print("Fitting product text TF-IDF on Train...")
    product_tfidf = make_vectorizer(max_features=3000, min_df=2)
    # Some tiny/offline test fixtures lack these fields entirely; don't fail
    # with an empty vocabulary. In the audited real subset product titles exist.
    try:
        x_product_text_train = product_tfidf.fit_transform(train["product_text"])
        x_product_text_val = product_tfidf.transform(val["product_text"])
    except ValueError as exc:
        if "empty vocabulary" not in str(exc) and "After pruning" not in str(exc):
            raise
        warnings.warn("Product metadata text has no usable vocabulary; using empty block")
        product_tfidf = None
        x_product_text_train = sparse.csr_matrix((len(train), 0), dtype=np.float32)
        x_product_text_val = sparse.csr_matrix((len(val), 0), dtype=np.float32)

    print("Fitting structured product transformer on Train...")
    product_structured = ColumnTransformer(
        transformers=[
            ("category", OneHotEncoder(
                handle_unknown="infrequent_if_exist",
                min_frequency=15,
                sparse_output=True,
                dtype=np.float32,
            ), CATEGORICAL),
            ("numeric", make_numeric_pipeline(), PRODUCT_NUMERIC),
        ], sparse_threshold=1.0,
    )
    x_product_structured_train = sparse.csr_matrix(product_structured.fit_transform(train))
    x_product_structured_val = sparse.csr_matrix(product_structured.transform(val))

    print("Fitting review-context transformer on Train...")
    review_context = ColumnTransformer(
        transformers=[("numeric", make_numeric_pipeline(), REVIEW_NUMERIC)],
        sparse_threshold=1.0,
    )
    x_review_context_train = sparse.csr_matrix(review_context.fit_transform(train))
    x_review_context_val = sparse.csr_matrix(review_context.transform(val))

    outputs = {
        "review_text_train": x_review_train,
        "review_text_val": x_review_val,
        "product_text_train": x_product_text_train,
        "product_text_val": x_product_text_val,
        "product_structured_train": x_product_structured_train,
        "product_structured_val": x_product_structured_val,
        "review_context_train": x_review_context_train,
        "review_context_val": x_review_context_val,
    }
    for label, matrix in outputs.items():
        assert_finite_sparse(label, matrix)
        print(f"{label}_shape: {list(matrix.shape)}")

    if not all(outputs[f"{name}_train"].shape[0] == len(train)
               and outputs[f"{name}_val"].shape[0] == len(val)
               for name in ("review_text", "product_text", "product_structured", "review_context")):
        raise ValueError("Row count mismatch")

    # All transformations and validations succeeded: now write fresh outputs.
    DATA_OUT.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.mkdir(parents=True, exist_ok=True)
    for key, matrix in outputs.items():
        sparse.save_npz(DATA_OUT / f"phase2_fe_{key}.npz", matrix)

    joblib.dump({
        "review_tfidf": review_tfidf,
        "product_text_tfidf": product_tfidf,
        "product_structured_transformer": product_structured,
        "review_context_transformer": review_context,
        "categorical_columns": CATEGORICAL,
        "product_numeric_columns": PRODUCT_NUMERIC,
        "review_numeric_columns": REVIEW_NUMERIC,
        "html_cleanup": "html.unescape twice; remove HTML tags + zero-width; normalize spaces",
        "timestamp_unit": "source seconds; loader may already convert to datetime64",
        "review_age_reference_utc": df.attrs["review_age_reference_utc"],
        "review_age_reference_fit_on": "train_only",
        "random_state": SEED,
    }, DATA_OUT / "phase2_fe_transformers.joblib")

    # A compact rationale table for the formal course report.
    reasons = {
        "log_price": "Log transform to reduce skew; price is missing for many products",
        "price_missing": "Preserve the fact that the seller did not publish a parseable price",
        "product_title_log_words": "Approximate specificity/length of product title",
        "product_features_log_count": "Number of advertised feature bullets",
        "product_description_log_words": "Amount of available product description text",
        "product_details_log_count": "Completeness of product detail dictionary",
        "product_title_missing": "Availability of product title",
        "product_features_missing": "Availability of product features",
        "product_description_missing": "Availability of product description",
        "review_body_log_words": "Length of customer feedback after HTML cleanup",
        "review_title_log_words": "Length of review headline after cleanup",
        "review_body_log_chars": "Character length may contain additional detail beyond word count",
        "review_exclamation_log_count": "Punctuation intensity; not a sentiment label",
        "review_question_log_count": "Presence/frequency of questions in review",
        "review_has_body": "Distinguish missing/empty review body from short text",
        "review_has_title": "Distinguish missing/empty review headline",
        "review_year": "Calendar year recorded at review publication time",
        "review_age_days_from_train_max": (
            "Days between publication and the latest Train review; the reference "
            "is derived from Train only so Validation/Test cannot influence it"
        ),
        "review_month_sin": "Cyclical month encoding: January adjacent to December",
        "review_month_cos": "Second dimension of cyclic calendar-month encoding",
        "verified_purchase": "Verified-purchase status observed for the review",
        "verified_purchase_missing": "Indicates unavailable/unrecognized verification status",
    }
    inventory = []
    inventory.extend([
        {
            "feature": "clean_review_text_tfidf_1_2gram",
            "modality": "review_text",
            "derived_from": "HTML-cleaned review title and body",
            "rationale": (
                "Classical sparse representation of review wording; Train-fitted "
                "unigrams/bigrams preserve local phrases without target labels"
            ),
            "fitted_parameters_train_only": "yes; vocabulary and IDF",
        },
        {
            "feature": "product_text_tfidf_1_2gram",
            "modality": "product_text",
            "derived_from": "product title, feature bullets, and description",
            "rationale": (
                "Separates product semantics from customer language and supports "
                "product-side and multimodal pattern comparisons"
            ),
            "fitted_parameters_train_only": "yes; vocabulary and IDF",
        },
    ])
    categorical_reasons = {
        "main_category": "Broad product family for domain-level grouping",
        "store": "Seller/store identity; missing values remain an explicit UNKNOWN category",
        "brand": "Brand identity; missingness may be informative and is audited post-hoc",
        "item_form": "Physical/form-factor attribute extracted from product details",
        "skin_type": "Intended skin-type attribute extracted from product details",
        "hair_type": "Intended hair-type attribute extracted from product details",
    }
    for column in CATEGORICAL:
        inventory.append({
            "feature": column,
            "modality": "product_structured",
            "derived_from": "product metadata/details",
            "rationale": categorical_reasons[column],
            "fitted_parameters_train_only": (
                "yes; infrequent-category pooling and one-hot categories"
            ),
        })
    for modality, columns in (
        ("product_structured", PRODUCT_NUMERIC),
        ("review_context", REVIEW_NUMERIC),
    ):
        for column in columns:
            inventory.append({
                "feature": column,
                "modality": modality,
                "derived_from": "product metadata" if modality == "product_structured" else "review at publication",
                "rationale": reasons[column],
                "fitted_parameters_train_only": "yes; imputation/scaling",
            })
    pd.DataFrame(inventory).to_csv(
        REPORT_OUT / "feature_engineering_inventory.csv", index=False
    )

    old_markup = train["review_text"].fillna("").astype(str).str.contains(BR_HTML)
    clean_markup = train["clean_review_text"].str.contains(BR_HTML)
    summary = {
        "protocol": "Train-only fit; Validation transform only; Test excluded from all fit/selection/evaluation",
        "source_loader": "phase2_preprocessing.load_and_join; Test rows are read only for join/split integrity checks",
        "train_rows": int(len(train)),
        "val_rows": int(len(val)),
        "train_products": int(train["item_id"].nunique()),
        "val_products": int(val["item_id"].nunique()),
        "train_markup_before_pct": round(float(old_markup.mean()) * 100, 2),
        "train_markup_after_pct": round(float(clean_markup.mean()) * 100, 2),
        "review_text_changed_train_pct": round(
            float(train["review_text"].ne(train["clean_review_text"]).mean()) * 100, 2
        ),
        "product_missing_price_train_pct_reviews": round(
            float(train["price_missing"].eq(1).mean()) * 100, 2
        ),
        "review_age_reference_utc": df.attrs["review_age_reference_utc"],
        "review_age_reference_fit_on": "train_only",
        "review_age_train_range_days": [
            round(float(train["review_age_days_from_train_max"].min()), 3),
            round(float(train["review_age_days_from_train_max"].max()), 3),
        ],
        "review_age_validation_negative_rows": int(
            val["review_age_days_from_train_max"].lt(0).sum()
        ),
        "train_feature_matrices": {
            key: list(matrix.shape) for key, matrix in outputs.items()
        },
        "review_text_vocabulary_size": len(review_tfidf.vocabulary_),
        "product_text_vocabulary_size": len(product_tfidf.vocabulary_) if product_tfidf else 0,
        "product_numeric_columns": PRODUCT_NUMERIC,
        "review_numeric_columns": REVIEW_NUMERIC,
        "product_categorical_columns": CATEGORICAL,
        "excluded_from_input": [
            "rating", "target_high_rating", "average_rating", "rating_number",
            "helpful_vote", "item_id", "user_id"
        ],
        "next_steps": [
            "Review engineered feature distributions and verify saved transformers",
            "Use product text and numeric features in future modality ablations",
            "Re-fit reduced representations in separate experiment before comparing clustering",
        ],
        "warning": "Missingness can dominate clustering; preserve separate price-ablation results. Review context is not product metadata and must be accounted for in phase-3 ablation comparisons.",
    }
    with (REPORT_OUT / "feature_engineering_summary.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, allow_nan=False)

    print("\nSaved:")
    print(" - data/processed/phase2_fe_*.npz (eight matrices)")
    print(" - data/processed/phase2_fe_transformers.joblib")
    print(" - reports/phase2/feature_engineering_inventory.csv")
    print(" - reports/phase2/feature_engineering_summary.json")
    print("\nSUCCESS: features engineered; original experiments preserved.")


if __name__ == "__main__":
    main()
