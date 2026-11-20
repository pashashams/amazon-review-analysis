
import ast
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

META_PATH = ROOT / "data/meta_sample.jsonl.gz"
REVIEWS_PATH = ROOT / "data/processed/reviews_deduplicated.jsonl.gz"
SPLIT_PATH = ROOT / "configs/product_group_split_v1.csv"

OUT_DIR = ROOT / "reports/phase2"

EXPECTED_SPLITS = {"train", "val", "test"}


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def is_missing(value):
    if value is None:
        return True

    if isinstance(value, str):
        return value.strip().lower() in {
            "", "none", "null", "nan"
        }

    if isinstance(value, (dict, list, tuple, set)):
        return len(value) == 0

    try:
        result = pd.isna(value)
        return isinstance(result, (bool, np.bool_)) and bool(result)
    except (TypeError, ValueError):
        return False


def parse_container(value, expected_type):
    """
    Parse JSON or Python list/dict values.
    Ordinary text is never mistakenly treated as JSON.
    """

    if isinstance(value, expected_type):
        return value

    if not isinstance(value, str) or is_missing(value):
        return None

    text = value.strip()

    if not text.startswith(("[", "{")):
        return None

    try:
        obj = json.loads(text)

    except (ValueError, TypeError):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)

            try:
                obj = ast.literal_eval(text)
            except (ValueError, SyntaxError, TypeError):
                return None

    return obj if isinstance(obj, expected_type) else None


def has_text(value):
    return not is_missing(value)


def has_structured_content(value, expected_type):
    parsed = parse_container(value, expected_type)

    return parsed is not None and len(parsed) > 0


def parse_price(value):
    if is_missing(value):
        return np.nan

    try:
        number = float(
            str(value)
            .strip()
            .replace("$", "")
            .replace(",", "")
        )

        return number if np.isfinite(number) and number >= 0 else np.nan

    except (TypeError, ValueError):
        return np.nan


def normalize_ids(frame):
    frame = frame.copy()

    frame["item_id"] = (
        frame["item_id"]
        .astype("string")
        .str.strip()
    )

    frame.loc[
        frame["item_id"].eq(""), "item_id"
    ] = pd.NA

    return frame


# ============================================================
# 3. MAIN AUDIT
# ============================================================

def main():

    print("Loading datasets...")

    for path in (META_PATH, REVIEWS_PATH, SPLIT_PATH):
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing input: {path}"
            )

    meta_raw = pd.read_json(
        META_PATH,
        lines=True,
        compression="gzip"
    )

    reviews = pd.read_json(
        REVIEWS_PATH,
        lines=True,
        compression="gzip"
    )

    split = pd.read_csv(
        SPLIT_PATH,
        dtype={
            "item_id": "string",
            "split": "string"
        }
    )

    # --------------------------------------------------------
    # Validate required columns
    # --------------------------------------------------------

    required_meta = {
        "item_id",
        "title",
        "store",
        "main_category",
        "price",
        "features",
        "description",
        "details",
        "categories",
        "images",
        "average_rating",
        "rating_number"
    }

    required_reviews = {
        "item_id", "user_id", "rating", "timestamp"
    }

    required_split = {
        "item_id", "split"
    }

    for label, frame, required in (
        ("Metadata", meta_raw, required_meta),
        ("Reviews", reviews, required_reviews),
        ("Split", split, required_split)
    ):

        missing_cols = required - set(frame.columns)

        if missing_cols:
            raise ValueError(
                f"{label} missing columns: {sorted(missing_cols)}"
            )

    # --------------------------------------------------------
    # Normalize identifiers
    # --------------------------------------------------------

    meta_raw = normalize_ids(meta_raw)
    reviews = normalize_ids(reviews)
    split = normalize_ids(split)

    split["split"] = (
        split["split"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    metadata_missing_ids = int(
        meta_raw["item_id"].isna().sum()
    )

    metadata_duplicate_ids = int(
        meta_raw["item_id"].dropna().duplicated().sum()
    )

    reviews_missing_ids = int(
        reviews["item_id"].isna().sum()
    )

    split_missing_ids = int(
        split["item_id"].isna().sum()
    )

    split_duplicate_ids = int(
        split["item_id"].dropna().duplicated().sum()
    )

    if (
        reviews_missing_ids
        or split_missing_ids
        or split["split"].isna().any()
    ):
        raise ValueError(
            "Review/split has missing item_id or split label."
        )

    if split_duplicate_ids:
        raise ValueError(
            f"Duplicate product IDs in split: {split_duplicate_ids}"
        )

    # --------------------------------------------------------
    # Deduplicate metadata
    # --------------------------------------------------------

    meta = (
        meta_raw
        .dropna(subset=["item_id"])
        .drop_duplicates(subset=["item_id"], keep="first")
        .copy()
    )

    source_total_products = len(meta)

    if source_total_products == 0:
        raise ValueError("Metadata is empty.")

    unexpected_labels_before_analysis = sorted(
        set(split["split"].dropna()) - EXPECTED_SPLITS
    )

    if unexpected_labels_before_analysis:
        raise ValueError(
            "Unexpected split labels: "
            f"{unexpected_labels_before_analysis}"
        )

    train_product_ids = set(
        split.loc[
            split["split"].eq("train"),
            "item_id"
        ]
    )

    analysis_meta = (
        meta.loc[meta["item_id"].isin(train_product_ids)]
        .copy()
    )

    if (
        not train_product_ids
        or set(analysis_meta["item_id"]) != train_product_ids
    ):
        raise ValueError(
            "Train product IDs are empty or not fully covered by metadata."
        )

    total_products = len(analysis_meta)

    print(
        f"Reviews: {len(reviews):,}; "
        f"source products: {source_total_products:,}; "
        f"Train products analyzed: {total_products:,}"
    )

    print(
        f"Missing metadata IDs: {metadata_missing_ids}; "
        f"duplicate IDs: {metadata_duplicate_ids}"
    )

    # ========================================================
    # 4. PRODUCT-LEVEL FEATURE COVERAGE
    # ========================================================

    analysis_meta["price_numeric"] = (
        analysis_meta["price"].apply(parse_price)
    )

    analysis_meta["average_rating_numeric"] = pd.to_numeric(
        analysis_meta["average_rating"],
        errors="coerce"
    )

    analysis_meta["rating_number_numeric"] = pd.to_numeric(
        analysis_meta["rating_number"],
        errors="coerce"
    )

    fields = {

        "product_title":
            analysis_meta["title"].apply(has_text),

        "store":
            analysis_meta["store"].apply(has_text),

        "main_category":
            analysis_meta["main_category"].apply(has_text),

        "price":
            analysis_meta["price_numeric"].notna(),

        "features":
            analysis_meta["features"].apply(
                lambda x: has_structured_content(x, list)
            ),

        "description":
            analysis_meta["description"].apply(
                lambda x: has_structured_content(x, list)
            ),

        "details":
            analysis_meta["details"].apply(
                lambda x: has_structured_content(x, dict)
            ),

        "categories":
            analysis_meta["categories"].apply(
                lambda x: has_structured_content(x, list)
            ),

        "image_url_reference":
            analysis_meta["images"].apply(
                lambda x: not is_missing(x)
                and bool(
                    re.search(
                        r"https?://",
                        str(x),
                        re.IGNORECASE
                    )
                )
            ),

        "average_rating":
            analysis_meta["average_rating_numeric"].notna(),

        "rating_number":
            analysis_meta["rating_number_numeric"].notna()

    }

    coverage_rows = []

    for name, mask in fields.items():

        available = int(mask.sum())

        coverage_rows.append({

            "analysis_scope": "train_products_only",

            "feature": name,

            "available_products": available,

            "missing_products": total_products - available,

            "total_products": total_products,

            "coverage_pct": round(
                100 * available / total_products, 2
            )

        })

    coverage_df = pd.DataFrame(coverage_rows)

    # ========================================================
    # 5. PRODUCT DETAILS ANALYSIS
    # ========================================================

    detail_rows = []

    details_parseable = 0
    details_nonempty = 0
    details_unparseable = 0

    for item_id, raw in analysis_meta[
        ["item_id", "details"]
    ].itertuples(index=False, name=None):

        obj = parse_container(raw, dict)

        if obj is None:

            if not is_missing(raw):
                details_unparseable += 1

            continue

        details_parseable += 1

        if obj:
            details_nonempty += 1

        for key, value in obj.items():

            key = str(key).strip()

            if key and not is_missing(value):

                detail_rows.append({

                    "item_id": item_id,

                    "detail_key": key,

                    "detail_value": str(value).strip()

                })

    if detail_rows:

        detail_df = pd.DataFrame(detail_rows)

        key_stats = (
            detail_df
            .groupby("detail_key")
            .agg(
                product_count=("item_id", "nunique"),
                unique_values=("detail_value", "nunique")
            )
            .reset_index()
        )

        key_stats["coverage_pct"] = (
            100
            * key_stats["product_count"]
            / total_products
        ).round(2)

        examples = (
            detail_df
            .groupby("detail_key")["detail_value"]
            .apply(
                lambda s: " | ".join(
                    str(v)[:70]
                    for v in s.value_counts().head(3).index
                )
            )
            .rename("sample_values")
            .reset_index()
        )

        key_stats = (
            key_stats
            .merge(
                examples,
                on="detail_key",
                how="left"
            )
            .sort_values(
                ["product_count", "unique_values"],
                ascending=[False, False]
            )
        )

    else:

        key_stats = pd.DataFrame(
            columns=[
                "detail_key",
                "product_count",
                "unique_values",
                "coverage_pct",
                "sample_values"
            ]
        )

    key_stats.insert(
        0,
        "analysis_scope",
        "train_products_only"
    )

    # ========================================================
    # 6. PRODUCT-DISJOINT SPLIT VALIDATION
    # ========================================================

    meta_ids = set(meta["item_id"])
    review_ids = set(reviews["item_id"])
    split_ids = set(split["item_id"])

    unexpected_labels = sorted(
        set(split["split"]) - EXPECTED_SPLITS
    )

    partitions = {

        label: set(
            split.loc[
                split["split"].eq(label),
                "item_id"
            ]
        )

        for label in ("train", "val", "test")

    }

    overlaps = {

        "train_val": len(
            partitions["train"] & partitions["val"]
        ),

        "train_test": len(
            partitions["train"] & partitions["test"]
        ),

        "val_test": len(
            partitions["val"] & partitions["test"]
        )

    }

    split_map = split.set_index("item_id")["split"]

    review_split_labels = (
        reviews["item_id"].map(split_map)
    )

    split_summary = {}

    for label in ("train", "val", "test"):

        split_summary[label] = {

            "products": len(partitions[label]),

            "reviews": int(
                review_split_labels.eq(label).sum()
            )

        }

    split_integrity = {

        "metadata_products": len(meta_ids),

        "split_unique_products": len(split_ids),

        "review_unique_products": len(review_ids),

        "duplicate_split_ids": split_duplicate_ids,

        "conflicting_split_ids": 0,

        "metadata_products_missing_from_split": len(
            meta_ids - split_ids
        ),

        "unknown_products_in_split": len(
            split_ids - meta_ids
        ),

        "review_products_missing_metadata": len(
            review_ids - meta_ids
        ),

        "review_products_missing_split": len(
            review_ids - split_ids
        ),

        "reviews_missing_split": int(
            review_split_labels.isna().sum()
        ),

        "unexpected_split_labels": unexpected_labels,

        "product_overlaps": overlaps,

        "product_disjoint": all(
            value == 0 for value in overlaps.values()
        ),

        "split_summary": split_summary

    }

    # Fail before saving if the split is inconsistent.

    integrity_keys = (
        "metadata_products_missing_from_split",
        "unknown_products_in_split",
        "review_products_missing_metadata",
        "review_products_missing_split",
        "reviews_missing_split"
    )

    integrity_errors = [
        key
        for key in integrity_keys
        if split_integrity[key] != 0
    ]

    if (
        integrity_errors
        or unexpected_labels
        or not split_integrity["product_disjoint"]
    ):

        raise ValueError(
            "Split integrity failed:\n"
            + json.dumps(
                split_integrity,
                indent=2,
                ensure_ascii=False
            )
        )

    # ========================================================
    # 7. SUMMARY
    # ========================================================

    category_distribution = {

        str(k): int(v)

        for k, v in (
            analysis_meta["main_category"]
            .value_counts(dropna=False)
            .items()
        )

    }

    summary = {

        "analysis_scope": "train_products_only",

        "test_used_for_source_split_integrity_only": True,

        "test_used_for_metadata_attribute_analysis": False,

        "metadata": {

            "raw_records": len(meta_raw),

            "unique_products": len(meta),

            "attribute_analysis_products": total_products,

            "attribute_analysis_scope": "train_products_only",

            "duplicate_ids": metadata_duplicate_ids,

            "missing_ids": metadata_missing_ids,

            "details_parseable_products": details_parseable,

            "details_nonempty_products": details_nonempty,

            "details_unparseable_products": details_unparseable,

            "details_key_count": len(key_stats),

            "main_category_distribution": category_distribution

        },

        "reviews": {

            "scope": "source_integrity_counts_only",

            "review_count": len(reviews),

            "unique_products": len(review_ids),

            "missing_item_ids": reviews_missing_ids

        },

        "split_integrity": split_integrity

    }

    # ========================================================
    # 8. SAVE OUTPUTS
    # ========================================================

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    coverage_df.to_csv(
        OUT_DIR / "metadata_product_coverage.csv",
        index=False
    )

    key_stats.to_csv(
        OUT_DIR / "details_key_frequency.csv",
        index=False
    )

    with open(
        OUT_DIR / "metadata_schema_summary.json",
        "w",
        encoding="utf-8"
    ) as handle:

        json.dump(
            summary,
            handle,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        )

    # ========================================================
    # 9. PRINT RESULTS
    # ========================================================

    print("\n=== PHASE 2: METADATA SCHEMA AUDIT ===")

    print("\nPRODUCT-LEVEL FEATURE COVERAGE:")
    print(coverage_df.to_string(index=False))

    print("\nDETAILS PARSING:")
    print(
        f"Parseable: {details_parseable}; "
        f"nonempty: {details_nonempty}; "
        f"unparseable: {details_unparseable}"
    )

    print("\nTOP 25 PRODUCT DETAIL KEYS:")
    print(key_stats.head(25).to_string(index=False))

    print("\nCATEGORY DISTRIBUTION:")
    print(
        json.dumps(
            category_distribution,
            indent=2,
            ensure_ascii=False
        )
    )

    print("\nSPLIT INTEGRITY:")
    print(
        json.dumps(
            split_integrity,
            indent=2,
            ensure_ascii=False
        )
    )

    print("\nSaved reports:")

    for name in (
        "metadata_product_coverage.csv",
        "details_key_frequency.csv",
        "metadata_schema_summary.json"
    ):
        print(" -", OUT_DIR / name)

    print("\nAUDIT COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
