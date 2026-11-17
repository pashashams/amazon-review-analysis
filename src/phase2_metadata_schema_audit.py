
import json
import ast
import warnings
import re
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 0. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

META_PATH = ROOT / "data/meta_sample.jsonl.gz"
REVIEWS_PATH = ROOT / "data/processed/reviews_deduplicated.jsonl.gz"
SPLIT_PATH = ROOT / "configs/product_group_split_v1.csv"

OUT_DIR = ROOT / "reports/phase2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_SPLITS = {"train", "val", "test"}


# ============================================================
# 1. LOAD DATA
# ============================================================

print("Loading datasets...")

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

split_raw = pd.read_csv(SPLIT_PATH)

required_meta = {
    "item_id", "title", "store", "main_category",
    "price", "features", "description", "details",
    "categories", "images", "average_rating", "rating_number"
}

required_reviews = {"item_id", "user_id", "rating", "timestamp"}
required_split = {"item_id", "split"}

missing_meta = required_meta - set(meta_raw.columns)
missing_reviews = required_reviews - set(reviews.columns)
missing_split = required_split - set(split_raw.columns)

if missing_meta or missing_reviews or missing_split:
    raise ValueError(
        f"Missing columns:\n"
        f"Metadata: {sorted(missing_meta)}\n"
        f"Reviews: {sorted(missing_reviews)}\n"
        f"Split: {sorted(missing_split)}"
    )


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def is_missing(value):
    """Check whether a scalar value is missing."""

    if value is None:
        return True

    if isinstance(value, str):
        return value.strip().lower() in (
            "", "none", "null", "nan"
        )

    try:
        result = pd.isna(value)
        if isinstance(result, (bool, np.bool_)):
            return bool(result)
    except (TypeError, ValueError):
        pass

    return False


def parse_container(value, expected_type):
    """
    Parse serialized JSON/Python containers.

    Ordinary strings are never interpreted as missing values.
    Only actual structured containers are returned.
    """

    if isinstance(value, expected_type):
        return value

    if not isinstance(value, str):
        return None

    s = value.strip()

    if is_missing(s):
        return None

    if not s.startswith(("{", "[")):
        return None

    parsed = None

    try:
        parsed = json.loads(s)
    except (ValueError, TypeError):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)

            try:
                parsed = ast.literal_eval(s)
            except (ValueError, SyntaxError, TypeError):
                return None

    if isinstance(parsed, expected_type):
        return parsed

    return None


def has_text(value):
    """Check whether an ordinary text field contains content."""

    return not is_missing(value)


def has_structured_content(value, expected_type):
    """Check whether a serialized structured field is nonempty."""

    parsed = parse_container(value, expected_type)

    if parsed is None:
        return False

    return len(parsed) > 0


def has_detail_value(value):
    """Check whether a product detail value is meaningful."""

    if is_missing(value):
        return False

    if isinstance(value, (dict, list, tuple, set)):
        return len(value) > 0

    return True


def parse_price(value):
    """Convert a price string into a finite numeric value."""

    if is_missing(value):
        return np.nan

    s = str(value).strip()
    s = s.replace("$", "").replace(",", "")

    try:
        number = float(s)

        if np.isfinite(number) and number >= 0:
            return number

    except (ValueError, TypeError):
        pass

    return np.nan


def coverage_record(name, mask, total):
    count = int(mask.sum())

    return {
        "feature": name,
        "available_products": count,
        "missing_products": total - count,
        "total_products": total,
        "coverage_pct": round(100 * count / total, 2)
        if total else 0.0
    }


# ============================================================
# 3. METADATA ID QUALITY
# ============================================================

print("Checking metadata product IDs...")

metadata_missing_ids = int(meta_raw["item_id"].isna().sum())

metadata_duplicate_ids = int(
    meta_raw["item_id"].duplicated().sum()
)

meta = (
    meta_raw
    .dropna(subset=["item_id"])
    .drop_duplicates("item_id", keep="first")
    .copy()
)

meta = meta.reset_index(drop=True)

reviews_missing_ids = int(reviews["item_id"].isna().sum())

print(f"Raw metadata records: {len(meta_raw)}")
print(f"Unique metadata products: {len(meta)}")
print(f"Duplicate metadata IDs: {metadata_duplicate_ids}")
print(f"Metadata records with missing IDs: {metadata_missing_ids}")


# ============================================================
# 4. PRODUCT-LEVEL FEATURE COVERAGE
# ============================================================

print("\nCalculating product-level feature coverage...")

total_products = len(meta)

meta["price_numeric"] = meta["price"].apply(parse_price)

meta["average_rating_numeric"] = pd.to_numeric(
    meta["average_rating"],
    errors="coerce"
)

meta["rating_number_numeric"] = pd.to_numeric(
    meta["rating_number"],
    errors="coerce"
)

image_mask = meta["images"].apply(
    lambda x: bool(
        re.search(r"https?://", str(x), flags=re.IGNORECASE)
    ) if not is_missing(x) else False
)

fields = {
    "product_title": meta["title"].apply(has_text),

    "store": meta["store"].apply(has_text),

    "main_category": meta["main_category"].apply(has_text),

    "price": meta["price_numeric"].notna(),

    "features": meta["features"].apply(
        lambda x: has_structured_content(x, list)
    ),

    "description": meta["description"].apply(
        lambda x: has_structured_content(x, list)
    ),

    "details": meta["details"].apply(
        lambda x: has_structured_content(x, dict)
    ),

    "categories": meta["categories"].apply(
        lambda x: has_structured_content(x, list)
    ),

    "image_url_reference": image_mask,

    "average_rating": meta["average_rating_numeric"].notna(),

    "rating_number": meta["rating_number_numeric"].notna()
}

coverage = [
    coverage_record(name, mask, total_products)
    for name, mask in fields.items()
]

coverage_df = pd.DataFrame(coverage)

coverage_df.to_csv(
    OUT_DIR / "metadata_product_coverage.csv",
    index=False
)


# ============================================================
# 5. PRODUCT DETAILS STRUCTURE ANALYSIS
# ============================================================

print("\nInspecting product details...")

detail_rows = []

details_parseable = 0
details_nonempty = 0
details_unparseable = 0

for item_id, raw in meta[
    ["item_id", "details"]
].itertuples(index=False, name=None):

    obj = parse_container(raw, dict)

    if obj is None:
        if not is_missing(raw):
            details_unparseable += 1
        continue

    details_parseable += 1

    if not obj:
        continue

    details_nonempty += 1

    for key, value in obj.items():

        key = str(key).strip()

        if not key or not has_detail_value(value):
            continue

        detail_rows.append({
            "item_id": item_id,
            "detail_key": key,
            "detail_value": str(value).strip()
        })


if detail_rows:

    detail_df = pd.DataFrame(detail_rows)

    key_stats = (
        detail_df.groupby("detail_key")
        .agg(
            product_count=("item_id", "nunique"),
            unique_values=("detail_value", "nunique")
        )
        .reset_index()
    )

    key_stats["coverage_pct"] = (
        100 * key_stats["product_count"] / total_products
    ).round(2)

    examples = (
        detail_df.groupby("detail_key")["detail_value"]
        .apply(
            lambda s: " | ".join(
                str(x)[:70]
                for x in s.value_counts().head(3).index
            )
        )
        .rename("sample_values")
        .reset_index()
    )

    key_stats = key_stats.merge(
        examples,
        on="detail_key",
        how="left"
    )

    key_stats = key_stats.sort_values(
        ["product_count", "unique_values"],
        ascending=[False, False]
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


key_stats.to_csv(
    OUT_DIR / "details_key_frequency.csv",
    index=False
)


# ============================================================
# 6. PRODUCT-DISJOINT SPLIT VALIDATION
# ============================================================

print("\nValidating product-disjoint split...")

split = split_raw.dropna(
    subset=["item_id", "split"]
).copy()

split["split"] = (
    split["split"]
    .astype(str)
    .str.strip()
    .str.lower()
)

split_duplicate_ids = int(
    split["item_id"].duplicated().sum()
)

conflicting_split_ids = int(
    (
        split.groupby("item_id")["split"]
        .nunique() > 1
    ).sum()
)

meta_ids = set(meta["item_id"])
review_ids = set(reviews["item_id"].dropna())
split_ids = set(split["item_id"])

train_ids = set(
    split.loc[split["split"] == "train", "item_id"]
)

val_ids = set(
    split.loc[split["split"] == "val", "item_id"]
)

test_ids = set(
    split.loc[split["split"] == "test", "item_id"]
)

split_mapping = (
    split.drop_duplicates("item_id", keep="first")
    .set_index("item_id")["split"]
)

review_split_labels = reviews["item_id"].map(
    split_mapping
)

metadata_missing_from_split = meta_ids - split_ids
unknown_split_products = split_ids - meta_ids

review_products_missing_metadata = review_ids - meta_ids
review_products_missing_split = review_ids - split_ids

reviews_missing_split = int(
    review_split_labels.isna().sum()
)

unexpected_labels = sorted(
    set(split["split"]) - EXPECTED_SPLITS
)

split_overlaps = {
    "train_val": len(train_ids & val_ids),
    "train_test": len(train_ids & test_ids),
    "val_test": len(val_ids & test_ids)
}

split_summary = {}

for name in ["train", "val", "test"]:

    product_count = split.loc[
        split["split"] == name, "item_id"
    ].nunique()

    review_count = int(
        (review_split_labels == name).sum()
    )

    split_summary[name] = {
        "products": int(product_count),
        "reviews": review_count
    }


split_integrity = {

    "metadata_products": len(meta_ids),

    "split_unique_products": len(split_ids),

    "review_unique_products": len(review_ids),

    "duplicate_split_ids": split_duplicate_ids,

    "conflicting_split_ids": conflicting_split_ids,

    "metadata_products_missing_from_split": len(
        metadata_missing_from_split
    ),

    "unknown_products_in_split": len(
        unknown_split_products
    ),

    "review_products_missing_metadata": len(
        review_products_missing_metadata
    ),

    "review_products_missing_split": len(
        review_products_missing_split
    ),

    "reviews_missing_split": reviews_missing_split,

    "unexpected_split_labels": unexpected_labels,

    "product_overlaps": split_overlaps,

    "product_disjoint": all(
        count == 0 for count in split_overlaps.values()
    ),

    "split_summary": split_summary
}


# ============================================================
# 7. CATEGORY DISTRIBUTION
# ============================================================

category_distribution = {
    str(k): int(v)
    for k, v in (
        meta["main_category"]
        .value_counts(dropna=False)
        .items()
    )
}


# ============================================================
# 8. FINAL SUMMARY
# ============================================================

summary = {

    "metadata": {

        "raw_records": len(meta_raw),

        "unique_products": len(meta),

        "duplicate_ids": metadata_duplicate_ids,

        "missing_ids": metadata_missing_ids,

        "details_parseable_products": details_parseable,

        "details_nonempty_products": details_nonempty,

        "details_unparseable_products": details_unparseable,

        "details_key_count": len(key_stats),

        "main_category_distribution": category_distribution
    },

    "reviews": {

        "review_count": len(reviews),

        "unique_products": len(review_ids),

        "missing_item_ids": reviews_missing_ids,

        "unique_users": int(reviews["user_id"].nunique())
    },

    "split_integrity": split_integrity
}


with open(
    OUT_DIR / "metadata_schema_summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        summary,
        f,
        indent=2,
        ensure_ascii=False
    )


# ============================================================
# 9. PRINT RESULTS
# ============================================================

print("\n" + "=" * 65)
print("PHASE 2: CORRECTED METADATA SCHEMA AUDIT")
print("=" * 65)

print("\nPRODUCT-LEVEL FEATURE COVERAGE:")
print(coverage_df.to_string(index=False))

print("\nDETAILS PARSING:")
print(f"Parseable details: {details_parseable}")
print(f"Nonempty details: {details_nonempty}")
print(f"Unparseable details: {details_unparseable}")

print("\nTOP 25 PRODUCT DETAIL KEYS:")
print(key_stats.head(25).to_string(index=False))

print("\nCATEGORY DISTRIBUTION:")
print(json.dumps(
    category_distribution,
    indent=2,
    ensure_ascii=False
))

print("\nSPLIT INTEGRITY:")
print(json.dumps(
    split_integrity,
    indent=2,
    ensure_ascii=False
))

print("\nSAVED FILES:")

for filename in [
    "metadata_product_coverage.csv",
    "details_key_frequency.csv",
    "metadata_schema_summary.json"
]:
    print(" -", OUT_DIR / filename)

print("\nAUDIT COMPLETED SUCCESSFULLY.")
