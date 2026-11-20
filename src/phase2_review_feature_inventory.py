
import json
import ast
import warnings
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

REVIEWS_PATH = ROOT / "data/processed/reviews_deduplicated.jsonl.gz"
META_PATH = ROOT / "data/meta_sample.jsonl.gz"
SPLIT_PATH = ROOT / "configs/product_group_split_v1.csv"

OUT_DIR = ROOT / "reports/phase2"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD DATA
# ============================================================

print("Loading reviews and metadata...")

for path in [REVIEWS_PATH, META_PATH, SPLIT_PATH]:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

reviews = pd.read_json(
    REVIEWS_PATH,
    lines=True,
    compression="gzip",
    dtype=False
)

meta = pd.read_json(
    META_PATH,
    lines=True,
    compression="gzip"
)

split = pd.read_csv(SPLIT_PATH)


# Required columns validation

required_reviews = {
    "user_id", "item_id", "rating", "title",
    "text", "timestamp", "helpful_vote",
    "verified_purchase"
}

required_metadata = {
    "item_id", "title", "main_category", "store",
    "price", "features", "description", "details",
    "images", "average_rating", "rating_number"
}

required_split = {"item_id", "split"}

for name, frame, required in [
    ("Reviews", reviews, required_reviews),
    ("Metadata", meta, required_metadata),
    ("Split", split, required_split)
]:
    missing = required - set(frame.columns)

    if missing:
        raise ValueError(
            f"{name} is missing columns: {sorted(missing)}"
        )


# Normalize product IDs

for frame in [reviews, meta, split]:
    frame["item_id"] = (
        frame["item_id"]
        .astype("string")
        .str.strip()
    )

    frame["item_id"] = frame["item_id"].mask(
        frame["item_id"].eq("")
    )

if meta["item_id"].isna().any():
    raise ValueError("Metadata contains missing product IDs.")

if reviews["item_id"].isna().any():
    raise ValueError("Reviews contain missing product IDs.")

if split["item_id"].isna().any():
    raise ValueError("Split contains missing product IDs.")


# Check duplicate metadata and split IDs

duplicate_metadata_ids = int(
    meta["item_id"].duplicated().sum()
)

meta = meta.drop_duplicates(
    subset="item_id",
    keep="first"
).copy()

if split["item_id"].duplicated().any():
    raise ValueError("Split contains duplicate product IDs.")


# Normalize split labels

split["split"] = (
    split["split"]
    .astype(str)
    .str.strip()
    .str.lower()
)

if not set(split["split"]).issubset({"train", "val", "test"}):
    raise ValueError("Unexpected split labels.")


# Validate product coverage

meta_ids = set(meta["item_id"])
split_ids = set(split["item_id"])

if meta_ids != split_ids:
    raise ValueError(
        "Metadata and split product IDs do not match. "
        f"Missing from split: {len(meta_ids - split_ids)}, "
        f"Unknown in split: {len(split_ids - meta_ids)}"
    )


# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def is_missing(value):

    if value is None:
        return True

    if isinstance(value, str):
        return value.strip().lower() in (
            "", "none", "null", "nan"
        )

    if isinstance(value, (list, dict, tuple, set)):
        return len(value) == 0

    try:
        result = pd.isna(value)

        if isinstance(result, (bool, np.bool_)):
            return bool(result)

    except (TypeError, ValueError):
        pass

    return False


def parse_serialized(value):

    if is_missing(value):
        return None

    if isinstance(value, (dict, list)):
        return value

    if not isinstance(value, str):
        return value

    value = value.strip()

    for parser in (json.loads, ast.literal_eval):

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                return parser(value)

        except (ValueError, SyntaxError, TypeError):
            pass

    # Preserve ordinary text if it is not serialized JSON.
    return value


def parse_details(value):

    parsed = parse_serialized(value)

    if isinstance(parsed, dict):
        return parsed

    return {}


def normalize_metadata_text(value):

    parsed = parse_serialized(value)

    def flatten(obj):

        if is_missing(obj):
            return []

        if isinstance(obj, dict):

            result = []

            for key, val in obj.items():

                parts = flatten(val)

                if parts:
                    result.append(
                        f"{key}: {' '.join(parts)}"
                    )

            return result

        if isinstance(obj, (list, tuple, set)):

            result = []

            for element in obj:
                result.extend(flatten(element))

            return result

        text = str(obj).strip()

        return [text] if text else []

    return " ".join(flatten(parsed))


def parse_price(value):

    if is_missing(value):
        return np.nan

    try:
        result = float(
            str(value)
            .strip()
            .replace("$", "")
            .replace(",", "")
        )

        if np.isfinite(result) and result >= 0:
            return result

    except (ValueError, TypeError):
        pass

    return np.nan


def detect_timestamp_unit(series):

    numeric = pd.to_numeric(
        series,
        errors="coerce"
    )

    valid = numeric.dropna()

    if valid.empty:
        return None, numeric

    median_value = valid.abs().median()

    if median_value >= 1e17:
        unit = "ns"

    elif median_value >= 1e14:
        unit = "us"

    elif median_value >= 1e11:
        unit = "ms"

    else:
        unit = "s"

    return unit, numeric


def count_distribution(series, integer_keys=False):

    counts = series.value_counts(
        dropna=True
    ).sort_index()

    result = {}

    for key, value in counts.items():

        if integer_keys:
            key = str(int(key))
        else:
            key = str(key)

        result[key] = int(value)

    return result


# ============================================================
# 4. DEFINE PRODUCT-DETAIL FIELDS
# ============================================================

print("Defining product-detail fields...")


DETAIL_FIELDS = {

    "Brand": "detail_brand",

    "Item Form": "detail_item_form",

    "Material": "detail_material",

    "Unit Count": "detail_unit_count",

    "Is Discontinued By Manufacturer": "detail_discontinued",

    "Number of Items": "detail_number_of_items",

    "Hair Type": "detail_hair_type",

    "Age Range (Description)": "detail_age_range",

    "Skin Type": "detail_skin_type",

    "Material Feature": "detail_material_feature",

    "Scent": "detail_scent",

    "Color": "detail_color",

    "Product Benefits": "detail_product_benefits",

    "Special Feature": "detail_special_feature",

    "Finish Type": "detail_finish_type",

    "Style": "detail_style",

    "Manufacturer": "detail_manufacturer"

}


# ============================================================
# 5. JOIN REVIEWS AND PRODUCT METADATA
# ============================================================

print("Joining reviews with product metadata...")


metadata_columns = [

    "item_id",

    "title",

    "main_category",

    "store",

    "price",

    "features",

    "description",

    "average_rating",

    "rating_number",

    "images",

    "details"

]


df = reviews.merge(

    meta[metadata_columns],

    on="item_id",

    how="left",

    validate="many_to_one",

    suffixes=("_review", "_product"),

    indicator="_metadata_merge"

)


if len(df) != len(reviews):

    raise ValueError(
        "Unexpected change in review row count."
    )


metadata_matches = int(
    (df["_metadata_merge"] == "both").sum()
)

unmatched_metadata_reviews = (
    len(df) - metadata_matches
)

df = df.drop(
    columns="_metadata_merge"
)


# ============================================================
# 6. ATTACH EXISTING PRODUCT-DISJOINT SPLIT
# ============================================================

print("Attaching product-disjoint split...")


split_map = (

    split.set_index("item_id")["split"]

)


df["split"] = df["item_id"].map(
    split_map
)


if df["split"].isna().any():

    raise ValueError(
        "Some reviews have no assigned split."
    )


if not set(df["split"]).issubset(
    {"train", "val", "test"}
):

    raise ValueError(
        "Unexpected split label detected."
    )


# Explicitly verify product-level disjointness

train_products = set(
    split.loc[
        split["split"] == "train",
        "item_id"
    ]
)

val_products = set(
    split.loc[
        split["split"] == "val",
        "item_id"
    ]
)

test_products = set(
    split.loc[
        split["split"] == "test",
        "item_id"
    ]
)


split_overlaps = {

    "train_val": len(train_products & val_products),

    "train_test": len(train_products & test_products),

    "val_test": len(val_products & test_products)

}


if any(split_overlaps.values()):

    raise ValueError(
        f"Product overlap detected: {split_overlaps}"
    )


# Test is retained above only for source/join/split-integrity counts. All
# feature construction, availability statistics, timestamp analysis and
# rating/target summaries below are deliberately restricted to Train.

analysis_df = (
    df.loc[df["split"] == "train"]
    .copy()
)

if analysis_df.empty:
    raise ValueError("Train split is empty.")

print(
    "Feature inventory analysis scope: Train only "
    f"({len(analysis_df)} reviews)"
)


# Expand product metadata only inside the Train analysis frame.

details_dict = analysis_df["details"].apply(
    parse_details
)

for original_name, column_name in DETAIL_FIELDS.items():

    analysis_df[column_name] = details_dict.apply(
        lambda d: d.get(original_name, np.nan)
    )

analysis_df["product_features_text"] = (
    analysis_df["features"].apply(normalize_metadata_text)
)

analysis_df["product_description_text"] = (
    analysis_df["description"].apply(normalize_metadata_text)
)

analysis_df["product_title"] = analysis_df["title_product"]


# Image availability means an actual URL reference, not a downloaded image.

analysis_df["image_url_reference"] = (
    analysis_df["images"]
    .fillna("")
    .astype(str)
    .str.contains(
        r"https?://",
        case=False,
        regex=True
    )
)


# ============================================================
# 7. ENGINEER REVIEW-LEVEL FEATURES
# ============================================================

print("Creating engineered features...")


text = (
    analysis_df["text"]
    .fillna("")
    .astype(str)
)

title = (
    analysis_df["title_review"]
    .fillna("")
    .astype(str)
)


# Combined review text

analysis_df["review_text_combined"] = (

    title.str.strip()
    + " "
    + text.str.strip()

).str.replace(
    r"\s+",
    " ",
    regex=True
).str.strip()


# Review length features

analysis_df["review_word_count"] = (
    text.str.split().str.len()
)

analysis_df["review_title_word_count"] = (
    title.str.split().str.len()
)

analysis_df["review_char_count"] = (
    text.str.len()
)


# ------------------------------------------------------------
# Timestamp processing
# ------------------------------------------------------------

print("Processing timestamps...")


raw_timestamp = analysis_df["timestamp"]


timestamp_unit, timestamp_numeric = (
    detect_timestamp_unit(raw_timestamp)
)


if timestamp_unit is not None:

    numeric_mask = timestamp_numeric.notna()

    dates = pd.Series(
        pd.NaT,
        index=analysis_df.index,
        dtype="datetime64[ns, UTC]"
    )

    # Parse numeric timestamps using the detected unit.

    if numeric_mask.any():

        dates.loc[numeric_mask] = pd.to_datetime(

            timestamp_numeric.loc[numeric_mask],

            unit=timestamp_unit,

            utc=True,

            errors="coerce"

        )

    # Parse non-numeric timestamps as datetime strings.
    # Numeric timestamps are never reinterpreted as nanoseconds.

    string_mask = (
        ~numeric_mask
        & raw_timestamp.notna()
    )

    if string_mask.any():

        dates.loc[string_mask] = pd.to_datetime(

            raw_timestamp.loc[string_mask],

            utc=True,

            errors="coerce"

        )

else:

    timestamp_unit = "datetime_string"

    dates = pd.to_datetime(

        raw_timestamp,

        utc=True,

        errors="coerce"

    )


if dates.notna().sum() == 0:

    raise ValueError(

        "No valid timestamps found. "
        "Inspect the original timestamp values."

    )


reference_date = dates.max()


print("\nTIMESTAMP VALIDATION:")

print("Detected format:", timestamp_unit)

print("Valid timestamps:", int(dates.notna().sum()))

print("Missing timestamps:", int(dates.isna().sum()))

print("Minimum date:", dates.min())

print("Maximum date:", dates.max())


# Time-based features

analysis_df["review_year"] = dates.dt.year

analysis_df["review_month"] = dates.dt.month


analysis_df["review_age_days"] = (

    reference_date - dates

).dt.total_seconds() / 86400


# ------------------------------------------------------------
# Product price features
# ------------------------------------------------------------

analysis_df["price_numeric"] = (
    analysis_df["price"].apply(parse_price)
)


analysis_df["price_missing"] = (
    analysis_df["price_numeric"].isna().astype(int)
)


# ------------------------------------------------------------
# Target variable
# ------------------------------------------------------------

analysis_df["rating"] = pd.to_numeric(
    analysis_df["rating"],
    errors="coerce"
)


invalid_ratings = (

    analysis_df["rating"].notna()

    & ~analysis_df["rating"].between(1, 5)

)


if invalid_ratings.any():

    raise ValueError(
        "Ratings outside the expected 1-5 range detected."
    )


# Binary classification:
# 0 = Low rating (1, 2, 3)
# 1 = High rating (4, 5)

analysis_df["target_high_rating"] = np.where(

    analysis_df["rating"].notna(),

    (analysis_df["rating"] >= 4).astype(int),

    np.nan

)


# ------------------------------------------------------------
# Helpful votes
# ------------------------------------------------------------

analysis_df["helpful_vote"] = pd.to_numeric(

    analysis_df["helpful_vote"],

    errors="coerce"

)


# Numeric metadata fields

analysis_df["average_rating"] = pd.to_numeric(

    analysis_df["average_rating"],

    errors="coerce"

)


analysis_df["rating_number"] = pd.to_numeric(

    analysis_df["rating_number"],

    errors="coerce"

)


# ============================================================
# 8. FEATURE DICTIONARY
# ============================================================

FEATURES = [

    # Review features

    (
        "review_text_combined",
        "Review",
        "Text",
        "Input candidate",
        "Combined review title and body."
    ),

    (
        "review_word_count",
        "Review",
        "Numeric",
        "Input candidate",
        "Number of words in review body."
    ),

    (
        "review_title_word_count",
        "Review",
        "Numeric",
        "Input candidate",
        "Number of words in review title."
    ),

    (
        "review_char_count",
        "Review",
        "Numeric",
        "Input candidate",
        "Number of characters in review body."
    ),


    # Time features

    (
        "review_age_days",
        "Time",
        "Numeric",
        "Input candidate",
        "Days before the latest Train review; reference is derived from Train only."
    ),

    (
        "review_year",
        "Time",
        "Numeric",
        "Input candidate",
        "Year of review publication."
    ),

    (
        "review_month",
        "Time",
        "Numeric",
        "Input candidate",
        "Month of review publication."
    ),


    # Interaction features

    (
        "verified_purchase",
        "Interaction",
        "Boolean",
        "Input candidate",
        "Whether the review is marked as verified purchase."
    ),


    # Product metadata

    (
        "product_title",
        "Product metadata",
        "Text",
        "Input candidate",
        "Product title, kept separate from review text."
    ),

    (
        "product_features_text",
        "Product metadata",
        "Text",
        "Input candidate",
        "Serialized product features converted into text. Sparse."
    ),

    (
        "product_description_text",
        "Product metadata",
        "Text",
        "Input candidate",
        "Product description converted into text. Sparse."
    ),

    (
        "main_category",
        "Product metadata",
        "Categorical",
        "Input candidate",
        "Product category; only two observed categories."
    ),

    (
        "store",
        "Product metadata",
        "Categorical",
        "Input candidate",
        "Store name; high cardinality must be controlled."
    ),

    (
        "price_numeric",
        "Product metadata",
        "Numeric",
        "Input candidate",
        "Numeric product price; missingness must be handled."
    ),

    (
        "price_missing",
        "Product metadata",
        "Boolean",
        "Input candidate",
        "Explicit price availability indicator."
    ),


    # Selected product details

    (
        "detail_brand",
        "Product metadata",
        "Categorical",
        "Input candidate",
        "Brand; high cardinality must be controlled."
    ),

    (
        "detail_item_form",
        "Product metadata",
        "Categorical",
        "Input candidate",
        "Product form such as cream, liquid or gel."
    ),

    (
        "detail_material",
        "Product metadata",
        "Categorical",
        "Input candidate",
        "Product material."
    ),

    (
        "detail_unit_count",
        "Product metadata",
        "Categorical",
        "Input candidate",
        "Product unit count."
    ),

    (
        "detail_discontinued",
        "Product metadata",
        "Categorical",
        "Input candidate",
        "Whether the product is discontinued."
    ),

    (
        "detail_number_of_items",
        "Product metadata",
        "Categorical",
        "Input candidate",
        "Number of items in package."
    ),

    (
        "detail_hair_type",
        "Product metadata",
        "Categorical",
        "Input candidate",
        "Intended hair type."
    ),

    (
        "detail_age_range",
        "Product metadata",
        "Categorical",
        "Input candidate",
        "Intended age range."
    ),

    (
        "detail_skin_type",
        "Product metadata",
        "Categorical",
        "Input candidate",
        "Intended skin type."
    ),

    (
        "detail_material_feature",
        "Product metadata",
        "Categorical",
        "Input candidate",
        "Material-related product feature."
    ),

    (
        "detail_scent",
        "Product metadata",
        "Categorical",
        "Input candidate",
        "Product scent."
    ),

    (
        "detail_color",
        "Product metadata",
        "Categorical",
        "Input candidate",
        "Product color."
    ),

    (
        "detail_product_benefits",
        "Product metadata",
        "Categorical",
        "Input candidate",
        "Advertised product benefits."
    ),

    (
        "detail_special_feature",
        "Product metadata",
        "Categorical",
        "Input candidate",
        "Special product features."
    ),

    (
        "detail_finish_type",
        "Product metadata",
        "Categorical",
        "Input candidate",
        "Product finish type."
    ),

    (
        "detail_style",
        "Product metadata",
        "Categorical",
        "Input candidate",
        "Product style."
    ),

    (
        "detail_manufacturer",
        "Product metadata",
        "Categorical",
        "Input candidate",
        "Manufacturer; high cardinality must be controlled."
    ),


    # Diagnostic-only features

    (
        "helpful_vote",
        "Interaction",
        "Numeric",
        "Diagnostic only",
        "Post-publication interaction; not a prediction input."
    ),

    (
        "image_url_reference",
        "Product metadata",
        "Boolean",
        "Diagnostic only",
        "Image URL presence only; actual images are not downloaded."
    ),


    # Target variables

    (
        "rating",
        "Target",
        "Ordinal",
        "Target only",
        "Original rating; never use as an input feature."
    ),

    (
        "target_high_rating",
        "Target",
        "Binary",
        "Target only",
        "High rating indicator; never use as an input feature."
    ),


    # Leakage exclusions

    (
        "average_rating",
        "Product metadata",
        "Numeric",
        "Leakage exclusion",
        "Aggregated rating; excluded due to potential target leakage."
    ),

    (
        "rating_number",
        "Product metadata",
        "Numeric",
        "Leakage exclusion",
        "Aggregated rating count; excluded from model inputs."
    )

]


# ============================================================
# 9. CALCULATE REVIEW-LEVEL FEATURE AVAILABILITY
# ============================================================

print("Calculating review-level feature availability...")


inventory = []


for column, source, data_type, role, note in FEATURES:

    # Image URL availability means an actual URL exists.
    # False is not counted as available.

    if column not in analysis_df.columns:

        raise ValueError(
            f"Missing Train analysis feature column: {column}"
        )


    if column == "image_url_reference":

        mask = analysis_df[column].fillna(False).astype(bool)

    else:

        mask = analysis_df[column].apply(
            lambda x: not is_missing(x)
        )


    available = int(mask.sum())

    unique_values = int(

        analysis_df.loc[mask, column]
        .astype(str)
        .nunique()

    )


    inventory.append({

        "feature": column,

        "source": source,

        "data_type": data_type,

        "role": role,

        "available_reviews": available,

        "missing_reviews": len(analysis_df) - available,

        "total_reviews": len(analysis_df),

        "coverage_pct": round(
            100 * available / len(analysis_df), 2
        ),

        "unique_values": unique_values,

        "notes": note

    })


inventory_df = pd.DataFrame(inventory)


inventory_df.to_csv(

    OUT_DIR / "review_feature_inventory.csv",

    index=False

)


# ============================================================
# 10. DATA SUMMARY AND VALIDATION
# ============================================================

rating_distribution = count_distribution(
    analysis_df["rating"],
    integer_keys=True
)


target_distribution = count_distribution(
    analysis_df["target_high_rating"],
    integer_keys=True
)


year_distribution = count_distribution(
    analysis_df["review_year"].dropna(),
    integer_keys=True
)


main_category_distribution = {

    str(k): int(v)

    for k, v in analysis_df["main_category"]
    .value_counts(dropna=False)
    .items()

}


# Split summary

split_summary = {}


for name in ["train", "val", "test"]:

    subset = df[df["split"] == name]

    split_summary[name] = {

        "reviews": int(len(subset)),

        "products": int(
            subset["item_id"].nunique()
        )

    }


# Timestamp validation summary

timestamp_summary = {

    "scope": "train_only",

    "detected_unit": timestamp_unit,

    "valid_timestamps": int(
        dates.notna().sum()
    ),

    "missing_timestamps": int(
        dates.isna().sum()
    ),

    "minimum_date_utc": str(dates.min()),

    "maximum_date_utc": str(dates.max()),

    "reference_date_utc": str(reference_date),

    "reference_date_definition": "latest valid Train review timestamp"

}


# Product-disjoint split integrity

split_integrity = {

    "metadata_products": int(len(meta_ids)),

    "split_products": int(len(split_ids)),

    "duplicate_metadata_ids": duplicate_metadata_ids,

    "duplicate_split_ids": int(
        split["item_id"].duplicated().sum()
    ),

    "metadata_products_missing_from_split": int(
        len(meta_ids - split_ids)
    ),

    "unknown_products_in_split": int(
        len(split_ids - meta_ids)
    ),

    "reviews_missing_split": int(
        df["split"].isna().sum()
    ),

    "product_overlaps": split_overlaps

}


# Final summary

summary = {

    "analysis_scope": "train_only",

    "test_used_for_source_split_integrity_only": True,

    "test_used_for_feature_analysis": False,

    "review_count": int(len(analysis_df)),

    "unique_products": int(
        analysis_df["item_id"].nunique()
    ),

    "unique_users": int(
        analysis_df["user_id"].nunique()
    ),

    "source_review_count_for_integrity": int(len(df)),

    "source_unique_products_for_integrity": int(
        df["item_id"].nunique()
    ),

    "metadata_matches": metadata_matches,

    "unmatched_metadata_reviews": unmatched_metadata_reviews,

    "rating_distribution_scope": "train_only",

    "rating_distribution": rating_distribution,

    "target_distribution_scope": "train_only_posthoc_description",

    "target_distribution": target_distribution,

    "feature_availability_scope": "train_only",

    "review_year_distribution": year_distribution,

    "main_category_distribution": main_category_distribution,

    "timestamp_validation": timestamp_summary,

    "split_summary": split_summary,

    "split_integrity": split_integrity,

    "feature_count": len(FEATURES),

    "input_candidate_count": sum(
        1 for f in FEATURES
        if f[3] == "Input candidate"
    ),

    "diagnostic_only": [
        f[0] for f in FEATURES
        if f[3] == "Diagnostic only"
    ],

    "target_only": [
        f[0] for f in FEATURES
        if f[3] == "Target only"
    ],

    "leakage_exclusions": [
        f[0] for f in FEATURES
        if f[3] == "Leakage exclusion"
    ]

}


# ============================================================
# 11. SAVE SUMMARY
# ============================================================

with open(

    OUT_DIR / "review_feature_inventory_summary.json",

    "w",

    encoding="utf-8"

) as f:

    json.dump(

        summary,

        f,

        indent=2,

        ensure_ascii=False,

        allow_nan=False

    )


# ============================================================
# 12. PRINT RESULTS
# ============================================================

print("\n" + "=" * 70)

print("PHASE 2: REVIEW-LEVEL FEATURE INVENTORY")

print("=" * 70)


print("\nDATA SUMMARY:")

print(
    json.dumps(
        summary,
        indent=2,
        ensure_ascii=False
    )
)


print("\nFEATURE AVAILABILITY:")

print(

    inventory_df[

        [

            "feature",

            "source",

            "role",

            "available_reviews",

            "coverage_pct",

            "unique_values"

        ]

    ].to_string(index=False)

)


print("\nTIMESTAMP VALIDATION:")

print(
    json.dumps(
        timestamp_summary,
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


print("\nSAVED REPORTS:")

print(
    OUT_DIR / "review_feature_inventory.csv"
)

print(
    OUT_DIR / "review_feature_inventory_summary.json"
)


print("\n" + "=" * 70)

print("REVIEW-LEVEL FEATURE INVENTORY COMPLETED.")

print("=" * 70)
