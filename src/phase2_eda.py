
import json
import ast
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

REVIEWS_PATH = ROOT / "data/processed/reviews_deduplicated.jsonl.gz"
META_PATH = ROOT / "data/meta_sample.jsonl.gz"
SPLIT_PATH = ROOT / "configs/product_group_split_v1.csv"

OUT_DIR = ROOT / "reports/phase2"
FIG_DIR = ROOT / "figures/phase2"

OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD DATA
# ============================================================

print("Loading data...")

reviews = pd.read_json(
    REVIEWS_PATH,
    lines=True,
    compression="gzip",
    dtype=False
)

meta = pd.read_json(
    META_PATH,
    lines=True,
    compression="gzip",
    dtype=False
)

split = pd.read_csv(SPLIT_PATH)

for frame in [reviews, meta, split]:
    frame["item_id"] = frame["item_id"].astype(str).str.strip()

meta = meta.drop_duplicates("item_id").copy()


# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def parse_value(value):

    if value is None:
        return None

    if isinstance(value, (list, dict)):
        return value

    if not isinstance(value, str):
        try:
            if pd.isna(value):
                return None
        except (TypeError, ValueError):
            pass

        return value

    value = value.strip()

    if value.lower() in ("", "none", "null", "nan"):
        return None

    for parser in (json.loads, ast.literal_eval):
        try:
            return parser(value)
        except (ValueError, SyntaxError, TypeError):
            pass

    return value


def has_content(value):

    parsed = parse_value(value)

    if parsed is None:
        return False

    if isinstance(parsed, (list, dict)):
        return len(parsed) > 0

    return bool(str(parsed).strip())


def parse_price(value):

    if value is None:
        return np.nan

    try:
        if pd.isna(value):
            return np.nan
    except (TypeError, ValueError):
        pass

    try:
        price = float(
            str(value).strip().replace("$", "").replace(",", "")
        )

        return price if np.isfinite(price) and price >= 0 else np.nan

    except (ValueError, TypeError):
        return np.nan


def save_plot(filename):

    plt.tight_layout()

    plt.savefig(
        FIG_DIR / filename,
        dpi=160,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 4. EXTRACT SELECTED METADATA
# ============================================================

print("Extracting product metadata...")

details = meta["details"].apply(parse_value)

meta["detail_brand"] = details.apply(
    lambda x: x.get("Brand") if isinstance(x, dict) else np.nan
)

meta["detail_item_form"] = details.apply(
    lambda x: x.get("Item Form") if isinstance(x, dict) else np.nan
)

meta["detail_material"] = details.apply(
    lambda x: x.get("Material") if isinstance(x, dict) else np.nan
)

meta["detail_skin_type"] = details.apply(
    lambda x: x.get("Skin Type") if isinstance(x, dict) else np.nan
)

meta["detail_hair_type"] = details.apply(
    lambda x: x.get("Hair Type") if isinstance(x, dict) else np.nan
)

meta["price_numeric"] = meta["price"].apply(parse_price)


# ============================================================
# 5. JOIN REVIEWS, METADATA AND SPLIT
# ============================================================

print("Joining datasets...")

metadata_columns = [
    "item_id",
    "title",
    "main_category",
    "store",
    "price_numeric",
    "features",
    "description",
    "details",
    "detail_brand",
    "detail_item_form",
    "detail_material",
    "detail_skin_type",
    "detail_hair_type"
]

df = reviews.merge(
    meta[metadata_columns],
    on="item_id",
    how="left",
    suffixes=("_review", "_product"),
    validate="many_to_one"
)

split_mapping = split.set_index("item_id")["split"]

df["split"] = df["item_id"].map(split_mapping)

if df["split"].isna().any():
    raise ValueError("Some reviews have no assigned split.")

# EDA for feature decisions is performed on TRAIN only.

train = df[df["split"] == "train"].copy()

print("Training reviews:", len(train))
print("Training products:", train["item_id"].nunique())


# ============================================================
# 6. FEATURE ENGINEERING FOR EDA
# ============================================================

print("Creating EDA features...")

train["rating"] = pd.to_numeric(
    train["rating"], errors="coerce"
)

train["target_high_rating"] = (
    train["rating"] >= 4
).astype(int)

train["review_word_count"] = (
    train["text"]
    .fillna("")
    .astype(str)
    .str.split()
    .str.len()
)

train["review_char_count"] = (
    train["text"]
    .fillna("")
    .astype(str)
    .str.len()
)

train["title_word_count"] = (
    train["title_review"]
    .fillna("")
    .astype(str)
    .str.split()
    .str.len()
)

train["review_date"] = pd.to_datetime(
    pd.to_numeric(train["timestamp"], errors="coerce"),
    unit="s",
    utc=True,
    errors="coerce"
)

train["review_year"] = train["review_date"].dt.year

train["price_numeric"] = pd.to_numeric(
    train["price_numeric"],
    errors="coerce"
)


# ============================================================
# 7. RATING DISTRIBUTION
# ============================================================

print("Analyzing rating distribution...")

rating_counts = (
    train["rating"]
    .value_counts()
    .reindex([1, 2, 3, 4, 5], fill_value=0)
    .rename_axis("rating")
    .reset_index(name="reviews")
)

rating_counts["percentage"] = (
    100 * rating_counts["reviews"] / len(train)
).round(2)

rating_counts.to_csv(
    OUT_DIR / "eda_train_rating_distribution.csv",
    index=False
)

plt.figure(figsize=(8, 5))

plt.bar(
    rating_counts["rating"].astype(str),
    rating_counts["reviews"]
)

plt.title("Rating Distribution - Training Set")
plt.xlabel("Rating")
plt.ylabel("Number of Reviews")

save_plot("01_train_rating_distribution.png")


# ============================================================
# 8. REVIEW LENGTH DISTRIBUTION
# ============================================================

print("Analyzing review lengths...")

word_summary = train["review_word_count"].describe(
    percentiles=[0.25, 0.50, 0.75, 0.95, 0.99]
)

word_summary.to_csv(
    OUT_DIR / "eda_train_review_length_summary.csv"
)

p99 = train["review_word_count"].quantile(0.99)

plot_lengths = train.loc[
    train["review_word_count"] <= p99,
    "review_word_count"
]

plt.figure(figsize=(9, 5))

plt.hist(
    plot_lengths,
    bins=40
)

plt.title("Review Word Count Distribution - Train")
plt.xlabel("Number of Words")
plt.ylabel("Frequency")

save_plot("02_train_review_length_distribution.png")


# ============================================================
# 9. REVIEW LENGTH BY RATING
# ============================================================

print("Comparing review lengths by rating...")

length_by_rating = (
    train.groupby("rating")["review_word_count"]
    .agg(
        count="count",
        mean="mean",
        median="median",
        std="std"
    )
    .reset_index()
)

length_by_rating.to_csv(
    OUT_DIR / "eda_train_length_by_rating.csv",
    index=False
)

box_data = [
    train.loc[
        train["rating"] == rating,
        "review_word_count"
    ].values
    for rating in [1, 2, 3, 4, 5]
]

plt.figure(figsize=(9, 5))

plt.boxplot(
    box_data,
    tick_labels=["1", "2", "3", "4", "5"],
    showfliers=False
)

plt.title("Review Length by Rating - Train")
plt.xlabel("Rating")
plt.ylabel("Review Word Count")

save_plot("03_train_length_by_rating.png")


# ============================================================
# 10. TEMPORAL DISTRIBUTION
# ============================================================

print("Analyzing review publication years...")

year_counts = (
    train["review_year"]
    .value_counts()
    .sort_index()
    .rename_axis("year")
    .reset_index(name="reviews")
)

year_counts.to_csv(
    OUT_DIR / "eda_train_year_distribution.csv",
    index=False
)

plt.figure(figsize=(11, 5))

plt.plot(
    year_counts["year"],
    year_counts["reviews"],
    marker="o"
)

plt.title("Reviews by Year - Training Set")
plt.xlabel("Year")
plt.ylabel("Number of Reviews")
plt.xticks(rotation=45)

save_plot("04_train_reviews_by_year.png")


# ============================================================
# 11. VERIFIED PURCHASE ANALYSIS
# ============================================================

print("Analyzing verified purchases...")

train["verified_label"] = (
    train["verified_purchase"]
    .map({
        True: "Verified",
        False: "Not Verified"
    })
    .fillna("Unknown")
)

verified_summary = (
    train.groupby("verified_label", dropna=False)
    .agg(
        reviews=("rating", "size"),
        high_rating_count=("target_high_rating", "sum"),
        mean_rating=("rating", "mean")
    )
    .reset_index()
)

verified_summary["high_rating_rate_pct"] = (
    100
    * verified_summary["high_rating_count"]
    / verified_summary["reviews"]
).round(2)

verified_summary.to_csv(
    OUT_DIR / "eda_train_verified_purchase.csv",
    index=False
)

plt.figure(figsize=(8, 5))

plt.bar(
    verified_summary["verified_label"],
    verified_summary["high_rating_rate_pct"]
)

plt.title("High Rating Rate by Purchase Verification")
plt.xlabel("Purchase Verification")
plt.ylabel("High Rating Rate (%)")

save_plot("05_train_verified_purchase.png")


# ============================================================
# 12. PRODUCT PRICE ANALYSIS
# ============================================================

print("Analyzing product prices...")

known_prices = train["price_numeric"].dropna()

price_summary = known_prices.describe(
    percentiles=[0.25, 0.50, 0.75, 0.95, 0.99]
)

price_summary.to_csv(
    OUT_DIR / "eda_train_price_summary.csv"
)

if len(known_prices) > 0:

    price_p99 = known_prices.quantile(0.99)

    plot_prices = known_prices[
        known_prices <= price_p99
    ]

    plt.figure(figsize=(9, 5))

    plt.hist(
        plot_prices,
        bins=35
    )

    plt.title("Product Price Distribution - Train")
    plt.xlabel("Price")
    plt.ylabel("Number of Reviews")

    save_plot("06_train_price_distribution.png")


price_by_rating = (
    train.groupby("rating")["price_numeric"]
    .agg(
        known_prices="count",
        median_price="median",
        mean_price="mean"
    )
    .reset_index()
)

price_by_rating.to_csv(
    OUT_DIR / "eda_train_price_by_rating.csv",
    index=False
)


# ============================================================
# 13. PRODUCT METADATA COVERAGE
# ============================================================

print("Analyzing metadata coverage...")

coverage_fields = {

    "Product Title": (
        train["title_product"]
        .fillna("")
        .astype(str)
        .str.strip()
        .ne("")
    ),

    "Store": train["store"].apply(has_content),

    "Main Category": train["main_category"].apply(has_content),

    "Price": train["price_numeric"].notna(),

    "Brand": train["detail_brand"].apply(has_content),

    "Item Form": train["detail_item_form"].apply(has_content),

    "Material": train["detail_material"].apply(has_content),

    "Skin Type": train["detail_skin_type"].apply(has_content),

    "Hair Type": train["detail_hair_type"].apply(has_content),

    "Features": train["features"].apply(has_content),

    "Description": train["description"].apply(has_content),

    "Details": train["details"].apply(has_content)

}

coverage_rows = []

for name, mask in coverage_fields.items():

    available = int(mask.sum())

    coverage_rows.append({

        "feature": name,

        "available_reviews": available,

        "total_reviews": len(train),

        "coverage_pct": round(
            100 * available / len(train), 2
        )

    })


coverage_df = pd.DataFrame(coverage_rows)

coverage_df.to_csv(
    OUT_DIR / "eda_train_metadata_coverage.csv",
    index=False
)

plt.figure(figsize=(10, 6))

plt.barh(
    coverage_df["feature"],
    coverage_df["coverage_pct"]
)

plt.title("Product Metadata Coverage - Train")
plt.xlabel("Coverage (%)")
plt.ylabel("Feature")

save_plot("07_train_metadata_coverage.png")


# ============================================================
# 14. BRAND ANALYSIS
# ============================================================

print("Analyzing product brands...")

top_brands = (

    train["detail_brand"]
    .dropna()
    .astype(str)
    .str.strip()

)

top_brands = top_brands[
    top_brands.ne("")
]

top_brands = (

    top_brands
    .value_counts()
    .head(20)
    .rename_axis("brand")
    .reset_index(name="reviews")

)

top_brands.to_csv(
    OUT_DIR / "eda_train_top_brands.csv",
    index=False
)

if not top_brands.empty:

    plt.figure(figsize=(10, 7))

    plt.barh(
        top_brands["brand"].iloc[::-1],
        top_brands["reviews"].iloc[::-1]
    )

    plt.title("Top 20 Product Brands - Train")
    plt.xlabel("Number of Reviews")
    plt.ylabel("Brand")

    save_plot("08_train_top_brands.png")


# ============================================================
# 15. NUMERIC FEATURE ANALYSIS
# ============================================================

print("Analyzing numeric features...")

numeric_columns = [

    "review_word_count",

    "review_char_count",

    "title_word_count",

    "price_numeric",

    "helpful_vote",

    "rating"

]

numeric_summary = train[numeric_columns].describe(
    percentiles=[0.25, 0.50, 0.75, 0.95]
).T

numeric_summary.to_csv(
    OUT_DIR / "eda_train_numeric_summary.csv"
)


correlation = train[numeric_columns].corr(
    method="spearman"
)

correlation.to_csv(
    OUT_DIR / "eda_train_spearman_correlation.csv"
)


# ============================================================
# 16. FINAL SUMMARY
# ============================================================

print("Preparing final EDA summary...")


summary = {

    "analysis_split": "train",

    "review_count": int(len(train)),

    "unique_products": int(
        train["item_id"].nunique()
    ),

    "unique_users": int(
        train["user_id"].nunique()
    ),

    "rating_distribution": {
        str(int(row.rating)): int(row.reviews)
        for row in rating_counts.itertuples()
    },

    "high_rating_count": int(
        (train["target_high_rating"] == 1).sum()
    ),

    "low_rating_count": int(
        (train["target_high_rating"] == 0).sum()
    ),

    "high_rating_percentage": round(
        100 * train["target_high_rating"].mean(),
        2
    ),

    "review_word_count": {

        "mean": float(
            train["review_word_count"].mean()
        ),

        "median": float(
            train["review_word_count"].median()
        ),

        "p95": float(
            train["review_word_count"].quantile(0.95)
        ),

        "maximum": int(
            train["review_word_count"].max()
        )

    },

    "price": {

        "known_price_reviews": int(
            train["price_numeric"].notna().sum()
        ),

        "price_coverage_pct": round(
            100 * train["price_numeric"].notna().mean(),
            2
        )

    },

    "review_date": {

        "minimum": str(
            train["review_date"].min()
        ),

        "maximum": str(
            train["review_date"].max()
        )

    },

    "verified_purchase_distribution": {

        str(k): int(v)

        for k, v in train["verified_purchase"]
        .value_counts(dropna=False)
        .items()

    }

}


with open(
    OUT_DIR / "eda_train_summary.json",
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
# 17. PRINT RESULTS
# ============================================================

print("\n" + "=" * 65)

print("PHASE 2: EXPLORATORY DATA ANALYSIS")

print("=" * 65)

print("\nFINAL SUMMARY:")

print(
    json.dumps(
        summary,
        indent=2,
        ensure_ascii=False
    )
)

print("\nRATING DISTRIBUTION:")

print(rating_counts.to_string(index=False))

print("\nREVIEW LENGTH BY RATING:")

print(length_by_rating.to_string(index=False))

print("\nVERIFIED PURCHASE ANALYSIS:")

print(verified_summary.to_string(index=False))

print("\nMETADATA COVERAGE:")

print(coverage_df.to_string(index=False))

print("\nTOP BRANDS:")

print(top_brands.head(10).to_string(index=False))

print("\nNUMERIC CORRELATION:")

print(correlation.round(3).to_string())

print("\nSAVED REPORTS:", OUT_DIR)

print("SAVED FIGURES:", FIG_DIR)

print("\nPHASE 2 EDA COMPLETED.")
