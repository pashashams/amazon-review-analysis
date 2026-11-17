import gzip
import json
import ast
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

reviews_path = ROOT / "data/processed/reviews_deduplicated.jsonl.gz"
meta_path = ROOT / "data/meta_sample.jsonl.gz"
split_path = ROOT / "configs/product_group_split_v1.csv"

out_dir = ROOT / "reports/phase2"
out_dir.mkdir(parents=True, exist_ok=True)

reviews = pd.read_json(
    reviews_path, lines=True, compression="gzip"
)

meta = pd.read_json(
    meta_path, lines=True, compression="gzip"
)

def parse_value(value):
    if not isinstance(value, str):
        return value

    value = value.strip()

    if value.lower() in ("", "none", "null", "nan"):
        return None

    for parser in (json.loads, ast.literal_eval):
        try:
            return parser(value)
        except (ValueError, SyntaxError, TypeError):
            pass

    return None


def nonempty(value):
    parsed = parse_value(value)

    if parsed is None:
        return False

    if isinstance(parsed, (list, dict, str)):
        return len(parsed) > 0

    return True


def parse_price(value):
    if value is None or pd.isna(value):
        return np.nan

    value = str(value).strip().replace("$", "").replace(",", "")

    if value.lower() in ("", "none", "null", "nan"):
        return np.nan

    try:
        return float(value)
    except ValueError:
        return np.nan


meta_unique = meta.drop_duplicates("item_id").copy()

joined = reviews.merge(
    meta_unique,
    on="item_id",
    how="left",
    suffixes=("_review", "_product")
)

joined["price_numeric"] = joined["price"].apply(parse_price)

timestamps = pd.to_datetime(
    joined["timestamp"],
    unit="s",
    utc=True,
    errors="coerce"
)

text = joined["text"].fillna("").astype(str)
title = joined["title_review"].fillna("").astype(str)

joined["review_word_count"] = text.str.split().str.len()
joined["title_word_count"] = title.str.split().str.len()
joined["review_year"] = timestamps.dt.year

latest_date = timestamps.max()

joined["days_before_latest_review"] = (
    latest_date - timestamps
).dt.total_seconds() / 86400

coverage = []

fields = {
    "review_text": joined["text"].fillna("").astype(str).str.strip().ne(""),
    "review_title": joined["title_review"].fillna("").astype(str).str.strip().ne(""),
    "store": joined["store"].notna(),
    "main_category": joined["main_category"].notna(),
    "price": joined["price_numeric"].notna(),
    "features": joined["features"].apply(nonempty),
    "description": joined["description"].apply(nonempty),
    "details": joined["details"].apply(nonempty),
    "categories": joined["categories"].apply(nonempty),
    "image_url_reference": joined["images"].fillna("").astype(str).str.contains("http"),
    "average_rating": joined["average_rating"].notna(),
    "rating_number": joined["rating_number"].notna(),
}

for name, mask in fields.items():
    count = int(mask.sum())
    coverage.append({
        "feature": name,
        "available_reviews": count,
        "total_reviews": len(joined),
        "coverage_pct": round(100 * count / len(joined), 2)
    })

coverage_df = pd.DataFrame(coverage)

coverage_df.to_csv(
    out_dir / "feature_availability.csv",
    index=False
)

summary = {
    "review_count": len(reviews),
    "metadata_count": len(meta),
    "unique_review_products": int(reviews["item_id"].nunique()),
    "unique_metadata_products": int(meta["item_id"].nunique()),
    "duplicate_metadata_item_ids": int(meta["item_id"].duplicated().sum()),
    "metadata_matches": int(joined["main_category"].notna().sum()),
    "unique_users": int(reviews["user_id"].nunique()),
    "rating_distribution": {
        str(k): int(v)
        for k, v in reviews["rating"].value_counts().sort_index().items()
    },
    "review_year_distribution": {
        str(k): int(v)
        for k, v in joined["review_year"].value_counts().sort_index().items()
    },
    "main_category_distribution": {
        str(k): int(v)
        for k, v in meta["main_category"].value_counts(dropna=False).items()
    },
    "review_word_count": {
        "median": float(joined["review_word_count"].median()),
        "p95": float(joined["review_word_count"].quantile(0.95)),
        "max": int(joined["review_word_count"].max())
    },
    "price": {
        "known_products": int(meta["price"].apply(
            lambda x: pd.notna(parse_price(x))
        ).sum()),
        "known_reviews": int(joined["price_numeric"].notna().sum())
    },
    "helpful_vote": {
        "median": float(reviews["helpful_vote"].median()),
        "p95": float(reviews["helpful_vote"].quantile(0.95)),
        "positive_count": int((reviews["helpful_vote"] > 0).sum())
    },
    "verified_purchase": {
        str(k): int(v)
        for k, v in reviews["verified_purchase"].value_counts(dropna=False).items()
    },
    "latest_review_timestamp_utc": str(latest_date),
    "split_columns": (
        list(pd.read_csv(split_path).columns)
        if split_path.exists() else None
    )
}

with open(out_dir / "input_audit.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)

print("=" * 55)
print("PHASE 2 INPUT AUDIT")
print("=" * 55)

print(json.dumps(summary, indent=2, ensure_ascii=False))

print("\nFEATURE AVAILABILITY:")
print(coverage_df.to_string(index=False))

print("\nSaved reports to:", out_dir)
