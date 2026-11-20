"""Phase 2 input audit with a locked Test partition.

Run from the repository root:
    python .\src\phase2_input_audit.py

Complete sources are read only to validate joins and the fixed product split.
All descriptive distributions and feature availability statistics use Train.
Validation and Test contribute only row/product counts and overlap checks.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
REVIEWS_PATH = ROOT / "data/processed/reviews_deduplicated.jsonl.gz"
META_PATH = ROOT / "data/meta_sample.jsonl.gz"
SPLIT_PATH = ROOT / "configs/product_group_split_v1.csv"
OUT_DIR = ROOT / "reports/phase2"


def parse_value(value):
    if not isinstance(value, str):
        return value
    text = value.strip()
    if text.lower() in {"", "none", "null", "nan"}:
        return None
    for parser in (json.loads, ast.literal_eval):
        try:
            return parser(text)
        except (ValueError, SyntaxError, TypeError):
            continue
    return None


def nonempty(value) -> bool:
    parsed = parse_value(value)
    if parsed is None:
        return False
    if isinstance(parsed, (list, dict, str)):
        return len(parsed) > 0
    return True


def parse_price(value) -> float:
    try:
        number = float(str(value).strip().replace("$", "").replace(",", ""))
    except (TypeError, ValueError):
        return np.nan
    return number if np.isfinite(number) and number >= 0 else np.nan


def normalize_ids(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    frame = frame.copy()
    if "item_id" not in frame:
        raise ValueError(f"{label} is missing item_id")
    frame["item_id"] = frame["item_id"].astype("string").str.strip()
    if frame["item_id"].isna().any() or frame["item_id"].eq("").any():
        raise ValueError(f"{label} contains a missing item_id")
    return frame


def main() -> None:
    for path in (REVIEWS_PATH, META_PATH, SPLIT_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Missing required input: {path}")

    reviews = normalize_ids(
        pd.read_json(REVIEWS_PATH, lines=True, compression="gzip", dtype=False),
        "reviews",
    )
    meta = normalize_ids(
        pd.read_json(META_PATH, lines=True, compression="gzip", dtype=False),
        "metadata",
    )
    split = normalize_ids(
        pd.read_csv(SPLIT_PATH, dtype={"item_id": "string", "split": "string"}),
        "split",
    )
    required_review = {"text", "title", "rating", "timestamp", "user_id"}
    required_meta = {
        "store", "main_category", "price", "features", "description",
        "details", "categories", "images", "average_rating", "rating_number",
    }
    missing_review = required_review - set(reviews)
    missing_meta = required_meta - set(meta)
    if missing_review:
        raise ValueError(f"Missing review columns: {sorted(missing_review)}")
    if missing_meta:
        raise ValueError(f"Missing metadata columns: {sorted(missing_meta)}")
    if "split" not in split:
        raise ValueError("Split manifest is missing split")

    split["split"] = split["split"].str.strip().str.lower()
    if set(split["split"]) != {"train", "val", "test"}:
        raise ValueError("Expected exactly train, val, and test split labels")
    if meta["item_id"].duplicated().any() or split["item_id"].duplicated().any():
        raise ValueError("Metadata/split item_id values must be unique")
    review_ids, meta_ids, split_ids = (
        set(reviews["item_id"]), set(meta["item_id"]), set(split["item_id"])
    )
    if review_ids != meta_ids or meta_ids != split_ids:
        raise ValueError("Product IDs differ across reviews, metadata, and split")

    product_sets = {
        name: set(split.loc[split["split"].eq(name), "item_id"])
        for name in ("train", "val", "test")
    }
    overlaps = {
        "train_val": len(product_sets["train"] & product_sets["val"]),
        "train_test": len(product_sets["train"] & product_sets["test"]),
        "val_test": len(product_sets["val"] & product_sets["test"]),
    }
    if any(overlaps.values()):
        raise ValueError(f"Product overlap detected: {overlaps}")

    joined = reviews.merge(
        meta, on="item_id", how="left", suffixes=("_review", "_product"),
        validate="many_to_one",
    )
    joined = joined.merge(split, on="item_id", how="left", validate="many_to_one")
    if len(joined) != len(reviews) or joined["split"].isna().any():
        raise ValueError("Join changed row count or left unmatched reviews")

    split_counts = {
        name: {
            "reviews": int(joined["split"].eq(name).sum()),
            "products": int(len(product_sets[name])),
        }
        for name in ("train", "val", "test")
    }
    train = joined.loc[joined["split"].eq("train")].copy()
    train_meta = meta.loc[meta["item_id"].isin(product_sets["train"])].copy()
    del joined

    train["price_numeric"] = train["price"].map(parse_price)
    timestamps = pd.to_datetime(
        pd.to_numeric(train["timestamp"], errors="coerce"),
        unit="s", utc=True, errors="coerce",
    )
    if timestamps.isna().any():
        raise ValueError(f"Invalid Train timestamps: {int(timestamps.isna().sum())}")
    text = train["text"].fillna("").astype(str)
    title = train["title_review"].fillna("").astype(str)
    train["review_word_count"] = text.str.split().str.len()
    train["review_year"] = timestamps.dt.year

    fields = {
        "review_text": text.str.strip().ne(""),
        "review_title": title.str.strip().ne(""),
        "store": train["store"].notna(),
        "main_category": train["main_category"].notna(),
        "price": train["price_numeric"].notna(),
        "features": train["features"].map(nonempty),
        "description": train["description"].map(nonempty),
        "details": train["details"].map(nonempty),
        "categories": train["categories"].map(nonempty),
        "image_url_reference": train["images"].fillna("").astype(str).str.contains("http"),
        "average_rating_leakage_exclusion": train["average_rating"].notna(),
        "rating_number_leakage_exclusion": train["rating_number"].notna(),
    }
    coverage = pd.DataFrame([
        {
            "feature": name,
            "analysis_split": "train",
            "available_reviews": int(mask.sum()),
            "total_reviews": int(len(train)),
            "coverage_pct": round(100.0 * float(mask.mean()), 2),
        }
        for name, mask in fields.items()
    ])

    rating = pd.to_numeric(train["rating"], errors="coerce")
    if rating.isna().any() or not rating.isin([1, 2, 3, 4, 5]).all():
        raise ValueError("Train contains invalid ratings")
    known_price_products = int(train_meta["price"].map(parse_price).notna().sum())
    helpful = pd.to_numeric(train["helpful_vote"], errors="coerce")
    summary = {
        "status": "PASS",
        "analysis_split": "train",
        "protocol": "All-source join/split integrity; descriptive audit on Train only",
        "test_used_for_source_split_integrity_only": True,
        "test_used_for_feature_or_target_analysis": False,
        "source_integrity": {
            "review_count": int(len(reviews)),
            "metadata_count": int(len(meta)),
            "unique_products": int(len(review_ids)),
            "duplicate_metadata_item_ids": 0,
            "metadata_matches": int(len(reviews)),
            "product_overlaps": overlaps,
            "split_counts": split_counts,
        },
        "train": {
            "review_count": int(len(train)),
            "product_count": int(train["item_id"].nunique()),
            "unique_users": int(train["user_id"].nunique()),
            "rating_distribution": {
                str(k): int(v) for k, v in rating.value_counts().sort_index().items()
            },
            "review_year_distribution": {
                str(k): int(v) for k, v in train["review_year"].value_counts().sort_index().items()
            },
            "main_category_distribution_products": {
                str(k): int(v) for k, v in train_meta["main_category"].value_counts(dropna=False).items()
            },
            "review_word_count": {
                "median": float(train["review_word_count"].median()),
                "p95": float(train["review_word_count"].quantile(0.95)),
                "max": int(train["review_word_count"].max()),
            },
            "price": {
                "known_products": known_price_products,
                "known_reviews": int(train["price_numeric"].notna().sum()),
            },
            "helpful_vote_diagnostic_only": {
                "median": float(helpful.median()),
                "positive_count": int((helpful > 0).sum()),
            },
            "verified_purchase": {
                str(k): int(v) for k, v in train["verified_purchase"].value_counts(dropna=False).items()
            },
            "latest_review_timestamp_utc": timestamps.max().isoformat(),
        },
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    coverage.to_csv(OUT_DIR / "feature_availability.csv", index=False)
    with (OUT_DIR / "input_audit.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False, allow_nan=False)

    print("=== PHASE 2 INPUT AUDIT (TRAIN ANALYSIS; TEST LOCKED) ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\nFEATURE AVAILABILITY (TRAIN):")
    print(coverage.to_string(index=False))
    print("SUCCESS: Test used only for join/split integrity counts.")


if __name__ == "__main__":
    main()
