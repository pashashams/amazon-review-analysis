"""Phase 1: inspect the small All_Beauty *third-party filtered* sample.

Run from the project root: python src/inspect_sample.py
Only standard-library Python is required locally.
"""
from collections import Counter
from pathlib import Path
import gzip
import json

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
REVIEWS = DATA / "reviews_sample.jsonl.gz"
METADATA = DATA / "meta_sample.jsonl.gz"


def load_jsonl_gz(path):
    if not path.exists():
        raise SystemExit(f"File not found: {path}\nExtract sample_data.zip into the project root first.")
    with gzip.open(path, "rt", encoding="utf-8") as file:
        for line_num, line in enumerate(file, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as ex:
                    raise ValueError(f"Invalid JSON on line {line_num} of {path.name}") from ex


def key(row):
    return row.get("item_id") or row.get("parent_asin")


def percent(n, d):
    return round(n * 100 / d, 2) if d else None


metadata_ids = set()
metadata_rows = 0
price_found = 0
meta_keys = Counter()
for product in load_jsonl_gz(METADATA):
    metadata_rows += 1
    meta_keys.update(product.keys())
    product_id = key(product)
    if product_id:
        metadata_ids.add(product_id)
    if product.get("price") is not None and str(product.get("price")).strip() not in ("", "NaN", "nan"):
        price_found += 1

review_rows = 0
rating_counts = Counter()
review_keys = Counter()
missing_text = 0
matched = 0
unique_users = set()
unique_products = set()
text_lengths = []
examples = []
for review in load_jsonl_gz(REVIEWS):
    review_rows += 1
    review_keys.update(review.keys())
    rating_counts[str(review.get("rating"))] += 1
    content = review.get("text") or ""
    if not str(content).strip():
        missing_text += 1
    text_lengths.append(len(str(content).split()))
    product_id = key(review)
    if product_id:
        unique_products.add(product_id)
        matched += product_id in metadata_ids
    if review.get("user_id"):
        unique_users.add(review["user_id"])
    if len(examples) < 2:
        examples.append({"rating": review.get("rating"), "title": review.get("title"),
                         "text_preview": str(content)[:110]})

print("=== Amazon Reviews'23: All_Beauty filtered sample ===")
print("IMPORTANT: this is a prefiltered third-party subset, not the complete raw dataset.")
print("Reviews:", review_rows)
print("Metadata product records:", metadata_rows)
print("Unique users:", len(unique_users))
print("Unique items in reviews:", len(unique_products))
print("Review fields:", sorted(review_keys))
print("Metadata fields:", sorted(meta_keys))
print("Ratings:", dict(sorted(rating_counts.items())))
print("Reviews with missing/empty text (%):", percent(missing_text, review_rows))
print("Metadata records with price (%):", percent(price_found, metadata_rows))
print("Reviews matched to metadata (%):", percent(matched, review_rows))
print("Average review text length (words):", round(sum(text_lengths) / review_rows, 2) if review_rows else 0)
print("Example records (text truncated):", json.dumps(examples, ensure_ascii=False, indent=2))
