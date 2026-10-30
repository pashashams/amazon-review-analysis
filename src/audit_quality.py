"""Phase 1 - Data Quality Audit for the filtered Amazon Reviews'23 sample.

Run from the project root:
    python src/audit_quality.py

Requires only Python 3.11 standard library. Does NOT change the raw data.
Creates aggregated audit files under reports/phase1/.
"""

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
import csv
import gzip
import hashlib
import json
import math
import re

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
REVIEWS_FILE = DATA_DIR / "reviews_sample.jsonl.gz"
METADATA_FILE = DATA_DIR / "meta_sample.jsonl.gz"
OUTPUT_DIR = ROOT / "reports" / "phase1"


def read_gz_jsonl(path):
    if not path.is_file():
        raise SystemExit(f"Missing file: {path}\nCheck where you extracted the ZIP.")
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"Malformed JSON in {path.name}, line {number}: {exc}")
            if not isinstance(row, dict):
                raise SystemExit(f"Expected JSON object in {path.name}, line {number}")
            yield row


def present(value):
    """Measure practical content, including nested images lists/dicts."""
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip().lower() not in {"", "none", "null", "nan", "n/a"}
    if isinstance(value, (tuple, list, set)):
        return any(present(v) for v in value)
    if isinstance(value, dict):
        return any(present(v) for v in value.values())
    if isinstance(value, float) and math.isnan(value):
        return False
    return True  # 0 and False are valid values


def product_key(row):
    return row.get("item_id") or row.get("parent_asin")


def pct(count, total):
    return round(100 * count / total, 2) if total else 0.0


def price_to_number(value):
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(value) else None
    raw = str(value).strip().replace(",", "")
    raw = re.sub(r"^(?:USD\s*)?\$", "", raw, flags=re.IGNORECASE)
    try:
        number = float(raw)
        return number if math.isfinite(number) else None
    except ValueError:
        return None


def timestamp_to_year(value):
    if not present(value):
        return None
    try:
        if isinstance(value, str) and not re.fullmatch(r"[-+]?\d+(\.\d+)?", value.strip()):
            return datetime.fromisoformat(value.replace("Z", "+00:00")).year
        seconds = float(value)
        if abs(seconds) > 10_000_000_000:  # milliseconds, not seconds
            seconds /= 1000
        return datetime.fromtimestamp(seconds, tz=timezone.utc).year
    except (ValueError, OverflowError, OSError, TypeError):
        return None


def exact_row_fingerprint(row):
    normalized = json.dumps(row, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    meta_by_id = {}
    meta_field_present = Counter()
    meta_fields = set()
    metadata_rows = 0
    metadata_duplicate_keys = 0
    exact_meta = set()
    duplicate_meta_rows = 0
    numeric_prices = []
    invalid_price_values = 0
    nonpositive_prices = 0
    for meta in read_gz_jsonl(METADATA_FILE):
        metadata_rows += 1
        meta_fields.update(meta)
        for field, value in meta.items():
            if present(value):
                meta_field_present[field] += 1
        k = product_key(meta)
        if present(k):
            if k in meta_by_id:
                metadata_duplicate_keys += 1
            meta_by_id[k] = meta
        fingerprint = exact_row_fingerprint(meta)
        duplicate_meta_rows += fingerprint in exact_meta
        exact_meta.add(fingerprint)
        if present(meta.get("price")):
            price = price_to_number(meta.get("price"))
            if price is None:
                invalid_price_values += 1
            else:
                numeric_prices.append(price)
                nonpositive_prices += price <= 0

    review_field_present = Counter()
    review_fields = set()
    review_rows = 0
    ratings = Counter()
    valid_rating = 0
    invalid_rating = 0
    year_counts = Counter()
    invalid_time = 0
    review_text_lengths = []
    unusually_long_reviews = 0
    meta_matched = 0
    review_has_text = 0
    review_has_meta_price = 0
    review_has_meta_title = 0
    review_has_meta_image = 0
    review_user_item = Counter()
    unique_users, unique_items = set(), set()
    exact_reviews = set()
    duplicate_reviews = 0
    review_triplets = set()
    duplicated_triplets = 0
    for review in read_gz_jsonl(REVIEWS_FILE):
        review_rows += 1
        review_fields.update(review)
        for field, value in review.items():
            if present(value):
                review_field_present[field] += 1
        user, item = review.get("user_id"), product_key(review)
        if present(user):
            unique_users.add(user)
        if present(item):
            unique_items.add(item)
        if present(user) and present(item):
            review_user_item[(str(user), str(item))] += 1

        fingerprint = exact_row_fingerprint(review)
        duplicate_reviews += fingerprint in exact_reviews
        exact_reviews.add(fingerprint)
        triple = (str(user), str(item), str(review.get("timestamp")))
        duplicated_triplets += triple in review_triplets
        review_triplets.add(triple)

        try:
            rating = float(review.get("rating"))
            if math.isfinite(rating) and rating in (1.0, 2.0, 3.0, 4.0, 5.0):
                ratings[int(rating)] += 1
                valid_rating += 1
            else:
                invalid_rating += 1
        except (TypeError, ValueError):
            invalid_rating += 1

        text = review.get("text")
        review_has_text += present(text)
        words = len(str(text).split()) if present(text) else 0
        review_text_lengths.append(words)
        unusually_long_reviews += words > 1000

        year = timestamp_to_year(review.get("timestamp"))
        if year is None or not (1995 <= year <= 2026):
            invalid_time += 1
        else:
            year_counts[year] += 1

        meta = meta_by_id.get(item)
        if meta is not None:
            meta_matched += 1
            review_has_meta_price += present(meta.get("price"))
            review_has_meta_title += present(meta.get("title"))
            review_has_meta_image += present(meta.get("images"))

    if not review_rows or not metadata_rows:
        raise SystemExit("One of the data files has no records.")

    group_high = sum(ratings[k] for k in (4, 5))
    group_low = sum(ratings[k] for k in (1, 2, 3))
    rating_majority_acc = pct(max(group_high, group_low), group_high + group_low)
    text_lengths_sorted = sorted(review_text_lengths)
    p95_idx = max(0, math.ceil(0.95 * len(text_lengths_sorted)) - 1)

    summary = {
        "dataset_warning": "Third-party prefiltered All_Beauty sample; NOT representative of full Amazon Reviews'23",
        "reviews": review_rows,
        "metadata_records": metadata_rows,
        "unique_users": len(unique_users),
        "unique_items_in_reviews": len(unique_items),
        "ratings": {str(k): ratings[k] for k in range(1, 6)},
        "invalid_rating_rows": invalid_rating,
        "high_ratings_4_5": group_high,
        "low_ratings_1_3": group_low,
        "high_ratings_pct": pct(group_high, valid_rating),
        "majority_class_accuracy_pct_reference_only": rating_majority_acc,
        "review_text_present_pct": pct(review_has_text, review_rows),
        "average_review_words": round(sum(review_text_lengths) / review_rows, 2),
        "median_review_words": median(review_text_lengths),
        "p95_review_words": text_lengths_sorted[p95_idx],
        "reviews_over_1000_words": unusually_long_reviews,
        "metadata_match_pct": pct(meta_matched, review_rows),
        "price_coverage_of_all_metadata_pct": pct(meta_field_present["price"], metadata_rows),
        "numeric_price_values": len(numeric_prices),
        "unparseable_nonempty_price_values": invalid_price_values,
        "nonpositive_price_values": nonpositive_prices,
        "price_min": round(min(numeric_prices), 2) if numeric_prices else None,
        "price_max": round(max(numeric_prices), 2) if numeric_prices else None,
        "price_median": median(numeric_prices) if numeric_prices else None,
        "metadata_image_available_for_reviews_pct": pct(review_has_meta_image, review_rows),
        "metadata_price_available_for_reviews_pct": pct(review_has_meta_price, review_rows),
        "metadata_title_available_for_reviews_pct": pct(review_has_meta_title, review_rows),
        "exact_duplicate_review_records": duplicate_reviews,
        "duplicated_user_item_timestamp_keys": duplicated_triplets,
        "user_item_pairs_with_more_than_one_review": sum(n > 1 for n in review_user_item.values()),
        "exact_duplicate_metadata_records": duplicate_meta_rows,
        "duplicate_metadata_product_ids": metadata_duplicate_keys,
        "invalid_or_out_of_range_timestamps": invalid_time,
        "review_year_min": min(year_counts) if year_counts else None,
        "review_year_max": max(year_counts) if year_counts else None,
    }

    with (OUTPUT_DIR / "quality_summary.json").open("w", encoding="utf-8") as out:
        json.dump(summary, out, indent=2, ensure_ascii=False)

    with (OUTPUT_DIR / "missingness.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["table", "field", "rows", "present", "missing", "missing_percent"])
        for table, fields, present_by_field, total in [
            ("reviews", review_fields, review_field_present, review_rows),
            ("metadata", meta_fields, meta_field_present, metadata_rows),
        ]:
            for field in sorted(fields):
                present_count = present_by_field[field]
                writer.writerow([table, field, total, present_count, total - present_count,
                                 pct(total - present_count, total)])

    print("=== PHASE 1: DATA QUALITY AUDIT ===")
    print(f"Review records: {review_rows:,} | Metadata records: {metadata_rows:,}")
    print(f"Reviews with text: {pct(review_has_text, review_rows)}%")
    print(f"Review length: median={summary['median_review_words']} words; p95={summary['p95_review_words']} words")
    print(f"Rating counts: {dict(sorted(ratings.items()))}")
    print(f"Invalid rating rows: {invalid_rating}")
    print(f"Rating groups: 1-3 = {group_low:,} ({pct(group_low, valid_rating)}%); "
          f"4-5 = {group_high:,} ({pct(group_high, valid_rating)}%)")
    print(f"Majority baseline accuracy (theoretical reference): {rating_majority_acc}%")
    print(f"Matched review -> metadata: {meta_matched:,} / {review_rows:,} ({pct(meta_matched, review_rows)}%)")
    print(f"Metadata price coverage: {pct(meta_field_present['price'], metadata_rows)}%")
    print(f"Price values: numeric={len(numeric_prices)}, not-numeric={invalid_price_values}, "
          f"non-positive={nonpositive_prices}")
    print(f"Metadata image available for reviews: {pct(review_has_meta_image, review_rows)}%")
    print(f"Exact duplicate reviews: {duplicate_reviews}")
    print(f"Duplicated (user,item,timestamp) keys: {duplicated_triplets}")
    print(f"Repeated (user,item) pairs: {summary['user_item_pairs_with_more_than_one_review']}")
    print(f"Duplicate metadata product IDs: {metadata_duplicate_keys}")
    print(f"Invalid or out-of-range timestamps: {invalid_time}; "
          f"years: {summary['review_year_min']}..{summary['review_year_max']}")
    print("\nOUTPUT FILES:")
    print(OUTPUT_DIR / "quality_summary.json")
    print(OUTPUT_DIR / "missingness.csv")
    print("\nReminder: 100% match/price coverage may be caused by third-party filtering.")
    print("Do NOT automatically delete flagged records before documenting each decision.")


if __name__ == "__main__":
    main()
