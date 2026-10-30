"""Phase 1 EDA for the filtered Amazon Reviews'23 All_Beauty subset.

Reads ONLY the deduplicated reviews and the corresponding metadata.
This script does NOT fit machine learning models or change the input data.
Dependencies: matplotlib (Python 3.11 compatible).
Run from the project root: python src/phase1_eda.py
"""

from __future__ import annotations

import csv
import gzip
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median

try:
    import matplotlib
    matplotlib.use("Agg")  # Works in PowerShell, without a GUI or GPU.
    import matplotlib.pyplot as plt
except ImportError as exc:
    raise SystemExit("Matplotlib is missing. Run: python -m pip install matplotlib") from exc

ROOT = Path(__file__).resolve().parents[1]
REVIEWS_PATH = ROOT / "data" / "processed" / "reviews_deduplicated.jsonl.gz"
META_CANDIDATES = [
    ROOT / "data" / "meta_sample.jsonl.gz",
    ROOT / "data" / "metadata_sample.jsonl.gz",
    ROOT / "data" / "metadata_All_Beauty.jsonl.gz",
    ROOT / "data" / "meta_All_Beauty.jsonl.gz",
]
FIG_DIR = ROOT / "figures" / "phase1"
REP_DIR = ROOT / "reports" / "phase1"


def read_jsonl_gz(path: Path) -> list[dict]:
    if not path.is_file():
        raise SystemExit(f"Input file not found: {path}")
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise SystemExit(f"Invalid JSON at {path}, line {line_number}: {exc}") from exc
                if isinstance(obj, dict):
                    rows.append(obj)
    return rows


def percentile(values, pct):
    if not values:
        return None
    v = sorted(values)
    pos = (len(v) - 1) * pct / 100.0
    lower = int(math.floor(pos))
    upper = int(math.ceil(pos))
    if lower == upper:
        return v[lower]
    return v[lower] * (upper - pos) + v[upper] * (pos - lower)


def parse_price(v):
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        p = float(v)
    elif isinstance(v, str):
        value = v.strip()
        if not re.fullmatch(r"(?:\$|USD\s*)?\s*[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?", value, re.I):
            return None
        p = float(re.sub(r"[$,]", "", re.sub(r"^USD\s*", "", value, flags=re.I)))
    else:
        return None
    return p if math.isfinite(p) and p > 0 else None


def parse_year(v):
    try:
        if isinstance(v, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}.*", v):
            year = int(v[:4])
            return year if 1990 <= year <= 2030 else None
        n = float(v)
        if n > 1e11:  # millisecond Unix epoch
            n /= 1000
        year = datetime.fromtimestamp(n, tz=timezone.utc).year
        return year if 1990 <= year <= 2030 else None
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def has_content(v):
    if v is None:
        return False
    if isinstance(v, str):
        return bool(v.strip())
    if isinstance(v, (list, dict)):
        return bool(v)
    return True


def save_csv(filename, headings, rows):
    with (REP_DIR / filename).open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(headings)
        writer.writerows(rows)


def save_figure(filename):
    plt.tight_layout()
    plt.savefig(FIG_DIR / filename, dpi=160, bbox_inches="tight")
    plt.close()


def main():
    meta_path = next((p for p in META_CANDIDATES if p.is_file()), None)
    if meta_path is None:
        raise SystemExit("Metadata file not found. Expected one of:\n" + "\n".join(map(str, META_CANDIDATES)))
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    REP_DIR.mkdir(parents=True, exist_ok=True)

    reviews = read_jsonl_gz(REVIEWS_PATH)
    metadata = read_jsonl_gz(meta_path)
    if not reviews:
        raise SystemExit("The deduplicated review file is empty.")

    meta_by_item = {str(row.get("item_id")): row for row in metadata if has_content(row.get("item_id"))}
    ratings = []
    lengths = []
    years = []
    prices_on_reviews = []
    joined = []
    missing_text = 0
    missing_meta = 0
    invalid_ratings = 0
    for rec in reviews:
        try:
            rf = float(rec.get("rating"))
        except (TypeError, ValueError):
            invalid_ratings += 1
            continue
        if rf not in (1., 2., 3., 4., 5.):
            invalid_ratings += 1
            continue
        rating = int(rf)
        text = rec.get("text") if isinstance(rec.get("text"), str) else ""
        words = len(text.split())
        if not text.strip():
            missing_text += 1
        item = meta_by_item.get(str(rec.get("item_id")))
        if item is None:
            missing_meta += 1
        price = parse_price(item.get("price")) if item else None
        year = parse_year(rec.get("timestamp"))
        ratings.append(rating)
        lengths.append(words)
        prices_on_reviews.append(price)
        years.append(year)
        joined.append({"rating": rating, "word_count": words, "year": year,
                       "price": price, "has_text": bool(text.strip()), "item_id": rec.get("item_id")})

    n = len(joined)
    by_rating = Counter(ratings)
    high = by_rating[4] + by_rating[5]
    rating_rows = []
    for rating in range(1, 6):
        data = [r for r in joined if r["rating"] == rating]
        wc = [r["word_count"] for r in data]
        price_known = [r["price"] for r in data if r["price"] is not None]
        rating_rows.append([rating, len(data), round(100 * len(data) / n, 2),
                            round(median(wc), 2) if wc else None,
                            round(mean(wc), 2) if wc else None,
                            len(price_known), round(100 * len(price_known) / len(data), 2) if data else None,
                            round(median(price_known), 2) if price_known else None])
    save_csv("eda_by_rating.csv",
             ["rating", "review_count", "review_pct", "median_review_words", "mean_review_words",
              "reviews_with_price", "reviews_with_price_pct", "median_price_when_available"], rating_rows)

    year_summary = defaultdict(list)
    for r in joined:
        if r["year"] is not None:
            year_summary[r["year"]].append(r["rating"])
    year_rows = []
    for year in sorted(year_summary):
        yr_ratings = year_summary[year]
        count = len(yr_ratings)
        year_rows.append([year, count, round(100 * sum(x >= 4 for x in yr_ratings) / count, 2)])
    save_csv("eda_by_year.csv", ["year_utc", "review_count", "high_rating_pct"], year_rows)

    available_prices = [parse_price(m.get("price")) for m in metadata]
    available_prices = [x for x in available_prices if x is not None]
    unavailable_prices = len(metadata) - len(available_prices)
    all_ratings_counts = [by_rating[i] for i in range(1, 6)]

    # Figure 1: class balance after exact deduplication.
    plt.figure(figsize=(7, 4.6))
    bars = plt.bar([str(i) for i in range(1, 6)], all_ratings_counts, color="#3D668A")
    for bar, val in zip(bars, all_ratings_counts):
        plt.text(bar.get_x() + bar.get_width()/2, val + max(all_ratings_counts)*0.014,
                 f"{val:,}", ha="center", va="bottom", fontsize=9)
    plt.ylim(0, max(all_ratings_counts) * 1.15)
    plt.xlabel("Star rating")
    plt.ylabel("Number of reviews")
    plt.title("Ratings after exact deduplication")
    plt.grid(axis="y", alpha=.2)
    save_figure("01_ratings_after_dedup.png")

    # Figure 2: word counts; cap display range only (not data).
    cap = max(1, math.ceil(percentile(lengths, 99) or 1))
    plt.figure(figsize=(7, 4.6))
    plt.hist([x for x in lengths if x <= cap], bins=32, color="#3D668A")
    plt.xlabel("Review length (words)")
    plt.ylabel("Number of reviews")
    plt.title(f"Review lengths (showing <= p99 = {cap} words)")
    plt.grid(axis="y", alpha=.2)
    save_figure("02_review_lengths.png")

    # Figure 3: length vs rating; capped plot, no data deletion.
    by_rating_lengths = [[min(r["word_count"], cap) for r in joined if r["rating"] == i] for i in range(1, 6)]
    plt.figure(figsize=(7, 4.6))
    plt.boxplot(by_rating_lengths, tick_labels=[str(i) for i in range(1, 6)], showfliers=False)
    plt.xlabel("Star rating")
    plt.ylabel("Review length (words)")
    plt.title(f"Review length by rating (display capped at p99 = {cap})")
    plt.grid(axis="y", alpha=.2)
    save_figure("03_review_length_by_rating.png")

    # Figure 4: sample composition by year (NOT overall Amazon demand).
    if year_rows:
        plt.figure(figsize=(8, 4.6))
        plt.bar([str(r[0]) for r in year_rows], [r[1] for r in year_rows], color="#3D668A")
        plt.xticks(rotation=60, ha="right")
        plt.xlabel("Review year (UTC)")
        plt.ylabel("Reviews in this selected sample")
        plt.title("Selected review sample by year")
        plt.grid(axis="y", alpha=.2)
        save_figure("04_reviews_by_year.png")

    # Figure 5: price availability (per review) by star rating.
    plt.figure(figsize=(7, 4.6))
    xlabels = [str(r[0]) for r in rating_rows]
    values = [r[6] or 0 for r in rating_rows]
    bars = plt.bar(xlabels, values, color="#B7793D")
    for b, v in zip(bars, values):
        plt.text(b.get_x() + b.get_width()/2, v + 1.0, f"{v:.1f}%", ha="center", fontsize=9)
    plt.ylim(0, max(25, max(values) * 1.20))
    plt.xlabel("Star rating")
    plt.ylabel("Reviews with known product price (%)")
    plt.title("Price availability is not guaranteed across rating groups")
    plt.grid(axis="y", alpha=.2)
    save_figure("05_price_availability_by_rating.png")

    # Figure 6: distribution only for products with valid price.
    if available_prices:
        price_cap = percentile(available_prices, 99) or max(available_prices)
        plt.figure(figsize=(7, 4.6))
        plt.hist([p for p in available_prices if p <= price_cap], bins=30, color="#3D668A")
        plt.xlabel("Product price (USD, as recorded in source)")
        plt.ylabel("Products with known price")
        plt.title(f"Available product prices (showing <= p99 = ${price_cap:.2f})")
        plt.grid(axis="y", alpha=.2)
        save_figure("06_product_prices.png")

    # Figure 7: high rating rate by year, only adequate-size years plotted.
    eligible = [row for row in year_rows if row[1] >= 30]
    if eligible:
        plt.figure(figsize=(8, 4.6))
        plt.plot([str(row[0]) for row in eligible], [row[2] for row in eligible], "o-", color="#3D668A")
        plt.xticks(rotation=60, ha="right")
        plt.ylim(0, 100)
        plt.xlabel("Review year (UTC; years with >= 30 sample reviews)")
        plt.ylabel("High rating (4-5) percentage")
        plt.title("High rating share by year in this filtered sample")
        plt.grid(alpha=.2)
        save_figure("07_high_rating_share_by_year.png")

    summary = {
        "dataset_limitation": "Third-party prefiltered All_Beauty subset, not representative of the full dataset",
        "input_reviews": str(REVIEWS_PATH.relative_to(ROOT)).replace("\\", "/"),
        "input_metadata": str(meta_path.relative_to(ROOT)).replace("\\", "/"),
        "review_rows_after_dedup": len(reviews),
        "valid_ratings_analyzed": n,
        "invalid_ratings_excluded_from_eda": invalid_ratings,
        "rating_counts": {str(k): by_rating[k] for k in range(1, 6)},
        "high_rating_4_5_count": high,
        "high_rating_4_5_pct": round(high * 100 / n, 2),
        "low_rating_1_3_count": n - high,
        "low_rating_1_3_pct": round((n - high) * 100 / n, 2),
        "review_text_missing_count": missing_text,
        "review_text_missing_pct": round(missing_text * 100 / n, 2),
        "review_words_mean": round(mean(lengths), 2),
        "review_words_median": round(median(lengths), 2),
        "review_words_p95": round(percentile(lengths, 95), 2),
        "review_words_p99": round(percentile(lengths, 99), 2),
        "missing_metadata_for_reviews": missing_meta,
        "metadata_product_count": len(metadata),
        "products_with_valid_price": len(available_prices),
        "products_without_valid_price": unavailable_prices,
        "products_with_valid_price_pct": round(100 * len(available_prices)/len(metadata), 2) if metadata else None,
        "reviews_with_known_product_price": sum(p is not None for p in prices_on_reviews),
        "reviews_with_known_product_price_pct": round(100*sum(p is not None for p in prices_on_reviews)/n, 2),
        "known_price_median": round(median(available_prices), 2) if available_prices else None,
        "year_min": min(year_summary) if year_summary else None,
        "year_max": max(year_summary) if year_summary else None,
        "years_with_at_least_30_reviews": [r[0] for r in eligible],
        "important_warnings": [
            "All percentages describe a third-party filtered sample, not all Amazon beauty reviews.",
            "Price analysis excludes missing product prices and is vulnerable to selection bias.",
            "Words are counted by whitespace splitting; not language-aware tokenization.",
            "The year-by-year chart describes sample composition, not population growth or causal trends.",
            "Never include rating or product average_rating/rating_number as model inputs for rating prediction without leakage analysis.",
            "Fit TF-IDF, vocabulary, scalers and imputers only on training folds after splitting."
        ]
    }
    with (REP_DIR / "eda_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("=== PHASE 1 EDA: DEDUPLICATED AMAZON BEAUTY SAMPLE ===")
    print(f"Reviews analyzed: {n:,}")
    print(f"Rating counts: {summary['rating_counts']}")
    print(f"High rating 4-5: {high:,} ({summary['high_rating_4_5_pct']}%)")
    print(f"Low rating 1-3: {n-high:,} ({summary['low_rating_1_3_pct']}%)")
    print(f"Review word count median / p95: {summary['review_words_median']} / {summary['review_words_p95']}")
    print(f"Known-price products: {summary['products_with_valid_price']} / {len(metadata)}")
    print(f"Known-price reviews: {summary['reviews_with_known_product_price']} / {n} ({summary['reviews_with_known_product_price_pct']}%)")
    print(f"Year range (UTC): {summary['year_min']} - {summary['year_max']}")
    print(f"EDA figures saved to: {FIG_DIR}")
    print(f"EDA tables and summary saved to: {REP_DIR}")
    print("IMPORTANT: This is a prefiltered subset. Interpret all patterns descriptively.")


if __name__ == "__main__":
    main()
