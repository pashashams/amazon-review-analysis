"""Phase 1 / Step 3.3: Create a reproducible deduplicated review file.

Run from project root:
    python src/prepare_phase1.py

- Uses Python standard library only (no GPU or extra packages).
- Leaves raw files unchanged.
- Removes only records that have identical full JSON content.
- Keeps different reviews even if user_id and item_id are repeated.
- Saves a new compressed file and a JSON audit of the action.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from hashlib import sha256
import gzip
import json

ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / 'data' / 'reviews_sample.jsonl.gz'
OUTPUT = ROOT / 'data' / 'processed' / 'reviews_deduplicated.jsonl.gz'
AUDIT = ROOT / 'reports' / 'phase1' / 'dedup_summary.json'


def fingerprint(record: dict) -> str:
    normalized = json.dumps(record, sort_keys=True, ensure_ascii=False, default=str)
    return sha256(normalized.encode('utf-8')).hexdigest()


def run():
    if not INPUT.is_file():
        raise SystemExit(f'Input file not found: {INPUT}')
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    AUDIT.parent.mkdir(parents=True, exist_ok=True)

    seen: set[str] = set()
    raw_count = duplicate_count = 0
    original_ratings = Counter()
    cleaned_ratings = Counter()
    unique_products = set()
    unique_users = set()
    missing_text_cleaned = 0

    # Atomic replace: do not leave a partial output under the final filename.
    tmp_file = OUTPUT.with_suffix(OUTPUT.suffix + '.tmp')
    try:
        with gzip.open(INPUT, 'rt', encoding='utf-8') as src, gzip.open(tmp_file, 'wt', encoding='utf-8') as dst:
            for line_number, line in enumerate(src, start=1):
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f'Invalid JSON at line {line_number}: {exc}') from exc
                if not isinstance(item, dict):
                    raise ValueError(f'Expected JSON object at line {line_number}')

                raw_count += 1
                original_ratings[str(item.get('rating'))] += 1
                fp = fingerprint(item)
                if fp in seen:
                    duplicate_count += 1
                    continue
                seen.add(fp)
                dst.write(json.dumps(item, ensure_ascii=False, separators=(',', ':')) + '\n')
                cleaned_ratings[str(item.get('rating'))] += 1
                unique_products.add(str(item.get('item_id')))
                unique_users.add(str(item.get('user_id')))
                if not str(item.get('text') or '').strip():
                    missing_text_cleaned += 1
        tmp_file.replace(OUTPUT)
    finally:
        tmp_file.unlink(missing_ok=True)

    cleaned_count = raw_count - duplicate_count
    result = {
        'source': str(INPUT.relative_to(ROOT)).replace('\\', '/'),
        'cleaned_output': str(OUTPUT.relative_to(ROOT)).replace('\\', '/'),
        'method': 'SHA256 of canonical JSON object with sorted keys',
        'raw_review_count': raw_count,
        'removed_exact_duplicate_rows': duplicate_count,
        'kept_review_count': cleaned_count,
        'original_rating_counts': dict(sorted(original_ratings.items())),
        'cleaned_rating_counts': dict(sorted(cleaned_ratings.items())),
        'unique_products_after_dedup': len(unique_products),
        'unique_users_after_dedup': len(unique_users),
        'missing_text_rows_after_dedup': missing_text_cleaned,
        'data_policy': 'No metadata or non-identical repeated user-item reviews removed; original input not changed',
        'representativeness_warning': 'Third-party prefiltered 3-core subset, not a random sample of entire Amazon Reviews 2023',
    }
    AUDIT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print('=== PHASE 1: EXACT DEDUPLICATION ===')
    print(f'Raw reviews: {raw_count:,}')
    print(f'Exact duplicate rows removed: {duplicate_count:,}')
    print(f'Unique reviews kept: {cleaned_count:,}')
    print(f'Class balance after dedup: {dict(sorted(cleaned_ratings.items()))}')
    print(f'Clean data saved to: {OUTPUT}')
    print(f'Decision log saved to: {AUDIT}')
    if raw_count != 12219 or duplicate_count != 2027:
        print('NOTE: Counts differ from original quality_summary.json; check input file/version.')


if __name__ == '__main__':
    run()
