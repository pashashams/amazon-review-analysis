"""Phase 1: effective modality coverage and leakage-safe product split audit.

Run from project root:
    python src/phase1_modality_split_audit.py

Python 3.11 standard library only. Does not train models, alter raw/clean
reviews, or download product images. Saves a deterministic product split map
and descriptive reports. Dataset: third-party filtered Amazon All_Beauty sample.
"""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import gzip
import hashlib
import json
import math
import re

ROOT = Path(__file__).resolve().parent.parent
REVIEWS = ROOT / 'data' / 'processed' / 'reviews_deduplicated.jsonl.gz'
METADATA = ROOT / 'data' / 'meta_sample.jsonl.gz'
REPORT_DIR = ROOT / 'reports' / 'phase1'
CONFIG_DIR = ROOT / 'configs'
SEED = 42


def read_rows(path):
    if not path.is_file():
        raise SystemExit(f'Missing file: {path}\nPlace the script under src/ and run it from project root.')
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f'Invalid JSON in {path.name} on line {line_no}: {exc}')
            if not isinstance(row, dict):
                raise SystemExit(f'Expected JSON object in {path.name} on line {line_no}')
            yield row


def product_id(row):
    value = row.get('item_id') or row.get('parent_asin')
    return str(value).strip() if value is not None else ''


def present(v):
    if v is None:
        return False
    if isinstance(v, str):
        return v.strip().lower() not in ('', 'none', 'null', 'nan', 'n/a')
    if isinstance(v, (list, tuple)):
        return any(present(x) for x in v)
    if isinstance(v, dict):
        return any(present(x) for x in v.values())
    if isinstance(v, float) and not math.isfinite(v):
        return False
    return True


def valid_price(v):
    if not present(v) or isinstance(v, bool):
        return False
    s = str(v).strip().replace(',', '')
    s = re.sub(r'^(?:USD\s*)?\$', '', s, flags=re.I)
    try:
        return math.isfinite(float(s)) and float(s) > 0
    except (ValueError, TypeError):
        return False


def has_image_url(obj):
    if isinstance(obj, str):
        return obj.lstrip().startswith(('http://', 'https://'))
    if isinstance(obj, list):
        return any(has_image_url(v) for v in obj)
    if isinstance(obj, dict):
        return any(has_image_url(v) for v in obj.values())
    return False


def pct(n, d):
    return round(100 * n / d, 2) if d else 0.0


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)

    metadata = {}
    for m in read_rows(METADATA):
        k = product_id(m)
        if k in metadata:
            raise SystemExit(f'Duplicate metadata product id: {k!r}; investigate first.')
        if k:
            metadata[k] = m
    if not metadata:
        raise SystemExit('Metadata input empty.')

    # This is deliberately an *effective* coverage check: empty lists and
    # dictionaries count as missing, unlike simple not-None checks.
    fields = ('title', 'store', 'main_category', 'categories', 'price',
              'features', 'description', 'details', 'images', 'videos')
    coverage = {field: {'products': 0, 'reviews': 0} for field in fields}
    coverage.update({
        'image_url_reference': {'products': 0, 'reviews': 0},
        'review_text': {'products': None, 'reviews': 0},
        'review_title': {'products': None, 'reviews': 0},
        'structured_product_info': {'products': 0, 'reviews': 0},
    })

    present_by_product = {}
    store_names = set()
    main_categories = set()
    category_labels = set()
    for item, m in metadata.items():
        if present(m.get('store')):
            store_names.add(str(m['store']).strip())
        if present(m.get('main_category')):
            main_categories.add(str(m['main_category']).strip())
        if isinstance(m.get('categories'), list):
            for val in m['categories']:
                if isinstance(val, str) and present(val):
                    category_labels.add(val.strip())
        flags = {f: valid_price(m.get(f)) if f == 'price' else present(m.get(f)) for f in fields}
        flags['image_url_reference'] = has_image_url(m.get('images'))
        flags['structured_product_info'] = any(flags[f] for f in ('store', 'categories', 'price'))
        present_by_product[item] = flags
        for field, yes in flags.items():
            coverage[field]['products'] += int(yes)

    reviews = 0
    group_rows = Counter()
    group_pos = Counter()
    group_users = defaultdict(set)
    text_missing = 0
    text_non_ascii = 0
    text_very_short = 0
    no_product = 0
    invalid_ratings = 0
    match_count = 0
    pos_total = 0
    for r in read_rows(REVIEWS):
        reviews += 1
        item = product_id(r)
        if not item:
            no_product += 1
            continue
        if item not in metadata:
            raise SystemExit(f'Review item {item!r} is not in metadata; investigate before splitting.')
        match_count += 1
        group_rows[item] += 1
        user = r.get('user_id')
        if present(user):
            group_users[item].add(str(user))

        try:
            rating = int(float(r.get('rating')))
            if float(r.get('rating')) != rating or rating not in (1,2,3,4,5):
                raise ValueError
        except (TypeError, ValueError):
            invalid_ratings += 1
            continue
        high = int(rating >= 4)
        pos_total += high
        group_pos[item] += high
        text = str(r.get('text') or '')
        if not text.strip():
            text_missing += 1
        if len(text.split()) < 5:
            text_very_short += 1
        if any(ord(ch) > 127 for ch in text):
            text_non_ascii += 1
        coverage['review_text']['reviews'] += int(bool(text.strip()))
        coverage['review_title']['reviews'] += int(present(r.get('title')))
        for f, has in present_by_product[item].items():
            coverage[f]['reviews'] += int(has)

    if not reviews or not group_rows:
        raise SystemExit('No usable review records. Check your cleaned data.')
    if no_product or invalid_ratings:
        raise SystemExit(f'Found {no_product} reviews with missing item_id and '
                         f'{invalid_ratings} invalid ratings; do not generate split yet.')

    # Split by *product IDs*, never by individual review rows. Hash order
    # is deterministic and independent of original input-file row order.
    items = sorted(group_rows, key=lambda item: hashlib.sha256(
        f'phase1|seed={SEED}|item={item}'.encode('utf-8')).hexdigest())
    n = len(items)
    train_n = int(n * 0.70)
    val_n = int(n * 0.15)
    assignment = {}
    for i, item in enumerate(items):
        assignment[item] = 'train' if i < train_n else ('val' if i < train_n + val_n else 'test')

    # Overview of label proportions and user overlaps; user-disjointness
    # is not guaranteed, because our goal is generalization to unseen items.
    names = ('train', 'val', 'test')
    split_stats = {name: {'products': 0, 'reviews': 0, 'high': 0, 'low': 0} for name in names}
    split_users = {name: set() for name in names}
    for item, name in assignment.items():
        st = split_stats[name]
        st['products'] += 1
        st['reviews'] += group_rows[item]
        st['high'] += group_pos[item]
        st['low'] += group_rows[item] - group_pos[item]
        split_users[name].update(group_users[item])
    for st in split_stats.values():
        st['review_pct'] = pct(st['reviews'], reviews)
        st['high_pct'] = pct(st['high'], st['reviews'])
    overlaps = {
        'train_val': len(split_users['train'] & split_users['val']),
        'train_test': len(split_users['train'] & split_users['test']),
        'val_test': len(split_users['val'] & split_users['test']),
    }

    with (CONFIG_DIR / 'product_group_split_v1.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(('item_id', 'split'))
        for item in sorted(assignment):
            w.writerow((item, assignment[item]))

    with (REPORT_DIR / 'modality_coverage.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(('field', 'available_products', 'products_total', 'products_pct',
                    'available_reviews', 'reviews_total', 'reviews_pct'))
        for field, v in coverage.items():
            w.writerow((field, '' if v['products'] is None else v['products'],
                        '' if v['products'] is None else len(metadata),
                        '' if v['products'] is None else pct(v['products'], len(metadata)),
                        v['reviews'], reviews, pct(v['reviews'], reviews)))

    summary = {
        'dataset_limitations': 'Third-party filtered sample; percentages are not representative of all Amazon reviews.',
        'source_review_file': str(REVIEWS.relative_to(ROOT)).replace('\\', '/'),
        'source_metadata_file': str(METADATA.relative_to(ROOT)).replace('\\', '/'),
        'review_rows': reviews,
        'product_groups': n,
        'metadata_products': len(metadata),
        'distinct_store_values': len(store_names),
        'distinct_main_category_values': len(main_categories),
        'distinct_nonempty_category_labels': len(category_labels),
        'matched_reviews': match_count,
        'target_definition': 'high = 1 if rating in {4,5}, else 0 for {1,2,3}',
        'majority_class_pct_on_full_cleaned_sample_reference_only': pct(pos_total, reviews),
        'empty_review_text': text_missing,
        'reviews_shorter_than_5_words': text_very_short,
        'reviews_with_non_ascii_characters': text_non_ascii,
        'non_ascii_is_not_a_language_detector': True,
        'modality_coverage': {
            f: {'available_products': v['products'], 'products_pct': (
                pct(v['products'], len(metadata)) if v['products'] is not None else None),
                'available_reviews': v['reviews'], 'reviews_pct': pct(v['reviews'], reviews)}
            for f, v in coverage.items()},
        'split_method': 'SHA256 ordering of unique item_id with seed=42, 70/15/15 by number of products',
        'seed': SEED,
        'split': split_stats,
        'user_overlap_between_splits': overlaps,
        'product_overlap_between_splits': 0,
        'leakage_exclusions': ['rating', 'average_rating', 'rating_number', 'helpful_vote',
                               'user_id as a model feature', 'item_id as a model feature'],
        'warnings': [
            'Image URL presence does not imply that an image can be downloaded or decoded.',
            'The product-group split does not ensure disjoint users or chronological ordering.',
            'No text vectorizers, imputers, or models have been fitted; use train only for fitting.',
            'Validation/test labels are used only to document class balance, never to choose hyperparameters based on test performance.',
        ],
    }
    with (REPORT_DIR / 'modality_split_audit.json').open('w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
        f.write('\n')

    print('=== PHASE 1: MODALITY COVERAGE & PRODUCT-DISJOINT SPLIT ===')
    print(f'Reviews: {reviews:,} | Unique products: {n:,} | Metadata matches: {match_count:,}')
    print(f'High class (4-5): {pos_total:,}/{reviews:,} = {pct(pos_total, reviews):.2f}%')
    print(f'Empty review text: {text_missing:,}')
    for f in ('review_text', 'store', 'categories', 'price', 'image_url_reference', 'structured_product_info'):
        s = coverage[f]
        print(f'{f}: {s["reviews"]:,}/{reviews:,} reviews ({pct(s["reviews"], reviews):.2f}%)')
    print(f'Distinct stores={len(store_names):,}; main_categories={len(main_categories):,}; category labels={len(category_labels):,}')
    print('Split (no product overlap):')
    for name in names:
        st = split_stats[name]
        print(f'  {name}: products={st["products"]:,}, reviews={st["reviews"]:,} '
              f'({st["review_pct"]:.2f}%), high={st["high_pct"]:.2f}%, '
              f'low={st["low"]:,}')
    print('User overlaps (expected; this is product-disjoint, not user-disjoint):', overlaps)
    print('Saved:', REPORT_DIR / 'modality_coverage.csv')
    print('Saved:', REPORT_DIR / 'modality_split_audit.json')
    print('Saved:', CONFIG_DIR / 'product_group_split_v1.csv')
    print('NOTE: Keep test data untouched for later evaluation.')


if __name__ == '__main__':
    main()
