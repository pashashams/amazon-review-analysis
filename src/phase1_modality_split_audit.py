"""Phase 1: effective modality coverage and leakage-safe product split audit.

Run from project root:
    python src/phase1_modality_split_audit.py

Python 3.11 standard library only. Does not train models, alter raw/clean
reviews, or download product images. Saves a deterministic product split map
and descriptive reports. Dataset: third-party filtered Amazon All_Beauty sample.
"""
from collections import Counter, defaultdict
from pathlib import Path
import ast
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


def unpack(v):
    """Decode JSON / Python-repr strings used in third-party metadata.

    Example: a string "[]" represents no categories, while
    "['https://...']" represents a nonempty list. This function parses
    *data literals only* (ast.literal_eval), never evaluates code.
    """
    if not isinstance(v, str):
        return v
    s = v.strip()
    if s.lower() in ('', 'none', 'null', 'nan', 'n/a', 'na'):
        return None
    if not (s.startswith('[') and s.endswith(']') or
            s.startswith('{') and s.endswith('}') or
            s.startswith('(') and s.endswith(')')):
        return s
    for parser in (json.loads, ast.literal_eval):
        try:
            decoded = parser(s)
            if isinstance(decoded, (list, dict, tuple, str)):
                return decoded
        except (ValueError, SyntaxError, TypeError, json.JSONDecodeError):
            pass
    return s


def present(v, depth=0):
    """Effective nonempty value, including strings of serialized structures."""
    if depth > 12:
        return False
    v = unpack(v)
    if v is None:
        return False
    if isinstance(v, str):
        return v.strip().lower() not in ('', 'none', 'null', 'nan', 'n/a', '[]', '{}', '()')
    if isinstance(v, (list, tuple, dict)):
        values = v.values() if isinstance(v, dict) else v
        return any(present(x, depth + 1) for x in values)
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


# URLs may be nested in real lists/dicts OR stored as *strings containing*
# serialized lists/dicts, which the older detector missed.
_URL = re.compile(r'https?://[^\s\\"\'<>\[\](),;]+', re.IGNORECASE)


def has_image_url(obj, depth=0):
    """Detect HTTP(S) image references, not image downloads or valid pixels."""
    if depth > 12:
        return False
    obj = unpack(obj)
    if isinstance(obj, str):
        return bool(_URL.search(obj))
    if isinstance(obj, (list, tuple)):
        return any(has_image_url(v, depth + 1) for v in obj)
    if isinstance(obj, dict):
        return any(has_image_url(v, depth + 1) for v in obj.values())
    return False


def category_strings(obj, depth=0):
    if depth > 12:
        return
    obj = unpack(obj)
    if isinstance(obj, str):
        if present(obj):
            yield obj.strip()
    elif isinstance(obj, (list, tuple)):
        for x in obj:
            yield from category_strings(x, depth + 1)
    elif isinstance(obj, dict):
        for x in obj.values():
            yield from category_strings(x, depth + 1)


def normalized_category(value):
    x = unpack(value)
    return x.strip() if isinstance(x, str) and present(x) else 'Unknown'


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
        for val in category_strings(m.get('categories')):
            category_labels.add(val)
        flags = {f: valid_price(m.get(f)) if f == 'price' else present(m.get(f)) for f in fields}
        flags['image_url_reference'] = has_image_url(m.get('images'))
        flags['structured_product_info'] = any(flags[f] for f in ('store', 'categories', 'price'))
        present_by_product[item] = flags
        for field, yes in flags.items():
            coverage[field]['products'] += int(yes)

    by_category_reviews = defaultdict(lambda: Counter())
    by_category_products = defaultdict(lambda: Counter())
    for item, m in metadata.items():
        cat = normalized_category(m.get('main_category'))
        by_category_products[cat]['total'] += 1
        for f in ('price', 'categories', 'image_url_reference'):
            by_category_products[cat][f] += int(present_by_product[item][f])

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
        cat = normalized_category(metadata[item].get('main_category'))
        by_category_reviews[cat]['total'] += 1
        for f in ('price', 'categories', 'image_url_reference'):
            by_category_reviews[cat][f] += int(present_by_product[item][f])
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

    # Preserve an existing held-out test split. A changed assignment should
    # trigger investigation, not silently overwrite the previous split.
    split_file = CONFIG_DIR / 'product_group_split_v1.csv'
    if split_file.is_file():
        with split_file.open('r', newline='', encoding='utf-8-sig') as f:
            previous = {row['item_id']: row['split'] for row in csv.DictReader(f)}
        if previous != assignment:
            raise SystemExit('STOP: Saved product split differs from the proposed split. '
                             'Keep the original test split; investigate dataset/seed changes.')

    with split_file.open('w', newline='', encoding='utf-8-sig') as f:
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

    # Missingness by broad product category. A tiny subgroup is descriptive
    # only, and cannot support claims about systematic missingness.
    with (REPORT_DIR / 'modality_by_main_category.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(('main_category', 'products', 'reviews', 'product_price_pct',
                    'review_price_pct', 'product_image_url_pct', 'review_image_url_pct',
                    'product_categories_pct', 'review_categories_pct'))
        for cat in sorted(by_category_products):
            p = by_category_products[cat]
            r = by_category_reviews[cat]
            w.writerow((cat, p['total'], r['total'], pct(p['price'], p['total']),
                        pct(r['price'], r['total']),
                        pct(p['image_url_reference'], p['total']),
                        pct(r['image_url_reference'], r['total']),
                        pct(p['categories'], p['total']),
                        pct(r['categories'], r['total'])))

    summary = {
        'audit_version': '2.0-corrected-serialized-list-image-and-category-detection',
        'modality_by_main_category_file': 'reports/phase1/modality_by_main_category.csv',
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
            'Category presence reflects parsed nonempty category labels; a serialized empty list counts as missing.',
            'Missingness across broad main_category groups is descriptive and may be underpowered for small categories.',
            'The product-group split does not ensure disjoint users or chronological ordering.',
            'No text vectorizers, imputers, or models have been fitted; use train only for fitting.',
            'Validation/test labels are used only to document class balance, never to choose hyperparameters based on test performance.',
        ],
    }
    with (REPORT_DIR / 'modality_split_audit.json').open('w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
        f.write('\n')

    print('=== PHASE 1: CORRECTED MODALITY COVERAGE AUDIT (v2) ===')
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
    print('Saved:', REPORT_DIR / 'modality_by_main_category.csv')
    print('Saved:', CONFIG_DIR / 'product_group_split_v1.csv')
    print('NOTE: Only counts of image URL references are checked; images are not downloaded.')
    print('NOTE: Keep test data untouched for later evaluation.')


if __name__ == '__main__':
    main()
