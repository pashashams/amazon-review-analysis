r"""Phase-1 text/character audit for deduplicated Amazon review sample.
No external Python packages. Counts only; does not print or persist review bodies.
Run from the repository root: python .\src\phase1_text_audit.py
"""
import gzip
import json
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REVIEWS = ROOT / 'data' / 'processed' / 'reviews_deduplicated.jsonl.gz'
OUTPUT = ROOT / 'reports' / 'phase1' / 'text_audit.json'

if not REVIEWS.is_file():
    raise FileNotFoundError(f'Processed reviews not found: {REVIEWS}')

stats = Counter()
script_counts = Counter()
non_ascii_chars = Counter()
lengths = []

def script_for(char):
    name = unicodedata.name(char, '')
    for script in ('LATIN', 'ARABIC', 'CYRILLIC', 'GREEK', 'HEBREW',
                   'DEVANAGARI', 'HIRAGANA', 'KATAKANA', 'HANGUL', 'CJK'):
        if script in name:
            return script
    return 'OTHER'

with gzip.open(REVIEWS, 'rt', encoding='utf-8') as fh:
    for lineno, line in enumerate(fh, start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        raw = row.get('text', '')
        text = raw if isinstance(raw, str) else ''
        stats['rows'] += 1
        words = text.split()
        nw = len(words)
        lengths.append(nw)
        if not text.strip():
            stats['empty_text'] += 1
        if 0 < nw <= 3:
            stats['short_1_to_3_words'] += 1
        if nw >= 500:
            stats['long_at_least_500_words'] += 1
        if nw >= 1000:
            stats['very_long_at_least_1000_words'] += 1
        if '\ufffd' in text:
            stats['rows_with_replacement_character'] += 1
        if any(ord(c) >= 128 for c in text):
            stats['rows_with_non_ascii_character'] += 1
        if any(unicodedata.category(c) == 'Cc' and c not in '\r\n\t' for c in text):
            stats['rows_with_unusual_control_character'] += 1
        if any(c in ('\u200b', '\u200c', '\u200d', '\ufeff') for c in text):
            stats['rows_with_zero_width_or_BOM_character'] += 1
        row_has_non_latin_letters = False
        for c in text:
            if ord(c) < 128:
                continue
            if unicodedata.category(c).startswith('L'):
                script = script_for(c)
                script_counts[script] += 1
                if script != 'LATIN':
                    row_has_non_latin_letters = True
            non_ascii_chars[c] += 1
        if row_has_non_latin_letters:
            stats['rows_with_non_latin_letters'] += 1

lengths.sort()
summary = {
    'source': 'data/processed/reviews_deduplicated.jsonl.gz',
    'record_count': stats['rows'],
    'empty_text': stats['empty_text'],
    'very_short_1_to_3_words': stats['short_1_to_3_words'],
    'long_at_least_500_words': stats['long_at_least_500_words'],
    'very_long_at_least_1000_words': stats['very_long_at_least_1000_words'],
    'rows_with_non_ascii_character': stats['rows_with_non_ascii_character'],
    'rows_with_non_latin_letters': stats['rows_with_non_latin_letters'],
    'rows_with_replacement_character': stats['rows_with_replacement_character'],
    'rows_with_unusual_control_character': stats['rows_with_unusual_control_character'],
    'rows_with_zero_width_or_BOM_character': stats['rows_with_zero_width_or_BOM_character'],
    'non_ascii_letter_script_character_counts': dict(script_counts.most_common()),
    'word_length_min': lengths[0] if lengths else None,
    'word_length_max': lengths[-1] if lengths else None,
    'limitations': [
        'Script identification uses Unicode character names and is not a language classifier.',
        'Non-ASCII does not imply corrupted data; punctuation and accented words may be legitimate.',
        'Text is counted using whitespace splitting.',
        'No raw user review text is stored in the generated report.',
    ],
}
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print('=== PHASE 1: TEXT CHARACTER AUDIT ===')
for key, val in summary.items():
    if isinstance(val,(int,float)):
        print(f'{key}: {val}')
print('Letter scripts (character counts):',summary['non_ascii_letter_script_character_counts'])
print('Saved:',OUTPUT)
