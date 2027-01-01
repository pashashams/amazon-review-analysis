"""Deterministic text changes and template sentences for behavioural tests. No labels are used."""
from __future__ import annotations

import re

import numpy as np

from phase5_encoder import CFG5

CONTRACTIONS = [(r"\bcan['’]t\b", "can not"), (r"\bwon['’]t\b", "will not"), (r"n['’]t\b", " not"),
                (r"['’]re\b", " are"), (r"['’]ve\b", " have"), (r"['’]ll\b", " will"), (r"\bi['’]m\b", "I am")]


def _typos(text, share, rng):
    words = text.split()
    for i, word in enumerate(words):
        if len(word) >= 4 and rng.random() < share:
            k = rng.integers(0, len(word) - 1)
            words[i] = word[:k] + word[k + 1] + word[k] + word[k + 2:]
    return " ".join(words)


def _drop(text, share, rng):
    words = text.split()
    kept = [w for w in words if rng.random() >= share]
    return " ".join(kept or words[:1])


def perturb(texts, name):
    rng = np.random.default_rng([CFG5["seed"], sum(map(ord, name))])
    if name in CFG5["appended"]:
        return [f"{t} {CFG5['appended'][name]}" for t in texts]
    kind, _, amount = name.rpartition("_")
    if kind == "typo":
        return [_typos(t, int(amount) / 100, rng) for t in texts]
    if kind == "drop_words":
        return [_drop(t, int(amount) / 100, rng) for t in texts]
    if name in ("first_50_words", "first_25_words"):
        return [" ".join(t.split()[:int(name.split("_")[1])]) for t in texts]
    if name == "no_punctuation":
        return [" ".join(re.sub(r"[^\w\s'’]", " ", t).lower().split()) for t in texts]
    if name == "expand_contractions":
        for pattern, new in CONTRACTIONS:
            texts = [re.sub(pattern, new, t, flags=re.I) for t in texts]
        return list(texts)
    raise ValueError(name)


def templates():
    """Short sentences with an unarguable label: 1 positive, 0 negative."""
    things = ["shampoo", "face cream", "nail polish", "hair brush", "lip balm", "serum", "razor", "mascara"]
    good, bad = ["great", "excellent", "wonderful", "amazing"], ["terrible", "awful", "horrible", "useless"]
    rows = []

    def add(test, pattern, words, label):
        rows.extend(dict(test=test, text=pattern.format(t=t, w=w), label=label) for t in things for w in words)

    add("plain", "This {t} is {w}.", good, 1)
    add("plain", "This {t} is {w}.", bad, 0)
    add("negated_positive", "This {t} is not {w} at all.", good, 0)
    add("negated_negative", "This {t} is not {w} at all.", bad, 1)
    add("turn_to_positive", "I expected this {t} to be {w}, but I love it.", bad, 1)
    add("turn_to_negative", "I expected this {t} to be {w}, but I hate it.", good, 0)
    add("other_product_negative", "My old {t} was {w}. This one is perfect.", bad, 1)
    add("other_product_positive", "My old {t} was {w}. This one is a waste of money.", good, 0)
    return rows
