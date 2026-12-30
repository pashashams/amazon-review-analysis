"""Rule-based clause sentiment and aspects. Star ratings are never read here."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from phase4_images import CFG4

ASPECTS = {k: re.compile(rf"\b(?:{v})\b", re.I) for k, v in CFG4["aspects"].items()}
CLAUSE = re.compile(CFG4["clause_split"], re.I)


def clauses(text):
    return [c.strip() for c in CLAUSE.split(text) if c and re.search(r"\w", c)]


def _chunk(texts):
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    engine = SentimentIntensityAnalyzer()
    rows = []
    for text in texts:
        parts = clauses(text)
        scores = [engine.polarity_scores(c)["compound"] for c in parts]
        row = dict(sentiment=float(np.mean(scores)) if scores else 0.0, clauses=len(parts),
                   negative_clauses=sum(s <= -CFG4["sentiment_cutoff"] for s in scores))
        for name, pattern in ASPECTS.items():
            hit = [s for c, s in zip(parts, scores) if pattern.search(c)]
            row[name] = float(np.mean(hit)) if hit else np.nan
        rows.append(row)
    return rows


def annotate(texts, jobs=4):
    """Aspect columns hold mean clause sentiment, or missing when the aspect is not mentioned."""
    texts = list(texts)
    parts = [texts[i:i + 400] for i in range(0, len(texts), 400)]
    result = Parallel(n_jobs=jobs)(delayed(_chunk)(p) for p in parts)
    return pd.DataFrame([row for part in result for row in part])
