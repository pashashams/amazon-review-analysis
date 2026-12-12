"""Phase 3 data contract. Reuse Phase 2 cleaning, never its fitted caches."""
from __future__ import annotations

import gzip
import hashlib
import json
import re
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, normalize

from phase2_preprocessing import (
    ROOT, REVIEWS_PATH, META_PATH, SPLIT_PATH, CATEGORICAL, NUMERIC,
    clean_category, parse_details, parse_price,
)
from phase2_feature_engineering import (
    clean_html_review, to_product_text, make_numeric_pipeline, word_count,
)

CONFIG = ROOT / "configs/phase3.json"
CFG = json.loads(CONFIG.read_text(encoding="utf-8"))
OUT = ROOT / "reports/phase3"
FIG = ROOT / "figures/phase3"
LOCAL = ROOT / "data/processed/phase3"
COLUMNS = CATEGORICAL + NUMERIC
# Suppress conspicuous numeric self-ratings without looking at the true rating.
NUMBER = r"(?:[0-5](?:[.][05])?|one|two|three|four|five|zero)"
STARS = re.compile(
    rf"\b{NUMBER}(?:\s+and\s+a\s+half)?(?:[\s‐‑–-]*stars?\b|"
    rf"\s*(?:/|out\s+of)\s*(?:5|five)\b(?:\s*stars?\b)?)|[★☆⭐]+", re.I
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    raw = gzip.open(path, "rb").read() if path.suffix == ".gz" else path.read_bytes()
    return hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()


def write_json(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def records(path):
    with gzip.open(path, "rt", encoding="utf-8") as src:
        for line in src:
            if line.strip():
                yield json.loads(line)


def load_parts(parts):
    """Read only requested rows into data frames. Other records supply keys/counts only."""
    require(digest(SPLIT_PATH) == CFG["split_sha256_lf"], "Changed Phase 1 split")
    split = pd.read_csv(SPLIT_PATH, dtype=str)
    require(split.item_id.is_unique and not split.isna().any().any(), "Invalid split keys")
    mapping = dict(zip(split.item_id, split.split))
    require(set(mapping.values()) == set(CFG["expected_reviews_products"]), "Bad split")
    require(set(parts) <= set(mapping.values()), "Unknown partition")
    counts = dict.fromkeys(mapping, 0)
    rows = []
    for r in records(REVIEWS_PATH):
        key = r["item_id"]
        counts[key] += 1
        part = mapping[key]
        if part not in parts:
            continue
        require(r["rating"] in (1, 2, 3, 4, 5), "Unexpected rating")
        raw = " ".join(clean_html_review(r[k]) for k in ("title", "text")).strip()
        text = " ".join(STARS.sub(" ", raw).split())
        rows.append(dict(item_id=key, split=part, rating=int(r["rating"]), user_id=r["user_id"],
                         review=text, cue=bool(STARS.search(raw)), words=word_count(text)))
    require(min(counts.values()) > 0, "Missing product reviews")
    for part, expected in CFG["expected_reviews_products"].items():
        keys = split.loc[split.split == part, "item_id"]
        require([sum(counts[k] for k in keys), len(keys)] == expected, f"Size drift: {part}")

    seen, products = set(), []
    for m in records(META_PATH):
        key = m["item_id"]
        require(key not in seen, "Many-to-many join")
        seen.add(key)
        if mapping[key] not in parts:
            continue
        details = parse_details(m["details"])
        price = parse_price(m["price"])
        cat = [m["main_category"], m["store"]] + [
            details.get(k) for k in ("Brand", "Item Form", "Skin Type", "Hair Type")]
        description = " ".join(clean_html_review(to_product_text(m[k]))
                               for k in ("title", "features", "description")).strip()
        products.append(dict(item_id=key, log_price=np.log1p(price),
                             price_missing=int(np.isnan(price)), product=description,
                             **dict(zip(CATEGORICAL, map(clean_category, cat), strict=True))))
    require(seen == set(mapping), "Source/split product mismatch")
    frame = pd.DataFrame(rows).merge(pd.DataFrame(products), on="item_id", how="left",
                                     validate="many_to_one", sort=False)
    frame["y"] = frame.rating.isin(CFG["target"]["high"]).astype(int)
    frames = {p: frame[frame.split == p].reset_index(drop=True) for p in parts}
    for a, b in combinations(parts, 2):
        require(set(frames[a].item_id).isdisjoint(frames[b].item_id), "Product leakage")
    return frames


def fit_blocks(train):
    shared = dict(CFG["tfidf_shared"])
    shared["ngram_range"] = tuple(shared["ngram_range"])
    encoders = {}
    for name in ("review", "product"):
        encoder = TfidfVectorizer(**shared, **CFG[f"{name}_tfidf"])
        encoders[name] = encoder.fit(train[name])
    structured = ColumnTransformer([
        ("category", OneHotEncoder(min_frequency=CFG["onehot_min_frequency"],
                                   handle_unknown="infrequent_if_exist"), CATEGORICAL),
        ("price", make_numeric_pipeline(), NUMERIC),
    ], sparse_threshold=1.0)
    encoders["structured"] = structured.fit(train[COLUMNS])
    return encoders


def transform(encoders, frame):
    result = {}
    for name, encoder in encoders.items():
        source = frame[COLUMNS] if name == "structured" else frame[name]
        x = sparse.csr_matrix(encoder.transform(source))
        require(x.shape[0] == len(frame) and np.isfinite(x.data).all(), f"Invalid {name}")
        result[name] = normalize(x, norm="l2", copy=False)
    return result


def matrix(blocks, view, scale):
    """The first block has unit weight. Each additional block has weight scale."""
    names = CFG["views"][view]
    if len(names) == 1:
        return blocks[names[0]]
    return sparse.hstack([blocks[names[0]], *(blocks[n] * scale for n in names[1:])],
                         format="csr")
