"""Corrected availability of every source, and whether gaps follow the type of product.

Phase 1 reported no usable pictures because its extractor missed a nested string. The `categories`
field is empty in this subset, so product type is a documented keyword proxy read from the title.
Star ratings are not used here.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from phase2_preprocessing import parse_details, parse_price
from phase3_data import META_PATH, REVIEWS_PATH, records
from phase4_images import EMBED, image_id
from phase5_encoder import CFG5, OUT

TYPES = {  # first match wins
    "hair": r"hair|wig|shampoo|conditioner|comb\b|curl|braid|scalp|beard|scrunchie|durag|headband",
    "nails": r"nail|manicure|pedicure|cuticle",
    "makeup": r"makeup|make up|\blips?\b|lipstick|lash|mascara|eye ?shadow|eyeliner|brow|foundation|blush"
              r"|concealer|cosmetic",
    "skin & body": r"skin|face|facial|serum|cream|lotion|mask|soap|body|bath|moistur|acne|sunscreen|cleans"
                   r"|spf|balm|\boil\b|deodorant",
    "fragrance": r"perfume|fragrance|cologne|eau de|scent",
}
PATTERNS = {k: re.compile(v, re.I) for k, v in TYPES.items()}


def product_type(title):
    return next((k for k, p in PATTERNS.items() if p.search(str(title or ""))), "other")


def products():
    with np.load(EMBED) as saved:
        picture = dict(zip(saved["items"], saved["available"]))
    rows = []
    for m in records(META_PATH):
        d = parse_details(m["details"])
        rows.append(dict(item_id=m["item_id"], type=product_type(m["title"]), main_category=m["main_category"],
                         price=not np.isnan(parse_price(m["price"])), image_url=image_id(m["images"]) is not None,
                         image=bool(picture[m["item_id"]]), store=bool(m["store"]), brand=bool(d.get("Brand")),
                         description=has_words(m["description"]), features=has_words(m["features"]),
                         category_label=has_words(m["categories"])))
    return pd.DataFrame(rows)


def has_words(value):
    return bool(re.search(r"\w", re.sub(r"[\[\]'\"]", "", str(value if value is not None else ""))))


def cramers_v(codes, flag):
    """Association between a group code and a yes/no flag: 0 is none, 1 is complete."""
    size = np.bincount(codes)
    hit = np.bincount(codes, weights=flag, minlength=len(size))
    share = flag.mean()
    if share in (0, 1):
        return 0.0
    expected = size * share
    chi2 = ((hit - expected) ** 2 / expected + (hit - expected) ** 2 / (size - expected)).sum()
    return float(np.sqrt(chi2 / len(codes)))


def outliers():
    """Values above the usual box-plot fence. They are counted and kept."""
    reviews = pd.DataFrame([dict(item_id=r["item_id"], user_id=r["user_id"], words=len(str(r["text"] or "").split()))
                            for r in records(REVIEWS_PATH)])
    values = {"words per review": reviews.words, "price of product (USD)":
              pd.Series([parse_price(m["price"]) for m in records(META_PATH)]).dropna(),
              "reviews per user": reviews.user_id.value_counts(), "reviews per product": reviews.item_id.value_counts()}
    rows = []
    for name, v in values.items():
        q1, median, q3 = v.quantile([.25, .5, .75])
        fence = q3 + 1.5 * (q3 - q1)
        rows.append(dict(variable=name, n=len(v), median=median, q3=q3, fence=fence, above_fence=int((v > fence).sum()),
                         share_pct=100 * (v > fence).mean(), largest=v.max()))
    pd.DataFrame(rows).to_csv(OUT / "outliers.csv", index=False, float_format="%.6g")


def main():
    outliers()
    items = products()
    reviews = pd.DataFrame([dict(item_id=r["item_id"], user_id=r["user_id"], timestamp=r["timestamp"],
                                 text=has_words(r["text"]), title=has_words(r["title"]))
                            for r in records(REVIEWS_PATH)])
    first = reviews.groupby("user_id").timestamp.transform("min")
    joined = reviews.merge(items, on="item_id", validate="many_to_one")
    names = ["price", "image_url", "image", "store", "brand", "description", "features", "category_label"]
    rows = [dict(source=c, reviews_pct=100 * v, products_pct=None) for c, v in
            (("review text", reviews.text.mean()), ("review title", reviews.title.mean()),
             ("star rating", 1.0), ("time", 1.0), ("earlier review by the user", (reviews.timestamp > first).mean()))]
    rows += [dict(source=c, reviews_pct=100 * joined[c].mean(), products_pct=100 * items[c].mean()) for c in names]
    pd.DataFrame(rows).to_csv(OUT / "modality_coverage.csv", index=False, float_format="%.6g")

    last = pd.to_datetime(reviews.groupby("item_id").timestamp.max(), unit="s").dt.year
    items["last_review"] = pd.cut(items.item_id.map(last), [0, 2019, 2020, 2021, 2023],
                                  labels=["to 2019", "2020", "2021", "2022-2023"]).astype(str)
    rng = np.random.default_rng(CFG5["seed"])
    tests, shares = [], []
    for by in ("type", "main_category", "last_review"):
        for c in ("price", "image", "brand", "description", "features"):
            flag, codes = items[c].to_numpy(dtype=float), pd.factorize(items[by])[0]
            seen = cramers_v(codes, flag)
            null = [cramers_v(codes, rng.permutation(flag)) for _ in range(1000)]
            tests.append(dict(grouping=by, source=c, cramers_v=seen,
                              permutation_p=(1 + sum(v >= seen for v in null)) / 1001))
        for g, part in items.groupby(by):
            shares.append(dict(grouping=by, group=g, products=len(part),
                               **{c: 100 * part[c].mean() for c in ("price", "image", "brand", "description",
                                                                     "features")}))
    pd.DataFrame(tests).to_csv(OUT / "missingness_tests.csv", index=False, float_format="%.6g")
    pd.DataFrame(shares).to_csv(OUT / "missingness_by_group.csv", index=False, float_format="%.6g")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    main()
    for name in ("outliers", "modality_coverage", "missingness_tests", "missingness_by_group"):
        print(pd.read_csv(OUT / f"{name}.csv").round(3).to_string(index=False), "\n")
