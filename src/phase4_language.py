"""Aspects, text/star disagreement and change over time.

Descriptions use Train + Validation. Test repeats the main numbers and supplies model errors.
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

from phase4_data import CFG4, LOCAL, OUT, load
from phase4_metrics import group_rates, interval
from phase4_text import ASPECTS, annotate
from phase4_train import BUNDLE, PLAN

CUT = CFG4["sentiment_cutoff"]


def save(name, rows):
    pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False, float_format="%.10g")


def aspects(data):
    rows = []
    for part, df in data.items():
        low = 1 - df.y
        for name in ASPECTS:
            tone = df[name]
            rate = group_rates(df, low, {"neg": tone <= -CUT, "pos": tone >= CUT, "none": tone.isna()})
            gap = interval(rate["neg"] - rate["pos"])
            hit = tone.notna()
            rows.append(dict(sample=part, aspect=name, mentions=int(hit.sum()), mention_share=hit.mean(),
                             negative=int((tone <= -CUT).sum()), negative_share=(tone[hit] <= -CUT).mean(),
                             low_if_negative=rate["neg"][0], low_if_positive=rate["pos"][0],
                             low_if_absent=rate["none"][0], risk_difference=gap["estimate"],
                             ci_low=gap["ci_low"], ci_high=gap["ci_high"]))
    save("aspects", rows)
    dev = data["development"]
    save("aspect_by_star", [dict(aspect=a, stars=s, mentions=int(g[a].notna().sum()),
                                 mean_sentiment=g[a].mean(), mention_share=g[a].notna().mean())
                            for a in ASPECTS for s, g in dev.groupby("rating")])


def agreement(df):
    """Lexicon tone against stars. Three stars have no expected tone and stay separate."""
    tone, stars = df.sentiment, df.rating
    return np.select([(stars <= 2) & (tone >= CUT), (stars >= 4) & (tone <= -CUT), stars == 3],
                     ["positive_text_low_star", "negative_text_high_star", "three_star"], "consistent")


def mismatch(data):
    rows = []
    for part, df in data.items():
        kind = agreement(df)
        for name in ("consistent", "positive_text_low_star", "negative_text_high_star", "three_star"):
            at = kind == name
            row = dict(sample=part, kind=name, n=int(at.sum()), share=at.mean(),
                       median_words=df.words[at].median(),
                       mean_negative_clause_share=(df.negative_clauses / df.clauses.clip(lower=1))[at].mean())
            if "wrong" in df:
                row.update({f"model_error_{k}": v for k, v in interval(
                    group_rates(df, df.wrong, {"x": at})["x"]).items()})
            rows.append(row)
        by_star = df.groupby("rating").sentiment.agg(["size", "mean", "median"]).reset_index()
        by_star["non_negative_share"] = [(g.sentiment > -CUT).mean() for _, g in df.groupby("rating")]
        by_star.insert(0, "sample", part)
        by_star.to_csv(OUT / f"sentiment_by_star_{part}.csv", index=False, float_format="%.10g")
    save("mismatch", rows)


def over_time(data):
    rows, mention = [], []
    for part, df in data.items():
        for name, (a, b) in CFG4["periods"].items():
            at = df.year.between(a, b).to_numpy()
            g = df[at]
            row = dict(sample=part, period=name, n=len(g), products=g.item_id.nunique(),
                       **{f"low_{k}": v for k, v in interval(group_rates(df, 1 - df.y, {"x": at})["x"]).items()},
                       median_words=g.words.median(), mean_sentiment=g.sentiment.mean(),
                       verified_share=g.verified.mean())
            if "wrong" in df:
                row.update({f"error_{k}": v for k, v in interval(
                    group_rates(df, df.wrong, {"x": at})["x"]).items()})
            rows.append(row)
            if part == "development":
                mention += [dict(period=name, aspect=x, mention_share=g[x].notna().mean(),
                                 negative_share=(g[x].dropna() <= -CUT).mean()) for x in ASPECTS]
    save("time_periods", rows)
    save("time_aspects", mention)


def tenure(dev):
    """Order of a review within the same user, and the within-user change from first to later ones."""
    df = dev.sort_values(["user_id", "timestamp"], kind="stable")
    order = df.groupby("user_id").cumcount() + 1
    bins = pd.cut(order, [0, 1, 3, 10, 1000], labels=["1", "2-3", "4-10", "11+"])
    rows = []
    for label in bins.cat.categories:
        at = (bins == label).to_numpy()
        g = df[at]
        rows.append(dict(review_order=label, n=len(g), users=g.user_id.nunique(),
                         **{f"low_{k}": v for k, v in interval(group_rates(df, 1 - df.y, {"x": at})["x"]).items()},
                         median_words=g.words.median()))
    save("user_order", rows)


def language_change(dev):
    """Weighted log-odds of words with an informative Dirichlet prior, z-scored."""
    spec = CFG4["language_contrast"]
    early, late = (dev[dev.year.between(*spec[k])].review for k in ("early", "late"))
    counter = CountVectorizer(token_pattern=r"(?u)\b[^\W\d_]{3,}\b", min_df=5)
    counter.fit(pd.concat([early, late]))
    a, b = (np.asarray(counter.transform(t).sum(axis=0)).ravel().astype(float) for t in (early, late))
    documents = np.asarray((counter.transform(pd.concat([early, late])) > 0).sum(axis=0)).ravel()
    prior = spec["prior_scale"] * (a + b) / (a + b).sum()
    odds = [np.log((c + prior) / (c.sum() + prior.sum() - c - prior)) for c in (a, b)]
    z = (odds[1] - odds[0]) / np.sqrt(1 / (a + prior) + 1 / (b + prior))
    words = counter.get_feature_names_out()
    keep = documents >= spec["min_count"]
    order = [i for i in np.argsort(-z) if keep[i]]
    save("language_change", [dict(direction=d, word=words[i], z=z[i], early_per_10k=1e4 * a[i] / a.sum(),
                                  late_per_10k=1e4 * b[i] / b.sum(), reviews=int(documents[i]))
                             for d, pick in (("later", order[:12]), ("earlier", order[::-1][:12])) for i in pick])


def verified_association(dev):
    """Crude and stratified association. Adjustment for two observed variables is not identification."""
    df = dev.assign(length=pd.cut(dev.words, [-1, 25, 50, 100, 1e6], labels=False),
                    late=(dev.year >= 2021).astype(int) + (dev.year >= 2019))
    low, seen = (1 - df.y).to_numpy(), (df.verified == 1).to_numpy()
    crude = group_rates(df, low, {"a": seen, "b": ~seen})
    adjusted = 0
    for _, g in df.groupby(["length", "late"]):
        at = np.zeros(len(df), bool)
        at[df.index.get_indexer(g.index)] = True
        part = group_rates(df, low, {"a": seen & at, "b": ~seen & at})
        adjusted = adjusted + len(g) / len(df) * (part["a"] - part["b"])
    save("verified_association", [
        dict(estimate_type="crude", low_verified=crude["a"][0], low_not_verified=crude["b"][0],
             **interval(crude["a"] - crude["b"])),
        dict(estimate_type="length_and_period_standardized", **interval(adjusted))])


def main():
    cache = LOCAL / "annotations.joblib"
    frames = load(["train", "val", "test"])
    key = joblib.hash([CFG4["aspects"], CFG4["clause_split"], [f.review.tolist() for f in frames.values()]])
    if cache.exists() and joblib.load(cache)[0] == key:
        notes = joblib.load(cache)[1]
    else:
        notes = {k: annotate(f.review) for k, f in frames.items()}
        joblib.dump((key, notes), cache)
    full = {k: pd.concat([f, notes[k]], axis=1) for k, f in frames.items()}
    dev = pd.concat([full["train"], full["val"]], ignore_index=True)
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    model = joblib.load(BUNDLE)
    p = model["models"]["text"].predict_proba(
        model["features"].transform(frames["test"])["text"])[:, 1]
    test = full["test"].assign(wrong=(p >= plan["panel"]["text"]["threshold"]) != full["test"].y)
    data = {"development": dev, "test": test}
    aspects(data)
    mismatch(data)
    over_time(data)
    tenure(dev)
    language_change(dev)
    verified_association(dev)
    dev.assign(kind=agreement(dev)).drop(columns=["user_id", "item_id"]).to_pickle(LOCAL / "development_notes.pkl")
    for name in ("aspects", "mismatch", "time_periods", "user_order", "language_change",
                 "verified_association", "sentiment_by_star_development"):
        print(f"\n{name}\n", pd.read_csv(OUT / f"{name}.csv").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
