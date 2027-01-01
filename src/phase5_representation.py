"""What TF-IDF and a sentence embedding are each good for, and how much labelled data each needs.

Spaces and clusters use Train only. Validation supplies queries. Test is never read.
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import adjusted_rand_score, f1_score, normalized_mutual_info_score, silhouette_score
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from phase3_data import META_PATH, fit_blocks, records, transform
from phase4_data import load
from phase4_train import BUNDLE as BUNDLE4, logistic
from phase5_audit import product_type
from phase5_encoder import CFG5, OUT, encode
from phase5_train import PLAN

SEED = CFG5["seed"]
GRID = [2, 3, 4, 5, 6, 8, 10, 12]  # the Phase 2 grid


def clusters(x, k, seed=SEED, rows=None):
    model = MiniBatchKMeans(k, random_state=seed, n_init=10, batch_size=1024)
    return model.fit(x if rows is None else x[rows]).predict(x)


def neighbours(train_x, query_x, k=10):
    similarity = query_x @ train_x.T
    return np.argsort(-np.asarray(similarity), axis=1, kind="stable")[:, :k]


def compare(train, val, kinds):
    tfidf = joblib.load(BUNDLE4)["features"].sparse["review"]
    a, b = tfidf.transform(train.review), tfidf.transform(val.review)
    svd = TruncatedSVD(64, random_state=SEED).fit(a)
    spaces = {"TF-IDF": (normalize(svd.transform(a)), (a, b)),
              "MiniLM": (encode("minilm", train.review).astype(float), None)}
    val_vectors = encode("minilm", val.review).astype(float)
    rng = np.random.default_rng(SEED)
    sample = rng.choice(len(train), 2500, replace=False)
    activity = train.groupby("user_id").item_id.transform("size")
    summary, profiles, chosen = [], [], {}
    for name, (x, sparse_pair) in spaces.items():
        found = {k: clusters(x, k) for k in GRID}
        quality = {k: silhouette_score(x[sample], c[sample]) for k, c in found.items()}
        k = max(quality, key=quality.get)
        c = chosen[name] = found[k]
        seeds = [adjusted_rand_score(c, clusters(x, k, SEED + s)) for s in (10, 20, 30)]
        halves = [adjusted_rand_score(c, clusters(x, k, SEED, rng.choice(len(x), int(.8 * len(x)), replace=False)))
                  for _ in range(3)]
        near = (neighbours(sparse_pair[0].toarray(), sparse_pair[1].toarray()) if sparse_pair
                else neighbours(x, val_vectors))
        vote = train.y.to_numpy()[near].mean(axis=1)
        same_type = (train.type.to_numpy()[near] == val.type.to_numpy()[:, None]).mean()
        base_type = sum((train.type == t).mean() * (val.type == t).mean() for t in kinds)
        summary.append(dict(space=name, dimensions=8000 if sparse_pair else x.shape[1], k=k, silhouette=quality[k],
                            seed_ari=np.mean(seeds), subsample_ari=np.mean(halves),
                            nmi_type=normalized_mutual_info_score(train.type, c),
                            nmi_rating=normalized_mutual_info_score(train.y, c),
                            neighbour_same_type=same_type, chance_same_type=base_type,
                            neighbour_macro_f1=f1_score(val.y, vote >= train.y.mean(), average="macro")))
        centre = a.mean(axis=0).A1 if hasattr(a.mean(axis=0), "A1") else np.asarray(a.mean(axis=0)).ravel()
        words = np.array(tfidf.get_feature_names_out())
        for g in range(k):
            at = c == g
            lift = np.asarray(a[at].mean(axis=0)).ravel() - centre
            top = [w for w in words[np.argsort(-lift)] if " " not in w and len(w) > 2][:6]
            part = train[at]
            profiles.append(dict(space=name, cluster=g, reviews=int(at.sum()), terms=" ".join(top),
                                 main_type=part.type.value_counts().index[0],
                                 main_type_share=part.type.value_counts(normalize=True).iloc[0],
                                 low_share=1 - part.y.mean(), median_words=part.words.median(),
                                 verified_share=part.verified.mean(),
                                 active_user_share=float((activity[at] >= 10).mean())))
    summary[0]["ari_between_spaces"] = adjusted_rand_score(chosen["TF-IDF"], chosen["MiniLM"])
    pd.DataFrame(summary).to_csv(OUT / "text_spaces.csv", index=False, float_format="%.10g")
    pd.DataFrame(profiles).to_csv(OUT / "text_space_clusters.csv", index=False, float_format="%.10g")


def curve_point(train, val, x, z, share, draw, panel):
    rng = np.random.default_rng([SEED, draw])
    names = np.sort(train.item_id.unique())
    keep = train.item_id.isin(rng.permutation(names)[:max(1, int(round(share * len(names))))]).to_numpy()
    part = train[keep].reset_index(drop=True)
    encoder = fit_blocks(part)["review"]
    rows = []
    for name, a, b in (("text", encoder.transform(part.review), encoder.transform(val.review)), ("minilm", x[keep], z)):
        p = logistic(panel[name]["C"]).fit(a, part.y).predict_proba(b)[:, 1]
        rows.append(dict(model=name, share=share, draw=draw, reviews=len(part),
                         macro_f1=f1_score(val.y, p >= panel[name]["threshold"], average="macro")))
    return rows


def learning_curve(train, val):
    import json
    panel = json.loads(PLAN.read_text(encoding="utf-8"))["panel"]
    x, z = (encode("minilm", f.review).astype(float) for f in (train, val))
    spec = CFG5["learning_curve"]
    tasks = [(s, d) for s in spec["shares"] for d in range(spec["draws"] if s < 1 else 1)]
    rows = Parallel(n_jobs=4)(delayed(curve_point)(train, val, x, z, s, d, panel) for s, d in tasks)
    frame = pd.DataFrame([r for part in rows for r in part])
    table = frame.groupby(["model", "share"]).agg(reviews=("reviews", "mean"), draws=("draw", "size"),
                                                  macro_f1=("macro_f1", "mean"), sd=("macro_f1", "std")).reset_index()
    table.to_csv(OUT / "learning_curve.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    data = load(["train", "val"])
    titles = {m["item_id"]: product_type(m["title"]) for m in records(META_PATH)}
    for part in data.values():
        part["type"] = part.item_id.map(titles)
    with threadpool_limits(limits=4):
        compare(data["train"], data["val"], sorted(set(titles.values())))
    learning_curve(data["train"], data["val"])
    for table in ("text_spaces", "text_space_clusters", "learning_curve"):
        print(pd.read_csv(OUT / f"{table}.csv").round(3).to_string(index=False), "\n")
