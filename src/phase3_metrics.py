"""Review-weighted scores, with paired resampling of entire product groups."""
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.metrics import (
    auc, average_precision_score, confusion_matrix, precision_recall_curve,
    precision_recall_fscore_support, roc_auc_score,
)

from phase3_data import CFG, require
from phase2_feature_engineering import WORD


def metrics(y, predicted, scores):
    cm = confusion_matrix(y, predicted, labels=[0, 1])
    p, r, f, n = precision_recall_fscore_support(y, predicted, labels=[0, 1], zero_division=0)
    result = dict(n=len(y), n_lower=n[0], n_high=n[1], accuracy=cm.trace()/len(y),
                  macro_f1=f.mean(), balanced_accuracy=r.mean(),
                  c00=cm[0, 0], c01=cm[0, 1], c10=cm[1, 0], c11=cm[1, 1])
    for i, label in enumerate(("lower", "high")):
        binary = y == i
        oriented = scores if i else -scores
        precision, recall, _ = precision_recall_curve(binary, oriented)
        result.update({f"precision_{label}": p[i], f"recall_{label}": r[i],
                       f"f1_{label}": f[i], f"ap_{label}": average_precision_score(binary, oriented),
                       f"pr_auc_{label}": auc(recall, precision)})
    result["roc_auc"] = roc_auc_score(y, scores)
    return result


def f1_from_counts(cm):
    correct_low, miss_low, miss_high, correct_high = cm.T
    errors = miss_low + miss_high
    result = {}
    for name, correct in (("lower", correct_low), ("high", correct_high)):
        total = 2 * correct + errors
        result["f1_" + name] = np.divide(2 * correct, total,
                                         out=np.zeros(len(cm)), where=total > 0)
    result["macro_f1"] = (result["f1_lower"] + result["f1_high"]) / 2
    return result


def by_product(y, pred, group, n):
    cm = np.zeros((n, 4), dtype=np.int64)
    np.add.at(cm, (group, y * 2 + pred.astype(int)), 1)
    return cm


def bootstrap(frame, predictions):
    """Sample N products with replacement N times per replicate, shared across models."""
    cfg = CFG["bootstrap"]
    group, products = pd.factorize(frame[cfg["unit"]])
    n = len(products)
    rng = np.random.default_rng(cfg["seed"])
    counts = rng.multinomial(n, np.full(n, 1/n), size=cfg["repetitions"])
    y = frame.y.to_numpy()
    estimates, draws = {}, {}
    for name, pred in predictions.items():
        totals = by_product(y, pred, group, n)
        estimates[name] = f1_from_counts(totals.sum(axis=0, keepdims=True))
        draws[name] = f1_from_counts(counts @ totals)
    return estimates, draws


def intervals(frame, predictions, comparisons):
    estimates, draws = bootstrap(frame, predictions)
    tail = (1 - CFG["bootstrap"]["confidence"]) / 2
    rows = []
    for a, b in [(m, None) for m in predictions] + comparisons:
        for metric in ("macro_f1", "f1_lower", "f1_high"):
            point = estimates[a][metric][0]
            samples = draws[a][metric]
            if b:
                point -= estimates[b][metric][0]
                samples = samples - draws[b][metric]
            lo, hi = np.quantile(samples, [tail, 1-tail])
            rows.append(dict(model=a, reference=b or "", metric=metric, estimate=point,
                             ci_low=lo, ci_high=hi))
    return pd.DataFrame(rows)


def text_overlap(reference, target):
    """Exact token sequences at any length + near matches among longer reviews."""
    config = CFG["near_duplicate"]
    k, minimum = config["shingle_size"], config["min_words"]

    def fingerprint(text):
        tokens = WORD.findall(text.casefold())
        key = " ".join(tokens)
        if len(tokens) < minimum:
            return key, set()
        return key, {" ".join(tokens[i:i+k]) for i in range(len(tokens)-k+1)}

    keys, index, shingles = set(), defaultdict(list), []
    for i, text in enumerate(reference.review):
        key, parts = fingerprint(text)
        if key:
            keys.add(key)
        shingles.append(parts)
        for part in parts:
            index[part].append(i)
    flags = []
    for text in target.review:
        key, parts = fingerprint(text)
        if key in keys:
            flags.append("exact")
            continue
        candidates = {i for part in parts for i in index.get(part, ())}
        similar = any(len(parts & shingles[i]) / len(parts | shingles[i]) >= config["jaccard"]
                      for i in candidates)
        flags.append("near" if similar else "clear")
    return np.array(flags)


def diagnostics(frames):
    audit, exclusions = [], {}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        ref, target = frames[a], frames[b]
        overlap = text_overlap(ref, target)
        products = len(set(ref.item_id) & set(target.item_id))
        require(products == 0, "Product overlap")
        exclusions[b] = exclusions.get(b, False) | (overlap != "clear")
        audit.append(dict(reference=a, target=b, shared_products=products,
                          shared_users=len(set(ref.user_id) & set(target.user_id)),
                          exact_target_rows=int(sum(overlap == "exact")),
                          near_only_target_rows=int(sum(overlap == "near"))))
    return pd.DataFrame(audit), ~exclusions["test"]


def subgroup_table(train, test, clean, predictions, pair):
    groups = {
        "main_category": test.main_category,
        "price_available": test.price_missing.eq(0),
        "length_50_words": np.where(test.words < 50, "<50", ">=50"),
        "seen_user": test.user_id.isin(train.user_id),
        "rating_cue": test.cue,
        "contrast": test.review.str.contains(r"\b(?:but|however|although|yet|though)\b", case=False),
        "no_text_overlap": clean,
    }
    require(list(groups) == CFG["subgroups"], "Unexpected subgroup definition")
    rows = []
    a, b = pair
    for dimension, values in groups.items():
        for group in sorted(set(values)):
            if dimension == "no_text_overlap" and not group:
                continue
            mask = np.asarray(values == group)
            df = test[mask]
            preds = {k: p[mask] for k, p in predictions.items()}
            y = df.y.to_numpy()
            products = df.item_id.nunique()
            row = dict(dimension=dimension, group=str(group), n=len(df), products=products,
                       n_lower=int(sum(y == 0)), n_high=int(sum(y == 1)))
            for name, pred in preds.items():
                cm = confusion_matrix(y, pred, labels=[0, 1])
                row[name + "_errors"] = int(sum(y != pred))
                row[name + "_error_rate"] = (y != pred).mean()
                if min(cm.sum(axis=1)) > 0:
                    row[name] = f1_from_counts(cm.reshape(1, 4))["macro_f1"][0]
                    row[name + "_lower_recall"] = cm[0, 0] / cm[0].sum()
            if a in row:
                row["delta"] = row[a] - row[b]
                if products >= 10 and min(row["n_lower"], row["n_high"]) >= 10:
                    _, draws = bootstrap(df, {a: preds[a], b: preds[b]})
                    diff = draws[a]["macro_f1"] - draws[b]["macro_f1"]
                    row["ci_low"], row["ci_high"] = np.quantile(diff, [.025, .975])
            rows.append(row)
    return pd.DataFrame(rows)
