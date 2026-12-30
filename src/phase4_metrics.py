"""Paired whole-product bootstrap for threshold and ranking metrics, vectorized over draws."""
import numpy as np
import pandas as pd

from phase3_metrics import by_product, f1_from_counts
from phase4_images import CFG4

SPEC = CFG4["bootstrap"]
TAIL = [(1 - SPEC["confidence"]) / 2, (1 + SPEC["confidence"]) / 2]


def product_draws(frame):
    group, products = pd.factorize(frame[SPEC["unit"]])
    n = len(products)
    rng = np.random.default_rng(SPEC["seed"])
    return group, rng.multinomial(n, np.full(n, 1 / n), size=SPEC["repetitions"])


def ranking(y, scores, weights):
    """ROC-AUC and average precision for the lower class, for each weight row, with ties."""
    order = np.argsort(scores, kind="stable")
    starts = np.flatnonzero(np.r_[True, np.diff(scores[order]) != 0])
    w = weights[:, order].astype(float)
    low = np.add.reduceat(w * (y[order] == 0), starts, axis=1)
    high = np.add.reduceat(w * (y[order] == 1), starts, axis=1)
    low_seen, high_seen = low.cumsum(axis=1), high.cumsum(axis=1)
    total_low, total_high = low_seen[:, -1:], high_seen[:, -1:]
    auc = ((low_seen - low / 2) * high).sum(axis=1) / (total_low * total_high)[:, 0]
    seen = low_seen + high_seen
    precision = np.divide(low_seen, seen, out=np.zeros_like(seen), where=seen > 0)
    return dict(roc_auc=auc, ap_lower=(precision * low).sum(axis=1) / total_low[:, 0])


def draws(frame, scores, predictions):
    """Point estimates and bootstrap samples of all metrics. Draws are shared across models."""
    group, counts = product_draws(frame)
    y = frame.y.to_numpy()
    result = {}
    for name, pred in predictions.items():
        cm = by_product(y, pred, group, counts.shape[1])
        both = np.vstack([np.ones(counts.shape[1], dtype=int), counts])
        result[name] = {"macro_f1": f1_from_counts(both @ cm)["macro_f1"]}
        if name in scores:
            result[name].update(ranking(y, scores[name], both[:, group]))
    return result


def contrast(result, a, b=None):
    rows = []
    for metric, values in result[a].items():
        if b:
            if metric not in result[b]:
                continue
            values = values - result[b][metric]
        lo, hi = np.quantile(values[1:], TAIL)
        rows.append(dict(model=a, reference=b or "", metric=metric, estimate=values[0],
                         ci_low=lo, ci_high=hi))
    return rows


def group_rates(frame, event, masks):
    """Mean of a 0/1 event within each mask: point estimate first, then bootstrap draws."""
    group, counts = product_draws(frame)
    both = np.vstack([np.ones(counts.shape[1], dtype=int), counts])
    out = {}
    for name, mask in masks.items():
        mask = np.asarray(mask, dtype=bool)
        hit = np.bincount(group[mask], weights=np.asarray(event, float)[mask], minlength=counts.shape[1])
        size = np.bincount(group[mask], minlength=counts.shape[1])
        total = both @ size
        out[name] = np.divide(both @ hit, total, out=np.full(len(both), np.nan), where=total > 0)
    return out


def interval(values):
    lo, hi = np.nanquantile(values[1:], TAIL)
    return dict(estimate=values[0], ci_low=lo, ci_high=hi)
