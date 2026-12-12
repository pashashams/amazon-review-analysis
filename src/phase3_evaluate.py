"""Evaluate the precommitted panel without fitting or tuning on the holdout."""
from __future__ import annotations

import json
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from phase3_data import CFG, LOCAL, OUT, load_parts, require, transform, matrix
from phase3_train import PLAN, BUNDLE, fingerprints, score
from phase3_metrics import metrics, intervals, diagnostics, subgroup_table


def save(name, rows):
    pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False, float_format="%.12g")


def split_summary(frames):
    rows = []
    for name, df in frames.items():
        rows.append(dict(split=name, n=len(df), products=df.item_id.nunique(),
                         lower=int(sum(df.y == 0)), high=int(sum(df.y == 1)),
                         share_high=df.y.mean(), price_missing=int(df.price_missing.sum()),
                         masked_rows=int(df.cue.sum()), empty_after_mask=int(df.review.eq("").sum())))
    return rows


def star_errors(test, predictions, winner, pair):
    rows = []
    for star in range(1, 6):
        mask = test.rating.to_numpy() == star
        y = test.y.to_numpy()[mask]
        result = dict(stars=star, n=len(y), selected_errors=int(sum(predictions[winner][mask] != y)))
        for name in predictions:
            result[name] = (predictions[name][mask] != y).mean()
        a, b = (predictions[name][mask] for name in pair)
        result["fixed_by_fusion"] = int(sum((a == y) & (b != y)))
        result["broken_by_fusion"] = int(sum((a != y) & (b == y)))
        rows.append(result)
    return rows


def cases(df, pred, scores, threshold):
    """Rank mistakes separately by true star. Public case numbers contain no row keys."""
    public, local = [], []
    for star in range(1, 6):
        rows = np.flatnonzero((df.rating.to_numpy() == star) & (df.y.to_numpy() != pred))
        order = rows[np.argsort(-np.abs(scores[rows] - threshold), kind="stable")]
        for rank, i in enumerate(order[:3], start=1):
            row = df.iloc[i]
            sample = dict(case=f"S{star}-{rank}", stars=star, predicted_high=int(pred[i]),
                          high_score=scores[i], distance=abs(scores[i]-threshold),
                          word_count=row.words, rating_cue=bool(row.cue))
            public.append(sample)
            local.append(dict(**sample, review=row.review))
    pd.DataFrame(local).to_csv(LOCAL / "cases_private.csv", index=False)
    return public


def evaluate():
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    require(plan["inputs_sha256_lf"] == fingerprints(), "Changed input or training code")
    # Only load files produced locally by phase3_train.py.
    bundle = joblib.load(BUNDLE)
    require(plan == bundle["plan"], "Model bundle differs from frozen plan")
    panel = plan["panel"]
    require(plan["winner"] == max(panel, key=lambda m: panel[m]["val_macro_f1"]),
            "Inconsistent selection")
    specs = {**panel, **plan["fixed_controls"]}
    require(set(specs) == set(bundle["models"]), "Incomplete panel")
    frames = load_parts(["train", "val", "test"])
    train, test = frames["train"], frames["test"]
    blocks = transform(bundle["encoders"], test)
    y = test.y.to_numpy()
    predictions, scores, results = {}, {}, []
    for name, row in specs.items():
        x = matrix(blocks, row["view"], row["scale"])
        scores[name] = score(bundle["models"][name], x)
        predictions[name] = (scores[name] >= row["threshold"]).astype(int)
        results.append(dict(model=name, role="tuned" if name in panel else "fixed",
                            val_macro_f1=row["val_macro_f1"],
                            **metrics(y, predictions[name], scores[name])))
    results[0]["role"] = "baseline"
    pair = CFG["primary_contrast"]
    comparisons = [(f"{f}_fusion", f"{f}_{base}") for f in ("LR", "SVM", "ET", "control")
                   for base in ("text", "structured")]
    comparisons += [("LR_extended", "LR_text"), ("LR_extended", "LR_fusion"),
                    ("LR_extended", "LR_product"), (plan["winner"], "majority")]
    ci = intervals(test, predictions, comparisons)
    overlap, clean = diagnostics(frames)
    sub = subgroup_table(train, test, clean, predictions, pair)
    selected = plan["winner"]
    save("benchmark", results)
    save("split_summary", split_summary(frames))
    save("overlap", overlap)
    save("intervals", ci)
    save("subgroups", sub)
    save("errors_by_star", star_errors(test, predictions, selected, pair))
    save("error_cases", cases(test, predictions[selected], scores[selected],
                             panel[selected]["threshold"]))
    # For local rendering and independent metric checks only. Do not publish row scores.
    np.savez_compressed(LOCAL / "scores.npz", y=y, **scores)
    print(pd.DataFrame(results)[["model", "macro_f1", "balanced_accuracy", "recall_lower",
                                "f1_lower", "f1_high", "roc_auc", "ap_lower"]].to_string(index=False))
    print(ci[(ci.reference != "") & (ci.metric == "macro_f1")].to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        evaluate()
