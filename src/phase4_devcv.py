"""Repeated product-grouped CV on Train + Validation. Test is not read.

Every fold refits vocabulary, PCA, scalers, user history and classifiers. Settings are fixed in
configs/phase4.json, so this measures training-sample variability and not tuned performance.
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from phase4_data import CFG4, OUT, Features, load, matrix
from phase4_train import logistic

SPEC = CFG4["development_cv"]


def fold(data, repeat, number, fit, held):
    with threadpool_limits(limits=1):
        train, test = (data.iloc[i].reset_index(drop=True) for i in (fit, held))
        features = Features(train)
        a, b = features.transform(train), features.transform(test)
        rows = []
        for view in CFG4["views"]:
            model = logistic(SPEC["C"]).fit(matrix(a, view, SPEC["scale"]), train.y)
            p = model.predict_proba(matrix(b, view, SPEC["scale"]))[:, 1]
            rows.append(dict(repeat=repeat, fold=number, view=view, n=len(test),
                             macro_f1=f1_score(test.y, p >= SPEC["threshold"], average="macro"),
                             roc_auc=roc_auc_score(test.y, p),
                             ap_lower=average_precision_score(test.y == 0, -p)))
        return rows


def summary(scores):
    wide = scores.pivot(index=["repeat", "fold"], columns="view")
    k = SPEC["folds"]
    pairs = [(v, "text") for v in CFG4["views"] if v.startswith("text+") or v == "all"]
    pairs += [("all", v) for v in CFG4["views"] if v.startswith("all-")]
    rows = []
    for metric in ("macro_f1", "roc_auc", "ap_lower"):
        for a, b in pairs:
            d = wide[metric][a] - wide[metric][b]
            # Nadeau-Bengio variance correction: overlapping training folds are not independent.
            se = np.sqrt(d.var(ddof=1) * (1 / len(d) + 1 / (k - 1)))
            rows.append(dict(model=a, reference=b, metric=metric, mean_difference=d.mean(),
                             corrected_se=se, folds_positive=int((d > 0).sum()), folds=len(d)))
    return pd.DataFrame(rows)


def main():
    data = pd.concat(load(["train", "val"]).values(), ignore_index=True)
    jobs = []
    for repeat in range(SPEC["repeats"]):
        cv = StratifiedGroupKFold(SPEC["folds"], shuffle=True, random_state=CFG4["seed"] + repeat)
        jobs += [(repeat, i, a, b) for i, (a, b) in enumerate(cv.split(data, data.y, data.item_id))]
    rows = Parallel(n_jobs=5)(delayed(fold)(data, *job) for job in jobs)
    scores = pd.DataFrame([r for part in rows for r in part])
    scores.to_csv(OUT / "devcv_folds.csv", index=False, float_format="%.10g")
    table = summary(scores)
    table.to_csv(OUT / "devcv_ablation.csv", index=False, float_format="%.10g")
    print(scores.groupby("view")[["macro_f1", "roc_auc", "ap_lower"]].mean().round(4).to_string())
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
