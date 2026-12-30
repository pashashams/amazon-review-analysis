"""Explain the frozen text classifier and the early-fusion model. No choice depends on results."""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.special import expit
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from phase3_data import require
from phase4_data import CFG4, LOCAL, OUT, load, matrix
from phase4_train import BUNDLE, PLAN, SOURCES, logistic

SPEC = CFG4["explanation"]
HISTORY = ["has_history", "log_count", "log_days_since_last", "past_mean_star", "past_low_share"]


def save(name, rows):
    pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False, float_format="%.10g")


def refit(x, y, weight, C):
    with threadpool_limits(limits=1):
        return logistic(C).fit(x, y, sample_weight=weight).coef_[0]


def global_terms(train, val, x, z, model, names):
    """Coefficients, linear SHAP values on Validation, and whole-product refit stability."""
    weights = model.coef_[0]
    center = np.asarray(x.mean(axis=0)).ravel()
    # For a linear model with independent inputs, SHAP is w * (x - mean).
    shap = np.abs((z.toarray() - center) * weights).mean(axis=0)
    group, products = pd.factorize(train.item_id)
    rng = np.random.default_rng(CFG4["seed"])
    n = len(products)
    counts = rng.multinomial(n, np.full(n, 1 / n), size=SPEC["refits"])
    fits = np.array(Parallel(n_jobs=5)(delayed(refit)(x, train.y, c[group].astype(float), model.C)
                                       for c in counts))
    k = SPEC["top_terms"]
    order = np.argsort(weights)
    top = {"low": order[:k], "high": order[::-1][:k]}
    present = np.asarray((x > 0).sum(axis=0)).ravel()
    rows = []
    for side, index in top.items():
        for rank, j in enumerate(index, 1):
            lo, hi = np.quantile(fits[:, j], [.025, .975])
            rows.append(dict(direction=side, rank=rank, term=names[j], coefficient=weights[j],
                             refit_low=lo, refit_high=hi,
                             same_sign=float((np.sign(fits[:, j]) == np.sign(weights[j])).mean()),
                             train_reviews=int(present[j]), mean_abs_shap_val=shap[j]))
    save("global_terms", rows)
    save("global_shap", [dict(rank=r, term=names[j], mean_abs_shap_val=shap[j], coefficient=weights[j])
                         for r, j in enumerate(np.argsort(-shap)[:25], 1)])
    overlap = {}
    for side, index in top.items():
        sign = 1 if side == "low" else -1
        overlap[side] = float(np.mean([len(set(np.argsort(sign * f)[:k]) & set(index)) / k for f in fits]))
    return overlap


def permutation(frames, blocks, bundle, plan):
    """Permute one entire source across rows. Other sources stay in place."""
    rng, rows = np.random.default_rng(CFG4["seed"]), []

    def measure(view, data, y):
        spec = plan["panel"][view]
        p = expit(bundle["models"][view].decision_function(matrix(data, view, spec["scale"])))
        return roc_auc_score(y, p), f1_score(y, p >= spec["threshold"], average="macro")

    for part in ("val", "test"):
        data, y = blocks[part], frames[part].y.to_numpy()
        base = np.array(measure("all", data, y))
        tasks = [(s, "all", s, None) for s in SOURCES]
        tasks += [(f"history:{h}", "text+history", "history", i) for i, h in enumerate(HISTORY)]
        reference = {"all": base, "text+history": np.array(measure("text+history", data, y))}
        for label, view, block, column in tasks:
            drops = []
            for _ in range(SPEC["permutations"]):
                order = rng.permutation(len(y))
                if column is None:
                    changed = data[block][order]
                else:
                    dense = data[block].toarray()
                    dense[:, column] = dense[order, column]
                    changed = type(data[block])(dense)
                drops.append(reference[view] - measure(view, dict(data, **{block: changed}), y))
            drops = np.array(drops)
            rows.append(dict(split=part, model=view, permuted=label, auc_drop=drops[:, 0].mean(),
                             auc_drop_sd=drops[:, 0].std(ddof=1), macro_f1_drop=drops[:, 1].mean(),
                             macro_f1_drop_sd=drops[:, 1].std(ddof=1)))
    save("permutation_importance", rows)


def deletion(x, model, threshold):
    """Remove terms from the input, renormalize, and count changed decisions."""
    rng, weights = np.random.default_rng(CFG4["seed"]), model.coef_[0]
    p = model.predict_proba(x)[:, 1]
    side = np.where(p >= threshold, 1, -1)
    rows = []
    for k in SPEC["deletion_k"]:
        for method, repeats in (("largest_support", 1), ("random_terms", 20)):
            flips, changes = [], []
            for _ in range(repeats):
                y = x.copy()
                for i in range(x.shape[0]):
                    a, b = x.indptr[i], x.indptr[i + 1]
                    if method == "random_terms":
                        picked = rng.permutation(b - a)[:k]
                    else:
                        picked = np.argsort(-side[i] * weights[x.indices[a:b]] * x.data[a:b])[:k]
                    y.data[a + picked] = 0
                q = model.predict_proba(normalize(y))[:, 1]
                flips.append(np.mean((q >= threshold) != (p >= threshold)))
                changes.append(np.mean(np.abs(q - p)))
            rows.append(dict(terms_removed=k, method=method, changed_decisions=np.mean(flips),
                             mean_score_change=np.mean(changes)))
    save("deletion_test", rows)


def cases(test, blocks, train_blocks, bundle, plan, names):
    """Deterministic selection by margin, class and length. Text stays local."""
    text, full = bundle["models"]["text"], bundle["models"]["all"]
    spec, spec_all = plan["panel"]["text"], plan["panel"]["all"]
    p = text.predict_proba(blocks["text"])[:, 1]
    q = full.predict_proba(matrix(blocks, "all", spec_all["scale"]))[:, 1]
    y, margin = test.y.to_numpy(), p - spec["threshold"]
    hat, hat_all = (margin >= 0).astype(int), (q >= spec_all["threshold"]).astype(int)
    usable = test.words.between(*SPEC["case_words"]).to_numpy()

    def pick(mask, score):
        rows = np.flatnonzero(mask & usable)
        return int(rows[np.argsort(-score[rows], kind="stable")[0]])

    chosen = {
        "correct_low": pick((y == 0) & (hat == 0), -margin),
        "correct_high": pick((y == 1) & (hat == 1), margin),
        "missed_low": pick((y == 0) & (hat == 1), margin),
        "false_alarm": pick((y == 1) & (hat == 0), -margin),
        "borderline_low": pick(hat == 0, margin),
        "borderline_high": pick(hat == 1, -margin),
        "fusion_corrects": pick((hat != y) & (hat_all == y), np.abs(q - p)),
        "fusion_breaks": pick((hat == y) & (hat_all != y), np.abs(q - p)),
    }
    center = np.asarray(train_blocks["text"].mean(axis=0)).ravel() @ text.coef_[0]
    # Log-odds of the fusion model by source, relative to the average training review.
    parts, start = {}, 0
    for name in CFG4["views"]["all"]:
        width = blocks[name].shape[1]
        w = full.coef_[0][start:start + width] * (1 if name == "text" else spec_all["scale"])
        parts[name] = blocks[name] @ w - (train_blocks[name] @ w).mean()
        start += width
    public, terms, sources, private = [], [], [], []
    for case, i in chosen.items():
        row = blocks["text"][i]
        contribution = row.data * text.coef_[0][row.indices]
        public.append(dict(case=case, stars=int(test.rating[i]), words=int(test.words[i]),
                           text_score=p[i], text_threshold=spec["threshold"], text_prediction=int(hat[i]),
                           fusion_score=q[i], fusion_threshold=spec_all["threshold"],
                           fusion_prediction=int(hat_all[i])))
        for j in np.argsort(-np.abs(contribution))[:8]:
            terms.append(dict(case=case, term=names[row.indices[j]], contribution=contribution[j]))
        sources += [dict(case=case, source=s, contribution=v[i]) for s, v in parts.items()]
        private.append(dict(case=case, stars=int(test.rating[i]), review=test.review[i], score=p[i],
                            fusion=q[i], check=float(text.intercept_[0] + contribution.sum()), center=center))
        require(np.isclose(expit(private[-1]["check"]), p[i]), "Contributions do not add up")
    save("cases", public)
    save("case_terms", terms)
    save("case_sources", sources)
    pd.DataFrame(private).to_csv(LOCAL / "cases_private.csv", index=False, encoding="utf-8-sig")


def main():
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    bundle = joblib.load(BUNDLE)
    require(bundle["plan"] == plan, "Bundle differs from the public plan")
    frames = load(["train", "val", "test"])
    blocks = {k: bundle["features"].transform(f) for k, f in frames.items()}
    names = bundle["features"].sparse["review"].get_feature_names_out()
    model = bundle["models"]["text"]
    overlap = global_terms(frames["train"], frames["val"], blocks["train"]["text"],
                           blocks["val"]["text"], model, names)
    permutation(frames, blocks, bundle, plan)
    deletion(blocks["test"]["text"], model, plan["panel"]["text"]["threshold"])
    cases(frames["test"], blocks["test"], blocks["train"], bundle, plan, names)
    save("term_stability", [dict(direction=k, top_terms=SPEC["top_terms"], refits=SPEC["refits"],
                                 mean_overlap=v) for k, v in overlap.items()])
    for name in ("global_terms", "global_shap", "permutation_importance", "deletion_test", "cases"):
        print(f"\n{name}\n", pd.read_csv(OUT / f"{name}.csv").round(4).to_string(index=False))
    print(overlap)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
