"""Fit Phase 4 models on Train, choose on Validation, write the public plan. Test is not read."""
from __future__ import annotations

import json
import warnings

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

import phase3_data as base
from phase3_data import CFG, META_PATH, REVIEWS_PATH, ROOT, SPLIT_PATH, digest, require, write_json
from phase4_data import CFG4, EMBED, LOCAL, OUT, Features, load, matrix
from phase4_text import annotate

PLAN = OUT / "frozen_plan.json"
BUNDLE = LOCAL / "models.joblib"
SOURCES = list(CFG4["blocks"])
GRID = CFG4["grid"]
VADER_GRID = [round(v, 2) for v in np.arange(-.5, .81, .05)]


def fingerprints():
    files = [ROOT / "configs/phase3.json", ROOT / "configs/phase4.json", SPLIT_PATH, REVIEWS_PATH,
             META_PATH, *[ROOT / f"src/{n}.py" for n in (
                 "phase2_preprocessing", "phase2_feature_engineering", "phase3_data",
                 "phase4_images", "phase4_data", "phase4_text", "phase4_train")]]
    with np.load(EMBED) as saved:  # rounded: harmless last-bit differences do not matter
        images = joblib.hash(np.round(saved["x"], 3) + 0.0)
    return {**{p.name: digest(p) for p in files}, "image_embeddings_rounded": images}


def logistic(C, weight="balanced"):
    return LogisticRegression(solver="liblinear", max_iter=2000, C=C, class_weight=weight,
                              random_state=CFG4["seed"])


def best_threshold(y, scores, grid):
    values = [f1_score(y, scores >= t, average="macro", labels=[0, 1], zero_division=0) for t in grid]
    i = int(np.argmax(values))  # first maximum, as in Phase 3
    return grid[i], float(values[i]), values


def logits(name, panel, models, blocks):
    """Log-odds of the high class. Its logistic transform equals predict_proba."""
    if name == "late":
        scaler, stacker = models["late"]
        inputs = np.column_stack([models[s].decision_function(blocks[s]) for s in SOURCES])
        return stacker.decision_function(scaler.transform(inputs))
    return models[name].decision_function(matrix(blocks, name, panel[name]["scale"]))


def tune_view(view, blocks, y, y_val):
    best, model, log = None, None, []
    scales = GRID["auxiliary_scales"] if len(CFG4["views"][view]) > 1 else [1.0]
    for scale in scales:
        for C in GRID["C"]:
            fitted = logistic(C).fit(matrix(blocks["train"], view, scale), y)
            scores = fitted.predict_proba(matrix(blocks["val"], view, scale))[:, 1]
            t, f, values = best_threshold(y_val, scores, GRID["thresholds"])
            log += [dict(model=view, C=C, scale=scale, threshold=a, val_macro_f1=b)
                    for a, b in zip(GRID["thresholds"], values)]
            if best is None or f > best["val_macro_f1"]:
                best, model = dict(view=view, C=C, scale=scale, threshold=t, val_macro_f1=f), fitted
    return view, best, model, log


def oof_fold(train, fit, held, choices):
    """Refit every transformation and history on the inner fold, then score its unseen products."""
    inner = train.iloc[fit].reset_index(drop=True)
    features = Features(inner)
    a, b = features.transform(inner), features.transform(train.iloc[held].reset_index(drop=True))
    return held, np.column_stack([logistic(choices[s]["C"]).fit(a[s], inner.y).decision_function(b[s])
                                  for s in SOURCES])


def text_variant(name, train, val):
    """One changed decision at a time. The operating threshold is chosen again on Validation."""
    options = dict(CFG["tfidf_shared"], **CFG["review_tfidf"])
    options["ngram_range"] = (1, 1) if name == "unigrams" else tuple(options["ngram_range"])
    options["stop_words"] = "english" if name == "stopwords_removed" else None
    column = name if name in ("title_only", "body_only", "stars_not_masked") else "review"
    cut = 3 if name == "target_1-2_vs_3-5" else 4
    fit = train[train.rating != 3] if name == "drop_3_star_training" else train
    encoder = TfidfVectorizer(**options)
    x, y = encoder.fit_transform(fit[column]), (fit.rating >= cut).astype(int)
    grid = GRID["thresholds"]
    if name == "linear_svm":
        models = [LinearSVC(C=c, class_weight="balanced", dual=True, max_iter=10000,
                            random_state=CFG4["seed"]) for c in CFG["models"]["SVM"]["C"]]
        grid = CFG["models"]["SVM"]["thresholds"]
    elif name == "complement_nb":
        models = [ComplementNB()]
    else:
        models = [logistic({"C=1": 1.0, "C=16": 16.0}.get(name, 4.0),
                           None if name == "unweighted_classes" else "balanced")]
    best = None
    for model in models:
        model.fit(x, y)
        z = encoder.transform(val[column])
        scores = model.decision_function(z) if name == "linear_svm" else model.predict_proba(z)[:, 1]
        t, f, _ = best_threshold((val.rating >= cut).astype(int), scores, grid)
        if best is None or f > best["val_macro_f1"]:
            best = dict(column=column, cut=cut, threshold=t, val_macro_f1=f, encoder=encoder, model=model)
    return name, best


def main():
    warnings.simplefilter("error", ConvergenceWarning)
    inputs = fingerprints()
    frames = load(["train", "val"])
    train, val = frames["train"], frames["val"]
    y, y_val = train.y.to_numpy(), val.y.to_numpy()
    features = Features(train)
    blocks = {k: features.transform(f) for k, f in frames.items()}
    panel, models, grid = {}, {}, []
    with Parallel(n_jobs=4) as pool:
        for view, best, model, log in pool(delayed(tune_view)(v, blocks, y, y_val) for v in CFG4["views"]):
            panel[view], models[view] = best, model
            grid += log
        # Late fusion: product-grouped out-of-fold scores train a five-input combiner.
        folds = list(GroupKFold(CFG4["stacking"]["folds"]).split(train, y, train.item_id))
        oof = np.empty((len(train), len(SOURCES)))
        for held, values in pool(delayed(oof_fold)(train, a, b, panel) for a, b in folds):
            oof[held] = values
        variants = dict(pool(delayed(text_variant)(n, train, val) for n in CFG4["sensitivity"]))
    scaler = StandardScaler().fit(oof)
    stacked = scaler.transform(np.column_stack(
        [models[s].decision_function(blocks["val"][s]) for s in SOURCES]))
    for C in CFG4["stacking"]["C"]:
        fitted = logistic(C).fit(scaler.transform(oof), y)
        t, f, values = best_threshold(y_val, fitted.predict_proba(stacked)[:, 1], GRID["thresholds"])
        grid += [dict(model="late", C=C, scale=1.0, threshold=a, val_macro_f1=b)
                 for a, b in zip(GRID["thresholds"], values)]
        if "late" not in panel or f > panel["late"]["val_macro_f1"]:
            panel["late"] = dict(view="late", C=C, scale=1.0, threshold=t, val_macro_f1=f)
            models["late"] = (scaler, fitted)

    phase3 = json.loads((ROOT / "reports/phase3/frozen_plan.json").read_text(encoding="utf-8"))
    old = phase3["panel"]["LR_text"]
    require(all(np.isclose(panel["text"][k], old[k]) for k in ("C", "threshold", "val_macro_f1")),
            "Text model must equal the Phase 3 selection")
    lexicon = annotate(val.review).sentiment.to_numpy()
    t, f, _ = best_threshold(y_val, lexicon, VADER_GRID)
    fusion = max(("all", "late"), key=lambda k: panel[k]["val_macro_f1"])
    calibration = {}
    for name in ("text", fusion):  # Platt scaling on Validation logits
        platt = LogisticRegression(C=1e6).fit(
            logits(name, panel, models, blocks["val"])[:, None], y_val)
        calibration[name] = dict(slope=round(float(platt.coef_[0, 0]), 6),
                                 intercept=round(float(platt.intercept_[0]), 6))
    plan = dict(inputs_sha256=inputs, protocol=CFG4["protocol"], settings_scored=len(grid),
                panel=panel, primary=[fusion, "text"],
                block_sizes={k: v.shape[1] for k, v in blocks["train"].items()},
                image_pca_variance=round(float(features.pca.explained_variance_ratio_.sum()), 6),
                late_weights=dict(zip(SOURCES, models["late"][1].coef_[0].round(6).tolist())),
                calibration=calibration,
                vader_baseline=dict(threshold=t, val_macro_f1=f),
                sensitivity={k: {a: v[a] for a in ("column", "cut", "threshold", "val_macro_f1")}
                             for k, v in variants.items()})
    plan = json.loads(json.dumps(plan))
    if PLAN.exists():
        previous = json.loads(PLAN.read_text(encoding="utf-8"))
        require(previous == plan, "Replication differs from the committed plan")
    pd.DataFrame(grid).to_csv(OUT / "validation_grid.csv", index=False, float_format="%.12g")
    write_json(PLAN, plan)
    joblib.dump(dict(plan=plan, features=features, models=models, variants=variants), BUNDLE, compress=3)
    print(pd.DataFrame(panel).T.drop(columns="view").to_string())
    print(json.dumps({k: plan[k] for k in ("primary", "late_weights", "calibration", "vader_baseline",
                                           "image_pca_variance", "block_sizes")}, indent=1))
    print(pd.DataFrame(plan["sensitivity"]).T.to_string())


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
