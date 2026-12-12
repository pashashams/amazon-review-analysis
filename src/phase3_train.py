"""Fit on Train, select on Validation and freeze the entire test panel."""
from __future__ import annotations

import json
import platform
import warnings
from importlib.metadata import version

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from phase3_data import (
    CFG, CONFIG, LOCAL, OUT, REVIEWS_PATH, META_PATH, SPLIT_PATH, ROOT,
    digest, load_parts, fit_blocks, transform, matrix, require, write_json,
)

PLAN = OUT / "frozen_plan.json"
BUNDLE = LOCAL / "models.joblib"


def fingerprints():
    files = [CONFIG, SPLIT_PATH, REVIEWS_PATH, META_PATH,
             *[ROOT / "src" / f"{name}.py" for name in (
                 "phase2_preprocessing", "phase2_feature_engineering",
                 "phase3_data", "phase3_train")]]
    return {p.name: digest(p) for p in files}


def candidates():
    yield "majority", "structured", 1.0, {}
    for family, grid in CFG["models"].items():
        for view, blocks in CFG["views"].items():
            if family != "LR" and view in CFG["lr_only"]:
                continue
            # ExtraTrees splits are invariant to positive rescaling.
            scales = CFG["auxiliary_scales"] if len(blocks) > 1 and family != "ET" else [1.0]
            key = "min_samples_leaf" if family == "ET" else "C"
            for scale in scales:
                for value in grid[key]:
                    yield family, view, scale, {key: value}


def estimator(family, params):
    if family == "majority":
        return DummyClassifier(strategy="most_frequent")
    common = dict(random_state=CFG["seed"], class_weight=CFG["class_weight"], **params)
    if family == "LR":
        return LogisticRegression(solver="liblinear", max_iter=2000, **common)
    if family == "SVM":
        return LinearSVC(dual=True, max_iter=10000, **common)
    return ExtraTreesClassifier(n_estimators=CFG["models"]["ET"]["n_estimators"],
                                n_jobs=2, max_features="sqrt", **common)


def score(model, x):
    require(list(model.classes_) == [0, 1], "Unexpected class order")
    values = (model.decision_function(x) if isinstance(model, LinearSVC)
              else model.predict_proba(x)[:, 1])
    require(np.isfinite(values).all(), "Non-finite scores")
    return values


def train():
    warnings.simplefilter("error", ConvergenceWarning)
    require(CFG["fit"] == "train" and CFG["selection"] == "val_macro_f1", "Wrong protocol")
    require(CFG["target"] == {"lower": [1, 2, 3], "high": [4, 5]}, "Changed target")
    inputs = fingerprints()
    frames = load_parts(["train", "val"])
    encoders = fit_blocks(frames["train"])
    blocks = {part: transform(encoders, df) for part, df in frames.items()}
    y, y_val = (frames[p].y.to_numpy() for p in ("train", "val"))
    chosen, models, history, controls = {}, {}, [], {}
    for family, view, scale, params in candidates():
        name = f"{family}_{view}" if family != "majority" else family
        model = estimator(family, params)
        model.fit(matrix(blocks["train"], view, scale), y)
        scores = score(model, matrix(blocks["val"], view, scale))
        thresholds = [0.5] if family == "majority" else CFG["models"][family]["thresholds"]
        for threshold in thresholds:
            val_f1 = f1_score(y_val, scores >= threshold, average="macro", labels=[0, 1],
                              zero_division=0)
            row = dict(model=name, view=view, scale=scale, **params, threshold=threshold,
                       val_macro_f1=float(val_f1))
            history.append(row)
            if name not in chosen or val_f1 > chosen[name]["val_macro_f1"]:
                chosen[name], models[name] = row, model
            fixed = CFG["fixed_lr_control"]
            if (family == "LR" and view in ("text", "fusion", "structured")
                    and params["C"] == fixed["C"] and threshold == fixed["threshold"]
                    and (view != "fusion" or scale == fixed["scale"])):
                label = "control_" + view
                controls[label], models[label] = dict(row, model=label), model
        print(name, params, scale, "best validation so far",
              round(chosen[name]["val_macro_f1"], 5), flush=True)

    winner = max(chosen, key=lambda n: chosen[n]["val_macro_f1"])
    plan = dict(inputs_sha256_lf=inputs, selection=CFG["selection"], winner=winner,
                block_sizes={k: v.shape[1] for k, v in blocks["train"].items()},
                candidates_scored=len(history), panel=chosen, fixed_controls=controls)
    # The public plan is an immutable check on replication, not a cache to overwrite.
    if PLAN.exists():
        require(plan == json.loads(PLAN.read_text(encoding="utf-8")),
                "Replication differs from the published lock. Check versions and inputs.")
    OUT.mkdir(exist_ok=True, parents=True)
    LOCAL.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(history).to_csv(OUT / "validation_grid.csv", index=False, float_format="%.12g")
    write_json(PLAN, plan)
    write_json(OUT / "environment.json", dict(python=platform.python_version(),
               packages={k: version(k) for k in ["numpy", "scipy", "pandas", "scikit-learn",
                                                  "joblib", "threadpoolctl", "matplotlib"]}))
    joblib.dump(dict(plan=plan, encoders=encoders, models=models), BUNDLE, compress=3)
    print(f"Frozen {len(chosen)} alternatives + {len(controls)} controls. Selected: {winner}")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        train()
