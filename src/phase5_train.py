"""Strong pretrained baselines: fit on Train, choose on Validation, write the public plan. No Test."""
from __future__ import annotations

import json
import warnings

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from phase3_data import ROOT, digest, require, write_json
from phase4_data import load
from phase4_train import BUNDLE as BUNDLE4, PLAN as PLAN4, best_threshold, fingerprints as inputs4, logistic
from phase5_encoder import CFG5, LOCAL, OUT, encode, zero_shot

PLAN = OUT / "frozen_plan.json"
BUNDLE = LOCAL / "models.joblib"
GRID = CFG5["grid"]


def fingerprints():
    files = [ROOT / "configs/phase5.json", *[ROOT / f"src/{n}.py" for n in (
        "phase5_encoder", "phase5_train", "phase5_perturb")]]
    return {**inputs4(), **{p.name: digest(p) for p in files}}


def encoded(frame):
    return dict(minilm=encode("minilm", frame.review), starbert=encode("starbert", frame.review))


def add_blocks(blocks, vectors, center):
    """Same scale rule as Phase 4: unit row norm, or unit mean squared norm for dense inputs."""
    mean, sd = center
    stars = (vectors["starbert"] - mean) / sd / np.sqrt(5)
    return dict(blocks, minilm=sparse.csr_matrix(vectors["minilm"].astype(float)),
                starbert=sparse.csr_matrix(stars))


def matrix(blocks, view, scale):
    first, *others = CFG5["views"][view]
    return sparse.hstack([blocks[first], *(blocks[n] * scale for n in others)], format="csr")


def tune(view, blocks, y, y_val):
    best, model, log = None, None, []
    for scale in GRID["auxiliary_scales"] if len(CFG5["views"][view]) > 1 else [1.0]:
        for C in GRID["C"]:
            fitted = logistic(C).fit(matrix(blocks["train"], view, scale), y)
            p = fitted.predict_proba(matrix(blocks["val"], view, scale))[:, 1]
            t, f, values = best_threshold(y_val, p, GRID["thresholds"])
            log += [dict(model=view, C=C, scale=scale, threshold=a, val_macro_f1=b)
                    for a, b in zip(GRID["thresholds"], values)]
            if best is None or f > best["val_macro_f1"]:
                best, model = dict(C=C, scale=scale, threshold=t, val_macro_f1=f), fitted
    return view, best, model, log


def main():
    warnings.simplefilter("error", ConvergenceWarning)
    plan4, old = json.loads(PLAN4.read_text(encoding="utf-8")), joblib.load(BUNDLE4)
    require(old["plan"] == plan4, "Run phase4_train.py first")
    frames = load(["train", "val"])
    y, y_val = (frames[p].y.to_numpy() for p in ("train", "val"))
    vectors = {p: encoded(f) for p, f in frames.items()}
    stars = vectors["train"]["starbert"].astype(float)
    center = (stars.mean(axis=0), stars.std(axis=0))
    blocks = {p: add_blocks(old["features"].transform(f), vectors[p], center) for p, f in frames.items()}
    panel, models, grid = {}, {}, []
    for view, best, model, log in Parallel(n_jobs=4)(
            delayed(tune)(v, blocks, y, y_val) for v in CFG5["views"]):
        panel[view], models[view] = best, model
        grid += log
    direct = zero_shot(vectors["val"]["starbert"].astype(float))
    t, f, values = best_threshold(y_val, direct, GRID["thresholds"])
    panel["starbert_zero_shot"] = dict(C=None, scale=None, threshold=t, val_macro_f1=f)
    grid += [dict(model="starbert_zero_shot", C=None, scale=None, threshold=a, val_macro_f1=b)
             for a, b in zip(GRID["thresholds"], values)]
    for name in ("text", "all"):
        panel[name] = {k: plan4["panel"][name][k] for k in ("C", "scale", "threshold", "val_macro_f1")}
    winner = max(panel, key=lambda k: panel[k]["val_macro_f1"])

    def logit(name):
        if name == "starbert_zero_shot":
            return np.log(direct / (1 - direct))
        if name in ("text", "all"):
            from phase4_train import logits
            return logits(name, plan4["panel"], old["models"], blocks["val"])
        return models[name].decision_function(matrix(blocks["val"], name, panel[name]["scale"]))

    calibration = {}
    for name in dict.fromkeys(("text", winner)):  # Platt scaling on Validation, as in Phase 4
        platt = LogisticRegression(C=1e6).fit(logit(name)[:, None], y_val)
        calibration[name] = dict(slope=round(float(platt.coef_[0, 0]), 6),
                                 intercept=round(float(platt.intercept_[0]), 6))
    plan = dict(inputs_sha256=fingerprints(), protocol=CFG5["protocol"], settings_scored=len(grid),
                panel=panel, winner=winner, primary=[[winner, "text"], ["all+starbert", "text+starbert"]],
                calibration=calibration)
    plan = json.loads(json.dumps(plan))
    if PLAN.exists():
        require(json.loads(PLAN.read_text(encoding="utf-8")) == plan,
                "Replication differs from the committed plan")
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(grid).to_csv(OUT / "validation_grid.csv", index=False, float_format="%.12g")
    write_json(PLAN, plan)
    joblib.dump(dict(plan=plan, center=center, models=models), BUNDLE, compress=3)
    print(pd.DataFrame(panel).T.sort_values("val_macro_f1").to_string())
    print("Validation choice:", winner, calibration)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
