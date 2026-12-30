"""Score the committed Phase 4 plan on Test. Nothing is fitted or selected here."""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from phase3_data import CFG, require
from phase3_metrics import metrics
from phase4_data import CFG4, LOCAL, OUT, load
from phase4_metrics import contrast, draws, group_rates, interval
from phase4_text import annotate
from phase4_train import BUNDLE, PLAN, fingerprints, logits


def save(name, rows):
    pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False, float_format="%.10g")


def sensitivity(test, plan, variants):
    rows, scores, predictions = [], {}, {}
    for name, v in variants.items():
        x = v["encoder"].transform(test[v["column"]])
        s = v["model"].decision_function(x) if name == "linear_svm" else v["model"].predict_proba(x)[:, 1]
        scores[name], predictions[name] = s, (s >= v["threshold"]).astype(int)
    result = draws(test, scores, predictions)
    for name, v in variants.items():
        own = test.assign(y=(test.rating >= v["cut"]).astype(int))
        m = metrics(own.y.to_numpy(), predictions[name], scores[name])
        row = dict(variant=name, threshold=v["threshold"], val_macro_f1=v["val_macro_f1"],
                   **{k: m[k] for k in ("macro_f1", "recall_lower", "precision_lower", "roc_auc", "ap_lower")})
        if v["cut"] == 4:  # another target is another question, so no paired difference
            row["changed_predictions"] = float(np.mean(predictions[name] != predictions["reference"]))
            for item in contrast(result, name, "reference"):
                if item["metric"] == "macro_f1":
                    row.update(delta=item["estimate"], ci_low=item["ci_low"], ci_high=item["ci_high"])
        rows.append(row)
    ends = test[test.rating != 3]
    keep = (test.rating != 3).to_numpy()
    m = metrics(ends.y.to_numpy(), predictions["reference"][keep], scores["reference"][keep])
    rows.append(dict(variant="score_without_3_star_rows", threshold=variants["reference"]["threshold"],
                     **{k: m[k] for k in ("macro_f1", "recall_lower", "precision_lower", "roc_auc", "ap_lower")}))
    save("sensitivity", rows)


def threshold_curve(test, p):
    rows = []
    for t in np.round(np.arange(.20, .801, .05), 2):
        m = metrics(test.y.to_numpy(), (p >= t).astype(int), p)
        rows.append(dict(threshold=t, macro_f1=m["macro_f1"], recall_lower=m["recall_lower"],
                         precision_lower=m["precision_lower"], flagged_share=float(np.mean(p < t))))
    save("threshold_curve", rows)


def subgroups(test, prediction, has_history):
    """Two-level contrasts. The star-standardized gap gives each group the same rating mix."""
    contrast_word = test.review.str.contains(r"\b(?:but|however|although|yet|though)\b", case=False)
    groups = {
        "contrast_word": (contrast_word, "yes", "no"),
        "long_review": (test.words >= 50, ">=50 words", "<50 words"),
        "verified": (test.verified == 1, "verified", "not verified"),
        "user_history": (has_history, "has history", "no history"),
        "price": (test.price_missing == 0, "known", "missing"),
        "period": (test.year >= 2021, "2021-2023", "2004-2020"),
    }
    wrong = (prediction != test.y).to_numpy()
    low = (test.y == 0).to_numpy()
    mix = test.rating.value_counts(normalize=True)
    rows = []
    for name, (mask, a, b) in groups.items():
        mask = np.asarray(mask, dtype=bool)
        error = group_rates(test, wrong, {"a": mask, "b": ~mask})
        miss = group_rates(test, wrong, {"a": mask & low, "b": ~mask & low})
        standard = {"a": 0, "b": 0}
        for star, share in mix.items():
            at = (test.rating == star).to_numpy()
            part = group_rates(test, wrong, {"a": mask & at, "b": ~mask & at})
            for side in standard:
                standard[side] = standard[side] + share * part[side]
        gap, adjusted = interval(error["a"] - error["b"]), interval(standard["a"] - standard["b"])
        for side, label, sub in (("a", a, mask), ("b", b, ~mask)):
            y = test.y.to_numpy()[sub]
            m = metrics(y, prediction[sub], prediction[sub].astype(float))
            rows.append(dict(dimension=name, group=label, n=int(sub.sum()),
                             products=test.item_id[sub].nunique(), n_lower=int((y == 0).sum()),
                             share_3_4_star=float(test.rating[sub].isin([3, 4]).mean()),
                             macro_f1=m["macro_f1"], error_rate=error[side][0], miss_rate_lower=miss[side][0],
                             gap=gap["estimate"], gap_low=gap["ci_low"], gap_high=gap["ci_high"],
                             standardized_gap=adjusted["estimate"], standardized_low=adjusted["ci_low"],
                             standardized_high=adjusted["ci_high"]))
    save("subgroups", rows)


def calibration(test, z, plan):
    rows, bins = [], []
    for name, raw in z.items():
        c = plan["calibration"][name]
        for stage, p in (("raw", expit(raw)), ("platt", expit(c["slope"] * raw + c["intercept"]))):
            y = test.y.to_numpy()
            cells = np.minimum((p * 10).astype(int), 9)
            ece = 0
            for b in range(10):
                at = cells == b
                if at.any():
                    ece += at.mean() * abs(p[at].mean() - y[at].mean())
                    bins.append(dict(model=name, stage=stage, bin=b, n=int(at.sum()),
                                     mean_probability_high=p[at].mean(), observed_high=y[at].mean()))
            rows.append(dict(model=name, stage=stage, brier=float(np.mean((p - y) ** 2)), ece=float(ece),
                             mean_probability_high=float(p.mean()), observed_high=float(y.mean())))
    save("calibration", rows)
    save("reliability", bins)


def decision(test, z, plan, fixed):
    """Unit cost for reading one review in vain. Ratio R is the cost of one missed low rating."""
    y = test.y.to_numpy()
    p_low = {k: 1 - expit(plan["calibration"][k]["slope"] * raw + plan["calibration"][k]["intercept"])
             for k, raw in z.items()}
    rows, capacity = [], []
    for ratio in CFG4["decision"]["cost_ratios"]:
        rules = {"review_none": np.zeros(len(y), bool), "review_all": np.ones(len(y), bool),
                 "phase3_threshold": fixed == 0}
        rules.update({f"cost_rule_{k}": p >= 1 / (1 + ratio) for k, p in p_low.items()})
        cost = {k: ratio * ((y == 0) & ~flag) + ((y == 1) & flag) for k, flag in rules.items()}
        everyone = np.ones(len(y), bool)
        sample = {k: group_rates(test, v, {"x": everyone})["x"] * 1000 for k, v in cost.items()}
        naive = min(("review_none", "review_all"), key=lambda k: sample[k][0])
        for k, flag in rules.items():
            saving = interval(sample[naive] - sample[k])
            versus = interval(sample["phase3_threshold"] - sample[k])
            rows.append(dict(cost_ratio=ratio, rule=k, probability_cut=1 / (1 + ratio) if "cost" in k else None,
                             flagged=int(flag.sum()), missed_low=int(((y == 0) & ~flag).sum()),
                             needless=int(((y == 1) & flag).sum()), cost_per_1000=sample[k][0],
                             better_naive=naive, saving_per_1000=saving["estimate"],
                             saving_low=saving["ci_low"], saving_high=saving["ci_high"],
                             saving_vs_phase3=versus["estimate"], versus_low=versus["ci_low"],
                             versus_high=versus["ci_high"]))
    for k, p in p_low.items():
        order = np.argsort(-p, kind="stable")
        for share in CFG4["decision"]["capacity_shares"]:
            top = order[:int(round(share * len(y)))]
            found = int((y[top] == 0).sum())
            capacity.append(dict(model=k, capacity_share=share, reviewed=len(top), found_low=found,
                                 precision=found / len(top), recall=found / int((y == 0).sum()),
                                 random_expected=float(len(top) * (y == 0).mean())))
    save("decision", rows)
    save("capacity", capacity)


def main():
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    require(plan["inputs_sha256"] == fingerprints(), "Inputs or training code changed after the plan")
    bundle = joblib.load(BUNDLE)  # produced locally by phase4_train.py
    require(bundle["plan"] == plan, "Bundle differs from the public plan")
    test = load(["test"])["test"]
    blocks = bundle["features"].transform(test)
    panel, y = plan["panel"], test.y.to_numpy()
    z = {k: logits(k, panel, bundle["models"], blocks) for k in panel}
    scores = {k: expit(v) for k, v in z.items()}
    predictions = {k: (scores[k] >= panel[k]["threshold"]).astype(int) for k in panel}
    old = np.load(LOCAL.parent / "phase3/scores.npz")
    require(np.allclose(old["LR_text"], scores["text"], atol=1e-8), "Phase 3 text model not reproduced")
    predictions["majority"], scores["majority"] = np.ones(len(y), int), np.ones(len(y))
    notes = annotate(test.review)
    scores["vader"] = notes.sentiment.to_numpy()
    predictions["vader"] = (scores["vader"] >= plan["vader_baseline"]["threshold"]).astype(int)
    val = {k: panel[k]["val_macro_f1"] for k in panel} | {"vader": plan["vader_baseline"]["val_macro_f1"]}
    save("benchmark", [dict(model=k, val_macro_f1=val.get(k), **metrics(y, predictions[k], scores[k]))
                       for k in predictions])
    result = draws(test, scores, predictions)
    pairs = [(k, None) for k in result] + [(k, "text") for k in result if k not in ("text", "majority")]
    pairs += [("all", k) for k in panel if k.startswith("all-")]
    pairs += [("text+history", "text+history_nolabel")]
    save("intervals", [row for a, b in pairs for row in contrast(result, a, b)])

    has_history = blocks["history"].toarray()[:, 0] > 0
    chosen = {k: z[k] for k in plan["calibration"]}
    sensitivity(test, plan, bundle["variants"])
    threshold_curve(test, scores["text"])
    subgroups(test, predictions["text"], has_history)
    calibration(test, chosen, plan)
    decision(test, chosen, plan, predictions["text"])
    np.savez_compressed(LOCAL / "scores.npz", y=y, **{k.replace("+", "_and_"): v for k, v in scores.items()})
    table = pd.read_csv(OUT / "benchmark.csv")
    print(table[["model", "val_macro_f1", "macro_f1", "recall_lower", "precision_lower", "roc_auc",
                 "ap_lower"]].round(4).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
