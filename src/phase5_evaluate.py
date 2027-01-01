"""Score the committed Phase 5 plan on Test. Nothing is fitted or selected here."""
from __future__ import annotations

import json
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from phase3_data import require
from phase3_metrics import metrics
from phase4_data import load
from phase4_metrics import contrast, draws, group_rates, interval
from phase4_train import BUNDLE as BUNDLE4, logits
from phase5_encoder import CFG5, LOCAL, OUT, encode, zero_shot
from phase5_perturb import perturb, templates
from phase5_train import BUNDLE, PLAN, add_blocks, encoded, fingerprints, matrix

KEYS = ("macro_f1", "recall_lower", "precision_lower", "f1_lower", "roc_auc", "ap_lower", "accuracy",
        "balanced_accuracy")


def save(name, rows):
    pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False, float_format="%.10g")


class Panel:
    """All fitted models behind one call: a frame in, P(4-5 stars) out."""

    def __init__(self):
        self.plan = json.loads(PLAN.read_text(encoding="utf-8"))
        require(self.plan["inputs_sha256"] == fingerprints(), "Inputs or training code changed after the plan")
        self.new, self.old = joblib.load(BUNDLE), joblib.load(BUNDLE4)  # both written locally by this project
        require(self.new["plan"] == self.plan, "Local models differ from the public plan")
        self.cut = {k: v["threshold"] for k, v in self.plan["panel"].items()}

    def blocks(self, frame, vectors):
        return add_blocks(self.old["features"].transform(frame), vectors, self.new["center"])

    def score(self, blocks, vectors):
        scores = {k: expit(logits(k, self.old["plan"]["panel"], self.old["models"], blocks))
                  for k in ("text", "all")}
        scores["starbert_zero_shot"] = zero_shot(vectors["starbert"].astype(float))
        for name, model in self.new["models"].items():
            x = matrix(blocks, name, self.plan["panel"][name]["scale"])
            scores[name] = model.predict_proba(x)[:, 1]
        return scores

    def decide(self, scores):
        return {k: (s >= self.cut[k]).astype(int) for k, s in scores.items()}


def benchmark(panel, test, scores, predictions):
    y = test.y.to_numpy()
    save("benchmark", [dict(model=k, val_macro_f1=panel.plan["panel"][k]["val_macro_f1"],
                            **{m: v for m, v in metrics(y, predictions[k], scores[k]).items()
                               if m in KEYS or m.startswith("c")}) for k in scores])
    result = draws(test, scores, predictions)
    pairs = [(k, None) for k in scores] + [(k, "text") for k in scores if k != "text"]
    pairs += [("all+starbert", "text+starbert"), ("text+starbert", "starbert_zero_shot"),
              ("all+starbert", "starbert_zero_shot")]
    save("intervals", [r for a, b in pairs for r in contrast(result, a, b)])


def contamination(panel, test, scores, predictions):
    """The star model was published on 2020-02-14, so later reviews cannot be in its training data."""
    release = pd.Timestamp(CFG5["encoders"]["starbert"]["weights_first_published"]).timestamp()
    rows = []
    for label, mask in (("before release", test.timestamp < release), ("after release", test.timestamp >= release)):
        part, at = test[mask].reset_index(drop=True), mask.to_numpy()
        names = ["text", "starbert_zero_shot", panel.plan["winner"]]
        names = list(dict.fromkeys(names))
        result = draws(part, {k: scores[k][at] for k in names}, {k: predictions[k][at] for k in names})
        for k in names:
            own = {r["metric"]: r for r in contrast(result, k)}
            gap = {r["metric"]: r for r in contrast(result, k, "text")} if k != "text" else {}
            for m in own:
                rows.append(dict(period=label, n=len(part), n_lower=int((part.y == 0).sum()), model=k, metric=m,
                                 estimate=own[m]["estimate"], ci_low=own[m]["ci_low"], ci_high=own[m]["ci_high"],
                                 gain=gap.get(m, {}).get("estimate"), gain_low=gap.get(m, {}).get("ci_low"),
                                 gain_high=gap.get(m, {}).get("ci_high")))
    save("starbert_release_check", rows)


def groups(panel, train, test, predictions):
    """Error rates in groups chosen before scoring: stars, users, length, contrast words, period."""
    contrast_word = test.review.str.contains(r"\b(?:but|however|although|yet|though)\b", case=False)
    masks = {f"{s} stars": test.rating == s for s in range(1, 6)}
    masks |= {"user seen in Train": test.user_id.isin(train.user_id),
              "new user": ~test.user_id.isin(train.user_id),
              "under 50 words": test.words < 50, "50 words or more": test.words >= 50,
              "contrast word": contrast_word, "no contrast word": ~contrast_word,
              "2004-2020": test.year <= 2020, "2021-2023": test.year >= 2021,
              "All Beauty": test.main_category == "All Beauty",
              "Premium Beauty": test.main_category != "All Beauty"}
    masks = {k: m.to_numpy() for k, m in masks.items()}
    names = list(dict.fromkeys(["text", "starbert_zero_shot", panel.plan["winner"]]))
    wrong = {k: (predictions[k] != test.y).to_numpy() for k in names}
    rates = {k: group_rates(test, wrong[k], masks) for k in names}
    rows = []
    for g, m in masks.items():
        for k in names:
            gap = interval(rates[k][g] - rates["text"][g]) if k != "text" else {}
            rows.append(dict(group=g, n=int(m.sum()), products=test.item_id[m].nunique(), model=k,
                             errors=int(wrong[k][m].sum()), **{"error_rate" if a == "estimate" else a: v
                                                               for a, v in interval(rates[k][g]).items()},
                             change=gap.get("estimate"), change_low=gap.get("ci_low"),
                             change_high=gap.get("ci_high")))
    save("groups", rows)


def decision(panel, test, scores, predictions):
    """Phase 4 cost rule on the calibrated scores of the text model and the selected model."""
    y, rows = test.y.to_numpy(), []
    low = {k: 1 - expit(c["slope"] * logit(np.clip(scores[k], 1e-12, 1 - 1e-12)) + c["intercept"])
           for k, c in panel.plan["calibration"].items()}
    everyone = np.ones(len(y), bool)
    for ratio in (2, 5, 10):
        flags = {k: p >= 1 / (1 + ratio) for k, p in low.items()}
        cost = {k: group_rates(test, ratio * ((y == 0) & ~f) + ((y == 1) & f), {"x": everyone})["x"] * 1000
                for k, f in flags.items()}
        for k, f in flags.items():
            saving = interval(cost["text"] - cost[k]) if k != "text" else {}
            rows.append(dict(cost_ratio=ratio, model=k, flagged=int(f.sum()), missed_low=int(((y == 0) & ~f).sum()),
                             needless=int(((y == 1) & f).sum()), cost_per_1000=cost[k][0],
                             saving=saving.get("estimate"), saving_low=saving.get("ci_low"),
                             saving_high=saving.get("ci_high")))
    save("decision", rows)
    prior = []
    for k in dict.fromkeys(["text", panel.plan["winner"]]):
        m = metrics(y, predictions[k], scores[k])
        hit, false = m["recall_lower"], m["c10"] / m["n_high"]
        for share in CFG5["prevalence"]:  # label shift: recall and false-alarm rate stay as on Test
            found, needless = share * hit, (1 - share) * false
            f_low = 2 * found / (share + found + needless)
            kept = 1 - share - needless
            f_high = 2 * kept / ((1 - share) + kept + share * (1 - hit))
            prior.append(dict(model=k, low_share=share, precision_lower=found / (found + needless),
                              flagged_share=found + needless, macro_f1=(f_low + f_high) / 2))
    save("prevalence_shift", prior)


def robustness(panel, test, scores, predictions):
    """Same reviews, changed text. Every non-text input stays as it was."""
    names = list(dict.fromkeys(["text", "minilm", "starbert_zero_shot", panel.plan["winner"]]))
    y, rows = test.y.to_numpy(), []
    for family, kinds in CFG5["perturbations"].items():
        for kind in kinds:
            changed = test.assign(review=perturb(test.review.tolist(), kind))
            vectors = encoded(changed)
            s = panel.score(panel.blocks(changed, vectors), vectors)
            p = panel.decide(s)
            both_s = {f"{k}|{w}": v[k] for k in names for w, v in (("old", scores), ("new", s))}
            both_p = {f"{k}|{w}": v[k] for k in names for w, v in (("old", predictions), ("new", p))}
            result = draws(test, both_s, both_p)
            for k in names:
                gap = {r["metric"]: r for r in contrast(result, f"{k}|new", f"{k}|old")}["macro_f1"]
                move, tolerance = s[k] - scores[k], CFG5["direction_tolerance"]
                wrong_way = {"add_negative": move > tolerance, "add_positive": move < -tolerance}.get(kind)
                rows.append(dict(family=family, change=kind, model=k, macro_f1=result[f"{k}|new"]["macro_f1"][0],
                                 delta=gap["estimate"], ci_low=gap["ci_low"], ci_high=gap["ci_high"],
                                 flipped=float(np.mean(p[k] != predictions[k])),
                                 left_queue=int(((predictions[k] == 0) & (p[k] == 1)).sum()),
                                 joined_queue=int(((predictions[k] == 1) & (p[k] == 0)).sum()),
                                 mean_shift=float(move.mean()),
                                 wrong_direction=None if wrong_way is None else float(wrong_way.mean())))
            print(f"  {kind} done", flush=True)
    save("robustness", rows)


def behaviour(panel):
    """Template sentences. Only models that need nothing but text can take part."""
    frame = pd.DataFrame(templates())
    vectors = encoded(frame.rename(columns={"text": "review"}))
    text = panel.old["features"].sparse["review"].transform(frame.text)
    s = {"text": panel.old["models"]["text"].predict_proba(text)[:, 1],
         "minilm": panel.new["models"]["minilm"].predict_proba(vectors["minilm"])[:, 1],
         "starbert_zero_shot": zero_shot(vectors["starbert"].astype(float))}
    rows = []
    for test, part in frame.groupby("test", sort=False):
        for k, v in s.items():
            rows.append(dict(test=test, model=k, sentences=len(part), expected_high=float(part.label.mean()),
                             failure_rate=float(np.mean((v[part.index] >= panel.cut[k]) != part.label))))
    save("behaviour", rows)


def missing_sources(panel, test, blocks, scores, predictions):
    """What the fitted five-source model does when one source is unavailable at scoring time."""
    s, p = {"all": scores["all"]}, {"all": predictions["all"]}
    for name in ("text", "catalog", "image", "history", "time"):
        gone = dict(blocks, **{name: blocks[name] * 0})
        s[name] = expit(logits("all", panel.old["plan"]["panel"], panel.old["models"], gone))
        p[name] = (s[name] >= panel.cut["all"]).astype(int)
    result = draws(test, s, p)
    save("missing_sources", [dict(r, model=r["model"]) for k in s if k != "all" for r in contrast(result, k, "all")]
         + contrast(result, "all"))


def main():
    panel = Panel()
    frames = load(["train", "test"])
    train, test = frames["train"], frames["test"]
    vectors = encoded(test)
    blocks = panel.blocks(test, vectors)
    scores = panel.score(blocks, vectors)
    predictions = panel.decide(scores)
    with np.load(LOCAL.parent / "phase4/scores.npz") as saved:
        require(all(np.allclose(saved[k], scores[k], atol=1e-8) for k in ("text", "all")),
                "Phase 4 scores were not reproduced")
    benchmark(panel, test, scores, predictions)
    contamination(panel, test, scores, predictions)
    groups(panel, train, test, predictions)
    decision(panel, test, scores, predictions)
    missing_sources(panel, test, blocks, scores, predictions)
    behaviour(panel)
    np.savez_compressed(LOCAL / "scores.npz", y=test.y.to_numpy(),
                        **{k.replace("+", "_and_"): v for k, v in scores.items()})
    print(pd.read_csv(OUT / "benchmark.csv")[["model", "val_macro_f1", "macro_f1", "recall_lower",
          "precision_lower", "roc_auc", "ap_lower"]].round(4).to_string(index=False), flush=True)
    if "--skip-robustness" not in sys.argv:
        robustness(panel, test, scores, predictions)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
