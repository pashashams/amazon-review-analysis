"""Check Phase 4 tables against labels, saved scores, the locked plan and the Persian report."""
import json
import re

import joblib
import numpy as np
import pandas as pd
import pymupdf
from scipy.special import expit
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from phase3_data import ROOT, require, write_json
from phase4_data import CFG4, DAY, FIG, LOCAL, OUT, history, load
from phase4_metrics import draws, product_draws
from phase4_train import BUNDLE, PLAN, fingerprints

PRIVATE = {"text", "review", "user_id", "item_id", "title", "product", "clause", "body"}


def close(a, b, tol=1e-8):
    return np.allclose(a, b, rtol=0, atol=tol)


def table(name):
    return pd.read_csv(OUT / f"{name}.csv")


def validate():
    log = OUT / "final_validation.json"
    log.unlink(missing_ok=True)
    checks = []

    def check(condition, label):
        require(bool(condition), label)
        checks.append(label)

    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    panel = plan["panel"]
    check(plan["inputs_sha256"] == fingerprints(), "Inputs, code and embeddings match the locked plan")
    check(joblib.load(BUNDLE)["plan"] == plan, "Local models belong to the locked plan")
    grid = table("validation_grid")
    check(len(grid) == plan["settings_scored"] and set(grid.model) == set(CFG4["views"]) | {"late"},
          "Complete validation search")
    check(all(close(grid[grid.model == k].val_macro_f1.max(), v["val_macro_f1"]) for k, v in panel.items()),
          "Every panel member is its validation optimum")
    old = json.loads((ROOT / "reports/phase3/frozen_plan.json").read_text(encoding="utf-8"))["panel"]["LR_text"]
    check(all(close(panel["text"][k], old[k]) for k in ("C", "threshold", "val_macro_f1")),
          "Text reference equals the Phase 3 selection")

    frames = load(["train", "val", "test"])
    train, test = frames["train"], frames["test"]
    items = {k: set(f.item_id) for k, f in frames.items()}
    check(not (items["train"] & items["test"] or items["val"] & items["test"] or items["train"] & items["val"]),
          "Products are disjoint")
    toy = pd.DataFrame(dict(user_id=["a", "a", "b"], timestamp=[DAY, 3 * DAY, DAY], rating=[1, 5, 4], y=[0, 1, 1]))
    probe = pd.DataFrame(dict(user_id=["a", "a", "a"], timestamp=[DAY, 2 * DAY, 9 * DAY]))
    check(close(np.expm1(history(probe, toy)[:, 1]), [0, 1, 2]), "History excludes same-time and later reviews")
    rows = np.random.default_rng(1).choice(len(test), 60, replace=False)
    past, base, k = history(test, train), train.rating.mean(), CFG4["history"]["smoothing"]
    ok = True
    for i in rows:
        q = test.iloc[i]
        seen = train[(train.user_id == q.user_id) & (train.timestamp < q.timestamp)]
        ok &= close(past[i, 1], np.log1p(len(seen)))
        ok &= close(past[i, 3], (seen.rating.sum() + k * base) / (len(seen) + k) - base)
    check(ok, "History of 60 test rows recomputed directly from Train")

    y, bench = test.y.to_numpy(), table("benchmark").set_index("model")
    with np.load(LOCAL / "scores.npz") as saved:
        scores = {n.replace("_and_", "+"): saved[n] for n in saved.files if n != "y"}
        check(np.array_equal(saved["y"], y), "Test label order")
    cut = {n: v["threshold"] for n, v in panel.items()} | {"vader": plan["vader_baseline"]["threshold"], "majority": .5}
    pred = {n: (s >= cut[n]).astype(int) for n, s in scores.items()}
    check(set(bench.index) == set(scores), "All models reported")
    check(all(close([bench.macro_f1[n], bench.roc_auc[n], bench.ap_lower[n]],
                    [f1_score(y, pred[n], average="macro"), roc_auc_score(y, s), average_precision_score(y == 0, -s)])
              for n, s in scores.items()), "Test metrics recomputed with scikit-learn")
    ci = pd.read_csv(OUT / "intervals.csv", keep_default_na=False)
    check(all(close(r.estimate, bench.loc[r.model, r.metric] - (bench.loc[r.reference, r.metric] if r.reference else 0))
              and r.ci_low <= r.ci_high for r in ci.itertuples()), "Interval estimates and order")
    group, counts = product_draws(test)
    one = draws(test, {"text": scores["text"]}, {"text": pred["text"]})["text"]
    w = counts[7][group]
    check(close([one["macro_f1"][8], one["roc_auc"][8], one["ap_lower"][8]],
                [f1_score(y, pred["text"], average="macro", sample_weight=w),
                 roc_auc_score(y, scores["text"], sample_weight=w),
                 average_precision_score(y == 0, -scores["text"], sample_weight=w)]),
          "Whole-product bootstrap draw recomputed")
    cv = table("devcv_folds")
    check(len(cv) == 20 * len(CFG4["views"]) and (cv.groupby(["repeat", "view"]).n.sum() == 8577).all(),
          "Repeated CV covers development rows only")

    s = table("sensitivity").set_index("variant")
    check(set(CFG4["sensitivity"]) < set(s.index) and close(s.macro_f1["reference"], bench.macro_f1["text"]),
          "All sensitivity variants and the reference")
    sub = table("subgroups")
    wrong = pred["text"] != y
    check((sub.groupby("dimension").n.sum() == len(test)).all() and
          all(close((g.n * g.error_rate).sum(), wrong.sum(), 1e-5) for _, g in sub.groupby("dimension")),
          "Subgroups partition Test and its errors")
    terms = table("global_terms")
    check(len(terms) == 30 and (terms.same_sign == 1).all(), "Thirty terms with stable signs")
    cases = table("cases")
    check(len(cases) == 8 and ((cases.text_score >= .45) == (cases.text_prediction == 1)).all(), "Eight cases")

    d, c = table("decision"), plan["calibration"]["text"]
    logit = np.log(scores["text"] / (1 - scores["text"]))
    low = 1 - expit(c["slope"] * logit + c["intercept"])
    ok = True
    for r in d[d.rule == "cost_rule_text"].itertuples():
        flag = low >= 1 / (1 + r.cost_ratio)
        missed, needless = ((y == 0) & ~flag).sum(), ((y == 1) & flag).sum()
        ok &= (r.missed_low, r.needless) == (missed, needless)
        ok &= close(r.cost_per_1000, 1000 * (r.cost_ratio * missed + needless) / len(y), 1e-5)
    check(ok, "Decision costs recomputed")
    periods = table("time_periods").groupby("sample").n.sum()
    check(periods["test"] == 1615 and periods["development"] == 8577, "Periods cover all rows")
    check(table("mismatch").groupby("sample").n.sum().tolist() == [8577, 1615], "Agreement groups cover all rows")

    for path in OUT.glob("*.csv"):
        frame = pd.read_csv(path)
        require(not set(frame.columns) & PRIVATE, f"Private column in {path.name}")
        longest = max((frame[x].astype(str).str.len().max() for x in frame), default=0)
        require(longest < 60, f"Long text in {path.name}")
    checks.append("No review text or identifiers in public tables")

    report = (ROOT / "reports/phase4_report.md").read_text(encoding="utf-8")
    plain = report.replace("**", "")
    for name in [n for n in panel if n not in ("all-catalog", "all-image", "all-history", "all-time",
                                               "text+history_nolabel")]:
        b = bench.loc[name]
        row = " | ".join(f"{v:.4f}" for v in (b.val_macro_f1, b.macro_f1, b.roc_auc, b.ap_lower))
        require(row in plain, f"Stale report row: {name}")
    for r in d[d.rule.isin(["phase3_threshold", "cost_rule_text"]) & d.cost_ratio.isin([2, 5, 10])].itertuples():
        require(f"{r.flagged} | {r.missed_low} | {r.needless} | {r.cost_per_1000:.1f}" in plain, "Stale decision row")
    for name in ("title_only", "stopwords_removed", "body_only", "unigrams", "linear_svm", "stars_not_masked"):
        require(f"{s.macro_f1[name]:.4f}" in plain, f"Stale sensitivity row: {name}")
    for value in sub.macro_f1[:8]:
        require(f"{value:.4f}" in plain, "Stale subgroup row")
    r = ci[(ci.model == "all") & (ci.reference == "text") & (ci.metric == "macro_f1")].iloc[0]
    require(f"[{r.ci_low:+.4f}, {r.ci_high:+.4f}]".replace("-", "−") in plain, "Stale primary interval")
    checks.append("Report tables match result files")
    figures = set(re.findall(r"figures/phase4/([\w]+\.png)", report))
    check(len(figures) == 9 and all((FIG / f).stat().st_size > 10000 for f in figures), "Nine figures")
    with pymupdf.open(ROOT / "reports/phase4.pdf") as pdf:
        check(len(pdf) == 12 and all(len(p.get_text()) > 400 for p in pdf)
              and sum(len(p.get_images()) for p in pdf) == 9, "Twelve populated pages with nine charts")
        check(all(f"{bench.macro_f1[n]:.4f}" in pdf[2].get_text() for n in ("text", "all", "late")), "Scores in PDF")
    write_json(log, dict(status="PASS", checks_passed=len(checks), checks=checks))
    print(f"PASS: {len(checks)} Phase 4 checks")


if __name__ == "__main__":
    validate()
