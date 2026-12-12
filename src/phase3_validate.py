"""Check the Phase 3 deliverables against labels, Train transforms and saved scores."""
import json
import re

import joblib
import numpy as np
import pandas as pd
import pymupdf
from sklearn.metrics import balanced_accuracy_score, f1_score
from threadpoolctl import threadpool_limits

from phase3_data import (
    CFG, COLUMNS, FIG, LOCAL, OUT, ROOT, STARS, fit_blocks, load_parts, matrix,
    require, transform, write_json,
)
from phase3_train import BUNDLE, PLAN, fingerprints, score
from phase3_metrics import metrics, text_overlap, f1_from_counts, by_product


def close(a, b):
    return np.allclose(a, b, rtol=0, atol=1e-10)


def validate():
    log = OUT / "final_validation.json"
    log.unlink(missing_ok=True)
    checks = []

    def check(condition, label):
        require(condition, label)
        checks.append(label)

    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    panel, controls = plan["panel"], plan["fixed_controls"]
    specs = panel | controls
    check(fingerprints() == plan["inputs_sha256_lf"], "Frozen input, manifest and code hashes")
    check(len(panel) == 12 and len(controls) == 3, "All panel members and fixed controls")
    grid = pd.read_csv(OUT / "validation_grid.csv")
    check(len(grid) == plan["candidates_scored"] == 397 and set(grid.model) == set(panel),
          "Complete validation search")
    for name, spec in panel.items():
        sub = grid[grid.model == name]
        best = sub.loc[sub.val_macro_f1.idxmax()]
        check(all(best[k] == v if isinstance(v, str) else close(best[k], v)
                  for k, v in spec.items()), f"Validation optimum: {name}")
    check(plan["winner"] == grid.loc[grid.val_macro_f1.idxmax(), "model"], "Selection by Validation")
    frames = load_parts(["train", "val", "test"])
    train, val, test = frames.values()
    check(set(train.item_id).isdisjoint(test.item_id) and set(val.item_id).isdisjoint(test.item_id),
          "Product-disjoint test")
    split = pd.read_csv(OUT / "split_summary.csv").set_index("split")
    for name, df in frames.items():
        s = split.loc[name]
        check([len(df), df.item_id.nunique(), int(sum(df.y == 0)), int(df.y.sum()), int(df.cue.sum())]
              == [s.n, s.products, s.lower, s.high, s.masked_rows], f"Counts and masking: {name}")
    check(all(STARS.sub("", t).strip() == "" for t in ("five stars", "4/5", "1-star", "★★")),
          "Explicit star cue masking")
    check(not set(COLUMNS) & {"item_id", "user_id", "rating", "average_rating", "rating_number",
                              "helpful_vote", "target_high_rating"}, "Structured feature exclusions")
    synthetic = " ".join(f"term{i}" for i in range(40))
    flags = text_overlap(pd.DataFrame({"review": [synthetic]}),
                         pd.DataFrame({"review": [synthetic, synthetic + " extra", "unrelated"]}))
    check(list(flags) == ["exact", "near", "clear"], "Exact and near-match detection")
    overlap = pd.read_csv(OUT / "overlap.csv")
    check(len(overlap) == 3 and (overlap.shared_products == 0).all(), "Overlap table")

    # Recreate transformations on training rows only. Evaluate no new candidate.
    bundle = joblib.load(BUNDLE)
    check(bundle["plan"] == plan, "Model bundle matches public lock")
    refit = fit_blocks(train)
    for name in ("review", "product"):
        saved = bundle["encoders"][name]
        check(refit[name].vocabulary_ == saved.vocabulary_ and close(refit[name].idf_, saved.idf_),
              f"Train vocabulary and IDF: {name}")
    struct = bundle["encoders"]["structured"]
    check(list(struct.feature_names_in_) == COLUMNS and
          close(refit["structured"].transform(train[COLUMNS]).toarray(),
                struct.transform(train[COLUMNS]).toarray()), "Train-only structured transformation")
    blocks = transform(bundle["encoders"], val)
    check({k: v.shape[1] for k, v in blocks.items()} == plan["block_sizes"], "Block dimensions")
    table = pd.read_csv(OUT / "benchmark.csv").set_index("model")
    check(table.index.is_unique and set(table.index) == set(specs), "All model rows")
    predictions = {}
    with np.load(LOCAL / "scores.npz") as scores:
        y = test.y.to_numpy()
        check(np.array_equal(y, scores["y"]), "Holdout label order")
        for name, spec in specs.items():
            x = matrix(blocks, spec["view"], spec["scale"])
            model = bundle["models"][name]
            pred_val = score(model, x) >= spec["threshold"]
            check(close(f1_score(val.y, pred_val, average="macro"), spec["val_macro_f1"]),
                  f"Reproduced validation score: {name}")
            pred = (scores[name] >= spec["threshold"]).astype(int)
            predictions[name] = pred
            row = table.loc[name]
            recomputed = metrics(y, pred, scores[name])
            check(all(close(row[k], v) for k, v in recomputed.items())
                  and close(balanced_accuracy_score(y, pred), row.balanced_accuracy)
                  and close(f1_score(y, pred, average="macro"), row.macro_f1)
                  and close(row.val_macro_f1, spec["val_macro_f1"]), f"Test metrics: {name}")

    ci = pd.read_csv(OUT / "intervals.csv", keep_default_na=False)
    check(len(ci) == 81 and (ci.ci_low <= ci.ci_high).all(), "Interval coverage and order")
    for row in ci.itertuples():
        ref = table.loc[row.reference, row.metric] if row.reference else 0
        require(close(row.estimate, table.loc[row.model, row.metric] - ref), "Wrong interval estimate")
    checks.append("All interval point estimates")
    # Independent check of a cluster bootstrap replicate, including repeated product draws.
    codes, products = pd.factorize(test.item_id)
    rng = np.random.default_rng(CFG["bootstrap"]["seed"])
    counts = rng.multinomial(len(products), np.full(len(products), 1/len(products)))
    a, b = CFG["primary_contrast"]
    for name in (a, b):
        pred = predictions[name]
        cm = counts @ by_product(y, pred, codes, len(products))
        check(close(f1_from_counts(cm[None, :])["macro_f1"][0],
                    f1_score(y, pred, average="macro", sample_weight=counts[codes])),
              f"Whole-product resampling: {name}")
    groups = pd.read_csv(OUT / "subgroups.csv")
    check(set(groups.dimension) == set(CFG["subgroups"]) and
          all(part.n.sum() == len(test) for label, part in groups.groupby("dimension")
              if label != "no_text_overlap") and close(groups.delta, groups[a] - groups[b]),
          "Subgroup coverage and paired differences")
    stars = pd.read_csv(OUT / "errors_by_star.csv")
    check(stars.n.sum() == len(y) and stars.selected_errors.sum() ==
          sum(predictions[plan["winner"]] != y) and
          stars.fixed_by_fusion.sum() + stars.broken_by_fusion.sum() ==
          sum(predictions[a] != predictions[b]), "Star errors and prediction flips")
    cases = pd.read_csv(OUT / "error_cases.csv")
    check(len(cases) == 15 and cases.case.is_unique and
          (cases.predicted_high != (cases.stars >= 4)).all(), "Ranked mistakes")
    for csv in OUT.glob("*.csv"):
        require(not (set(pd.read_csv(csv, nrows=0)) & {"text", "review", "user_id", "item_id",
                                                      "title", "product"}), f"Private field in {csv}")
    checks.append("No public row text or ID columns")

    report = (ROOT / "reports/phase3_report.md").read_text(encoding="utf-8")
    columns = ["val_macro_f1", "macro_f1", "balanced_accuracy", "accuracy", "roc_auc", "ap_lower"]
    for name in panel:
        line = " | ".join(f"{table.loc[name, c]:.4f}" for c in columns)
        require(line in report.replace("**", ""), f"Stale report row {name}")
    checks.append("All benchmark rows in Markdown")
    references = re.findall(r"\.\./figures/phase3/([A-Za-z0-9_]+\.png)", report)
    check(len(set(references)) == 5 and all((FIG / name).stat().st_size > 10000
                                             for name in references), "All five figures")
    with pymupdf.open(ROOT / "reports/phase3.pdf") as pdf:
        check(len(pdf) == 9 and all(len(p.get_text()) > 400 for p in pdf), "Nine populated pages")
        check(sum(len(p.get_images()) for p in pdf) == 5, "Five embedded charts")
        check(all(f"{table.loc[name, 'macro_f1']:.4f}" in pdf[3].get_text()
                  for name in panel), "Benchmark scores in PDF")
    write_json(log, {"status": "PASS", "checks_passed": len(checks), "checks": checks})
    print(f"PASS: {len(checks)} Phase 3 checks")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        validate()
