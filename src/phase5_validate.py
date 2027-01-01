"""Check the final tables against labels, saved scores and the locked plan, then the report and the repository."""
from __future__ import annotations

import json
import re

import joblib
import numpy as np
import pandas as pd
import pymupdf
from scipy.special import expit
from sklearn.metrics import average_precision_score, f1_score, recall_score, roc_auc_score

from phase3_data import ROOT, META_PATH, REVIEWS_PATH, digest, records, require, write_json
from phase4_data import load
from phase4_metrics import draws, product_draws
from phase5_audit import cramers_v
from phase5_encoder import CFG5, FIG, LOCAL, OUT, zero_shot, encode
from phase5_errors import error_type, sample
from phase5_perturb import perturb, templates
from phase5_shift import development, fold_of
from phase5_train import BUNDLE, PLAN, fingerprints

PRIVATE = {"text", "review", "user_id", "item_id", "title", "product", "body"}
REPORT = OUT / "final_report.md"
SECTIONS = ["Abstract", "Problem Definition and Motivation", "Related Work", "Data and Data Quality",
            "Exploratory Analysis", "Methods", "Experimental Design", "Results",
            "Interpretability and Error Analysis", "Robustness / Sensitivity / Shift Analysis",
            "Ethics, Privacy and Governance", "Discussion", "Limitations", "Conclusion", "References",
            "Supplementary Material"]
NOTEBOOKS = ["01_data_and_eda.ipynb", "02_models_and_results.ipynb"]
LAYOUT = ["README.md", "PROJECT_CARD.md", "AI_USAGE.md", "requirements.txt", "configs/phase5.json",
          "configs/phase5_versions.txt", "data/README.md", "models/README.md", "src/run_all.py",
          *[f"reports/phase{i}.pdf" for i in (1, 2, 3, 4)], "reports/final/final_report.pdf",
          *[f"notebooks/{n}" for n in NOTEBOOKS]]


def close(a, b, tol=1e-8):
    return np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=0, atol=tol)


def table(name):
    return pd.read_csv(OUT / f"{name}.csv")


def model_checks(check):
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    panel, winner = plan["panel"], plan["winner"]
    check(plan["inputs_sha256"] == fingerprints(), "Inputs and training code match the locked plan")
    check(joblib.load(BUNDLE)["plan"] == plan, "Local models belong to the locked plan")
    for name, spec in CFG5["encoders"].items():
        import hashlib
        with (LOCAL / "encoders" / name / "model.onnx").open("rb") as src:
            check(hashlib.file_digest(src, "sha256").hexdigest() == spec["model_sha256"], f"Encoder hash: {name}")
    grid = table("validation_grid")
    check(len(grid) == plan["settings_scored"] and
          all(close(g.val_macro_f1.max(), panel[k]["val_macro_f1"]) for k, g in grid.groupby("model")),
          "Every pretrained model is its validation optimum")
    edges = [k for k in CFG5["views"] if panel[k]["C"] in (min(CFG5["grid"]["C"]), max(CFG5["grid"]["C"]))
             or panel[k]["threshold"] in (min(CFG5["grid"]["thresholds"]), max(CFG5["grid"]["thresholds"]))]
    check(not edges and winner == max(panel, key=lambda k: panel[k]["val_macro_f1"]),
          "Optima lie inside the grid and the winner is the validation best")
    old = json.loads((ROOT / "reports/phase4/frozen_plan.json").read_text(encoding="utf-8"))["panel"]
    check(all(close(panel[k][f], old[k][f]) for k in ("text", "all") for f in ("C", "threshold", "val_macro_f1")),
          "Reference models keep their Phase 3 and Phase 4 settings")
    return plan


def test_checks(check, plan):
    panel, winner = plan["panel"], plan["winner"]
    frames = load(["train", "val", "test"])
    train, test = frames["train"], frames["test"]
    items = [set(f.item_id) for f in frames.values()]
    check(not (items[0] & items[1] or items[0] & items[2] or items[1] & items[2]), "Products are disjoint")
    y = test.y.to_numpy()
    with np.load(LOCAL / "scores.npz") as saved:
        scores = {k.replace("_and_", "+"): saved[k] for k in saved.files if k != "y"}
        check(np.array_equal(saved["y"], y) and set(scores) == set(panel), "Test labels and model list")
    pred = {k: (s >= panel[k]["threshold"]).astype(int) for k, s in scores.items()}
    direct = zero_shot(encode("starbert", test.review).astype(float))
    check(close(direct, scores["starbert_zero_shot"]), "Released star model scored without project labels")
    bench = table("benchmark").set_index("model")
    check(all(close([bench.macro_f1[k], bench.recall_lower[k], bench.roc_auc[k], bench.ap_lower[k]],
                    [f1_score(y, pred[k], average="macro"), recall_score(y, pred[k], pos_label=0),
                     roc_auc_score(y, s), average_precision_score(y == 0, -s)]) for k, s in scores.items()),
          "Test metrics recomputed with scikit-learn")
    earlier = pd.read_csv(ROOT / "reports/phase4/benchmark.csv").set_index("model")
    check(all(close(bench.loc[k, m], earlier.loc[k, m]) for k in ("text", "all") for m in ("macro_f1", "roc_auc")),
          "Phase 4 Test results reproduced")
    ci = pd.read_csv(OUT / "intervals.csv", keep_default_na=False)
    check(all(close(r.estimate, bench.loc[r.model, r.metric] - (bench.loc[r.reference, r.metric] if r.reference else 0))
              and float(r.ci_low) <= float(r.ci_high) for r in ci.itertuples()), "Interval estimates and order")
    group, counts = product_draws(test)
    one, w = draws(test, {winner: scores[winner]}, {winner: pred[winner]})[winner], counts[11][group]
    check(close([one["macro_f1"][12], one["roc_auc"][12]],
                [f1_score(y, pred[winner], average="macro", sample_weight=w),
                 roc_auc_score(y, scores[winner], sample_weight=w)]), "Whole-product bootstrap draw recomputed")

    release = pd.Timestamp(CFG5["encoders"]["starbert"]["weights_first_published"]).timestamp()
    late = (test.timestamp >= release).to_numpy()
    rows = table("starbert_release_check")
    at = rows[(rows.period == "after release") & (rows.model == winner) & (rows.metric == "macro_f1")].iloc[0]
    check(at.n == late.sum() and rows.groupby("period").n.first().sum() == len(y) and
          close(at.estimate, f1_score(y[late], pred[winner][late], average="macro")),
          "Reviews written after the star model was released")
    g = table("groups")
    stars = g[g.group.str.endswith(" stars")]
    check((stars.groupby("model").n.sum() == len(y)).all() and
          all(part.errors.sum() == (pred[k] != y).sum() for k, part in stars.groupby("model")),
          "Star groups partition Test and its errors")
    d, ok = table("decision"), True
    for r in d.itertuples():
        c, s = plan["calibration"][r.model], np.clip(scores[r.model], 1e-12, 1 - 1e-12)
        flag = 1 - expit(c["slope"] * np.log(s / (1 - s)) + c["intercept"]) >= 1 / (1 + r.cost_ratio)
        missed, needless = ((y == 0) & ~flag).sum(), ((y == 1) & flag).sum()
        ok &= (r.missed_low, r.needless) == (missed, needless)
        ok &= close(r.cost_per_1000, 1000 * (r.cost_ratio * missed + needless) / len(y), 1e-5)
    check(ok, "Decision costs recomputed")
    share, prior = (y == 0).mean(), table("prevalence_shift")
    for k, part in prior.groupby("model"):
        hit, false = ((pred[k] == 0) & (y == 0)).sum() / (y == 0).sum(), ((pred[k] == 0) & (y == 1)).sum() / (y == 1).sum()
        ok &= close(part.flagged_share, part.low_share * hit + (1 - part.low_share) * false)
        ok &= abs(np.interp(share, part.low_share, part.macro_f1) - bench.macro_f1[k]) < 2e-3
    check(ok, "Prevalence scenarios follow from the Test confusion matrix")
    return train, test, scores, pred, bench


def shift_checks(check, test):
    data = development()
    require(len(data) == 8577 and not set(data.item_id) & set(test.item_id), "Development rows exclude Test products")
    overlap = table("cold_start_overlap").set_index("scenario")
    check(overlap.known_product[["new product", "new product and user"]].eq(0).all() and
          overlap.known_user[["new user", "new product and user"]].eq(0).all() and
          (overlap.known_user["known product, known user"] > .5), "Cold-start pools hide the right products and users")
    cold = table("cold_start")
    base = cold[cold.scenario == "known product, known user"].set_index(["view", "metric"]).estimate
    check(all(close(r.gap, r.estimate - base[(r.view, r.metric)]) for r in
              cold[cold.scenario != "known product, known user"].itertuples(name="R", index=False)),
          "Cold-start gaps")
    t = table("temporal_shift")
    target = data.year.between(*CFG5["temporal"]["target_years"])
    pools = table("temporal_pools").set_index("pool").median_year
    check((t.n == target.sum()).all() and pools["past"] < pools["recent"], "Temporal target years and pool order")
    texts = test.review.tolist()[:200]
    check(all(perturb(texts, k) == perturb(texts, k) and perturb(texts, k) != texts
              for kinds in CFG5["perturbations"].values() for k in kinds), "Perturbations are deterministic and active")
    frame = pd.DataFrame(templates())
    b = table("behaviour")
    check(len(frame) == 256 and b.groupby("model").sentences.sum().eq(256).all(), "All template sentences scored")
    r = table("robustness")
    check(len(r) == 4 * 12 and r.flipped.between(0, 1).all(), "Twelve text changes for every model")


def reading_checks(check, test, pred):
    _, prediction, rows = sample()
    codes = pd.read_csv(OUT / "error_reading_codes.csv")
    y, wrong = test.y.to_numpy()[rows], prediction[rows] != test.y.to_numpy()[rows]
    kinds = pd.Series([error_type(a, b, c) for a, b, c in zip(codes.tone, codes.obstacle, y)])[wrong].value_counts()
    t = table("error_taxonomy").set_index("type")
    check(t.errors.sum() == (pred["text"] != test.y.to_numpy()).sum() == wrong.sum() and
          t.errors.to_dict() == kinds.to_dict() and (t.missed_low + t.false_alarm == t.errors).all(),
          "Error types rebuilt from the reading codes")


def audit_checks(check):
    products, reviews = pd.DataFrame(records(META_PATH)), pd.DataFrame(records(REVIEWS_PATH))
    priced = products.price.map(lambda v: bool(re.search(r"\d", str(v))) if v is not None else False)
    cover = table("modality_coverage").set_index("source")
    check(abs(100 * priced.mean() - cover.products_pct["price"]) < .2, "Price coverage recounted from the raw table")
    words = pd.Series([len(str(r["text"] or "").split()) for r in records(REVIEWS_PATH)])
    q1, q3 = words.quantile([.25, .75])
    far = table("outliers").set_index("variable").loc["words per review"]
    check(far.above_fence == (words > q3 + 1.5 * (q3 - q1)).sum() and far.largest == words.max(), "Long reviews recounted")
    check(close(cramers_v(np.array([0, 0, 1, 1]), np.array([1., 1., 0., 0.])), 1), "Association measure on a known case")


def privacy_checks(check):
    for path in OUT.glob("*.csv"):
        frame = pd.read_csv(path)
        require(not set(frame.columns) & PRIVATE, f"Private column in {path.name}")
        require(max((frame[c].astype(str).str.len().max() for c in frame), default=0) < 80, f"Long text in {path.name}")
    reviews = pd.DataFrame(records(REVIEWS_PATH))
    users = set(reviews.user_id)

    def shingles(text, n=9):
        words = re.findall(r"[a-z']+", str(text).lower())
        return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}

    products = pd.DataFrame(records(META_PATH))
    catalog = set().union(*map(shingles, products.title))  # reviewers sometimes paste the product name
    known = set().union(*map(shingles, reviews.text)) - catalog
    public = [*ROOT.glob("*.md"), *(ROOT / "reports").rglob("*.md"), *(ROOT / "notebooks").glob("*.ipynb"),
              *(ROOT / "reports").rglob("*.csv"), *(ROOT / "data").glob("*.md"), *(ROOT / "models").glob("*.md")]
    for path in public:
        text = path.read_text(encoding="utf-8")
        require(not set(re.findall(r"\bA[A-Z0-9]{12,}\b", text)) & users, f"User key in {path.name}")
        require(not shingles(text) & known, f"Review text in {path.name}")
    check(True, f"No user keys or nine-word review passages in {len(public)} public documents")


def report_checks(check, bench):
    source = REPORT.read_text(encoding="utf-8")
    plain = source.replace("**", "")
    check(all(re.search(rf"(^\*|^## \d+\. ){re.escape(s)}", source, re.M) for s in SECTIONS), "All sixteen required sections")
    for name in bench.index:
        b = bench.loc[name]
        row = " | ".join(f"{v:.4f}" for v in (b.val_macro_f1, b.macro_f1, b.recall_lower, b.precision_lower, b.roc_auc))
        require(row in plain, f"Stale benchmark row: {name} {row}")
    ci = pd.read_csv(OUT / "intervals.csv", keep_default_na=False)
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    for model, reference in plan["primary"]:
        r = ci[(ci.model == model) & (ci.reference == reference) & (ci.metric == "macro_f1")].iloc[0]
        text = f"[{float(r.ci_low):+.4f}, {float(r.ci_high):+.4f}]".replace("-", "−")
        require(text in plain, f"Stale interval: {model} {text}")
    for r in table("decision").itertuples():
        row = f"{r.flagged} | {r.missed_low} | {r.needless} | {r.cost_per_1000:.1f}"
        require(row in plain, f"Stale decision row: {row}")
    for r in table("error_taxonomy").itertuples():
        row = f"{r.errors} | {100 * r.share:.1f}٪ | {r.missed_low} | {r.false_alarm}"
        require(row in plain, f"Stale error row: {row}")
    cold = table("cold_start")
    for (_, view), part in cold[cold.metric == "roc_auc"].groupby(["scenario", "view"]):
        require(f"{part.estimate.iloc[0]:.4f}" in plain, f"Stale cold-start value: {view}")
    changes = table("robustness").set_index(["change", "model"])
    for kind, sentence in CFG5["appended"].items():
        a, b = changes.loc[(kind, "text")], changes.loc[(kind, plan["winner"])]
        row = f"{sentence.rstrip('.')} | {a.joined_queue} | {a.left_queue} | {b.joined_queue} | {b.left_queue} |"
        require(row in plain, f"Stale added-sentence row: {row}")
    for kind in ("typo_20", "drop_words_30"):
        value = f"{changes.loc[(kind, 'starbert_zero_shot')].delta:+.4f}".replace("-", "−")
        require(value in plain, f"Stale robustness value: {kind} {value}")
    check(True, "Report tables match result files")
    used = set(re.findall(r"figures/((?:final|phase\d)/[\w]+\.png)", source))
    check(len(used) >= 9 and all((ROOT / "figures" / f).stat().st_size > 10000 for f in used), "Figures exist")
    check({p.name for p in FIG.glob("*.png")} <= {f.split("/")[1] for f in used if f.startswith("final/")},
          "Every final figure is discussed")
    numbers = [int(n) for n in re.findall(r"^\*شکل (\d+)\.", source, re.M)]  # int() reads Persian digits
    check(numbers == list(range(1, len(numbers) + 1)), "Figures are numbered in order")
    pages = source.split("\n---\n")
    with pymupdf.open(OUT / "final_report.pdf") as pdf:
        text = [p.get_text() for p in pdf]
        check(len(pdf) == len(pages) and all(len(t) > 400 for t in text), f"{len(pdf)} populated PDF pages")
        joined = " ".join(text)
        check(all(f"{bench.macro_f1[k]:.4f}" in joined for k in bench.index), "Benchmark scores readable in the PDF")


def repository_checks(check):
    check(all((ROOT / p).exists() for p in LAYOUT), "Required files and folders")
    for name in NOTEBOOKS:
        cells = [c for c in json.loads((ROOT / "notebooks" / name).read_text(encoding="utf-8"))["cells"]
                 if c["cell_type"] == "code"]
        order = [c["execution_count"] for c in cells]
        require(order == list(range(1, len(cells) + 1)), f"{name} was not run top to bottom")
        require(not any(o["output_type"] == "error" for c in cells for o in c["outputs"]), f"Error output in {name}")
    check(True, "Both notebooks ran top to bottom without errors")
    broken, own_log = [], OUT / "final_validation.json"  # this script writes the log after the last check
    for doc in [*ROOT.glob("*.md"), ROOT / "data/README.md", ROOT / "models/README.md", REPORT]:
        words = doc.read_text(encoding="utf-8")
        require("{{" not in words, f"Unfilled placeholder in {doc.name}")
        for link in re.findall(r"\]\(([^)#\s]+)", words):
            target = doc.parent / link
            if not link.startswith(("http", "mailto")) and not target.exists() and target.resolve() != own_log:
                broken.append(f"{doc.name}: {link}")
    check(not broken, f"Local links resolve {broken}")


def validate():
    log = OUT / "final_validation.json"
    log.unlink(missing_ok=True)
    checks = []

    def check(condition, label):
        require(bool(condition), label)
        checks.append(label.removesuffix(" []"))

    plan = model_checks(check)
    _, test, _, pred, bench = test_checks(check, plan)
    shift_checks(check, test)
    reading_checks(check, test, pred)
    audit_checks(check)
    privacy_checks(check)
    report_checks(check, bench)
    repository_checks(check)
    write_json(log, dict(status="PASS", checks_passed=len(checks), checks=checks))
    print(f"PASS: {len(checks)} final checks")


if __name__ == "__main__":
    validate()
