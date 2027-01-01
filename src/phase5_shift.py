"""Distribution shift on development rows (Train + Validation). Test is never read.

Cold start: products and users are each cut into five folds. Every review sits in one of 25 cells.
Each cell is scored by four models that differ only in which related rows they may learn from.
All four see the same number of training rows, so a gap is not a sample-size effect.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

from phase4_data import Features, load, matrix
from phase4_metrics import contrast, draws
from phase4_train import logistic
from phase5_encoder import CFG5, OUT

SCENARIOS = ["known product, known user", "new product", "new user", "new product and user"]


def development():
    frames = load(["train", "val"])
    return pd.concat(frames.values(), ignore_index=True)


def fold_of(values, rng, k):
    names = np.sort(values.unique())
    return values.map(dict(zip(names, rng.permutation(len(names)) % k))).to_numpy()


def fit_score(train, held, spec):
    with threadpool_limits(limits=1):
        features = Features(train.reset_index(drop=True))
        a, b = features.transform(train), features.transform(held)
        return {v: logistic(spec.get("C", 4.0)).fit(matrix(a, v, spec.get("scale", .25)), train.y)
                .predict_proba(matrix(b, v, spec.get("scale", .25)))[:, 1] for v in spec["views"]}


def cold_start(data, jobs):
    spec = CFG5["cold_start"]
    k = spec["folds"]
    rng = np.random.default_rng(CFG5["seed"])
    p, u = fold_of(data.item_id, rng, k), fold_of(data.user_id, rng, k)
    tasks = []
    for i in range(k):
        for j in range(k):
            cell = (p == i) & (u == j)
            pools = [~cell, p != i, u != j, (p != i) & (u != j)]
            for name, pool in zip(SCENARIOS, pools):
                rows = np.sort(rng.choice(np.flatnonzero(pool), spec["train_rows"], replace=False))
                tasks.append((name, np.flatnonzero(cell), rows))
    found = Parallel(n_jobs=jobs)(delayed(fit_score)(
        data.iloc[rows].reset_index(drop=True), data.iloc[cell].reset_index(drop=True), spec)
        for _, cell, rows in tasks)
    scores, overlap = {}, []
    for (name, cell, rows), values in zip(tasks, found):
        for view, s in values.items():
            scores.setdefault(f"{view} | {name}", np.empty(len(data)))[cell] = s
        seen = data.iloc[rows]
        overlap.append(dict(scenario=name, known_product=data.item_id.iloc[cell].isin(seen.item_id).mean(),
                            known_user=data.user_id.iloc[cell].isin(seen.user_id).mean()))
    predictions = {n: (s >= spec["threshold"]).astype(int) for n, s in scores.items()}
    result = draws(data, scores, predictions)
    rows = []
    for view in spec["views"]:
        for name in SCENARIOS:
            base = None if name == SCENARIOS[0] else f"{view} | {SCENARIOS[0]}"
            own = {r["metric"]: r for r in contrast(result, f"{view} | {name}")}
            gap = {r["metric"]: r for r in contrast(result, f"{view} | {name}", base)} if base else {}
            for metric in own:
                r, g = own[metric], gap.get(metric, {})
                rows.append(dict(view=view, scenario=name, metric=metric, estimate=r["estimate"],
                                 ci_low=r["ci_low"], ci_high=r["ci_high"], gap=g.get("estimate"),
                                 gap_low=g.get("ci_low"), gap_high=g.get("ci_high")))
    pd.DataFrame(rows).to_csv(OUT / "cold_start.csv", index=False, float_format="%.10g")
    pd.DataFrame(overlap).groupby("scenario", sort=False).mean().reset_index().to_csv(
        OUT / "cold_start_overlap.csv", index=False, float_format="%.10g")


def temporal(data, jobs):
    """Same held-out products and target years. Only the age of the training reviews changes."""
    spec = CFG5["temporal"]
    rng = np.random.default_rng(CFG5["seed"] + 1)
    p = fold_of(data.item_id, rng, spec["folds"])
    target = data.year.between(*spec["target_years"]).to_numpy()
    tasks = []
    for i in range(spec["folds"]):
        for name, years in spec["pools"].items():
            pool = np.flatnonzero((p != i) & data.year.between(*years).to_numpy())
            for draw in range(spec["draws"]):
                rows = np.sort(rng.choice(pool, spec["train_rows"], replace=False))
                tasks.append((name, draw, np.flatnonzero((p == i) & target), rows))
    found = Parallel(n_jobs=jobs)(delayed(fit_score)(
        data.iloc[rows].reset_index(drop=True), data.iloc[held].reset_index(drop=True), spec)
        for _, _, held, rows in tasks)
    scores, info = {}, []
    for (name, draw, held, rows), values in zip(tasks, found):
        for view, s in values.items():  # average probability over the three training draws
            scores.setdefault(f"{view} | {name}", np.zeros(len(data)))[held] += s / spec["draws"]
        info.append(dict(pool=name, median_year=data.year.iloc[rows].median(),
                         known_user=data.user_id.iloc[held].isin(data.user_id.iloc[rows]).mean(),
                         low_share=1 - data.y.iloc[rows].mean()))
    frame = data[target].reset_index(drop=True)
    scores = {k: v[target] for k, v in scores.items()}
    cut = CFG5["cold_start"]["threshold"]
    result = draws(frame, scores, {k: (v >= cut).astype(int) for k, v in scores.items()})
    rows = []
    for view in spec["views"]:
        for name in spec["pools"]:
            own = contrast(result, f"{view} | {name}")
            gaps = contrast(result, f"{view} | {name}", f"{view} | mixed") if name != "mixed" else [{}] * 3
            for r, g in zip(own, gaps):
                rows.append(dict(view=view, pool=name, metric=r["metric"], n=len(frame), estimate=r["estimate"],
                                 ci_low=r["ci_low"], ci_high=r["ci_high"], gap=g.get("estimate"),
                                 gap_low=g.get("ci_low"), gap_high=g.get("ci_high")))
    pd.DataFrame(rows).to_csv(OUT / "temporal_shift.csv", index=False, float_format="%.10g")
    pd.DataFrame(info).groupby("pool", sort=False).mean().reset_index().to_csv(
        OUT / "temporal_pools.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    wanted = sys.argv[1:] or ["cold_start", "temporal"]
    rows = development()
    for part in wanted:
        {"cold_start": cold_start, "temporal": temporal}[part](rows, jobs=5)
        print(pd.read_csv(OUT / f"{part}{'_shift' if part == 'temporal' else ''}.csv").round(4).to_string())
