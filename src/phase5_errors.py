"""Error taxonomy of the Phase 3 text model on Test.

`export` writes a shuffled reading sheet with all errors and 60 correct controls. It holds no star
rating and no prediction. A reader gives each text two codes: overall tone and main obstacle.
`summarize` joins the codes to labels and applies fixed rules to name the error type.
The sheet stays local. The code file holds case numbers and letters only, so the table can be rebuilt
and a human reader can correct any code and run `summarize` again.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from phase3_data import require
from phase4_data import load
from phase5_encoder import CFG5, LOCAL, OUT

SHEET, CODES = LOCAL / "error_reading_private.csv", OUT / "error_reading_codes.csv"
TONE = {"p": "positive", "n": "negative", "m": "mixed", "u": "no verdict"}
OBSTACLE = {"c": "contrast or negation", "o": "other product or earlier time", "s": "service or delivery",
            "t": "too little text", "w": "positive and negative points", "x": "none seen"}


def sample():
    test = load(["test"])["test"]
    with np.load(LOCAL.parent / "phase4/scores.npz") as saved:
        prediction = (saved["text"] >= .45).astype(int)
    wrong = np.flatnonzero(prediction != test.y)
    rng = np.random.default_rng(CFG5["taxonomy"]["seed"])
    right = rng.choice(np.flatnonzero(prediction == test.y), CFG5["taxonomy"]["correct_controls"], replace=False)
    rows = rng.permutation(np.r_[wrong, right])
    return test, prediction, rows


def export():
    test, _, rows = sample()
    LOCAL.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dict(case=range(1, len(rows) + 1), review=test.review.iloc[rows])).to_csv(SHEET, index=False,
                                                                                         encoding="utf-8-sig")
    print("Reading sheet:", SHEET, len(rows))


def error_type(tone, obstacle, y):
    """Rules fixed before the codes were joined to stars."""
    if obstacle == "t" or tone == "u":
        return "little or no evidence"
    if tone == "m":
        return "genuinely mixed review"
    if (tone == "p") != (y == 1):
        return "tone disagrees with stars"
    return {"c": "clear tone, contrast or negation", "o": "clear tone, other product or earlier time"}.get(
        obstacle, "clear tone, plain miss")


def summarize():
    test, prediction, rows = sample()
    codes = pd.read_csv(CODES, dtype={"case": int, "tone": str, "obstacle": str})
    require(codes.case.tolist() == list(range(1, len(rows) + 1)), "Every case needs one code")
    require(set(codes.tone) <= set(TONE) and set(codes.obstacle) <= set(OBSTACLE), "Unknown code")
    frame = test.iloc[rows].reset_index(drop=True).assign(
        tone=codes.tone, obstacle=codes.obstacle, prediction=prediction[rows])
    with np.load(LOCAL / "scores.npz") as saved:
        import json
        plan = json.loads((OUT / "frozen_plan.json").read_text(encoding="utf-8"))
        name = plan["winner"]
        strong = (saved[name.replace("+", "_and_")] >= plan["panel"][name]["threshold"]).astype(int)[rows]
    frame["type"] = [error_type(*v) for v in zip(frame.tone, frame.obstacle, frame.y)]
    frame["error"] = frame.prediction != frame.y
    frame["fixed"] = strong == frame.y
    frame.assign(case=codes.case)[["case", "rating", "prediction", "error", "tone", "obstacle", "type", "fixed",
                                   "review"]].to_csv(LOCAL / "error_taxonomy_private.csv", index=False,
                                                     encoding="utf-8-sig")
    errors = frame[frame.error]
    table = errors.groupby("type").agg(errors=("y", "size"), missed_low=("y", lambda v: int((v == 0).sum())),
                                       false_alarm=("y", lambda v: int((v == 1).sum())),
                                       three_or_four_stars=("rating", lambda v: v.isin([3, 4]).mean()),
                                       fixed_by_selected=("fixed", "sum"), median_words=("words", "median"))
    table.insert(1, "share", table.errors / len(errors))
    table.sort_values("errors", ascending=False).reset_index().to_csv(
        OUT / "error_taxonomy.csv", index=False, float_format="%.10g")
    rows_out = []
    for label, part in (("errors", errors), ("correct controls", frame[~frame.error])):
        for kind, names in (("tone", TONE), ("obstacle", OBSTACLE)):
            for code, text in names.items():
                rows_out.append(dict(sample=label, n=len(part), code_type=kind, code=text,
                                     count=int((part[kind] == code).sum())))
    clear = frame[frame.tone.isin(["p", "n"])]
    agree = (clear.tone == "p") == (clear.y == 1)
    for label, part in (("errors", clear.error), ("correct controls", ~clear.error)):
        rows_out.append(dict(sample=label, n=int(part.sum()), code_type="tone agrees with stars", code="yes",
                             count=int(agree[part].sum())))
    pd.DataFrame(rows_out).to_csv(OUT / "error_codes.csv", index=False)
    print(pd.read_csv(OUT / "error_taxonomy.csv").round(3).to_string(index=False))
    print(pd.read_csv(OUT / "error_codes.csv").to_string(index=False))


if __name__ == "__main__":
    {"export": export, "summarize": summarize}[sys.argv[1]]()
