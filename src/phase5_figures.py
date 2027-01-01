"""Figures of the final report, drawn from saved public tables. No fitting and no review text."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from phase3_data import ROOT, REVIEWS_PATH, records
from phase4_figures import AQUA, BLUE, GRAY, GRID, INK, MUTED, ORANGE, rows_axis, whiskers
from phase5_encoder import FIG, OUT

NAMES = {"majority": "Majority class", "structured": "Structured fields only", "vader": "Sentiment word list",
         "minilm": "Sentence embedding + LR", "text": "TF-IDF text + LR (Phase 3)",
         "text+minilm": "TF-IDF + embedding", "all": "Five sources, no BERT",
         "starbert_zero_shot": "Star-rating BERT, as released", "starbert_refit": "BERT stars, refitted",
         "text+starbert": "TF-IDF + BERT stars", "all+starbert": "Five sources + BERT stars"}


def table(name):
    return pd.read_csv(OUT / f"{name}.csv")


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=190, bbox_inches="tight", pad_inches=.12)
    plt.close(fig)


def flow():
    """How records move from the two tables to one decision, and what Test is kept away from."""
    fig, ax = plt.subplots(figsize=(10.6, 4.9))
    ax.set(xlim=(-1, 106.5), ylim=(1, 49))
    ax.axis("off")

    def box(x, y, w, h, title, lines="", color=BLUE, fill="white"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.1", fc=fill, ec=color, lw=1.6))
        ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="center", fontsize=10.3, weight="bold")
        if lines:
            ax.text(x + w / 2, (y + h - 4.6 + y) / 2, lines, ha="center", va="center", fontsize=9, color=MUTED,
                    linespacing=1.45)

    def arrow(a, b, color=MUTED, style="-"):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, lw=1.5, color=color, ls=style,
                                     shrinkA=0, shrinkB=0))

    box(0, 36, 21, 12, "Reviews", "12,219 rows\ntext, stars, time, user", GRAY)
    box(0, 19, 21, 12, "Products", "2,216 rows\ntitle, brand, price, text", GRAY)
    box(0, 2, 21, 12, "Pictures", "2,201 products\nfrozen CLIP encoder", GRAY)
    box(27, 36, 20, 12, "Exact copies out", "−2,027 rows\n10,192 reviews", BLUE)
    box(27, 15, 20, 16, "Join on item_id", "one product row\nfor every review\nstars become the label", BLUE)
    arrow((21, 42), (27, 42))
    arrow((37, 36), (37, 31))
    arrow((21, 25), (27, 25))
    arrow((21, 8), (30, 15))
    box(53, 36, 24, 12, "Train", "7,090 reviews\n1,551 products\nfit everything here", AQUA)
    box(53, 19, 24, 12, "Validation", "1,487 reviews\n332 products\nchoose settings", AQUA)
    box(53, 2, 24, 12, "Test", "1,615 reviews\n333 products\nno shared product", ORANGE)
    for y in (42, 25, 8):
        arrow((47, 23 if y == 25 else (26 if y == 42 else 20)), (53, y))
    box(83, 27.5, 22, 13, "Plan committed", "settings, thresholds,\nfile hashes in Git", BLUE)
    box(83, 2, 22, 12, "Scores", "metrics and intervals\nby whole products", ORANGE)
    arrow((77, 42), (83, 36.5))
    arrow((77, 25), (83, 31.5))
    arrow((94, 27.5), (94, 14))
    arrow((77, 8), (83, 8))
    save(fig, "01_data_flow")


def overview():
    """Label, length and time in the deduplicated data: the facts that shape the design."""
    rows = [(r["rating"], len(str(r["text"]).split()), r["timestamp"]) for r in records(REVIEWS_PATH)]
    d = pd.DataFrame(rows, columns=["stars", "words", "timestamp"])
    d["year"] = pd.to_datetime(d.timestamp, unit="s").dt.year
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.1), layout="constrained")
    n = d.stars.value_counts().sort_index()
    bars = axes[0].bar(n.index, n, width=.68, color=[ORANGE] * 3 + [BLUE] * 2)
    axes[0].bar_label(bars, [f"{v:,}" for v in n], padding=3, fontsize=9.5)
    axes[0].set_title("Reviews by stars")
    axes[0].set_xticks(range(1, 6), [f"{i}★" for i in range(1, 6)])
    axes[0].set_ylim(top=n.max() * 1.12)
    q = d.groupby("stars").words.quantile([.25, .5, .75]).unstack()
    axes[1].vlines(q.index, q[.25], q[.75], color=GRAY, lw=7, alpha=.5)
    axes[1].scatter(q.index, q[.5], s=70, color=BLUE, edgecolor="white", zorder=3)
    for s, v in q[.5].items():
        axes[1].text(s + .17, v, f"{v:.0f}", va="center", fontsize=9.5)
    axes[1].set_title("Words: median, middle half")
    axes[1].set_xticks(range(1, 6), [f"{i}★" for i in range(1, 6)])
    axes[1].set_ylim(bottom=0)
    y = d.assign(year=d.year.clip(lower=2014)).year.value_counts().sort_index()
    axes[2].bar(y.index, y, width=.7, color=BLUE)
    axes[2].set_title("Reviews by year")
    axes[2].set_xticks([2014, 2017, 2020, 2023], ["to 2014", "2017", "2020", "2023"])
    for ax in (axes[0], axes[2]):
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    for ax in axes:
        ax.grid(axis="y", color=GRID, lw=.8)
        ax.spines.left.set_visible(False)
    save(fig, "02_overview")


def missingness():
    g = table("missingness_by_group")
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.5), layout="constrained")
    series = (("image", AQUA, "Picture"), ("brand", ORANGE, "Brand"), ("price", BLUE, "Price"))
    orders = (("type", ["hair", "skin & body", "makeup", "nails", "fragrance", "other"], "By product type (title keywords)"),
              ("last_review", ["to 2019", "2020", "2021", "2022-2023"], "By year of the latest review"))
    for ax, (by, order, title) in zip(axes, orders):
        part = g[g.grouping == by].set_index("group").loc[order]
        for name, color, label in series:
            ax.scatter(part[name], range(len(order)), s=66, color=color, edgecolor="white", label=label, zorder=3)
        rows_axis(ax, [f"{k.capitalize()} ({n:,})" for k, n in zip(order, part.products)], zero=False)
        ax.set_xlim(0, 104)
        ax.set_xlabel("Products with the field (%)")
        ax.set_title(title)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncol=3)
    save(fig, "03_missingness")


def benchmark():
    """One scale from the simplest rule to the strongest model, with product-bootstrap intervals."""
    new = table("intervals")
    new = new[new.reference.isna() & (new.metric == "macro_f1")].set_index("model")
    p3 = pd.read_csv(ROOT / "reports/phase3/intervals.csv")
    p3 = p3[p3.reference.isna() & (p3.metric == "macro_f1")].set_index("model")
    p4 = pd.read_csv(ROOT / "reports/phase4/intervals.csv")
    p4 = p4[p4.reference.isna() & (p4.metric == "macro_f1")].set_index("model")
    rows = {"majority": p3.loc["majority"], "structured": p3.loc["LR_structured"], "vader": p4.loc["vader"]}
    rows |= {k: new.loc[k] for k in new.index}
    order = sorted(rows, key=lambda k: rows[k].estimate)
    chosen = json.loads((OUT / "frozen_plan.json").read_text(encoding="utf-8"))["winner"]
    fig, ax = plt.subplots(figsize=(9.6, 4.5))
    for i, k in enumerate(order):
        color = ORANGE if k == chosen else AQUA if k == "text" else GRAY if k in ("majority", "structured", "vader") else BLUE
        whiskers(ax, i, rows[k], color)
        ax.text(1.02, i, f"{rows[k].estimate:.3f}", transform=ax.get_yaxis_transform(), va="center")
    rows_axis(ax, [NAMES[k] for k in order], zero=False)
    for label in ax.get_yticklabels():
        if label.get_text() in (NAMES[chosen], NAMES["text"]):
            label.set_fontweight("bold")
    ax.set_xlabel("Test macro-F1 (95% product bootstrap). Orange: chosen on Validation. Green: Phase 3 model")
    save(fig, "04_benchmark")


def cold_start():
    d = table("cold_start")
    d = d[d.metric == "roc_auc"]
    views = ["text", "all", "history", "catalog"]
    title = {"text": "Text only", "all": "All five sources", "history": "User history only", "catalog": "Catalog only"}
    names = list(dict.fromkeys(d.scenario))
    fig, axes = plt.subplots(1, 4, figsize=(10.8, 2.9), layout="constrained", sharey=True)
    for ax, v in zip(axes, views):
        part = d[d["view"] == v].set_index("scenario").loc[names]
        for i, (name, row) in enumerate(part.iterrows()):
            clear = i and (row.gap_high < 0 or row.gap_low > 0)
            whiskers(ax, i, row, GRAY if i == 0 else ORANGE if clear else BLUE)
            ax.text(row.estimate, i - .3, f"{row.estimate:.3f}", ha="center", va="center", fontsize=9)
        rows_axis(ax, [n.replace(", ", ",\n").replace(" and user", "\nand user") for n in names], zero=False)
        ax.set_title(title[v])
        ax.set_xlim(*((.80, 1.0) if part.estimate.min() > .8 else (.46, .66)))  # equal width, so gaps compare
        ax.set_xticks([.85, .90, .95] if part.estimate.min() > .8 else [.50, .55, .60, .65])
    fig.supxlabel("ROC-AUC on the same 8,577 development reviews, axes of equal width. "
                  "Orange: gap to the first row excludes zero", fontsize=10)
    save(fig, "05_cold_start")


def temporal():
    d = table("temporal_shift")
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 2.5), layout="constrained")
    label = {"past": "2004-2020 only", "mixed": "All years", "recent": "2021-2023 only"}
    for ax, metric, title in zip(axes, ("macro_f1", "roc_auc"), ("Macro-F1", "ROC-AUC")):
        for v, dy, color, key in (("text", -.15, BLUE, "Text only"), ("all", .15, ORANGE, "All five sources")):
            part = d[(d["view"] == v) & (d.metric == metric)].set_index("pool").loc[list(label)]
            for i, (_, row) in enumerate(part.iterrows()):
                whiskers(ax, i + dy, row, color, key if i == 0 else None)
        rows_axis(ax, label.values(), zero=False)
        ax.set_title(f"{title} on reviews from 2022-2023")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncol=2)
    save(fig, "06_temporal")


def robustness():
    d = table("robustness")
    label = {"typo_5": "Typos in 5% of words", "typo_10": "Typos in 10%", "typo_20": "Typos in 20%",
             "no_punctuation": "No punctuation or capitals", "expand_contractions": "don't → do not",
             "neutral_sentence": "Neutral sentence added", "drop_words_10": "10% of words lost",
             "drop_words_30": "30% of words lost", "first_50_words": "First 50 words only",
             "first_25_words": "First 25 words only"}
    d = d[d.change.isin(label)]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.3), layout="constrained", sharey=True)
    for ax, (column, title, scale) in zip(axes, (("delta", "Change in Test macro-F1", 1),
                                                ("flipped", "Decisions that changed (%)", 100))):
        for model, dy, color in (("text", -.24, BLUE), ("minilm", 0, AQUA), ("starbert_zero_shot", .24, ORANGE)):
            part = d[d.model == model].set_index("change").loc[list(label)]
            for i, (_, row) in enumerate(part.iterrows()):
                if column == "delta":
                    whiskers(ax, i + dy, row, color, NAMES[model] if i == 0 else None, mid="delta")
                else:
                    ax.scatter(scale * row[column], i + dy, s=58, color=color, edgecolor="white", zorder=3,
                               clip_on=False)
        rows_axis(ax, label.values(), zero=column == "delta")
        ax.set_xlabel(title)
    axes[1].set_xlim(left=0)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncol=3)
    save(fig, "07_robustness")


def taxonomy():
    t = table("error_taxonomy").sort_values("errors")
    label = {"genuinely mixed review": "Mixed review: good and bad points",
             "clear tone, contrast or negation": "Clear tone, contrast or negation",
             "clear tone, other product or earlier time": "Clear tone, other product or time",
             "clear tone, plain miss": "Clear tone, no visible obstacle",
             "tone disagrees with stars": "Tone disagrees with the stars",
             "little or no evidence": "Little or no evidence in text"}
    fig, ax = plt.subplots(figsize=(9.6, 3.3))
    y = np.arange(len(t))
    ax.barh(y, t.missed_low, height=.58, color=ORANGE, label="Missed 1-3 stars", edgecolor="white", lw=1.5)
    ax.barh(y, t.false_alarm, left=t.missed_low, height=.58, color=BLUE, label="False alarm on 4-5 stars",
            edgecolor="white", lw=1.5)
    for i, r in enumerate(t.itertuples()):
        ax.text(r.errors + 1.2, i, f"{r.errors} ({r.share:.0%})", va="center")
    ax.set_yticks(y, [label[v] for v in t.type])
    ax.set_xlim(right=t.errors.max() * 1.16)
    ax.grid(axis="x", color=GRID, lw=.8)
    ax.spines.left.set_visible(False)
    ax.set_xlabel("Errors of the Phase 3 text model on Test")
    ax.legend(loc="lower right")
    save(fig, "08_error_types")


def learning():
    d, b = table("learning_curve"), json.loads((OUT / "frozen_plan.json").read_text(encoding="utf-8"))["panel"]
    fig, ax = plt.subplots(figsize=(8.6, 3.2))
    for model, color in (("text", BLUE), ("minilm", AQUA)):
        part = d[d.model == model].sort_values("reviews")
        sd = part.sd.fillna(0)
        ax.fill_between(part.reviews, part.macro_f1 - sd, part.macro_f1 + sd, color=color, alpha=.13, lw=0)
        ax.plot(part.reviews, part.macro_f1, color=color, lw=2, marker="o", ms=7, mec="white", mew=1.4, label=NAMES[model])
    ax.axhline(b["starbert_zero_shot"]["val_macro_f1"], color=ORANGE, lw=2, ls=(0, (6, 3)),
               label=NAMES["starbert_zero_shot"] + " (only its threshold is ours)")
    ax.set_xscale("log")
    ticks = d[d.model == "text"].reviews.round(-1).astype(int)
    ax.set_xticks(ticks, [f"{t:,}" for t in ticks])
    ax.minorticks_off()
    ax.set(xlabel="Labelled training reviews (log scale)", ylabel="Validation macro-F1")
    ax.grid(axis="y", color=GRID, lw=.8)
    ax.spines.left.set_visible(False)
    ax.legend(loc="lower right")
    save(fig, "09_learning_curve")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    for draw in (flow, overview, missingness, benchmark, cold_start, temporal, robustness, taxonomy, learning):
        draw()
    print("Saved 9 figures to", FIG)


if __name__ == "__main__":
    main()
