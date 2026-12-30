"""Draw Phase 4 figures from saved public tables. No fitting and no row data."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from phase4_data import FIG, OUT

INK, MUTED, GRID = "#1f2d38", "#566674", "#e3e8ec"
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8a97a2"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "text.color": INK,
                     "axes.labelcolor": INK, "axes.titlesize": 11, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GRID, "xtick.color": MUTED, "ytick.color": INK,
                     "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0,
                     "legend.frameon": False})
SOURCE = {"catalog": "Catalog", "image": "Image", "history": "User history", "time": "Time",
          "text": "Review text"}


def table(name):
    return pd.read_csv(OUT / f"{name}.csv")


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=190, bbox_inches="tight", pad_inches=.12)
    plt.close(fig)


def whiskers(ax, y, row, color, label=None, low="ci_low", high="ci_high", mid="estimate"):
    ax.plot([row[low], row[high]], [y, y], color=color, lw=2, solid_capstyle="round")
    ax.scatter(row[mid], y, s=62, color=color, edgecolor="white", linewidth=1.4, zorder=3, label=label)


def rows_axis(ax, labels, zero=True):
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - .5, -.5)
    ax.grid(axis="x", color=GRID, lw=.8)
    ax.spines.left.set_visible(False)
    if zero:
        ax.axvline(0, color=INK, lw=1)


def sources():
    test, cv = table("intervals"), table("devcv_ablation")
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.7), layout="constrained", sharex=True)
    panels = [("Added to review text", [(f"text+{s}", "text") for s in ("catalog", "image", "history", "time")]
               + [("all", "text")]),
              ("Lost when removed from all five", [("all", f"all-{s}") for s in ("catalog", "image", "history", "time")])]
    for ax, (title, pairs) in zip(axes, panels):
        labels = []
        for i, (a, b) in enumerate(pairs):
            t = test[(test.model == a) & (test.reference == b) & (test.metric == "roc_auc")].iloc[0]
            c = cv[(cv.model == a) & (cv.reference == b) & (cv.metric == "roc_auc")].iloc[0]
            c = dict(estimate=c.mean_difference, ci_low=c.mean_difference - 2.093 * c.corrected_se,
                     ci_high=c.mean_difference + 2.093 * c.corrected_se)
            whiskers(ax, i - .15, t, BLUE, "Test, product bootstrap" if i == 0 else None)
            whiskers(ax, i + .17, c, ORANGE, "Train + Validation, repeated CV" if i == 0 else None)
            changed = a.split("+")[1] if "+" in a else b.removeprefix("all-")
            labels.append(SOURCE[changed] if changed != "text" else "All four")
        rows_axis(ax, labels)
        ax.set_title(title)
        ax.set_xlabel("ROC-AUC difference (95% interval)")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncol=2)
    save(fig, "01_sources")


def terms():
    t = table("global_terms")
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.7), layout="constrained")
    for ax, side, color, title in zip(axes, ("low", "high"), (ORANGE, BLUE),
                                      ("Toward 1-3 stars", "Toward 4-5 stars")):
        part = t[t.direction == side]
        for i, row in enumerate(part.to_dict("records")):
            whiskers(ax, i, row, color, low="refit_low", high="refit_high", mid="coefficient")
        rows_axis(ax, part.term.tolist())
        ax.set_title(title)
        ax.set_xlabel("Coefficient (95% of 200 product refits)")
    save(fig, "02_terms")


def permutation():
    p = table("permutation_importance")
    p = p[p.model == "all"]
    fig, ax = plt.subplots(figsize=(9.6, 2.9))
    names = ["text", "history", "catalog", "time", "image"]
    for part, dy, color in (("val", -.18, BLUE), ("test", .18, ORANGE)):
        values = p[p.split == part].set_index("permuted").loc[names]
        bars = ax.barh(np.arange(5) + dy, values.auc_drop.round(3).clip(lower=0), height=.32, color=color,
                       label={"val": "Validation", "test": "Test"}[part])
        ax.bar_label(bars, [f"{v:.3f}".replace("-0.000", "0.000").replace("-", "−") for v in values.auc_drop],
                     padding=4, fontsize=9.5, color=INK)
    rows_axis(ax, [SOURCE[n] for n in names])
    ax.set_xlabel("Mean ROC-AUC lost when the source is shuffled")
    ax.set_xlim(right=p.auc_drop.max() * 1.13)
    ax.legend(loc="lower right")
    save(fig, "03_permutation")


def case_terms():
    cases, t = table("cases").set_index("case"), table("case_terms")
    names = {"correct_low": "Correct, low", "missed_low": "Missed low", "false_alarm": "False alarm",
             "borderline_low": "Borderline"}
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 5.4), layout="constrained", sharex=True)
    for ax, (key, title) in zip(axes.flat, names.items()):
        part = t[t.case == key].head(6)
        ax.barh(range(len(part)), part.contribution, height=.55,
                color=np.where(part.contribution > 0, BLUE, ORANGE))
        rows_axis(ax, part.term.tolist())
        c = cases.loc[key]
        ax.set_title(f"{title}: {int(c.stars)} stars, score {c.text_score:.2f}")
    for ax in axes[1]:
        ax.set_xlabel("Contribution to log-odds of 4-5 stars")
    save(fig, "04_cases")


def sensitivity():
    s = table("sensitivity").dropna(subset=["delta"])
    s = s[s.variant != "reference"].rename(columns={"delta": "estimate"}).sort_values("estimate")
    label = {"C=1": "C = 1", "C=16": "C = 16", "unigrams": "Single words only", "stopwords_removed": "Stop words removed",
             "stars_not_masked": "Star mentions kept", "title_only": "Title only", "body_only": "Body only",
             "unweighted_classes": "No class weights", "linear_svm": "Linear SVM", "complement_nb": "Complement NB",
             "drop_3_star_training": "3-star rows not trained"}
    fig, ax = plt.subplots(figsize=(8.8, 4))
    for i, row in enumerate(s.to_dict("records")):
        clear = row["ci_high"] < 0 or row["ci_low"] > 0
        whiskers(ax, i, row, ORANGE if clear else BLUE)
        ax.text(1.02, i, f"{row['macro_f1']:.3f}", transform=ax.get_yaxis_transform(), va="center")
    ax.text(1.02, -.95, "Macro-F1", transform=ax.get_yaxis_transform(), color=MUTED, fontsize=9.5)
    rows_axis(ax, [label[v] for v in s.variant])
    ax.set_xlabel("Test macro-F1 minus reference (95% interval). Orange: interval excludes zero")
    save(fig, "05_sensitivity")


def subgroups():
    s = table("subgroups").drop_duplicates("dimension")
    label = {"contrast_word": "Contrast word vs none", "long_review": "50+ words vs shorter",
             "verified": "Verified vs not", "user_history": "User history vs none",
             "price": "Price known vs missing", "period": "2021-23 vs earlier"}
    fig, ax = plt.subplots(figsize=(8.8, 3.5))
    for i, row in enumerate(s.to_dict("records")):
        whiskers(ax, i - .16, row, BLUE, "Observed gap" if i == 0 else None, "gap_low", "gap_high", "gap")
        whiskers(ax, i + .16, row, ORANGE, "Same star mix" if i == 0 else None,
                 "standardized_low", "standardized_high", "standardized_gap")
    rows_axis(ax, [label[d] for d in s.dimension])
    ax.set_xticks([-.05, 0, .05, .10], ["−5", "0", "+5", "+10"])
    ax.set_xlabel("Error-rate gap, percentage points (95% interval)")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=2)
    save(fig, "06_subgroups")


def aspects():
    grid = table("aspect_by_star").pivot(index="aspect", columns="stars", values="mean_sentiment")
    a = table("aspects")
    dev = a[a["sample"] == "development"].set_index("aspect").sort_values("risk_difference", ascending=False)
    test = a[a["sample"] == "test"].set_index("aspect")
    names = [n.replace("_", " ").capitalize() for n in dev.index]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4), layout="constrained", width_ratios=[1, 1.15])
    ax, values = axes[0], grid.loc[dev.index].to_numpy()
    cmap = LinearSegmentedColormap.from_list("tone", [ORANGE, "#eceff1", BLUE])
    ax.imshow(values, cmap=cmap, vmin=-.6, vmax=.6, aspect="auto")
    for (i, j), v in np.ndenumerate(values):
        ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=9, color="white" if abs(v) > .45 else INK)
    ax.set_yticks(range(len(names)), names)
    ax.set_xticks(range(5), [f"{s}★" for s in range(1, 6)])
    ax.set_xticks(np.arange(.5, 4), minor=True)
    ax.set_yticks(np.arange(.5, len(names) - 1), minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("Mean clause sentiment")
    ax = axes[1]
    for i, name in enumerate(dev.index):
        for frame, dy, color, key in ((dev, -.16, BLUE, "Train + Validation"), (test, .16, ORANGE, "Test")):
            row = frame.loc[name].rename({"risk_difference": "estimate"})
            whiskers(ax, i + dy, row, color, key if i == 0 else None)
    rows_axis(ax, [""] * len(names))
    ax.xaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f}")
    ax.set_title("Extra 1-3 star share if negative")
    ax.set_xlabel("Percentage points vs positive mention")
    ax.legend(loc="lower right", fontsize=9.5)
    save(fig, "07_aspects")


def over_time():
    t = table("time_periods")
    names = list(dict.fromkeys(t.period))
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3), layout="constrained")
    dev, test = (t[t["sample"] == s].set_index("period").loc[names] for s in ("development", "test"))
    x = np.arange(len(names))

    def line(ax, frame, prefix, color, factor=100):
        ax.fill_between(x, factor * frame[prefix + "_ci_low"], factor * frame[prefix + "_ci_high"], color=color, alpha=.12, lw=0)
        ax.plot(x, factor * frame[prefix + "_estimate"], color=color, lw=2, marker="o", ms=7, mec="white", mew=1.4)

    line(axes[0], dev, "low", BLUE)
    axes[0].set_title("1-3 star share (%)")
    axes[1].plot(x, dev.median_words, color=BLUE, lw=2, marker="o", ms=7, mec="white", mew=1.4)
    axes[1].set_title("Median review words")
    axes[1].set_ylim(top=95)
    line(axes[2], test, "error", ORANGE)
    axes[2].set_title("Model error on Test (%)")
    for ax in axes:
        ax.set_xticks(x, [n.replace("2004-2018", "to 2018").replace("2022-2023", "2022-23") for n in names], fontsize=9)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color=GRID, lw=.8)
        ax.spines.left.set_visible(False)
    save(fig, "08_time")


def decision():
    r, d = table("reliability"), table("decision")
    r = r[(r.model == "text") & (r.n >= 10)]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8), layout="constrained")
    ax = axes[0]
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1.2, ls=(0, (6, 4)))
    for stage, color, label in (("raw", ORANGE, "Raw score"), ("platt", BLUE, "Calibrated on Validation")):
        g = r[r.stage == stage]
        ax.plot(g.mean_probability_high, g.observed_high, color=color, lw=2, marker="o", ms=7, mec="white", mew=1.4, label=label)
    ax.set(xlabel="Predicted probability of 4-5 stars", ylabel="Observed share", xlim=(0, 1), ylim=(0, 1.02))
    ax.set_title("Reliability on Test")
    ax.legend(loc="lower right")
    ax.grid(color=GRID, lw=.8)
    ax = axes[1]
    wide = d.pivot(index="cost_ratio", columns="rule", values="cost_per_1000")
    naive, x = wide[["review_none", "review_all"]].min(axis=1), np.arange(len(wide))
    for values, color, label in ((naive, GRAY, "Better of all / none"), (wide.phase3_threshold, ORANGE, "Phase 3 threshold"),
                                 (wide.cost_rule_text, BLUE, "Cost-based threshold")):
        ax.plot(x, values, color=color, lw=2, marker="o", ms=7, mec="white", mew=1.4, label=label)
    ax.set_xticks(x, wide.index)
    ax.set(xlabel="Cost of one missed low rating / one needless read", ylabel="Cost per 1,000 reviews")
    ax.set_ylim(bottom=0)
    ax.set_title("Expected queue cost on Test")
    ax.legend(loc="upper left")
    ax.grid(axis="y", color=GRID, lw=.8)
    save(fig, "09_decision")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    for draw in (sources, terms, permutation, case_terms, sensitivity, subgroups, aspects, over_time, decision):
        draw()
    print("Saved 9 figures to", FIG)


if __name__ == "__main__":
    main()
