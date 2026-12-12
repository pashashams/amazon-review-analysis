"""Plot the frozen Phase 3 benchmark from saved results. No model fitting."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, precision_recall_curve

from phase3_data import FIG, OUT, LOCAL

INK, MUTED, GRID = "#17364a", "#456175", "#dce5ec"
TEAL, RUST, BLUE = "#00796e", "#be521e", "#32669f"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
                     "axes.labelcolor": INK, "axes.titlecolor": INK, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRID,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.axisbelow": True})


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=.13)
    plt.close(fig)


def forest(data, names, labels, ticks, xlabel, filename, delta=False):
    fig, ax = plt.subplots(figsize=(9, .48 * len(names) + .75))
    ax.set_xticks(ticks)
    ax.grid(axis="x", color=GRID)
    if delta:
        ax.axvline(0, color=INK, lw=1.25)
    for i, name in enumerate(names):
        row = data.loc[name]
        c = (TEAL if name == "LR_text" else RUST if "fusion" in name else BLUE)
        if delta:
            c = TEAL if i == 0 else BLUE
        ax.plot([row.ci_low, row.ci_high], [i, i], lw=3, color=c, solid_capstyle="round")
        ax.scatter(row.estimate, i, s=83, c=c, edgecolor="white", linewidth=1.2, zorder=3)
        value = f"{row.estimate:+.4f}" if delta else f"{row.estimate:.4f}"
        ax.text(1.02, i, value, va="center", transform=ax.get_yaxis_transform(),
                weight="bold", color=c)
    ax.set_yticks(range(len(names)), labels)
    ax.set_ylim(len(names)-.5, -.5)
    ax.set_xlim(ticks[0], ticks[-1])
    ax.tick_params(axis="both", length=0, pad=7)
    ax.spines.left.set_visible(False)
    ax.set_xlabel(xlabel, labelpad=7)
    save(fig, filename)


def curves(scores, benchmark):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.65), layout="constrained")
    y = scores["y"] == 0
    axes[0].plot([0, 1], [0, 1], "--", color=MUTED, lw=1)
    axes[1].axhline(y.mean(), ls="--", color=MUTED, lw=1)
    for key, label, color, style in [("LR_structured", "Structured", BLUE, "-"),
                                      ("LR_fusion", "Fusion", RUST, "-"),
                                      ("LR_text", "Text", TEAL, "--")]:
        roc_x, roc_y, _ = roc_curve(y, -scores[key])
        p, r, _ = precision_recall_curve(y, -scores[key])
        rec = benchmark.loc[key]
        axes[0].plot(roc_x, roc_y, style, c=color, lw=1.8, label=f"{label}   {rec.roc_auc:.3f}")
        axes[1].step(r, p, where="post", lw=1.65, color=color, linestyle=style,
                     label=f"{label}   {rec.ap_lower:.3f}")
    for ax, title, x, ylab in zip(axes, ["ROC  /  AUC", "Precision-recall  /  AP"],
                                  ["False positive rate", "Recall"], ["True positive rate", "Precision"]):
        ax.set(title=title, xlabel=x, ylabel=ylab, xlim=(0, 1.01), ylim=(0, 1.03))
        ax.grid(color=GRID, lw=.65)
        ax.legend(loc="lower right" if ax is axes[0] else "center left",
                  bbox_to_anchor=(1, 0) if ax is axes[0] else (.055, .52),
                  framealpha=.93, edgecolor="none", fontsize=10)
    save(fig, "03_curves")


def confusion(bench):
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.65), layout="constrained")
    for ax, model, label in zip(axes, ["majority", "LR_text", "LR_fusion"],
                                ["Majority", "Text  /  LR", "Fusion  /  LR"]):
        c = bench.loc[model, ["c00", "c01", "c10", "c11"]].to_numpy(dtype=int).reshape(2, 2)
        rates = c / c.sum(axis=1, keepdims=True)
        ax.set(xlim=(0, 2), ylim=(2, 0), xlabel="Predicted", ylabel="True", title=label)
        ax.set_xticks([.5, 1.5], ["1–3", "4–5"])
        ax.set_yticks([.5, 1.5], ["1–3", "4–5"])
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for (i, j), n in np.ndenumerate(c):
            bg = ("#d8eee9" if i == j else "#fcdfcf")
            ax.add_patch(plt.Rectangle((j, i), 1, 1, fc=bg, ec="white", lw=2))
            ax.text(j+.5, i+.4, f"{n:,}", ha="center", va="center", size=14, weight="bold")
            ax.text(j+.5, i+.71, f"{rates[i, j]:.1%}", ha="center", va="center", size=10)
    save(fig, "04_confusion")


def errors():
    table = pd.read_csv(OUT / "errors_by_star.csv")
    fig, ax = plt.subplots(figsize=(9.3, 3.2))
    ax.grid(axis="y", color=GRID)
    for k, dx, color, label in [("LR_text", -.19, TEAL, "Text"), ("LR_fusion", .19, RUST, "Fusion")]:
        bars = ax.bar(table.stars + dx, table[k]*100, width=.36, color=color, label=label)
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=10)
    ax.set_xticks(table.stars, [f"{s} star{'s' if s>1 else ''}\n(n={n})"
                                for s, n in zip(table.stars, table.n)])
    ax.set(ylabel="Error rate (%)", ylim=(0, 49))
    ax.legend(frameon=False, ncol=2, loc="upper right")
    save(fig, "05_errors")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    ci = pd.read_csv(OUT / "intervals.csv")
    macro = ci[ci.metric == "macro_f1"]
    forest(macro[macro.reference.isna()].set_index("model"),
           ["majority", "LR_structured", "LR_text", "LR_fusion", "LR_extended"],
           ["Majority", "Structured", "Review text", "Text + structured", "Extended fusion"],
           [.4, .5, .6, .7, .8, .9], "Test macro-F1  /  95% product bootstrap interval", "01_benchmark")
    delta = macro[macro.reference.isin(["LR_text", "control_text", "SVM_text", "ET_text"])]
    forest(delta.set_index("model"),
           ["LR_fusion", "SVM_fusion", "ET_fusion", "LR_extended", "control_fusion"],
           ["Logistic regression", "Linear SVM", "Extra Trees", "LR extended fusion", "LR fixed settings"],
           [-.03, -.02, -.01, 0, .01, .02, .03], "Test macro-F1 difference  /  fusion minus review text",
           "02_paired", delta=True)
    benchmark = pd.read_csv(OUT / "benchmark.csv").set_index("model")
    with np.load(LOCAL / "scores.npz") as scores:
        curves(scores, benchmark)
    confusion(benchmark)
    errors()


if __name__ == "__main__":
    main()
