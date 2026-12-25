"""Draw the README figures from the saved report tables."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).parent
REPORTS, FIGURES = ROOT / "reports", ROOT / "reports" / "figures"
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#b8b8b8"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": GRID, "axes.spines.top": False,
    "axes.spines.right": False, "axes.spines.left": False, "axes.grid": False, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.titlepad": 14, "legend.frameon": False, "savefig.dpi": 160,
    "xtick.major.size": 0, "ytick.major.size": 0, "text.parse_math": False,
})


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name, bbox_inches="tight", facecolor="white", metadata={"Software": None})
    plt.close(fig)


NAMES = {"cardboard": "Cardboard", "paper": "Paper", "metal": "Metal", "plastic": "Plastic",
         "green-glass": "Green glass", "clothes": "Clothes", "shoes": "Shoes"}


def class_scores():
    t = pd.read_csv(REPORTS / "original_run" / "test_per_class.csv").sort_values("f1-score").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(t["class"].map(NAMES), t["f1-score"], color=BLUE, height=0.62)
    for i, v in enumerate(t["f1-score"]):
        ax.text(v + 0.01, i, f"{v:.2f}", va="center")
    ax.set(title="F1 score by material, original run", xticks=[], xlim=(0, 1))
    ax.spines["bottom"].set_visible(False)
    save(fig, "class_scores.png")


def size_vs_score():
    t = pd.read_csv(REPORTS / "original_run" / "architecture_comparison.csv")
    fig, ax = plt.subplots(figsize=(8, 4))
    chosen = t["model"].str.startswith("CNN-3")
    ax.scatter(t["parameters"], t["validation_macro_f1"], s=90, color=[BLUE if c else GREY for c in chosen])
    for r in t.itertuples():
        ax.annotate(r.model, (r.parameters, r.validation_macro_f1), xytext=(0, -18 if r.model.startswith("CNN-1") else 10), textcoords="offset points",
                    ha="right" if r.parameters > 1e7 else "center")
    ax.set(xscale="log", xlim=(1e4, 6e7), ylim=(0.62, 0.77), xlabel="Parameters (log scale)", ylabel="Validation macro F1",
           title="The best model is also 232 times smaller than the largest")
    ax.set_xticks([1e4, 1e5, 1e6, 1e7], ["10 thousand", "100 thousand", "1 million", "10 million"])
    ax.minorticks_off()
    ax.grid(axis="y")
    save(fig, "size_vs_score.png")


if __name__ == "__main__":
    class_scores()
    size_vs_score()
