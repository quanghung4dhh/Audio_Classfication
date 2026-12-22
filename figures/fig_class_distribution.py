"""Class distribution, drawn exactly as src/eda.py does (pandas bar, 11x5).
Uses archive/UrbanSound8K.csv if present; otherwise the official counts below
(sum = 8,732), so the figure can be reproduced without the dataset."""
import pandas as pd
from _common import CLASS_NAMES, DATA_ROOT, plt, save

OFFICIAL = dict(zip(CLASS_NAMES, [1000, 429, 1000, 1000, 1000, 1000, 374, 1000, 929, 1000]))

if __name__ == "__main__":
    csv = DATA_ROOT / "UrbanSound8K.csv"
    if csv.is_file():
        counts = pd.read_csv(csv)["class"].value_counts().sort_index()
    else:
        print("Dataset not found: using official class counts.")
        counts = pd.Series(OFFICIAL).sort_index()

    ax = counts.plot(kind="bar", figsize=(11, 5))
    ax.set_title("UrbanSound8K: Samples per Class")
    ax.set_xlabel("Sound class")
    ax.set_ylabel("Number of samples")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    save(ax.figure, "fig_class_distribution.png", dpi=150)
