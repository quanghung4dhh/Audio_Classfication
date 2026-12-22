"""Learning curves, drawn exactly as src/plot_history.py does (1x2, 14x5).
Reads outputs/reports/training_history.json (no dataset / GPU needed).

  python figures/fig_learning_curves.py            # original figure
  python figures/fig_learning_curves.py --paper    # compact variant for IEEE
"""
import argparse
import json

from _common import REPORT_DIR, plt, save

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", action="store_true")
    args = ap.parse_args()

    with open(REPORT_DIR / "training_history.json", "r", encoding="utf-8") as f:
        history = json.load(f)
    epochs = history["epoch"]

    if args.paper:
        plt.rcParams.update({"font.size": 7, "axes.titlesize": 8, "legend.fontsize": 6.5})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5) if args.paper else (14, 5))

    axes[0].plot(epochs, history["train_loss"], label="Train Loss")
    axes[0].plot(epochs, history["val_loss"], label="Validation Loss")
    axes[0].set_title("Training and Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(epochs, history["train_accuracy"], label="Train Accuracy")
    axes[1].plot(epochs, history["val_accuracy"], label="Validation Accuracy")
    axes[1].set_title("Training and Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True)

    fig.tight_layout()
    save(fig, "fig_learning_curves_paper.png" if args.paper else "fig_learning_curves.png")
