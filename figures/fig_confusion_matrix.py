"""Test confusion matrix, drawn exactly as src/evaluate.py does
(ConfusionMatrixDisplay, Blues, 12x10, 45-degree labels).

Default  : reads outputs/reports/confusion_matrix.csv (saved from the real
           evaluation) -> no dataset, no checkpoint, no GPU needed.
Recompute: python figures/fig_confusion_matrix.py --recompute
           needs archive/ (UrbanSound8K) and outputs/checkpoints/best_cnn.pth;
           re-runs the model on fold 10 and overwrites the CSV.
Paper    : python figures/fig_confusion_matrix.py --paper   (compact variant)
"""
import argparse

import numpy as np
from _common import CLASS_NAMES, REPORT_DIR, ROOT, plt, save
from sklearn.metrics import ConfusionMatrixDisplay

CSV = REPORT_DIR / "confusion_matrix.csv"


def recompute():
    import torch
    from sklearn.metrics import confusion_matrix

    from src.config import BATCH_SIZE, NUM_CLASSES
    from src.data import build_dataloaders
    from src.evaluate import evaluate, load_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = build_dataloaders(batch_size=BATCH_SIZE, num_workers=0)["test"]
    y_true, y_pred = evaluate(load_model(device), loader, device)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    np.savetxt(CSV, cm, fmt="%d", delimiter=",")
    print("Updated", CSV.relative_to(ROOT))
    return cm


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--paper", action="store_true")
    args = ap.parse_args()

    cm = recompute() if args.recompute else np.loadtxt(CSV, delimiter=",", dtype=int)

    display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES)
    if args.paper:
        plt.rcParams.update({"font.size": 6})
    fig, ax = plt.subplots(figsize=(4.6, 4.0) if args.paper else (12, 10))
    display.plot(ax=ax, cmap="Blues", xticks_rotation=45, values_format="d", colorbar=False)
    ax.set_title("CNN Baseline - UrbanSound8K Test Confusion Matrix")
    fig.tight_layout()
    save(fig, "fig_confusion_matrix_paper.png" if args.paper else "fig_confusion_matrix.png")
