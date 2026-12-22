"""Shared helpers for the figure scripts (run any script from the repo root).

Every script reproduces the figure exactly as the original project code drew it
(src/plot_history.py, src/evaluate.py, src/eda.py, assets/*.png).
Scripts with a `--paper` flag also write a compact variant (same style, larger
relative fonts) that stays legible when scaled into an IEEE column.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: always writes files, never needs a display
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # so `from src...` works

OUT_DIR = ROOT / "outputs" / "figures"
REPORT_DIR = ROOT / "outputs" / "reports"
DATA_ROOT = ROOT / "archive"  # UrbanSound8K (not included in the repo)

CLASS_NAMES = [
    "air_conditioner", "car_horn", "children_playing", "dog_bark",
    "drilling", "engine_idling", "gun_shot", "jackhammer",
    "siren", "street_music",
]


def save(fig, name: str, dpi: int = 300) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / name
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path.relative_to(ROOT)}")
    return path


def draw_flow_h(labels, figsize, fontsize):
    """Horizontal block diagram in the same style as the draw.io figures of the
    project (white boxes, black outline, black arrows)."""
    from matplotlib.patches import FancyArrowPatch, Rectangle

    n = len(labels)
    box_w, gap, box_h = 1.2, 0.3, 0.8
    total_w = n * box_w + (n - 1) * gap
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(-0.02, total_w + 0.02)
    ax.set_ylim(0, box_h)
    ax.axis("off")
    for i, text in enumerate(labels):
        x = i * (box_w + gap)
        ax.add_patch(Rectangle((x, 0.02), box_w, box_h - 0.04, fc="white", ec="black", lw=1.0))
        ax.text(x + box_w / 2, box_h / 2, text, ha="center", va="center",
                fontsize=fontsize, linespacing=1.15)
        if i < n - 1:
            ax.add_patch(FancyArrowPatch((x + box_w, box_h / 2), (x + box_w + gap, box_h / 2),
                                         arrowstyle="-|>", mutation_scale=9, lw=1.0, color="black"))
    return fig
