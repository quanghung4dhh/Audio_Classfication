"""CNN block diagram (same content as assets/cnn_block.png).
Run: python figures/fig_cnn_arch.py"""
from _common import draw_flow_h, save

LABELS = [
    "ConvBlock",
    "Adaptive Average\nPooling",
    "Flatten",
    "Dropout",
    "Fully Connected\nLayer",
]

if __name__ == "__main__":
    save(draw_flow_h(LABELS, figsize=(7.2, 0.95), fontsize=7), "fig_cnn_arch.png")
