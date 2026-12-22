"""System block diagram (same content as assets/Block_diagram.png).
Run: python figures/fig_system_block.py"""
from _common import draw_flow_h, save

LABELS = [
    "Dữ liệu âm thanh\nUrbanSound8K",
    "Tiền xử lý và trích\nxuất đặc trưng",
    "Mô hình CNN",
    "Kết quả dự đoán\n10 lớp âm thanh",
    "Đánh giá mô hình",
]

if __name__ == "__main__":
    save(draw_flow_h(LABELS, figsize=(7.2, 0.95), fontsize=7), "fig_system_block.png")
