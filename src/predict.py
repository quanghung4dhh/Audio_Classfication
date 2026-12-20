import sys
from pathlib import Path

import torch

from src.cnn import AudioCNN
from src.preprocess import load_fixed_audio, waveform_to_log_mel

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "outputs" / "checkpoints" / "best_cnn.pth"

CLASS_NAMES = [
    "air_conditioner", "car_horn", "children_playing", "dog_bark",
    "drilling", "engine_idling", "gun_shot", "jackhammer",
    "siren", "street_music",
]


def predict(audio_path: str, top_k: int = 3):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = AudioCNN(num_classes=10).to(device)
    ckpt = torch.load(CKPT, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Tiền xử lý giống hệt lúc huấn luyện: mono, 16 kHz, 4 s, log-Mel 64x201
    waveform = load_fixed_audio(audio_path)
    log_mel = waveform_to_log_mel(waveform)
    x = torch.from_numpy(log_mel).unsqueeze(
        0).unsqueeze(0).to(device)  # [1,1,64,201]

    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]

    top = probs.topk(top_k)
    return [(CLASS_NAMES[i], p.item()) for p, i in zip(top.values, top.indices)]


if __name__ == "__main__":
    for name, p in predict(sys.argv[1]):
        print(f"{name:18s} {p * 100:5.1f}%")
