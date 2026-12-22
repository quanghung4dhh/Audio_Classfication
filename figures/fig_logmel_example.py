"""Waveform / FFT / STFT / Log-Mel analysis of one clip, same layout and
processing as src/eda.py (native sample rate; first row of UrbanSound8K.csv).

  python figures/fig_logmel_example.py                  # first clip in archive/
  python figures/fig_logmel_example.py --audio my.wav   # any audio file

Without the dataset and without --audio a labelled synthetic clip is used.
"""
import argparse

import librosa
import librosa.display
import numpy as np
import pandas as pd
from _common import DATA_ROOT, plt, save


def load_clip(audio_arg):
    if audio_arg:
        y, sr = librosa.load(audio_arg, sr=None, mono=True)
        return y, sr, audio_arg
    csv = DATA_ROOT / "UrbanSound8K.csv"
    if csv.is_file():
        row = pd.read_csv(csv).iloc[0]
        path = DATA_ROOT / f"fold{int(row['fold'])}" / row["slice_file_name"]
        y, sr = librosa.load(str(path), sr=None, mono=True)
        return y, sr, row["class"]
    sr = 22050
    t = np.arange(int(sr * 0.6)) / sr
    f = 700 + 300 * np.sin(2 * np.pi * 2 * t)
    y = (0.6 * np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-3 * t)).astype(np.float32)
    return y, sr, "synthetic demo (dataset not found)"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio")
    args = ap.parse_args()
    y, sr, label = load_clip(args.audio)

    n_fft, hop_length = 2048, 512
    segment = y[:n_fft]
    if len(segment) < n_fft:
        segment = np.pad(segment, (0, n_fft - len(segment)))
    spectrum = np.abs(np.fft.rfft(segment * np.hanning(n_fft)))
    frequencies = np.fft.rfftfreq(n_fft, d=1 / sr)

    stft_db = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length)), ref=np.max)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=64, power=2.0)
    mel_db = librosa.power_to_db(mel, ref=np.max)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    librosa.display.waveshow(y, sr=sr, ax=axes[0, 0])
    axes[0, 0].set_title("Waveform")
    axes[0, 0].set_xlabel("Time (seconds)")
    axes[0, 0].set_ylabel("Amplitude")
    axes[0, 1].plot(frequencies, spectrum)
    axes[0, 1].set_title("FFT Magnitude Spectrum")
    axes[0, 1].set_xlabel("Frequency (Hz)")
    axes[0, 1].set_ylabel("Magnitude")
    im1 = librosa.display.specshow(stft_db, sr=sr, hop_length=hop_length, x_axis="time", y_axis="log", ax=axes[1, 0])
    axes[1, 0].set_title("STFT Spectrogram")
    fig.colorbar(im1, ax=axes[1, 0], format="%+2.0f dB")
    im2 = librosa.display.specshow(mel_db, sr=sr, hop_length=hop_length, x_axis="time", y_axis="mel", ax=axes[1, 1])
    axes[1, 1].set_title("Log-Mel Spectrogram")
    fig.colorbar(im2, ax=axes[1, 1], format="%+2.0f dB")
    fig.suptitle(f"Audio analysis: {label}", fontsize=14)
    fig.tight_layout()
    save(fig, "fig_logmel_example.png", dpi=150)
