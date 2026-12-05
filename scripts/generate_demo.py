# -*- coding: utf-8 -*-
"""
scripts/generate_demo.py
İlk eğitim/prototipleme için konuşma benzeri akustik sentetik veri seti oluşturur:
- data/processed/features_demo.csv  (MFCC + akustik özellikler)
- data/processed/mel_demo.npz       (128x128 Mel Spectrogramlar)
- data/demo_samples/dogal/*.wav     (Örnek Doğal Ses WAV dosyaları)
- data/demo_samples/yapay/*.wav     (Örnek Yapay Ses WAV dosyaları)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import butter, lfilter

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from audio_processor import SAMPLE_RATE, DURATION, extract_features_from_array

PROCESSED_DIR = ROOT / "data" / "processed"
SAMPLES_DIR = ROOT / "data" / "demo_samples"


def _bandpass(sig: np.ndarray, low: float, high: float, sr: int) -> np.ndarray:
    nyq = 0.5 * sr
    b, a = butter(2, [max(low / nyq, 0.01), min(high / nyq, 0.98)], btype="band")
    return lfilter(b, a, sig)


def _synthesize_natural_speech_like(rng: np.random.Generator, sr: int, duration: float) -> np.ndarray:
    """Doğal konuşmaya benzer değişken perde, formant, nefes ve hece zarfı."""
    n_samples = int(sr * duration)
    t = np.linspace(0, duration, n_samples, endpoint=False)

    f0_base = rng.uniform(95, 250)
    # Doğal prosodi / intonasyon + mikro titreşim (jitter)
    f0_t = (
        f0_base
        * (1.0 + 0.08 * np.sin(2 * np.pi * rng.uniform(0.7, 2.0) * t))
        * (1.0 + 0.012 * rng.standard_normal(n_samples))
    )
    phase = 2 * np.pi * np.cumsum(f0_t) / sr

    glottal = np.zeros(n_samples, dtype=np.float32)
    for k in range(1, 10):
        shimmer = 1.0 + 0.08 * np.sin(2 * np.pi * rng.uniform(2, 6) * t)
        glottal += (1.0 / (k ** 1.15)) * shimmer * np.sin(k * phase + rng.uniform(0, 0.5))

    # Formant rezonansları (F1, F2, F3)
    f1 = _bandpass(glottal, rng.uniform(300, 700), rng.uniform(750, 1100), sr)
    f2 = _bandpass(glottal, rng.uniform(1100, 1700), rng.uniform(1800, 2400), sr)
    speech = 0.65 * f1 + 0.35 * f2

    # Hece / nefes zarfı + doğal ortam gürültüsü
    syllable_rate = rng.uniform(2.5, 4.5)
    envelope = 0.45 + 0.55 * np.maximum(0.0, np.sin(2 * np.pi * syllable_rate * t + rng.uniform(0, 3)))
    breath = 0.035 * rng.standard_normal(n_samples)
    sig = speech * envelope + breath
    sig = sig / (np.max(np.abs(sig)) + 1e-9) * 0.8
    return sig.astype(np.float32)


def _synthesize_ai_speech_like(rng: np.random.Generator, sr: int, duration: float) -> np.ndarray:
    """Yapay / vokoder sentezine benzer sabit fazlı, düz enerjili sinyal."""
    n_samples = int(sr * duration)
    t = np.linspace(0, duration, n_samples, endpoint=False)

    f0 = rng.uniform(110, 320)
    # Daha mekanik / tekdüze perde ve faz uyumlu harmonikler
    f0_t = f0 * (1.0 + 0.015 * np.sin(2 * np.pi * 1.5 * t))
    phase = 2 * np.pi * np.cumsum(f0_t) / sr

    vocoder = np.zeros(n_samples, dtype=np.float32)
    for k in range(1, 7):
        vocoder += (1.0 / k) * np.sin(k * phase)

    # Yüksek frekanslı vokoder artığı / metalik tını
    buzz = 0.12 * np.sin(2 * np.pi * rng.uniform(2800, 4200) * t)
    sig = vocoder + buzz + 0.003 * rng.standard_normal(n_samples)
    sig = sig / (np.max(np.abs(sig)) + 1e-9) * 0.8
    return sig.astype(np.float32)


def generate_demo_dataset(n_files: int = 300, n_wav_samples_per_class: int = 5):
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    dogal_dir = SAMPLES_DIR / "dogal"
    yapay_dir = SAMPLES_DIR / "yapay"
    dogal_dir.mkdir(parents=True, exist_ok=True)
    yapay_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    records = []
    mel_list = []
    labels = []

    print(f"[Demo] {n_files} ornek olusturuluyor (Dogal Ses + Yapay Ses)...")
    half = n_files // 2

    for i in range(n_files):
        is_natural = i < half
        if is_natural:
            sig = _synthesize_natural_speech_like(rng, SAMPLE_RATE, DURATION)
            label = 0
            if i < n_wav_samples_per_class:
                sf.write(dogal_dir / f"ornek_dogal_{i+1}.wav", sig, SAMPLE_RATE)
        else:
            sig = _synthesize_ai_speech_like(rng, SAMPLE_RATE, DURATION)
            label = 1
            idx = i - half
            if idx < n_wav_samples_per_class:
                sf.write(yapay_dir / f"ornek_yapay_{idx+1}.wav", sig, SAMPLE_RATE)

        feats = extract_features_from_array(sig, SAMPLE_RATE)
        record = {"file_id": f"demo_{i:04d}", "label": label}
        for j, v in enumerate(feats["mfcc_features"]):
            record[f"feat_{j}"] = float(v)
        records.append(record)
        mel_list.append(feats["mel_fixed"])
        labels.append(label)

        if (i + 1) % 50 == 0:
            print(f"  [{i + 1}/{n_files}] tamamlandi")

    df = pd.DataFrame(records)
    csv_path = PROCESSED_DIR / "features_demo.csv"
    mel_path = PROCESSED_DIR / "mel_demo.npz"
    df.to_csv(csv_path, index=False)
    np.savez_compressed(mel_path, X=np.stack(mel_list, axis=0), y=np.array(labels, dtype=np.int32))

    print(f"[Demo] CSV kaydedildi : {csv_path} ({df.shape})")
    print(f"[Demo] Mel NPZ        : {mel_path}")
    print(f"[Demo] Ornek WAV'lar  : {SAMPLES_DIR}")
    return csv_path, mel_path


if __name__ == "__main__":
    generate_demo_dataset()
