"""
src/ssl_features.py
Önceden eğitilmiş öz-denetimli konuşma modeli (WavLM Base+) ile özellik çıkarımı.

MFCC gibi elle tasarlanmış özellikler kayıt zincirini (mikrofon, codec) kolayca
ezberler; WavLM ise 94 bin saat gerçek konuşmayla eğitildiği için insan sesinin
ince yapısını temsil eder. Sahte ses tespitinde hiç görülmemiş kaynaklara
genellemede en iyi bilinen yaklaşım budur.

Her 4 sn'lik pencere için 13 katmanın zaman-ortalaması alınır -> (13, 768).
"""

import os
from typing import List, Optional

import librosa
import numpy as np

from audio_processor import DURATION, SAMPLE_RATE, load_audio, preprocess_audio_array

SSL_MODEL_NAME = "microsoft/wavlm-base-plus"
N_LAYERS = 13
HIDDEN = 768

_model = None


def _get_model():
    global _model
    if _model is None:
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        import torch
        from transformers import WavLMModel

        torch.set_num_threads(max(1, (os.cpu_count() or 4)))
        _model = WavLMModel.from_pretrained(SSL_MODEL_NAME).eval()
    return _model


def _normalize_input(y: np.ndarray) -> np.ndarray:
    """WavLM'in beklediği sıfır ortalama / birim varyans normalizasyonu."""
    return ((y - y.mean()) / (y.std() + 1e-7)).astype(np.float32)


def embed_arrays(arrays: List[np.ndarray], batch_size: int = 8) -> np.ndarray:
    """Eşit uzunlukta (4 sn) ön-işlenmiş sinyallerden (n, 13, 768) katman ortalamaları."""
    import torch

    model = _get_model()
    out = []
    for i in range(0, len(arrays), batch_size):
        batch = np.stack([_normalize_input(a) for a in arrays[i : i + batch_size]])
        with torch.inference_mode():
            hs = model(torch.from_numpy(batch), output_hidden_states=True).hidden_states
        out.append(torch.stack([h.mean(dim=1) for h in hs], dim=1).numpy())
    return np.concatenate(out).astype(np.float32)


def load_clip(path: str) -> np.ndarray:
    """Eğitimde kullanılan tek 4 sn'lik pencere (audio_processor ile aynı ön-işleme)."""
    y, _ = load_audio(path)
    return y


def load_windows(path: str, max_windows: int = 6, max_seconds: float = 40.0) -> List[np.ndarray]:
    """
    Tahmin için: sesin ilk max_seconds'ını 4 sn'lik pencerelere böler.
    Uzun kayıtlarda tek pencereye bağlı kalmamak için birden fazla pencerenin
    olasılığı ortalanır.
    """
    y, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True, duration=max_seconds)
    if len(y) == 0:
        raise ValueError(f"Boş ses dosyası: {path}")
    if float(np.max(np.abs(y))) > 1e-6:
        yt, _ = librosa.effects.trim(y, top_db=28)
        if len(yt) >= int(SAMPLE_RATE * 0.25):
            y = yt
    win = int(SAMPLE_RATE * DURATION)
    if len(y) <= win * 1.5:
        return [preprocess_audio_array(y)]
    starts = list(range(0, len(y) - win + 1, win))[:max_windows]
    return [preprocess_audio_array(y[s : s + win]) for s in starts]


def select_layers(emb: np.ndarray, spec: dict) -> np.ndarray:
    """
    (n, 13, 768) -> sınıflandırıcı girişi.
    spec = {"mode": "avg"|"concat", "layers": [..]}
    """
    sel = emb[:, spec["layers"], :]
    if spec["mode"] == "avg":
        return sel.mean(axis=1)
    return sel.reshape(len(emb), -1)


def predict_file(bundle: dict, path: str) -> Optional[dict]:
    """Kaydedilmiş SSL paketini kullanarak dosya için yapay-ses olasılığı döndürür."""
    windows = load_windows(path)
    emb = embed_arrays(windows)
    X = bundle["scaler"].transform(select_layers(emb, bundle["layer_spec"]))
    p_ai = bundle["clf"].predict_proba(X)[:, 1]
    return {"p_ai": float(np.mean(p_ai)), "n_windows": len(windows), "window_p_ai": p_ai.tolist()}
