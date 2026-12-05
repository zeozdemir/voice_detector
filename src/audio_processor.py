"""
src/audio_processor.py
Ses dosyalarını okuma, ön işleme (sessizlik kırpma, normalizasyon) ve
doğal/yapay ses ayrımına yönelik akustik özellik çıkarımı.
"""

from typing import Any, Dict, Tuple

import librosa
import numpy as np


# ─── Sabitler ────────────────────────────────────────────────────────────────
SAMPLE_RATE = 16000      # ASVspoof standardı: 16 kHz
DURATION = 4.0           # Sabit analiz penceresi (saniye)
N_MFCC = 40              # MFCC katsayı sayısı
N_MELS = 128             # Mel filtre sayısı
HOP_LENGTH = 512
N_FFT = 2048
MEL_TARGET_FRAMES = 128  # CNN girişi için sabit zaman çerçevesi
FEATURE_DIM = 289        # Toplam akustik özellik vektörü boyutu


# ─── Yardımcı Fonksiyonlar ───────────────────────────────────────────────────

def load_audio(
    file_path: str,
    sr: int = SAMPLE_RATE,
    duration: float = DURATION,
) -> Tuple[np.ndarray, int]:
    """
    Ses dosyasını yükler, sessiz kısımları kırpar, normalize eder ve
    sabit uzunluğa getirir.
    """
    try:
        y, _ = librosa.load(file_path, sr=sr, duration=max(duration * 2.0, 8.0), mono=True)
    except Exception as e:
        raise ValueError(f"Ses dosyası yüklenemedi: {file_path} -> {e}")

    if y is None or len(y) == 0:
        raise ValueError(f"Boş ses dosyası: {file_path}")

    return preprocess_audio_array(y, sr=sr, duration=duration), sr


def preprocess_audio_array(
    y: np.ndarray,
    sr: int = SAMPLE_RATE,
    duration: float = DURATION,
) -> np.ndarray:
    """Bellekteki ses sinyalini kırpar, normalize eder ve sabit uzunluğa getirir."""
    y = np.asarray(y, dtype=np.float32)
    # Baş/son sessizlikleri kırp (kayıt süresine bağlı sıfır yanlılığını önler)
    if float(np.max(np.abs(y))) > 1e-6:
        y_trimmed, _ = librosa.effects.trim(y, top_db=28)
        if len(y_trimmed) >= int(sr * 0.25):
            y = y_trimmed

    y = _normalize_audio(y)
    y = _fix_length(y, sr, duration)
    return y.astype(np.float32)


def _normalize_audio(y: np.ndarray, target_db: float = -20.0) -> np.ndarray:
    """RMS tabanlı ses seviyesi normalizasyonu."""
    rms = float(np.sqrt(np.mean(y ** 2)))
    if rms < 1e-9:
        return y
    target_rms = 10.0 ** (target_db / 20.0)
    normalized = y * (target_rms / rms)
    peak = float(np.max(np.abs(normalized)))
    if peak > 1.0:
        normalized = normalized / peak
    return normalized


def _fix_length(y: np.ndarray, sr: int, duration: float) -> np.ndarray:
    """
    Sesi sabit uzunluğa getirir.
    Kısa kayıtlarda sıfır doldurmak yerine aktif konuşmayı tekrarlar (tile);
    böylece sıfır-sessizlik bölgeleri MFCC/ZCR ortalamalarını bozmaz.
    """
    target_len = int(sr * duration)
    if len(y) >= target_len:
        return y[:target_len]
    if len(y) == 0:
        return np.zeros(target_len, dtype=np.float32)
    reps = int(np.ceil(target_len / len(y)))
    return np.tile(y, reps)[:target_len]


# ─── Özellik Çıkarımı ────────────────────────────────────────────────────────

def extract_mfcc(
    y: np.ndarray,
    sr: int = SAMPLE_RATE,
    n_mfcc: int = N_MFCC,
) -> np.ndarray:
    """
    Pre-emphasis sonrası MFCC + Delta + Delta² istatistiklerini çıkarır.
    (40 * 6 = 240 boyut)
    """
    y_emph = librosa.effects.preemphasis(y, coef=0.97)
    mfcc = librosa.feature.mfcc(
        y=y_emph, sr=sr, n_mfcc=n_mfcc, n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    mfcc_delta = librosa.feature.delta(mfcc)
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)

    features = np.concatenate([
        np.mean(mfcc, axis=1),
        np.std(mfcc, axis=1),
        np.mean(mfcc_delta, axis=1),
        np.std(mfcc_delta, axis=1),
        np.mean(mfcc_delta2, axis=1),
        np.std(mfcc_delta2, axis=1),
    ])
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def extract_mel_spectrogram(
    y: np.ndarray,
    sr: int = SAMPLE_RATE,
    n_mels: int = N_MELS,
) -> np.ndarray:
    """Log-Mel Spectrogram çıkarır: (n_mels, time_frames)."""
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_mels=n_mels, n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)
    return np.nan_to_num(log_mel, nan=-80.0).astype(np.float32)


def extract_mel_resized(
    y: np.ndarray,
    sr: int = SAMPLE_RATE,
    n_mels: int = N_MELS,
    target_frames: int = MEL_TARGET_FRAMES,
) -> np.ndarray:
    """CNN ve 2D modeller için sabit (n_mels, target_frames) Mel Spectrogram."""
    mel = extract_mel_spectrogram(y, sr=sr, n_mels=n_mels)
    frames = mel.shape[1]
    if frames > target_frames:
        mel = mel[:, :target_frames]
    elif frames < target_frames:
        mel = np.pad(mel, ((0, 0), (0, target_frames - frames)), mode="edge")
    return mel.astype(np.float32)


def _extract_pitch_dynamics(y: np.ndarray, sr: int) -> np.ndarray:
    """
    Temel frekans (F0) ve mikro perde titreşimi (jitter benzeri) çıkarır. (4 boyut)
    İnsan sesi doğal mikro-dalgalanma taşır; TTS/vokoder daha mekaniktir.
    """
    try:
        f0 = librosa.yin(y, fmin=60, fmax=450, sr=sr, frame_length=N_FFT, hop_length=HOP_LENGTH)
        voiced = f0[(f0 > 65) & (f0 < 440) & np.isfinite(f0)]
        if len(voiced) < 4:
            return np.zeros(4, dtype=np.float32)
        f0_mean = float(np.mean(voiced))
        f0_std = float(np.std(voiced))
        f0_iqr = float(np.percentile(voiced, 75) - np.percentile(voiced, 25))
        jitter = float(np.mean(np.abs(np.diff(voiced))) / (f0_mean + 1e-6))
        return np.array([f0_mean, f0_std, f0_iqr, jitter], dtype=np.float32)
    except Exception:
        return np.zeros(4, dtype=np.float32)


def extract_extra_features(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """
    Doğal/yapay ses ayrımını güçlendiren akustik özellikler (49 boyut):
    - ZCR (mean, std) [2]
    - Spectral Centroid (mean, std) [2]
    - Spectral Bandwidth (mean, std) [2]
    - Spectral Rolloff (mean, std) [2]
    - Spectral Contrast (7 bant mean + 7 bant std) [14]
    - Spectral Flatness (mean, std) [2]
    - F0 Pitch & Jitter dinamikleri [4]
    - RMS enerji dinamikleri (std, max/mean, frame diff) [3]
    - Chroma [12] + Tonnetz [6] [18]
    """
    zcr = librosa.feature.zero_crossing_rate(y, hop_length=HOP_LENGTH)[0]
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)[0]
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)[0]
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)[0]

    contrast = librosa.feature.spectral_contrast(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)
    flatness = librosa.feature.spectral_flatness(y=y, n_fft=N_FFT, hop_length=HOP_LENGTH)[0]

    rms = librosa.feature.rms(y=y, hop_length=HOP_LENGTH)[0]
    rms_mean = float(np.mean(rms)) + 1e-9
    rms_stats = np.array([
        float(np.std(rms)),
        float(np.max(rms) / rms_mean),
        float(np.mean(np.abs(np.diff(rms))) / rms_mean) if len(rms) > 1 else 0.0,
    ], dtype=np.float32)

    pitch_stats = _extract_pitch_dynamics(y, sr)

    chroma = np.mean(
        librosa.feature.chroma_stft(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH),
        axis=1,
    )

    harmonic = librosa.effects.harmonic(y)
    if float(np.max(np.abs(harmonic))) < 1e-7:
        tonnetz = np.zeros(6, dtype=np.float32)
    else:
        tonnetz = np.mean(librosa.feature.tonnetz(y=harmonic, sr=sr), axis=1)

    features = np.concatenate([
        [float(np.mean(zcr)), float(np.std(zcr))],
        [float(np.mean(centroid)), float(np.std(centroid))],
        [float(np.mean(bandwidth)), float(np.std(bandwidth))],
        [float(np.mean(rolloff)), float(np.std(rolloff))],
        np.mean(contrast, axis=1),
        np.std(contrast, axis=1),
        [float(np.mean(flatness)), float(np.std(flatness))],
        pitch_stats,
        rms_stats,
        chroma,
        tonnetz,
    ])
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def extract_features_from_array(y: np.ndarray, sr: int = SAMPLE_RATE) -> Dict[str, Any]:
    """Bellekteki ön-işlenmiş ses dizisinden tüm özellikleri çıkarır."""
    mfcc_feats = extract_mfcc(y, sr)
    extra_feats = extract_extra_features(y, sr)
    rf_features = np.concatenate([mfcc_feats, extra_feats]).astype(np.float32)
    mel_spec = extract_mel_spectrogram(y, sr)
    mel_fixed = extract_mel_resized(y, sr)

    return {
        "mfcc_features": rf_features,
        "mel_spectrogram": mel_spec,
        "mel_fixed": mel_fixed,
        "sample_rate": sr,
        "duration": float(len(y) / sr),
        "raw_audio": y,
    }


def extract_full_features(file_path: str) -> Dict[str, Any]:
    """
    Bir ses dosyasından tüm özellikleri çıkarır.

    Returns:
        {
            'mfcc_features': np.ndarray (289,) -> RF/GB/MLP için
            'mel_spectrogram': np.ndarray (128, T) -> Görselleştirme
            'mel_fixed': np.ndarray (128, 128) -> CNN için
            'sample_rate': int
            'duration': float
            'raw_audio': np.ndarray
        }
    """
    y, sr = load_audio(file_path)
    return extract_features_from_array(y, sr)


def apply_mic_augmentation(
    y: np.ndarray,
    sr: int = SAMPLE_RATE,
    seed: int = 0,
) -> np.ndarray:
    """
    Eğitim verisine gerçekçi mikrofon ve oda akustiği varyasyonu ekler:
    hafif band-geçiren mikrofon yanıtı + düşük seviyeli ortam gürültüsü.
    """
    from scipy.signal import butter, lfilter

    rng = np.random.default_rng(seed)
    nyq = 0.5 * sr
    low = float(rng.uniform(110.0, 240.0)) / nyq
    high = float(rng.uniform(6200.0, 7600.0)) / nyq
    b, a = butter(2, [max(0.01, low), min(0.97, high)], btype="band")
    y_filt = lfilter(b, a, y).astype(np.float32)

    rms = float(np.sqrt(np.mean(y_filt ** 2))) + 1e-9
    snr_db = float(rng.uniform(18.0, 32.0))
    noise_rms = rms / (10.0 ** (snr_db / 20.0))
    noise = rng.standard_normal(len(y_filt)).astype(np.float32) * noise_rms
    return preprocess_audio_array(y_filt + noise, sr=sr, duration=DURATION)
