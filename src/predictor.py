"""
src/predictor.py
Eğitilmiş modeli kullanarak tek bir ses dosyasını veya toplu ses klasörünü analiz eder.
Çıktı sınıfları:
    0 -> Doğal Ses
    1 -> Yapay Ses
"""

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np

from audio_processor import extract_full_features


# ─── Yollar ──────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
MODELS_DIR = ROOT / "models" / "saved"

LABEL_NATURAL = "Doğal Ses"
LABEL_AI = "Yapay Ses"


def get_available_models() -> Dict[str, str]:
    """Diskte mevcut eğitilmiş modelleri döndürür."""
    candidates = {
        "WavLM (Önerilen)": "ssl_model",
        "En İyi Model (Otomatik)": "best_model",
        "Random Forest": "rf_model",
        "Gradient Boosting": "gb_model",
        "MLP Neural Net": "mlp_model",
    }
    available = {}
    for display_name, prefix in candidates.items():
        if (MODELS_DIR / f"{prefix}.joblib").exists():
            available[display_name] = prefix
    return available


def load_model_metadata() -> Optional[Dict[str, Any]]:
    """Eğitim metrikleri ve veri seti bilgisini döndürür."""
    meta_path = MODELS_DIR / "model_comparison.json"
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


class VoicePredictor:
    """
    Ses dosyasını analiz ederek Doğal Ses / Yapay Ses oranlarını döndüren sınıf.
    """

    def __init__(self, model_prefix: Optional[str] = None):
        self.model = None
        self.scaler = None
        if model_prefix is None:
            if (MODELS_DIR / "best_model.joblib").exists():
                model_prefix = "best_model"
            else:
                model_prefix = "rf_model"
        self.model_prefix = model_prefix
        self._load()

    def _load(self):
        """Model ve scaler'ı diskten yükler."""
        model_path = MODELS_DIR / f"{self.model_prefix}.joblib"
        scaler_path = MODELS_DIR / f"{self.model_prefix}_scaler.joblib"

        if not model_path.exists() or not scaler_path.exists():
            raise FileNotFoundError(
                f"Model bulunamadi: {model_path}\n"
                "Lutfen once src/model_trainer.py ile modeli egitin."
            )

        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)
        print(f"[Predictor] Model yuklendi: {model_path.name}")

    def predict(self, audio_path: str) -> Dict[str, Any]:
        """
        Tek bir ses dosyasını analiz eder.

        Returns:
            {
                'natural_pct': float  -> Doğal Ses yüzdesi (0-100)
                'human_pct'  : float  -> natural_pct ile aynı (geriye dönük uyumluluk)
                'ai_pct'     : float  -> Yapay Ses yüzdesi (0-100)
                'verdict'    : str    -> 'Doğal Ses' veya 'Yapay Ses'
                'confidence' : str    -> 'Yüksek' / 'Orta' / 'Düşük'
                'raw_proba'  : list   -> [natural_prob, ai_prob]
                'duration_sec': float
                'model_name' : str
            }
        """
        feats = extract_full_features(audio_path)
        X = feats["mfcc_features"].reshape(1, -1)
        X_scaled = self.scaler.transform(X)

        proba = self.model.predict_proba(X_scaled)[0]
        natural_prob = float(proba[0])
        ai_prob = float(proba[1])

        natural_pct = round(natural_prob * 100.0, 1)
        ai_pct = round(100.0 - natural_pct, 1)
        verdict = LABEL_NATURAL if natural_pct >= 50.0 else LABEL_AI

        max_prob = max(natural_pct, ai_pct)
        if max_prob >= 80.0:
            confidence = "Yüksek"
        elif max_prob >= 60.0:
            confidence = "Orta"
        else:
            confidence = "Düşük"

        return {
            "natural_pct": natural_pct,
            "human_pct": natural_pct,
            "ai_pct": ai_pct,
            "verdict": verdict,
            "confidence": confidence,
            "raw_proba": [round(natural_prob, 4), round(ai_prob, 4)],
            "duration_sec": feats["duration"],
            "model_name": self.model_prefix,
            "demo_mode": False,
        }

    def predict_batch(self, audio_paths: List[str]) -> List[Dict[str, Any]]:
        """Birden fazla ses dosyasını toplu analiz eder."""
        results = []
        for path in audio_paths:
            try:
                res = self.predict(str(path))
                res["file_name"] = Path(path).name
                res["file_path"] = str(path)
                res["status"] = "ok"
            except Exception as e:
                res = {
                    "file_name": Path(path).name,
                    "file_path": str(path),
                    "natural_pct": None,
                    "ai_pct": None,
                    "verdict": "Hata",
                    "confidence": "-",
                    "status": f"error: {e}",
                }
            results.append(res)
        return results


def _result_from_prob(natural_prob: float, duration: float, model_name: str) -> Dict[str, Any]:
    natural_pct = round(natural_prob * 100.0, 1)
    ai_pct = round(100.0 - natural_pct, 1)
    max_prob = max(natural_pct, ai_pct)
    confidence = "Yüksek" if max_prob >= 80.0 else ("Orta" if max_prob >= 60.0 else "Düşük")
    return {
        "natural_pct": natural_pct,
        "human_pct": natural_pct,
        "ai_pct": ai_pct,
        "verdict": LABEL_NATURAL if natural_pct >= 50.0 else LABEL_AI,
        "confidence": confidence,
        "raw_proba": [round(natural_prob, 4), round(1.0 - natural_prob, 4)],
        "duration_sec": duration,
        "model_name": model_name,
        "demo_mode": False,
    }


class SSLPredictor(VoicePredictor):
    """
    WavLM Base+ gömmeleri + lojistik regresyon.
    Uzun kayıtlarda en fazla 6 adet 4 sn'lik pencerenin olasılığı ortalanır.
    """

    def _load(self):
        path = MODELS_DIR / f"{self.model_prefix}.joblib"
        if not path.exists():
            raise FileNotFoundError(f"Model bulunamadi: {path}")
        self.bundle = joblib.load(path)
        print(f"[Predictor] SSL model yuklendi: {path.name}")

    def predict(self, audio_path: str) -> Dict[str, Any]:
        from ssl_features import predict_file

        r = predict_file(self.bundle, audio_path)
        res = _result_from_prob(1.0 - r["p_ai"], 4.0 * r["n_windows"], "WavLM + LogReg")
        res["n_windows"] = r["n_windows"]
        return res


class DemoPredictor:
    """Eğitilmiş model yoksa arayüzü test etmek için demo tahmin üretir."""

    def predict(self, audio_path: str) -> Dict[str, Any]:
        h = int(hashlib.md5(audio_path.encode()).hexdigest(), 16)
        natural_pct = round(40.0 + (h % 400) / 10.0, 1)
        natural_pct = min(99.9, max(0.1, natural_pct))
        ai_pct = round(100.0 - natural_pct, 1)
        verdict = LABEL_NATURAL if natural_pct >= 50.0 else LABEL_AI
        max_p = max(natural_pct, ai_pct)
        confidence = "Yüksek" if max_p >= 80 else ("Orta" if max_p >= 60 else "Düşük")

        return {
            "natural_pct": natural_pct,
            "human_pct": natural_pct,
            "ai_pct": ai_pct,
            "verdict": verdict,
            "confidence": confidence,
            "raw_proba": [round(natural_pct / 100.0, 4), round(ai_pct / 100.0, 4)],
            "duration_sec": 4.0,
            "model_name": "demo_mode",
            "demo_mode": True,
        }

    def predict_batch(self, audio_paths: List[str]) -> List[Dict[str, Any]]:
        results = []
        for path in audio_paths:
            res = self.predict(str(path))
            res["file_name"] = Path(path).name
            res["file_path"] = str(path)
            res["status"] = "ok"
            results.append(res)
        return results


def get_predictor(model_prefix: Optional[str] = None) -> Any:
    """Mevcut eğitilmiş modeli yükler; yoksa demo modunu açar."""
    if model_prefix is None and (MODELS_DIR / "ssl_model.joblib").exists():
        model_prefix = "ssl_model"
    try:
        if model_prefix == "ssl_model":
            return SSLPredictor(model_prefix="ssl_model")
        return VoicePredictor(model_prefix=model_prefix)
    except FileNotFoundError:
        print("[Predictor] Model bulunamadi -> Demo modu aktif.")
        return DemoPredictor()
