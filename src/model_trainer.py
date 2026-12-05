"""
src/model_trainer.py
Random Forest, Gradient Boosting ve MLP modellerinin eğitimi,
karşılaştırılması, değerlendirilmesi (Accuracy, Precision, Recall, F1, ROC-AUC, EER)
ve kaydedilmesi.
Sınıflar:
    0 -> Doğal Ses (bonafide)
    1 -> Yapay Ses (spoof)
"""

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight


# ─── Yollar ──────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models" / "saved"
ASSETS_DIR = ROOT / "assets"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["Doğal Ses", "Yapay Ses"]


# ─── Veri Yükleme ────────────────────────────────────────────────────────────

def load_features(csv_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """CSV'den özellik matrisi ve etiket vektörü döndürür."""
    df = pd.read_csv(csv_path)

    feature_cols = [c for c in df.columns if c.startswith("feat_")]
    X = np.nan_to_num(df[feature_cols].values.astype(np.float32), nan=0.0)
    y = df["label"].values.astype(int)

    print(f"[Trainer] Yuklendi: X={X.shape}, y={y.shape}")
    print(f"  Dogal Ses (0): {(y == 0).sum()} | Yapay Ses (1): {(y == 1).sum()}")
    return X, y


def compute_eer(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Equal Error Rate (EER) hesaplar (ASVspoof standart metriği)."""
    if len(np.unique(y_true)) < 2:
        return 0.0
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[idx] + fnr[idx]) / 2.0)


# ─── Modeller ────────────────────────────────────────────────────────────────

def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    calibrate: bool = True,
) -> Any:
    """Random Forest modelini eğitir ve olasılık kalibrasyonu uygular."""
    print("[Trainer] Random Forest egitiliyor...")
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=4,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    min_class = int(np.min(np.bincount(y_train)))
    if calibrate and min_class >= 3:
        cv_folds = min(3 if len(X_train) > 8000 else 5, min_class)
        model = CalibratedClassifierCV(rf, method="isotonic", cv=cv_folds)
    else:
        model = rf

    model.fit(X_train, y_train)
    return model


def train_gradient_boosting(X_train: np.ndarray, y_train: np.ndarray) -> Any:
    """Gradient Boosting modeli (karşılaştırma için)."""
    print("[Trainer] Gradient Boosting egitiliyor...")
    gb = GradientBoostingClassifier(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=4,
        random_state=42,
    )
    sample_weight = compute_sample_weight("balanced", y_train)
    gb.fit(X_train, y_train, sample_weight=sample_weight)
    return gb


def train_mlp_classifier(X_train: np.ndarray, y_train: np.ndarray) -> Any:
    """Çok katmanlı yapay sinir ağı (MLP) modeli."""
    print("[Trainer] MLP Neural Network egitiliyor...")
    min_class = int(np.min(np.bincount(y_train)))
    use_early_stopping = len(X_train) >= 50 and min_class >= 15
    mlp = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        max_iter=400,
        early_stopping=use_early_stopping,
        random_state=42,
    )
    if min_class >= 5 and len(X_train) < 8000:
        model = CalibratedClassifierCV(mlp, method="sigmoid", cv=min(5, min_class))
    else:
        model = mlp
    model.fit(X_train, y_train)
    return model


# ─── Değerlendirme ve Görselleştirme ─────────────────────────────────────────

def evaluate_model(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_name: str = "Model",
) -> Dict[str, float]:
    """Model performans metriklerini hesaplar ve grafiklerini kaydeder."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    roc_auc = (
        float(roc_auc_score(y_test, y_prob))
        if len(np.unique(y_test)) > 1
        else 1.0
    )

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": roc_auc,
        "eer": compute_eer(y_test, y_prob),
    }

    print(f"\n{'=' * 54}")
    print(f" {model_name} - Degerlendirme Sonuclari")
    print(f"{'=' * 54}")
    for k, v in metrics.items():
        print(f"  {k:12s}: {v:.4f}")
    print()
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=["Dogal Ses (0)", "Yapay Ses (1)"],
            zero_division=0,
        )
    )

    _plot_confusion_matrix(y_test, y_pred, model_name)
    _plot_roc_curve(y_test, y_prob, model_name, metrics["roc_auc"])
    return metrics


def _plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, model_name: str):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=ax,
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
    )
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gerçek")
    ax.set_title(f"{model_name} – Confusion Matrix")
    plt.tight_layout()
    slug = model_name.lower().replace(" ", "_")
    out = ASSETS_DIR / f"confusion_matrix_{slug}.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"[Trainer] Confusion matrix kaydedildi -> {out}")


def _plot_roc_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    model_name: str,
    auc: float,
):
    if len(np.unique(y_true)) < 2:
        return
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, lw=2, label=f"AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"{model_name} – ROC Eğrisi")
    ax.legend(loc="lower right")
    plt.tight_layout()
    slug = model_name.lower().replace(" ", "_")
    out = ASSETS_DIR / f"roc_{slug}.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"[Trainer] ROC egrisi kaydedildi -> {out}")


def _plot_model_comparison(comparison: Dict[str, Dict[str, float]]):
    """Tüm modellerin Accuracy, Precision, Recall ve F1 skorlarını karşılaştırır."""
    rows = []
    for model_name, metrics in comparison.items():
        for metric_key in ["accuracy", "precision", "recall", "f1_score", "roc_auc"]:
            rows.append({
                "Model": model_name,
                "Metrik": metric_key.upper(),
                "Skor": metrics.get(metric_key, 0.0),
            })

    df_plot = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=df_plot, x="Metrik", y="Skor", hue="Model", ax=ax)
    ax.set_ylim(0, 1.08)
    ax.set_title("Model Performans Karşılaştırması (Doğal Ses vs Yapay Ses)")
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    out = ASSETS_DIR / "model_comparison.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"[Trainer] Model karsilastirma grafigi -> {out}")


# ─── Kaydetme / Yükleme ──────────────────────────────────────────────────────

def save_model(model: Any, scaler: StandardScaler, path_prefix: str = "rf_model"):
    """Modeli ve ölçekleyiciyi kaydeder."""
    model_path = MODELS_DIR / f"{path_prefix}.joblib"
    scaler_path = MODELS_DIR / f"{path_prefix}_scaler.joblib"
    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)
    print(f"[Trainer] Model kaydedildi -> {model_path}")


def load_model(path_prefix: str = "rf_model"):
    """Kaydedilmiş modeli ve ölçekleyiciyi yükler."""
    model_path = MODELS_DIR / f"{path_prefix}.joblib"
    scaler_path = MODELS_DIR / f"{path_prefix}_scaler.joblib"
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    return model, scaler


# ─── Ana Eğitim Akışı ────────────────────────────────────────────────────────

def run_training_pipeline(
    features_csv: str,
    test_size: float = 0.2,
    mel_npz_path: Optional[str] = None,
    dataset_label: str = "Eğitim Veri Seti",
    eval_csv: Optional[str] = None,
) -> Tuple[Any, StandardScaler, Dict[str, Any]]:
    """
    Tam eğitim ve model karşılaştırma boru hattı:
    1. Özellikleri yükle
    2. Ölçekle ve eğitim/test olarak böl (veya resmi eval CSV kullan)
    3. Random Forest, Gradient Boosting ve MLP eğit
    4. Opsiyonel Mel-CNN / Mel-NN eğit (tahmin yoluna bağlanmaz)
    5. Metrikleri karşılaştır, grafikleri üret ve en iyi modeli kaydet
    """
    X, y = load_features(features_csv)
    if len(np.unique(y)) < 2:
        raise ValueError(
            "Egitim icin hem Dogal Ses (0) hem de Yapay Ses (1) ornekleri gereklidir."
        )

    scaler = StandardScaler()
    if eval_csv and Path(eval_csv).exists():
        X_eval, y_eval = load_features(eval_csv)
        X_train = scaler.fit_transform(X)
        y_train = y
        X_test = scaler.transform(X_eval)
        y_test = y_eval
        print(f"[Trainer] Resmi eval kullanildi. Egitim: {len(X_train)} | Eval: {len(X_test)}")
    else:
        X_scaled = scaler.fit_transform(X)
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=test_size, random_state=42, stratify=y
        )
        print(f"[Trainer] Egitim: {len(X_train)} | Test: {len(X_test)}")

    # 5-Fold Cross-Validation
    min_class = int(np.min(np.bincount(y_train)))
    cv_folds = min(5, min_class)
    cv_mean, cv_std = 0.0, 0.0
    if cv_folds >= 2:
        rf_base = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        cv_scores = cross_val_score(rf_base, X_train, y_train, cv=cv_folds, scoring="f1")
        cv_mean = float(cv_scores.mean())
        cv_std = float(cv_scores.std())
        print(f"[Trainer] {cv_folds}-Fold CV F1: {cv_mean:.4f} +- {cv_std:.4f}")

    # Modelleri eğit
    trained_models = {
        "Random Forest": ("rf_model", train_random_forest(X_train, y_train, calibrate=True)),
        "Gradient Boosting": ("gb_model", train_gradient_boosting(X_train, y_train)),
        "MLP Neural Net": ("mlp_model", train_mlp_classifier(X_train, y_train)),
    }

    comparison: Dict[str, Dict[str, float]] = {}
    best_name = "Random Forest"
    best_f1 = -1.0
    best_model = None

    for model_name, (prefix, model_obj) in trained_models.items():
        metrics = evaluate_model(model_obj, X_test, y_test, model_name)
        comparison[model_name] = metrics
        save_model(model_obj, scaler, prefix)

        if metrics["f1_score"] > best_f1:
            best_f1 = metrics["f1_score"]
            best_name = model_name
            best_model = model_obj

    # Opsiyonel Mel Spectrogram modelleri
    if mel_npz_path and Path(mel_npz_path).exists():
        try:
            from cnn_model import train_mel_models

            mel_results = train_mel_models(mel_npz_path)
            comparison.update(mel_results)
        except Exception as e:
            print(f"[Trainer] Mel/CNN egitimi atlandi: {e}")

    # En iyi modeli ayrıca best_model olarak kaydet
    save_model(best_model, scaler, "best_model")
    _plot_model_comparison(comparison)

    # Metadata & karşılaştırma raporu kaydet
    metadata = {
        "dataset_label": dataset_label,
        "dataset_csv": str(features_csv),
        "n_samples": int(len(y)),
        "n_natural": int((y == 0).sum()),
        "n_ai": int((y == 1).sum()),
        "n_features": int(X.shape[1]),
        "cv_f1_mean": cv_mean,
        "cv_f1_std": cv_std,
        "best_model": best_name,
        "class_names": {"0": "Doğal Ses", "1": "Yapay Ses"},
        "comparison": comparison,
    }
    with open(MODELS_DIR / "model_comparison.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"\n[Trainer] En iyi model: {best_name} (F1={best_f1:.4f})")
    return best_model, scaler, metadata


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Voice Detector Model Egitimi")
    parser.add_argument("--csv", default=None, help="Ozellik CSV dosyasi")
    parser.add_argument("--mel-npz", default=None, help="Mel Spectrogram NPZ dosyasi")
    parser.add_argument("--label", default="Eğitim Veri Seti", help="Veri seti adi")
    args = parser.parse_args()

    if args.csv:
        csv_path = args.csv
    else:
        train_csv = PROCESSED_DIR / "features_train.csv"
        demo_csv = PROCESSED_DIR / "features_demo.csv"
        csv_path = str(train_csv) if train_csv.exists() else str(demo_csv)

    mel_npz = args.mel_npz
    if mel_npz is None and (PROCESSED_DIR / "mel_train.npz").exists():
        mel_npz = str(PROCESSED_DIR / "mel_train.npz")

    print(f"[Trainer] Kullanilan veri seti: {csv_path}")
    run_training_pipeline(csv_path, mel_npz_path=mel_npz, dataset_label=args.label)
