"""
src/cnn_model.py
Mel Spectrogram verileri üzerinde çalışan 2D CNN (TensorFlow/Keras opsiyonel)
ve Mel-Spectrogram tabanlı Neural Network (MLP) modeli.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

ROOT = Path(__file__).parent.parent
MODELS_DIR = ROOT / "models" / "saved"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def is_tensorflow_available() -> bool:
    """TensorFlow/Keras kurulu olup olmadığını kontrol eder."""
    try:
        import tensorflow as tf  # noqa: F401
        return True
    except ImportError:
        return False


def is_torch_available() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def _compute_eer(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    from sklearn.metrics import roc_curve

    if len(np.unique(y_true)) < 2:
        return 0.0
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[idx] + fnr[idx]) / 2.0)


def _classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 1.0,
        "eer": _compute_eer(y_true, y_prob),
    }


def build_keras_cnn(input_shape: Tuple[int, int, int] = (128, 128, 1)) -> Any:
    """
    Mel Spectrogram sınıflandırması için 2D Convolutional Neural Network mimarisi.
    """
    import tensorflow as tf
    from tensorflow.keras import layers, models

    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(2, activation="softmax"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def _train_torch_cnn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    epochs: int,
    batch_size: int,
) -> Dict[str, float]:
    """TensorFlow yoksa ayni mimariyi PyTorch ile egitir. Tahmin yoluna baglanmaz."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    class MelCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(1, 32, 3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Dropout(0.25),
                nn.Conv2d(32, 64, 3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Dropout(0.25),
                nn.Conv2d(64, 128, 3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d(1),
            )
            self.head = nn.Sequential(
                nn.Flatten(),
                nn.Linear(128, 128),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(128, 2),
            )

        def forward(self, x):
            return self.head(self.net(x))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[CNN] PyTorch CNN egitiliyor (device={device})...")

    x_tr = torch.tensor(_normalize_mel_batch(X_train)[:, None, :, :], dtype=torch.float32)
    x_te = torch.tensor(_normalize_mel_batch(X_test)[:, None, :, :], dtype=torch.float32)
    y_tr = torch.tensor(y_train, dtype=torch.long)
    y_te = torch.tensor(y_test, dtype=torch.long)

    loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=batch_size, shuffle=True)
    model = MelCNN().to(device)
    weights = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_train)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    model.train()
    for epoch in range(epochs):
        running = 0.0
        n = 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            opt.step()
            running += float(loss.item()) * len(yb)
            n += len(yb)
        print(f"  epoch {epoch + 1}/{epochs} loss={running / max(n, 1):.4f}")

    model.eval()
    with torch.no_grad():
        logits = model(x_te.to(device)).cpu()
        probs = torch.softmax(logits, dim=1).numpy()
    y_pred = np.argmax(probs, axis=1)
    y_prob = probs[:, 1]
    torch.save(model.state_dict(), MODELS_DIR / "cnn_model.pt")
    print(f"[CNN] PyTorch model kaydedildi -> {MODELS_DIR / 'cnn_model.pt'}")
    return _classification_metrics(y_test, y_pred, y_prob)


def _normalize_mel_batch(X_mel: np.ndarray) -> np.ndarray:
    """Log-Mel Spectrogram matrislerini [0, 1] aralığına normalize eder."""
    # Tipik dB aralığı [-80, 0]
    X_norm = (X_mel + 80.0) / 80.0
    return np.clip(X_norm, 0.0, 1.0).astype(np.float32)


def _summarize_mel_2d(X_mel: np.ndarray) -> np.ndarray:
    """
    Mel Spectrogram'dan frekans ve zaman istatistikleri çıkarır (scikit-learn MLP için).
    Her Mel bandının ortalama, std, min, max ve zaman ortalaması alınır.
    """
    freq_mean = np.mean(X_mel, axis=2)
    freq_std = np.std(X_mel, axis=2)
    freq_max = np.max(X_mel, axis=2)
    time_mean = np.mean(X_mel, axis=1)
    return np.concatenate([freq_mean, freq_std, freq_max, time_mean], axis=1).astype(np.float32)


def train_mel_models(
    mel_npz_path: str,
    epochs: int = 12,
    batch_size: int = 32,
) -> Dict[str, Any]:
    """
    Mel Spectrogram verisi (.npz) ile CNN (TensorFlow varsa) ve Mel-MLP modelini eğitir.
    """
    data = np.load(mel_npz_path)
    X_mel = data["X"]
    y = data["y"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X_mel, y, test_size=0.2, random_state=42, stratify=y
    )

    results: Dict[str, Any] = {}

    # 1) Mel-Spectrogram Neural Network (her ortamda çalışır)
    X_train_sum = _summarize_mel_2d(X_train)
    X_test_sum = _summarize_mel_2d(X_test)
    mel_scaler = StandardScaler()
    X_train_s = mel_scaler.fit_transform(X_train_sum)
    X_test_s = mel_scaler.transform(X_test_sum)

    min_class = int(np.min(np.bincount(y_train)))
    use_early_stopping = len(X_train_s) >= 50 and min_class >= 15
    mlp = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        max_iter=400,
        early_stopping=use_early_stopping,
        random_state=42,
    )
    cv_folds = min(5, min_class)
    if cv_folds >= 5:
        mel_mlp = CalibratedClassifierCV(mlp, method="sigmoid", cv=cv_folds)
    else:
        mel_mlp = mlp
    mel_mlp.fit(X_train_s, y_train)

    y_pred = mel_mlp.predict(X_test_s)
    y_prob = mel_mlp.predict_proba(X_test_s)[:, 1]
    results["Mel-Spectrogram NN"] = _classification_metrics(y_test, y_pred, y_prob)
    joblib.dump(mel_mlp, MODELS_DIR / "mel_mlp_model.joblib")
    joblib.dump(mel_scaler, MODELS_DIR / "mel_mlp_model_scaler.joblib")

    # 2) 2D CNN — tahmin yoluna baglanmaz, sadece egitilip kaydedilir
    if is_tensorflow_available():
        from sklearn.utils.class_weight import compute_class_weight as _cw

        X_tr_cnn = _normalize_mel_batch(X_train)[..., np.newaxis]
        X_te_cnn = _normalize_mel_batch(X_test)[..., np.newaxis]
        cnn = build_keras_cnn(input_shape=X_tr_cnn.shape[1:])
        cw = _cw("balanced", classes=np.array([0, 1]), y=y_train)
        cnn.fit(
            X_tr_cnn,
            y_train,
            validation_data=(X_te_cnn, y_test),
            epochs=epochs,
            batch_size=batch_size,
            class_weight={0: float(cw[0]), 1: float(cw[1])},
            verbose=1,
        )
        probs = cnn.predict(X_te_cnn, verbose=0)
        y_pred_cnn = np.argmax(probs, axis=1)
        y_prob_cnn = probs[:, 1]
        results["CNN (Mel Spectrogram)"] = _classification_metrics(y_test, y_pred_cnn, y_prob_cnn)
        cnn.save(MODELS_DIR / "cnn_model.keras")
    elif is_torch_available():
        results["CNN (Mel Spectrogram)"] = _train_torch_cnn(
            X_train, y_train, X_test, y_test, epochs=epochs, batch_size=batch_size
        )
    else:
        print("[CNN] TensorFlow/PyTorch yok -> 2D CNN atlandi (Mel-Spectrogram NN egitildi).")

    return results
