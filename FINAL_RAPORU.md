#  Voice Detector – Final Proje Raporu

## 1. Proje Özeti
Bu proje, yapay zekâ (TTS / ses klonlama) ile üretilmiş sahte sesleri gerçek insan seslerinden ayırt edebilen bir makine öğrenmesi sistemi geliştirilmesini amaçlamaktadır. Bankacılık, müşteri hizmetleri ve sesli doğrulama sistemlerinde sahte ses kullanımına karşı ön analiz aracı olarak tasarlanmıştır.

Sistem çıktıları kullanıcıya iki net sınıf halinde sunulmaktadır:
- **Doğal Ses (%X):** Gerçek insan sesine ait olasılık oranı (Bonafide)
- **Yapay Ses (%Y):** Yapay/klonlanmış sese ait olasılık oranı (Spoof)

İki değerin toplamı her zaman **%100** olup kalibre edilmiş sınıf olasılıklarını ifade eder.

---

## 2. Sistem Mimarisi

1. **Ses Ön İşleme (`src/audio_processor.py`):**
   - 16 kHz örnekleme hızı, mono kanal
   - RMS ses seviyesi normalizasyonu (`-20 dB`)
   - 4 saniye sabit pencereleme
2. **Özellik Çıkarımı (`src/audio_processor.py`, `src/feature_extractor.py`):**
   - **MFCC + Delta + Delta²:** 40 katsayı için ortalama ve standart sapma (`240` boyut)
   - **Spektral & Tonal Özellikler:** ZCR, Spectral Centroid, Spectral Bandwidth, Spectral Rolloff, Chroma (12), Tonnetz (6) (`22` boyut) → Toplam **262 boyut**
   - **Mel Spectrogram:** 128-bant log-mel matris (`128 × 128`)
3. **Veri Seti Desteği:**
   - **ASVspoof 2019 (LA):** Protokol dosyaları + `.flac`/`.wav` otomatik eşleştirme
   - **Klasör Tabanlı Veri Setleri:** `dogal/` (veya `bonafide/`, `real/`) ve `yapay/` (veya `spoof/`, `fake/`)
4. **Sınıflandırma Modelleri (`src/model_trainer.py`, `src/cnn_model.py`):**
   - Random Forest (`CalibratedClassifierCV` – Isotonic)
   - Gradient Boosting
   - MLP Neural Network (`CalibratedClassifierCV` – Sigmoid)
   - Mel-Spectrogram NN & Opsiyonel Keras 2D CNN
5. **Kullanıcı Arayüzü (`app.py`):**
   - Tekli ses analizi (Doğal Ses %X / Yapay Ses %Y, Dalga Formu, Mel Spectrogram, MFCC Profili)
   - Toplu / veri seti analizi (çoklu dosya veya klasör tarama + CSV indirme)
   - Arayüz üzerinden yeni veri setiyle yeniden model eğitimi ve model karşılaştırması

---

## 3. Değerlendirme Metrikleri (İlk Veri Seti – 300 Örnek)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | EER |
|-------|----------|-----------|--------|----------|---------|-----|
| Random Forest | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |
| Gradient Boosting | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |
| MLP Neural Net | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |

> **Not:** Yukarıdaki değerler sentetik başlangıç veri seti (`data/processed/features_demo.csv`) üzerinde elde edilmiştir. Gerçek **ASVspoof 2019** veya kullanıcının kendi gerçek/yapay ses veri seti yüklendiğinde `scripts/train_on_dataset.py` veya arayüzdeki **Model & Eğitim** sekmesi ile modeller gerçek veriye göre yeniden eğitilir.

---

## 4. Üretilen Görseller ve Raporlar

- `assets/confusion_matrix_random_forest.png`
- `assets/confusion_matrix_gradient_boosting.png`
- `assets/confusion_matrix_mlp_neural_net.png`
- `assets/roc_random_forest.png`
- `assets/roc_gradient_boosting.png`
- `assets/roc_mlp_neural_net.png`
- `assets/model_comparison.png`
- `models/saved/model_comparison.json`

---

## 5. Sonuç ve Gelecek Çalışmalar

- Sistem hem tekli ses kaydı analizinde hem de klasör/veri seti bazlı toplu sınıflandırmada çalışır hale getirilmiştir.
- Kullanıcı kendi ses veri setini (`dogal/` ve `yapay/` klasörleri veya ASVspoof 2019 formatı) sisteme verdiğinde model otomatik olarak yeniden eğitilebilmektedir.
- TensorFlow destekli bir Python ortamında (ör. Python 3.11) `src/cnn_model.py` üzerinden 2D CNN eğitimi de doğrudan devreye girmektedir.
