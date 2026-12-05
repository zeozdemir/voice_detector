#  Voice Detector – Doğal Ses / Yapay Ses Tespit Sistemi

> Yapay zekâ ile oluşturulan veya klonlanan sesleri gerçek insan seslerinden Doğal Ses ve Yapay Ses ayırt eden makine öğrenmesi uygulaması.

---

##  Projenin Amacı

Bu proje, telefon görüşmeleri (bankacılık, müşteri hizmetleri vb.) ve ses doğrulama süreçlerinde yapay zekâ / TTS / ses klonlama ile üretilmiş sahte sesleri gerçek insan seslerinden ayırt edebilen bir makine öğrenmesi ön analiz mekanizması geliştirmeyi hedefler.

Kullanıcı uygulamaya bir ses dosyası (`.wav`, `.mp3`, `.flac`, `.ogg`) yüklediğinde veya toplu veri seti verdiğinde sistem ses kaydını analiz ederek Doğal Ses ve Yapay Ses yüzdelerini hesaplar:

```
Ses Analiz Sonucu
─────────────────────────────────
  Doğal Ses  │  %85.0
  Yapay Ses  │  %15.0
─────────────────────────────────
  Doğal Ses  │  Güven: Yüksek
```

---

##  Sistemin Çalışma Mantığı

1. **Ses Yükleme:** `.wav`, `.flac`, `.mp3`, `.ogg` ses dosyası okunur.
2. **Ses Ön İşleme:** 16 kHz mono dönüşüm, RMS ses seviyesi normalizasyonu ve 4 saniyeye sabitleme.
3. **Özellik Çıkarımı (`src/audio_processor.py`):**
   - 40 katsayılı MFCC + Delta + Delta² (ortalama ve standart sapma → 240 boyut)
   - ZCR, Spectral Centroid, Spectral Bandwidth, Spectral Rolloff (4 boyut)
   - Chroma (12 boyut) + Tonnetz (6 boyut) → **Toplam 262 boyut**
   - 128-bant Log-Mel Spectrogram (`128 × 128`)
4. **Makine Öğrenmesi Modelleri (`src/model_trainer.py`, `src/cnn_model.py`):**
   - **Random Forest** (`CalibratedClassifierCV` ile olasılık kalibrasyonu)
   - **Gradient Boosting**
   - **MLP Neural Network**
   - **Mel-Spectrogram NN / 2D CNN** (TensorFlow kuruluysa Keras `Conv2D`, değilse Mel-Spectrogram NN)
5. **Değerlendirme ve Arayüz (`app.py`):**
   - Accuracy, Precision, Recall, F1-Score, ROC-AUC ve EER metrikleri
   - Confusion Matrix, ROC eğrisi ve model karşılaştırma grafikleri
   - Tekli analiz, toplu veri seti analizi (CSV indirme) ve arayüzden yeni veri seti ile model eğitme

---

##  Proje Yapısı

```
voice_detector/
├── app.py                              # Streamlit arayüzü (Tekli, Toplu Analiz, Eğitim)
├── requirements.txt                    # Bağımlılıklar
├── README.md                           # Proje dokümantasyonu
├── FINAL_RAPORU.md                     # Final proje raporu
├── src/
│   ├── audio_processor.py              # Ses ön işleme, MFCC ve Mel Spectrogram çıkarımı
│   ├── feature_extractor.py            # ASVspoof 2019 & klasör (dogal/yapay) özellik çıkarımı
│   ├── model_trainer.py                # RF, GB, MLP eğitimi, değerlendirme, karşılaştırma
│   ├── cnn_model.py                    # Mel Spectrogram CNN (TF opsiyonel) & NN
│   └── predictor.py                    # Tekli ve toplu tahmin motoru (Doğal Ses / Yapay Ses)
├── scripts/
│   ├── download_dataset.py             # ASVspoof 2019 indirme rehberi & kontrol
│   ├── generate_demo.py                # İlk eğitim için konuşma profili sentetik veri seti
│   └── train_on_dataset.py             # Tek komutla özel veri seti / ASVspoof eğitimi
├── notebooks/
│   ├── 01_data_exploration.ipynb       # Hafta 1-2: Veri keşfi ve görselleştirme
│   └── 02_model_training.ipynb         # Hafta 3-4: Model eğitimi ve karşılaştırma
├── tests/
│   └── test_pipeline.py                # Uçtan uca otomatik testler
├── data/
│   ├── demo_samples/                   # Test için örnek dogal/ ve yapay/ WAV dosyaları
│   ├── processed/                      # Çıkarılmış CSV ve Mel NPZ dosyaları
│   └── raw/                            # ASVspoof 2019 veya özel ham veri seti
├── models/saved/                       # Eğitilmiş .joblib modelleri ve karşılaştırma JSON
└── assets/                             # Confusion matrix, ROC ve karşılaştırma grafikleri
```

---

##  Kurulum ve Çalıştırma

```bash
pip install -r requirements.txt
streamlit run app.py --server.port 8502
```

### Kendi Veri Setinle veya ASVspoof 2019 ile Eğitme

1. **Klasör formatı:** Veri seti klasörünün içinde `dogal/` (veya `bonafide/`) ve `yapay/` (veya `spoof/`) alt klasörlerine ses dosyalarını koyup çalıştır:
```bash
python scripts/train_on_dataset.py --mode folder --dataset-dir "C:\yol\veriseti"
```
Ya da doğrudan Streamlit arayüzündeki **"🧠 Model & Eğitim"** sekmesinden klasör yolunu girip **"Bu Veri Seti İle Modeli Eğit"** butonuna tıkla.

2. **ASVspoof 2019 formatı:** Veri setini `data/raw/LA/` altına çıkarttıktan sonra:
```bash
python scripts/train_on_dataset.py --mode asvspoof
```

### Testleri Çalıştırma

```bash
python -m unittest discover -s tests -v
```
