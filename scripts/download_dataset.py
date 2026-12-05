"""
scripts/download_dataset.py
ASVspoof 2019 veri setini indirme kılavuzu ve yardımcı araçlar.
Veri seti doğrudan indirilebilir değildir; kayıt gerekmektedir.
"""

import os
import sys
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data" / "raw"


def print_download_instructions():
    """ASVspoof 2019 veri seti indirme talimatları."""
    print("""
╔══════════════════════════════════════════════════════════════════╗
║           ASVspoof 2019 Veri Seti İndirme Talimatları           ║
╚══════════════════════════════════════════════════════════════════╝

1. 🌐 Kayıt sayfasına gidin:
   https://www.asvspoof.org/index2019.html

2. 📧 E-posta ile kayıt olun (ücretsiz).

3. 📥 "LA" (Logical Access) veri setini indirin:
   - ASVspoof2019_LA_train.zip  (~2.5 GB)
   - ASVspoof2019_LA_dev.zip    (~2.5 GB)
   - ASVspoof2019_LA_eval.zip   (~10 GB)
   - ASVspoof2019_LA_cm_protocols.zip

4. 📂 İndirilen dosyaları şu yapıya çıkartın:
   data/raw/
   └── LA/
       ├── ASVspoof2019_LA_train/
       │   └── flac/      ← .flac ses dosyaları
       ├── ASVspoof2019_LA_dev/
       │   └── flac/
       ├── ASVspoof2019_LA_eval/
       │   └── flac/
       └── ASVspoof2019_LA_cm_protocols/
           ├── ASVspoof2019.LA.cm.train.trn.txt
           ├── ASVspoof2019.LA.cm.dev.trl.txt
           └── ASVspoof2019.LA.cm.eval.trl.txt

5. ✅ Sonra şu komutu çalıştırın:
   cd src && python feature_extractor.py

╔══════════════════════════════════════════════════════════════════╗
║                  Alternatif: Hızlı Test Verisi                  ║
╚══════════════════════════════════════════════════════════════════╝
Model geliştirme için RAVDESS gibi küçük ve açık veri setleri kullanılabilir:
   pip install datasets
   python scripts/create_demo_dataset.py
""")


def check_dataset():
    """Veri setinin kurulu olup olmadığını kontrol eder."""
    la_dir = DATA_DIR / "LA"
    if not la_dir.exists():
        print("[-] Veri seti bulunamadi.")
        print_download_instructions()
        return False

    train_dir = la_dir / "ASVspoof2019_LA_train" / "flac"
    protocol = la_dir / "ASVspoof2019_LA_cm_protocols" / "ASVspoof2019.LA.cm.train.trn.txt"

    if not train_dir.exists():
        print(f"❌ Eğitim ses klasörü bulunamadı: {train_dir}")
        return False

    if not protocol.exists():
        print(f"❌ Protokol dosyası bulunamadı: {protocol}")
        return False

    wav_files = list(train_dir.glob("*.flac")) + list(train_dir.glob("*.wav"))
    print(f"✅ Veri seti bulundu: {len(wav_files)} ses dosyası.")
    return True


def create_demo_dataset():
    """
    Gerçek veri seti olmadan test için sentetik ses dosyaları oluşturur.
    Model geliştirme aşamasında hızlı prototyping için kullanılır.
    """
    import numpy as np
    import soundfile as sf
    import pandas as pd

    DEMO_DIR = DATA_DIR.parent / "processed"
    DEMO_DIR.mkdir(parents=True, exist_ok=True)

    print("[Demo] Sentetik veri seti olusturuluyor...")
    sr = 16000
    duration = 4.0
    n_samples = int(sr * duration)
    n_files = 500  # 250 insan + 250 yapay

    records = []
    for i in range(n_files):
        is_human = i < n_files // 2
        t = np.linspace(0, duration, n_samples)

        if is_human:
            # İnsan sesi benzeri: harmonikler + doğal titreme + gürültü
            f0 = np.random.uniform(80, 300)
            signal = sum(
                (1 / (k + 1)) * np.sin(2 * np.pi * f0 * (k + 1) * t +
                                         np.random.uniform(0, 0.3))
                for k in range(8)
            )
            # Doğal genlik değişimi
            envelope = 1 + 0.3 * np.sin(2 * np.pi * np.random.uniform(1, 5) * t)
            signal = signal * envelope + 0.05 * np.random.randn(n_samples)
            label = 0  # bonafide
        else:
            # Yapay ses benzeri: düzgün sinüs, az gürültü
            f0 = np.random.uniform(100, 400)
            signal = sum(
                (1 / (k + 1)) * np.sin(2 * np.pi * f0 * (k + 1) * t)
                for k in range(5)
            )
            signal += 0.005 * np.random.randn(n_samples)
            label = 1  # spoof

        # Normalize
        signal = signal / (np.abs(signal).max() + 1e-9) * 0.8

        # Özellik çıkar
        from audio_processor import extract_mfcc, extract_extra_features
        mfcc = extract_mfcc(signal, sr)
        extra = extract_extra_features(signal, sr)
        all_feats = np.concatenate([mfcc, extra])

        record = {"file_id": f"demo_{i:04d}", "label": label}
        for j, v in enumerate(all_feats):
            record[f"feat_{j}"] = float(v)
        records.append(record)

    df = pd.DataFrame(records)
    out_path = DEMO_DIR / "features_demo.csv"
    df.to_csv(out_path, index=False)

    n_human = (df["label"] == 0).sum()
    n_ai = (df["label"] == 1).sum()
    print(f"[Demo] Veri seti olusturuldu: {out_path}")
    print(f"   Dogal Ses (bonafide): {n_human} | Yapay Ses (spoof): {n_ai}")
    print("\nModeli egitmek icin:")
    print("   cd src && python model_trainer.py")
    return out_path


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--demo":
        sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
        create_demo_dataset()
    else:
        if not check_dataset():
            sys.exit(1)
        print("✅ Veri seti hazır! Feature extraction başlatılabilir.")
