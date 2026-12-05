"""
notebooks/01_data_exploration.ipynb
Hafta 1-2: Veri seti keşfi ve özellik çıkarımı.
Bu notebook'u doğrudan çalıştırmak için Jupyter Notebook kullanın.
"""

# Bu dosya notebook formatı yerine düz Python scripti olarak verilmiştir.
# Jupyter'da çalıştırmak için: jupyter nbconvert --to notebook --execute bu_script.py

# %% [markdown]
# # 🎙️ Voice Detector – Veri Keşfi
# ASVspoof 2019 veri setini inceleme, özellik çıkarımı ve görselleştirme

# %% Kütüphaneler
import sys
sys.path.insert(0, '../src')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import librosa
import librosa.display
from pathlib import Path

from audio_processor import load_audio, extract_mfcc, extract_mel_spectrogram, SAMPLE_RATE

plt.style.use('dark_background')
sns.set_palette("husl")

# %% [markdown]
# ## 1. Veri Seti Yapısı

DATA_DIR = Path('../data/raw')
PROCESSED_DIR = Path('../data/processed')

# Örnek ses dosyaları (gerçek veri seti indirildikten sonra)
# bonafide_files = list((DATA_DIR / 'LA/ASVspoof2019_LA_train/flac').glob('*.flac'))
# spoof_files = [f for f in bonafide_files if 'spoof' in str(f)]

# Demo: Sentetik ses oluştur
print("🎵 Demo: Sentetik ses sinyali oluşturuluyor...")
sr = SAMPLE_RATE
t = np.linspace(0, 2, sr * 2)

# İnsan benzeri ses (harmonik + gürültü)
human_signal = (
    0.5 * np.sin(2 * np.pi * 150 * t) +
    0.3 * np.sin(2 * np.pi * 300 * t) +
    0.2 * np.sin(2 * np.pi * 450 * t) +
    0.1 * np.random.randn(len(t))
)

# Yapay ses (düzgün sinüs, gürültüsüz)
ai_signal = (
    0.6 * np.sin(2 * np.pi * 220 * t) +
    0.3 * np.sin(2 * np.pi * 440 * t) +
    0.01 * np.random.randn(len(t))
)

# %% [markdown]
# ## 2. Dalga Formu Karşılaştırması

fig, axes = plt.subplots(2, 1, figsize=(14, 6))

axes[0].plot(t[:sr//4], human_signal[:sr//4], color='#10b981', linewidth=0.8)
axes[0].set_title('🧑 İnsan Sesi – Dalga Formu (İlk 0.25 saniye)', fontsize=12)
axes[0].set_ylabel('Genlik')
axes[0].grid(alpha=0.2)

axes[1].plot(t[:sr//4], ai_signal[:sr//4], color='#ef4444', linewidth=0.8)
axes[1].set_title('🤖 Yapay Ses – Dalga Formu (İlk 0.25 saniye)', fontsize=12)
axes[1].set_ylabel('Genlik')
axes[1].set_xlabel('Süre (sn)')
axes[1].grid(alpha=0.2)

plt.tight_layout()
plt.savefig('../assets/waveform_comparison.png', dpi=150, bbox_inches='tight')
plt.show()
print("✅ Dalga formu karşılaştırması kaydedildi.")

# %% [markdown]
# ## 3. MFCC Karşılaştırması

mfcc_human = librosa.feature.mfcc(y=human_signal, sr=sr, n_mfcc=40)
mfcc_ai = librosa.feature.mfcc(y=ai_signal, sr=sr, n_mfcc=40)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

librosa.display.specshow(mfcc_human, sr=sr, x_axis='time', ax=axes[0], cmap='Blues')
axes[0].set_title('🧑 İnsan Sesi – MFCC', fontsize=11)
axes[0].set_ylabel('MFCC Katsayıları')

librosa.display.specshow(mfcc_ai, sr=sr, x_axis='time', ax=axes[1], cmap='Reds')
axes[1].set_title('🤖 Yapay Ses – MFCC', fontsize=11)
axes[1].set_ylabel('MFCC Katsayıları')

plt.tight_layout()
plt.savefig('../assets/mfcc_comparison.png', dpi=150, bbox_inches='tight')
plt.show()
print("✅ MFCC karşılaştırması kaydedildi.")

# %% [markdown]
# ## 4. Mel Spectrogram Karşılaştırması

mel_human = librosa.feature.melspectrogram(y=human_signal, sr=sr, n_mels=128)
mel_ai = librosa.feature.melspectrogram(y=ai_signal, sr=sr, n_mels=128)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

librosa.display.specshow(librosa.power_to_db(mel_human, ref=np.max),
                          sr=sr, x_axis='time', y_axis='mel',
                          ax=axes[0], cmap='magma')
axes[0].set_title('🧑 İnsan Sesi – Mel Spectrogram', fontsize=11)

librosa.display.specshow(librosa.power_to_db(mel_ai, ref=np.max),
                          sr=sr, x_axis='time', y_axis='mel',
                          ax=axes[1], cmap='magma')
axes[1].set_title('🤖 Yapay Ses – Mel Spectrogram', fontsize=11)

plt.tight_layout()
plt.savefig('../assets/mel_spectrogram_comparison.png', dpi=150, bbox_inches='tight')
plt.show()
print("✅ Mel Spectrogram karşılaştırması kaydedildi.")

# %% [markdown]
# ## 5. MFCC İstatistiksel Fark Analizi

from audio_processor import extract_mfcc

mfcc_h = extract_mfcc(human_signal, sr)
mfcc_a = extract_mfcc(ai_signal, sr)

fig, ax = plt.subplots(figsize=(12, 4))
x = np.arange(len(mfcc_h[:40]))
ax.bar(x - 0.2, mfcc_h[:40], 0.4, label='İnsan', color='#10b981', alpha=0.8)
ax.bar(x + 0.2, mfcc_a[:40], 0.4, label='Yapay', color='#ef4444', alpha=0.8)
ax.set_title('MFCC Ortalama Değerleri – İnsan vs Yapay', fontsize=12)
ax.set_xlabel('MFCC Katsayı İndeksi')
ax.set_ylabel('Ortalama Değer')
ax.legend()
ax.grid(alpha=0.2, axis='y')
plt.tight_layout()
plt.savefig('../assets/mfcc_bar_comparison.png', dpi=150, bbox_inches='tight')
plt.show()

print("\n📊 Özellik özeti:")
print(f"  İnsan MFCC ortalaması: {mfcc_h[:40].mean():.4f}")
print(f"  Yapay MFCC ortalaması: {mfcc_a[:40].mean():.4f}")
print(f"  Fark: {abs(mfcc_h[:40].mean() - mfcc_a[:40].mean()):.4f}")
print("\n✅ Notebook tamamlandı!")
