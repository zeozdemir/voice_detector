# -*- coding: utf-8 -*-
"""
scripts/prepare_real_dataset.py
Gerçek insan sesi ve gerçek yapay/deepfake seslerinden oluşan dengeli eğitim veri seti hazırlar:
1. 3004lakshu/Deepfake-Audio (604 gerçek + deepfake ses)
2. Hemg/Deepfake-Audio-Dataset (100 gerçek + deepfake ses)
3. google/fleurs (tr_tr validation - gerçek Türkçe insan konuşmaları)
4. edge-tts (tr-TR-EmelNeural / tr-TR-AhmetNeural / en-US neural TTS yapay sesler)

Tüm sesler 16 kHz mono .wav olarak:
  data/raw/real_dataset/dogal/
  data/raw/real_dataset/yapay/
klasörlerine kaydedilir (böylece format/örnekleme hızı kaynaklı hile öğrenimi engellenir).
"""

import asyncio
import io
import os
import sys
import tempfile
import urllib.request
from pathlib import Path

import edge_tts
import librosa
import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from audio_processor import SAMPLE_RATE

OUT_DIR = ROOT / "data" / "raw" / "real_dataset"
DOGAL_DIR = OUT_DIR / "dogal"
YAPAY_DIR = OUT_DIR / "yapay"

TURKISH_SENTENCES = [
    "Merhaba, müşteri hizmetlerine hoş geldiniz. Size nasıl yardımcı olabilirim?",
    "Bugün hava oldukça güzel, dışarıda yürüyüş yapmak için harika bir gün.",
    "Hesap güvenliğiniz için lütfen tek kullanımlık doğrulama kodunu kimseyle paylaşmayın.",
    "Bankacılık işlemleriniz sırasında ses doğrulama sistemi aktif olarak çalışmaktadır.",
    "Yarın sabah saat dokuzda toplantı odasında proje sunumunu gerçekleştireceğiz.",
    "Siparişiniz kargoya verilmiştir, tahmini teslimat süresi iki iş günüdür.",
    "Yapay zekâ teknolojileri son yıllarda ses sentezi alanında büyük bir gelişme gösterdi.",
    "Telefon görüşmelerinde sahte ses tespiti finansal güvenlik açısından kritik öneme sahiptir.",
    "Lütfen kimlik numaranızın son dört hanesini sesli olarak tekrar eder misiniz?",
    "Bu ses kaydı doğal insan konuşması ile yapay ses arasındaki farkı test etmek için oluşturuldu.",
    "Akşam yemeğinden sonra arkadaşlarla buluşup yeni film hakkında konuşacağız.",
    "Kredi kartı limit artışı talebiniz değerlendirmeye alınmıştır, en kısa sürede dönüş yapılacaktır.",
    "Sistem mikrofon üzerinden gelen ses sinyallerini inceleyerek frekans özelliklerini çıkarır.",
    "İstanbul'da trafik sabah saatlerinde yoğun olsa da vapur yolculuğu her zaman keyiflidir.",
    "Eğitim verilerinin çeşitliliği modelin gerçek dünya koşullarındaki başarısını doğrudan etkiler.",
    "Ses dalgalarındaki mikro titreşimler ve nefes aralıkları konuşmacının doğallığını yansıtır.",
    "Şifre sıfırlama bağlantısı kayıtlı e-posta adresinize başarıyla gönderilmiştir.",
    "Konuşma hızı ve tonlama değişimleri akustik analiz sırasında dikkatle incelenir.",
    "Yeni güncelleme ile birlikte uygulama hem Türkçe hem İngilizce sesleri analiz edebiliyor.",
    "Güvenlik kontrolleri tamamlandıktan sonra işleminize kaldığınız yerden devam edebilirsiniz.",
    "Hafta sonu sahilde bisiklet sürmek ve kahve içmek çok iyi gelecek.",
    "Müşteri temsilcisine bağlanmak için lütfen kısa bir süre hatta bekleyiniz.",
    "Makine öğrenmesi modelleri mel spektrogram ve MFCC katsayılarından önemli ipuçları yakalar.",
    "Bu kayıt yapay sinir ağları kullanılarak metinden sese dönüştürme teknolojisiyle üretilmiştir.",
    "Yüksek kaliteli ses klonlama sistemleri bile yüksek frekanslarda küçük izler bırakabilir.",
]

ENGLISH_SENTENCES = [
    "Hello, thank you for calling customer support. How can I assist you today?",
    "Please verify your identity before we proceed with your banking transaction.",
    "Artificial intelligence voice cloning has become remarkably realistic in recent years.",
    "The acoustic analysis system inspects spectral contrast and pitch micro-variations.",
    "Your security code has been sent to your registered mobile phone number.",
    "Natural human speech contains subtle breathiness and irregular vocal fold vibrations.",
    "Today we are testing whether this audio recording sounds natural or synthetic.",
    "Machine learning classifiers use MFCC coefficients to detect spoofed voice recordings.",
    "Could you please repeat your account confirmation number clearly into the microphone?",
    "The weather forecast predicts clear skies and mild temperatures throughout the weekend.",
]


def _decode_audio_bytes_to_wav(audio_bytes: bytes, out_path: Path, sr: int = SAMPLE_RATE) -> bool:
    """Parquet içindeki ses baytlarını 16 kHz mono WAV olarak diske yazar."""
    try:
        y, orig_sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
        if y.ndim > 1:
            y = np.mean(y, axis=1)
        if orig_sr != sr:
            y = librosa.resample(y, orig_sr=orig_sr, target_sr=sr)
        if len(y) < int(sr * 0.4):
            return False
        peak = float(np.max(np.abs(y)))
        if peak > 1e-6:
            y = y / peak * 0.9
        sf.write(out_path, y.astype(np.float32), sr)
        return True
    except Exception:
        # Fallback: librosa.load via temp file (mp3/ogg/etc)
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".audio") as tmp:
                tmp.write(audio_bytes)
                tmp_path = tmp.name
            y, _ = librosa.load(tmp_path, sr=sr, mono=True)
            os.unlink(tmp_path)
            if len(y) < int(sr * 0.4):
                return False
            peak = float(np.max(np.abs(y)))
            if peak > 1e-6:
                y = y / peak * 0.9
            sf.write(out_path, y.astype(np.float32), sr)
            return True
        except Exception:
            return False


def fetch_hf_deepfake_datasets():
    """3004lakshu/Deepfake-Audio ve Hemg/Deepfake-Audio-Dataset verilerini indirir."""
    datasets_cfg = [
        {
            "name": "lakshu",
            "url": "https://huggingface.co/datasets/3004lakshu/Deepfake-Audio/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet",
            # schema: 0=fake, 1=real
            "real_label": 1,
        },
        {
            "name": "hemg",
            "url": "https://huggingface.co/datasets/Hemg/Deepfake-Audio-Dataset/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet",
            # schema: 0=Fake, 1=Real
            "real_label": 1,
        },
    ]

    counts = {"dogal": 0, "yapay": 0}
    for cfg in datasets_cfg:
        print(f"[Dataset] Indiriliyor: {cfg['name']}...")
        raw = urllib.request.urlopen(cfg["url"], timeout=120).read()
        df = pd.read_parquet(io.BytesIO(raw))
        print(f"  {cfg['name']} yuklendi: {len(df)} satir")

        for idx, row in df.iterrows():
            audio_obj = row["audio"]
            audio_bytes = audio_obj.get("bytes") if isinstance(audio_obj, dict) else None
            if not audio_bytes:
                continue
            is_real = int(row["label"]) == cfg["real_label"]
            target_dir = DOGAL_DIR if is_real else YAPAY_DIR
            cls_tag = "dogal" if is_real else "yapay"
            out_wav = target_dir / f"{cfg['name']}_{idx:04d}.wav"
            if out_wav.exists() or _decode_audio_bytes_to_wav(audio_bytes, out_wav):
                counts[cls_tag] += 1

    print(f"[Dataset] Deepfake benchmark eklendi -> Dogal: {counts['dogal']}, Yapay: {counts['yapay']}")
    return counts


def fetch_fleurs_turkish(max_clips: int = 160):
    """google/fleurs tr_tr validation setinden gerçek Türkçe insan konuşmaları indirir."""
    url = "https://huggingface.co/datasets/google/fleurs/resolve/refs%2Fconvert%2Fparquet/tr_tr/validation/0000.parquet"
    print("[Dataset] Indiriliyor: google/fleurs (tr_tr gercek Turkce insan sesleri)...")
    raw = urllib.request.urlopen(url, timeout=180).read()
    df = pd.read_parquet(io.BytesIO(raw))
    print(f"  fleurs tr_tr validation yuklendi: {len(df)} satir")

    saved = 0
    for idx, row in df.sample(n=min(max_clips, len(df)), random_state=42).iterrows():
        audio_obj = row["audio"]
        audio_bytes = audio_obj.get("bytes") if isinstance(audio_obj, dict) else None
        if not audio_bytes:
            continue
        out_wav = DOGAL_DIR / f"fleurs_tr_{idx:04d}.wav"
        if out_wav.exists() or _decode_audio_bytes_to_wav(audio_bytes, out_wav):
            saved += 1

    print(f"[Dataset] Gercek Turkce insan sesi eklendi: {saved} klip")
    return saved


async def _gen_one_edge_tts(text: str, voice: str, rate: str, pitch: str, out_wav: Path):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
        tmp_mp3 = tmp.name
    try:
        comm = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch)
        await comm.save(tmp_mp3)
        y, _ = librosa.load(tmp_mp3, sr=SAMPLE_RATE, mono=True)
        if len(y) >= int(SAMPLE_RATE * 0.4):
            peak = float(np.max(np.abs(y)))
            if peak > 1e-6:
                y = y / peak * 0.9
            sf.write(out_wav, y.astype(np.float32), SAMPLE_RATE)
            return True
        return False
    finally:
        try:
            os.unlink(tmp_mp3)
        except Exception:
            pass


async def _generate_edge_tts_batch(n_tr: int = 120, n_en: int = 40):
    tr_voices = ["tr-TR-EmelNeural", "tr-TR-AhmetNeural"]
    en_voices = ["en-US-JennyNeural", "en-US-GuyNeural", "en-GB-SoniaNeural"]
    rates = ["-10%", "+0%", "+10%"]
    pitches = ["-4Hz", "+0Hz", "+4Hz"]

    tasks = []
    idx = 0
    for i in range(n_tr):
        out_wav = YAPAY_DIR / f"edgetts_tr_{i:04d}.wav"
        if out_wav.exists():
            continue
        text = TURKISH_SENTENCES[i % len(TURKISH_SENTENCES)]
        voice = tr_voices[i % len(tr_voices)]
        rate = rates[(i // 2) % len(rates)]
        pitch = pitches[(i // 3) % len(pitches)]
        tasks.append((text, voice, rate, pitch, out_wav))
        idx += 1

    for i in range(n_en):
        out_wav = YAPAY_DIR / f"edgetts_en_{i:04d}.wav"
        if out_wav.exists():
            continue
        text = ENGLISH_SENTENCES[i % len(ENGLISH_SENTENCES)]
        voice = en_voices[i % len(en_voices)]
        rate = rates[i % len(rates)]
        pitch = pitches[(i // 2) % len(pitches)]
        tasks.append((text, voice, rate, pitch, out_wav))

    sem = asyncio.Semaphore(5)
    saved = 0

    async def worker(args):
        nonlocal saved
        async with sem:
            try:
                if await _gen_one_edge_tts(*args):
                    saved += 1
            except Exception:
                pass

    await asyncio.gather(*(worker(t) for t in tasks))
    print(f"[Dataset] Edge-TTS yapay ses uretildi: {saved} klip")
    return saved


def main():
    DOGAL_DIR.mkdir(parents=True, exist_ok=True)
    YAPAY_DIR.mkdir(parents=True, exist_ok=True)

    fetch_hf_deepfake_datasets()
    fetch_fleurs_turkish(max_clips=160)
    print("[Dataset] Edge-TTS Turkce & Ingilizce yapay sesler uretiliyor...")
    asyncio.run(_generate_edge_tts_batch(n_tr=120, n_en=40))

    n_dogal = len(list(DOGAL_DIR.glob("*.wav")))
    n_yapay = len(list(YAPAY_DIR.glob("*.wav")))
    print("\n==========================================")
    print(f" Hazirlanan Gercek Veri Seti: {OUT_DIR}")
    print(f"   Dogal Ses : {n_dogal} WAV")
    print(f"   Yapay Ses : {n_yapay} WAV")
    print("==========================================")


if __name__ == "__main__":
    main()
