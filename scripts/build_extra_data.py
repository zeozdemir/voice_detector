# -*- coding: utf-8 -*-
"""
scripts/build_extra_data.py
ASVspoof 2019'un "stüdyo kaydı = doğal" önyargısını kırmak için ek veri üretir:

  1. Doğal Ses : FLEURS Türkçe (gerçek insan okuması, farklı mikrofon/ortam)
  2. Yapay Ses : edge-tts (Microsoft Neural TTS) + Windows SAPI ile aynı cümleler
  3. Augmentasyon : Doğal ve yapay seslere EŞİT şekilde telefon / mp3 / gürültü /
     yankı bozulmaları uygulanır; böylece kayıt kalitesi etikete ipucu olmaz.

Çıktı: data/extra/{split}/{dogal,yapay}/*.wav  (split = train | eval)
  - FLEURS train+dev -> train,  FLEURS test -> eval  (konuşmacılar farklı)
    (indirme: huggingface.co/datasets/google/fleurs  data/tr_tr/audio/*.tar.gz -> data/raw/fleurs_tr/)
  - TTS sesleri: EVAL_VOICES listesindekiler sadece eval'e gider

Kullanım:
  python scripts/build_extra_data.py fleurs   # FLEURS'u 16k wav'a çevir
  python scripts/build_extra_data.py tts      # TTS üret
  python scripts/build_extra_data.py augment  # bozulmuş kopyaları üret
"""

import asyncio
import csv
import io
import random
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import butter, fftconvolve, sosfilt

ROOT = Path(__file__).parent.parent
FLEURS_DIR = ROOT / "data" / "raw" / "fleurs_tr"
EXTRA_DIR = ROOT / "data" / "extra"
SR = 16000

TRAIN_VOICES = [
    "tr-TR-EmelNeural",
    "tr-TR-AhmetNeural",
    "en-US-AvaMultilingualNeural",
    "en-US-AndrewMultilingualNeural",
    "en-US-EmmaMultilingualNeural",
]
EVAL_VOICES = ["en-US-BrianMultilingualNeural"]
TTS_PER_VOICE = {"train": 220, "eval": 150}
SAPI_COUNT = {"train": 120, "eval": 0}


def _out(split: str, cls: str) -> Path:
    p = EXTRA_DIR / split / cls
    p.mkdir(parents=True, exist_ok=True)
    return p


def _read_tsv(name: str):
    rows = []
    with open(FLEURS_DIR / f"{name}.tsv", encoding="utf-8") as f:
        for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(r) >= 3:
                rows.append({"wav": r[1], "text": r[2]})
    return rows


# ─── 1. FLEURS ──────────────────────────────────────────────────────────────
def build_fleurs():
    for name, split in [("dev", "train"), ("train", "train"), ("test", "eval")]:
        if not (FLEURS_DIR / f"{name}.tar.gz").exists():
            continue
        out = _out(split, "dogal")
        if list(out.glob(f"fleurs_{name}_*.wav")):
            print(f"[FLEURS] {name}: zaten var, atlandi")
            continue
        n = 0
        with tarfile.open(FLEURS_DIR / f"{name}.tar.gz", "r:gz") as tar:
            for m in tar:
                if not m.isfile() or not m.name.endswith(".wav"):
                    continue
                y, sr = sf.read(io.BytesIO(tar.extractfile(m).read()), dtype="float32")
                if y.ndim > 1:
                    y = y.mean(axis=1)
                if sr != SR:
                    y = librosa.resample(y, orig_sr=sr, target_sr=SR)
                sf.write(out / f"fleurs_{name}_{Path(m.name).stem}.wav", y, SR)
                n += 1
        print(f"[FLEURS] {name}: {n} dosya -> {out}")


# ─── 2. TTS ─────────────────────────────────────────────────────────────────
async def _edge_one(text, voice, path, rate, pitch):
    import edge_tts

    mp3 = path.with_suffix(".mp3")
    await edge_tts.Communicate(text, voice, rate=rate, pitch=pitch).save(str(mp3))
    y, _ = librosa.load(str(mp3), sr=SR, mono=True)
    sf.write(path, y, SR)
    mp3.unlink()


async def _edge_all(jobs, concurrency=6):
    sem = asyncio.Semaphore(concurrency)
    done = 0

    async def run(j):
        nonlocal done
        async with sem:
            for attempt in range(3):
                try:
                    await _edge_one(*j)
                    break
                except Exception as e:  # ağ hatası -> tekrar dene
                    if attempt == 2:
                        print("  hata:", j[2].name, e)
                    await asyncio.sleep(2)
            done += 1
            if done % 100 == 0:
                print(f"  {done}/{len(jobs)}")

    await asyncio.gather(*(run(j) for j in jobs))


def _sapi(texts, out: Path):
    """Windows System.Speech ile (eski tip birleştirmeli TTS) wav üretir."""
    tmp = Path(tempfile.mkdtemp())
    lines = []
    for i, t in enumerate(texts):
        (tmp / f"{i}.txt").write_text(t, encoding="utf-8")
        lines.append(
            f"$s.Rate={random.randint(-3, 3)}; $s.SetOutputToWaveFile('{out / f'sapi_{i:04d}.wav'}'); "
            f"$s.Speak([IO.File]::ReadAllText('{tmp / f'{i}.txt'}')); "
        )
    ps = "Add-Type -AssemblyName System.Speech; $s=New-Object System.Speech.Synthesis.SpeechSynthesizer; " + "".join(lines) + "$s.Dispose()"
    script = tmp / "run.ps1"
    script.write_text(ps, encoding="utf-8-sig")
    subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)], check=True)
    for w in out.glob("sapi_*.wav"):  # 16k mono'ya çevir
        y, _ = librosa.load(str(w), sr=SR, mono=True)
        sf.write(w, y, SR)


def build_tts():
    random.seed(0)
    texts = {"train": [r["text"] for r in _read_tsv("dev")], "eval": [r["text"] for r in _read_tsv("test")]}
    jobs = []
    for split, voices in [("train", TRAIN_VOICES), ("eval", EVAL_VOICES)]:
        out = _out(split, "yapay")
        for v in voices:
            for i, t in enumerate(random.sample(texts[split], TTS_PER_VOICE[split])):
                p = out / f"tts_{v}_{i:04d}.wav"
                if p.exists():
                    continue
                rate = f"{random.randint(-15, 15):+d}%"
                pitch = f"{random.randint(-8, 8):+d}Hz"
                jobs.append((t, v, p, rate, pitch))
    print(f"[TTS] edge-tts: {len(jobs)} dosya üretilecek")
    asyncio.run(_edge_all(jobs))

    if SAPI_COUNT["train"]:
        out = _out("train", "yapay")
        if not list(out.glob("sapi_*.wav")):
            _sapi(random.sample(texts["train"], SAPI_COUNT["train"]), out)
            print(f"[TTS] SAPI: {SAPI_COUNT['train']} dosya")


# ─── 3. Augmentasyon ────────────────────────────────────────────────────────
def _telephone(y, rng):
    y = librosa.resample(y, orig_sr=SR, target_sr=8000)
    y = sosfilt(butter(4, [300, 3400], btype="band", fs=8000, output="sos"), y)
    if rng.random() < 0.5:  # mu-law nicemleme
        mu = 255
        q = np.sign(y) * np.log1p(mu * np.clip(np.abs(y), 0, 1)) / np.log1p(mu)
        q = np.round(q * 127) / 127
        y = np.sign(q) * ((1 + mu) ** np.abs(q) - 1) / mu
    return librosa.resample(y, orig_sr=8000, target_sr=SR)


def _mp3(y, rng):
    buf = io.BytesIO()
    level = round(float(rng.uniform(0.5, 0.9)), 2)  # yüksek = düşük bitrate
    sf.write(buf, np.clip(y, -1, 1), SR, format="MP3", compression_level=level)
    buf.seek(0)
    z, _ = sf.read(buf, dtype="float32")
    return z


def _noise(y, rng):
    snr = rng.uniform(5, 25)
    n = rng.standard_normal(len(y))
    if rng.random() < 0.5:  # pembe gürültü
        n = np.cumsum(n)
        n -= np.convolve(n, np.ones(400) / 400, mode="same")
    p = np.mean(y**2) + 1e-12
    n *= np.sqrt(p / (10 ** (snr / 10)) / (np.mean(n**2) + 1e-12))
    return y + n


def _reverb(y, rng):
    t60 = rng.uniform(0.2, 0.8)
    t = np.arange(int(SR * t60)) / SR
    ir = rng.standard_normal(len(t)) * np.exp(-6.9 * t / t60)
    ir[0] = 1.0
    z = fftconvolve(y, ir)[: len(y)]
    return z / (np.abs(z).max() + 1e-9) * (np.abs(y).max() + 1e-9)


def _opus(y, rng):
    """WhatsApp/Telegram sesli mesaj codec'i (düşük bitrate Opus)."""
    buf = io.BytesIO()
    level = round(float(rng.uniform(0.5, 0.95)), 2)
    sf.write(buf, np.clip(y, -1, 1), SR, format="OGG", subtype="OPUS", compression_level=level)
    buf.seek(0)
    z, sr = sf.read(buf, dtype="float32")
    if sr != SR:
        z = librosa.resample(z, orig_sr=sr, target_sr=SR)
    return z[: len(y)] if len(z) >= len(y) else np.pad(z, (0, len(y) - len(z)))


AUGS = [_telephone, _mp3, _noise, _reverb, _opus]


def opus_file(src: Path, dst: Path, seed: int):
    """Sesli mesaj taklidi: Opus + rastgele seviye; %30 ihtimalle hafif gürültü."""
    rng = np.random.default_rng(seed + 10_000_000)
    y, _ = librosa.load(str(src), sr=SR, mono=True)
    if rng.random() < 0.3:
        y = _noise(y, rng)
    y = _opus(y, rng)
    y = y * rng.uniform(0.3, 1.0) / (np.abs(y).max() + 1e-9)
    sf.write(dst, y.astype(np.float32), SR)


def build_opus(n_per_group: int = 600):
    """Her kaynak grubundan (FLEURS, TTS, ASVspoof) Opus kopyası üretir."""
    from concurrent.futures import ProcessPoolExecutor

    rnd = random.Random(7)
    jobs = []
    for split in ["train", "eval"]:
        for cls in ["dogal", "yapay"]:
            d = EXTRA_DIR / split / cls
            srcs = [f for f in sorted(d.glob("*.wav")) if not f.stem.startswith(("aug_", "opus_"))]
            groups = {}
            for f in srcs:
                groups.setdefault(f.stem.split("_")[0], []).append(f)
            for g, files in groups.items():
                for f in rnd.sample(files, min(n_per_group, len(files))):
                    jobs.append((f, d / f"opus_{f.stem}.wav"))
    for f, cls in _asvspoof_pick(600, seed=3):
        jobs.append((f, _out("train", cls) / f"opus_asv_{f.stem}.wav"))
    jobs = [(s, d, i) for i, (s, d) in enumerate(jobs) if not d.exists()]
    print(f"[Opus] {len(jobs)} sesli-mesaj kopyası üretilecek")
    with ProcessPoolExecutor(max_workers=7) as ex:
        list(ex.map(opus_file, *zip(*jobs), chunksize=32)) if jobs else None
    print("[Opus] bitti")


def augment_file(src: Path, dst: Path, seed: int):
    rng = np.random.default_rng(seed)
    y, _ = librosa.load(str(src), sr=SR, mono=True)
    k = rng.integers(1, 3)  # 1-2 bozulma zinciri
    for fn in rng.choice(AUGS, size=k, replace=False):
        try:
            y = fn(y, rng)
        except Exception as e:  # tek bir bozulma başarısızsa diğerleriyle devam et
            print(f"  {fn.__name__} atlandi ({src.name}): {e}")
    y = y * rng.uniform(0.3, 1.0) / (np.abs(y).max() + 1e-9)
    sf.write(dst, y.astype(np.float32), SR)


def _asvspoof_pick(n_per_class: int, seed: int = 0):
    """ASVspoof train'den doğal/yapay eşit sayıda dosya seçer."""
    import pandas as pd

    base = ROOT / "data" / "raw" / "LA"
    proto = pd.read_csv(base / "ASVspoof2019_LA_cm_protocols" / "ASVspoof2019.LA.cm.train.trn.txt", sep=" ", header=None)
    flac = base / "ASVspoof2019_LA_train" / "flac"
    proto = proto[[(flac / f"{f}.flac").exists() for f in proto[1]]]
    out = []
    for lab, cls in [("bonafide", "dogal"), ("spoof", "yapay")]:
        ids = proto[proto[4] == lab][1].sample(n=n_per_class, random_state=seed)
        out += [(flac / f"{i}.flac", cls) for i in ids]
    return out


def build_augment():
    from concurrent.futures import ProcessPoolExecutor

    jobs = []
    for split in ["train", "eval"]:
        for cls in ["dogal", "yapay"]:
            src_dir = EXTRA_DIR / split / cls
            for f in sorted(src_dir.glob("*.wav")):
                if f.stem.startswith(("aug_", "opus_")):
                    continue
                jobs.append((f, src_dir / f"aug_{f.stem}.wav"))
    # ASVspoof'tan da her iki sınıfa eşit sayıda bozulmuş kopya (sadece train)
    for f, cls in _asvspoof_pick(1200):
        jobs.append((f, _out("train", cls) / f"aug_asv_{f.stem}.wav"))

    jobs = [(s, d, i) for i, (s, d) in enumerate(jobs) if not d.exists()]
    print(f"[Augment] {len(jobs)} bozulmuş kopya üretilecek")
    with ProcessPoolExecutor(max_workers=7) as ex:
        list(ex.map(augment_file, *zip(*jobs), chunksize=32)) if jobs else None
    print("[Augment] bitti")


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    if step in ("fleurs", "all"):
        build_fleurs()
    if step in ("tts", "all"):
        build_tts()
    if step in ("augment", "all"):
        build_augment()
    if step in ("opus", "all"):
        build_opus()
