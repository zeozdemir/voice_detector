# -*- coding: utf-8 -*-
"""
scripts/train_combined.py
ASVspoof 2019 (önceden çıkarılmış özellikler) + data/extra (FLEURS, TTS,
augmentasyon) verilerini birleştirip modelleri eğitir.

Değerlendirme, eğitimde hiç görülmeyen kaynaklarla yapılır:
  - FLEURS test konuşmacıları (doğal), Brian Multilingual TTS sesi (yapay)
  - ASVspoof'tan ayrılmış %15'lik parça

Önce: python scripts/build_extra_data.py all
Kullanım: python scripts/train_combined.py
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from feature_extractor import PROCESSED_DIR, _run_parallel_extraction  # noqa: E402
from model_trainer import run_training_pipeline  # noqa: E402

EXTRA_DIR = ROOT / "data" / "extra"
ASV_SPOOF_KEEP = 4000  # ASVspoof yapay örneklerini azalt (sınıf dengesi)


def extract_split(split: str) -> pd.DataFrame:
    out_csv = PROCESSED_DIR / f"features_extra_{split}.csv"
    jobs = []
    for cls, label in [("dogal", 0), ("yapay", 1)]:
        for f in sorted((EXTRA_DIR / split / cls).glob("*.wav")):
            jobs.append((f"{split}/{cls}/{f.stem}", str(f), label, False))
    if out_csv.exists():
        done = pd.read_csv(out_csv)
        if len(done) == len(jobs):
            print(f"[Combined] {split}: onbellekten {len(done)} kayit")
            return done
    return _run_parallel_extraction(jobs, str(out_csv), None, desc=f"extra/{split}", workers=7)


def main():
    from build_extra_data import _asvspoof_pick

    asv = pd.read_csv(PROCESSED_DIR / "features_train.csv")
    augmented_ids = {p.stem for p, _ in _asvspoof_pick(1200)}

    # ASVspoof eval parçası: augment edilmemiş dosyalardan %15
    candidates = asv[~asv["file_id"].isin(augmented_ids)]
    asv_eval = candidates.groupby("label", group_keys=False).sample(frac=0.15, random_state=1)
    asv_train = asv.drop(asv_eval.index)
    spoof = asv_train[asv_train["label"] == 1]
    spoof = spoof.sample(n=min(ASV_SPOOF_KEEP, len(spoof)), random_state=0)
    asv_train = pd.concat([asv_train[asv_train["label"] == 0], spoof])

    extra_train = extract_split("train")
    extra_eval = extract_split("eval")

    train = pd.concat([asv_train, extra_train], ignore_index=True)
    evald = pd.concat([asv_eval, extra_eval], ignore_index=True)

    train_csv = PROCESSED_DIR / "features_combined_train.csv"
    eval_csv = PROCESSED_DIR / "features_combined_eval.csv"
    train.to_csv(train_csv, index=False)
    evald.to_csv(eval_csv, index=False)

    for name, df in [("Egitim", train), ("Degerlendirme", evald)]:
        src = df["file_id"].astype(str).str.extract(r"^(?:\w+/\w+/)?(aug_)?(asv_|fleurs|tts|sapi|LA_)")
        print(f"\n[{name}] toplam={len(df)} dogal={(df.label == 0).sum()} yapay={(df.label == 1).sum()}")
        print(src.fillna("").agg("".join, axis=1).value_counts().to_string())

    run_training_pipeline(
        str(train_csv),
        mel_npz_path=None,
        dataset_label="ASVspoof 2019 LA + FLEURS-TR + Neural TTS (+augmentasyon)",
        eval_csv=str(eval_csv),
    )


if __name__ == "__main__":
    main()
