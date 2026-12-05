# -*- coding: utf-8 -*-
"""
scripts/train_on_dataset.py
Verilen veri seti (ASVspoof 2019 veya dogal/ + yapay/ klasör yapısı)
üzerinden özellikleri çıkarıp tüm modelleri eğitir.

Kullanım:
  python scripts/train_on_dataset.py --dataset-dir "C:\yol\veriseti"
  python scripts/train_on_dataset.py --mode asvspoof
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from feature_extractor import (
    DATA_DIR,
    PROCESSED_DIR,
    extract_dataset_features,
    extract_from_folders,
)
from model_trainer import run_training_pipeline


def main():
    parser = argparse.ArgumentParser(
        description="Ses veri setinden Dogal Ses / Yapay Ses modeli egitir"
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "folder", "asvspoof"],
        default="auto",
        help="Veri seti tipi",
    )
    parser.add_argument(
        "--dataset-dir",
        default=None,
        help="Klasor veri seti yolu (icinde dogal/ ve yapay/ veya bonafide/ ve spoof/)",
    )
    parser.add_argument("--protocol", default=None, help="ASVspoof protokol dosyasi")
    parser.add_argument("--max-samples", type=int, default=None, help="Maksimum dosya sayisi")
    parser.add_argument("--label", default="Kullanıcı Veri Seti", help="Veri seti etiketi")
    parser.add_argument("--workers", type=int, default=4, help="Ozellik cikarimi is parcacigi")
    args = parser.parse_args()

    out_csv = str(PROCESSED_DIR / "features_train.csv")
    out_mel = str(PROCESSED_DIR / "mel_train.npz")
    eval_csv = None

    mode = args.mode
    if mode == "auto":
        asv_proto = (
            DATA_DIR
            / "LA"
            / "ASVspoof2019_LA_cm_protocols"
            / "ASVspoof2019.LA.cm.train.trn.txt"
        )
        if args.dataset_dir:
            mode = "folder"
        elif asv_proto.exists():
            mode = "asvspoof"
        else:
            mode = "folder"

    if mode == "asvspoof":
        audio_dir = args.dataset_dir or str(DATA_DIR / "LA" / "ASVspoof2019_LA_train" / "flac")
        protocol = args.protocol or str(
            DATA_DIR
            / "LA"
            / "ASVspoof2019_LA_cm_protocols"
            / "ASVspoof2019.LA.cm.train.trn.txt"
        )
        extract_dataset_features(
            audio_dir=audio_dir,
            protocol_path=protocol,
            output_csv=out_csv,
            max_samples=args.max_samples,
            save_mel_npz=out_mel,
            workers=args.workers,
        )
        eval_audio = DATA_DIR / "LA" / "ASVspoof2019_LA_eval" / "flac"
        eval_proto = (
            DATA_DIR
            / "LA"
            / "ASVspoof2019_LA_cm_protocols"
            / "ASVspoof2019.LA.cm.eval.trl.txt"
        )
        if eval_audio.exists() and eval_proto.exists():
            eval_csv = str(PROCESSED_DIR / "features_eval.csv")
            extract_dataset_features(
                audio_dir=str(eval_audio),
                protocol_path=str(eval_proto),
                output_csv=eval_csv,
                max_samples=args.max_samples,
                save_mel_npz=None,
                workers=args.workers,
            )
        dataset_label = args.label if args.label != "Kullanıcı Veri Seti" else "ASVspoof 2019 LA"
    else:
        folder_dir = args.dataset_dir or str(DATA_DIR)
        extract_from_folders(
            dataset_dir=folder_dir,
            output_csv=out_csv,
            max_samples=args.max_samples,
            save_mel_npz=out_mel,
        )
        dataset_label = args.label

    run_training_pipeline(
        out_csv,
        mel_npz_path=out_mel,
        dataset_label=dataset_label,
        eval_csv=eval_csv,
    )
    print("\n[Tamamlandi] Model guncellendi! Streamlit uygulamasinda artik bu model kullanilacak.")


if __name__ == "__main__":
    main()
