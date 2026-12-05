"""
src/feature_extractor.py
ASVspoof 2019 veya klasör tabanlı (Doğal Ses / Yapay Ses) veri setlerinden
toplu özellik çıkarımı ve CSV / NPZ kaydı.
"""

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

from audio_processor import extract_full_features


# ─── Veri Seti Yolları ───────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
DATA_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

SUPPORTED_AUDIO_EXTS = (".flac", ".wav", ".mp3", ".ogg", ".m4a")

NATURAL_FOLDER_NAMES = {
    "bonafide", "dogal", "doğal", "dogal_ses", "real", "human", "insan",
    "gercek", "gerçek", "natural", "0",
}
AI_FOLDER_NAMES = {
    "spoof", "yapay", "yapay_ses", "fake", "ai", "sahte", "robot",
    "synthetic", "cloned", "1",
}


def parse_protocol_file(protocol_path: str) -> pd.DataFrame:
    """
    ASVspoof 2019 protokol dosyasını okur.
    Format: SPEAKER_ID AUDIO_FILE ENVIRONMENT ATTACK_TYPE LABEL

    Returns:
        DataFrame: ['file_id', 'label'] sütunları
        label: 0 = Doğal Ses (bonafide), 1 = Yapay Ses (spoof)
    """
    rows = []
    with open(protocol_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                file_id = parts[1]
                label_str = parts[-1].lower()
                label = 0 if label_str in NATURAL_FOLDER_NAMES else 1
                rows.append({"file_id": file_id, "label": label})
    return pd.DataFrame(rows)


def _resolve_audio_file(audio_dir: Path, file_id: str) -> Optional[Path]:
    """file_id için desteklenen ses uzantılarından var olan ilk dosyayı bulur."""
    direct = audio_dir / file_id
    if direct.exists() and direct.is_file():
        return direct
    for ext in SUPPORTED_AUDIO_EXTS:
        candidate = audio_dir / f"{file_id}{ext}"
        if candidate.exists():
            return candidate
    return None


def _save_outputs(
    records: List[dict],
    mel_list: List[np.ndarray],
    labels_list: List[int],
    output_csv: str,
    save_mel_npz: Optional[str] = None,
) -> pd.DataFrame:
    df = pd.DataFrame(records)
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"[FeatureExtractor] {len(df)} kayit -> {out_path}")

    if save_mel_npz and mel_list:
        mel_path = Path(save_mel_npz)
        mel_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            mel_path,
            X=np.stack(mel_list, axis=0),
            y=np.array(labels_list, dtype=np.int32),
        )
        print(f"[FeatureExtractor] Mel Spectrogramlar -> {mel_path}")

    if "label" in df.columns and len(df) > 0:
        counts = df["label"].value_counts()
        print(f"  Dogal Ses (0 / bonafide): {counts.get(0, 0)}")
        print(f"  Yapay Ses (1 / spoof)   : {counts.get(1, 0)}")

    return df


def _extract_one_file(payload: Tuple[str, str, int, bool]) -> Tuple[Optional[dict], Optional[np.ndarray], Optional[int], Optional[str]]:
    """ProcessPool icin tek dosya ozellik cikarimi."""
    file_id, file_path, label, want_mel = payload
    try:
        feats = extract_full_features(file_path)
        record = {"file_id": file_id, "label": int(label)}
        for i, v in enumerate(feats["mfcc_features"]):
            record[f"feat_{i}"] = float(v)
        mel = feats["mel_fixed"] if want_mel else None
        return record, mel, int(label), None
    except Exception as e:
        return None, None, None, f"{file_path}: {e}"


def _run_parallel_extraction(
    jobs: List[Tuple[str, str, int, bool]],
    output_csv: str,
    save_mel_npz: Optional[str],
    desc: str,
    workers: int = 4,
) -> pd.DataFrame:
    records: List[dict] = []
    mel_list: List[np.ndarray] = []
    labels_list: List[int] = []
    errors: List[str] = []

    print(f"[FeatureExtractor] {len(jobs)} ses dosyasi islenecek (workers={workers})...")
    if not jobs:
        return _save_outputs(records, mel_list, labels_list, output_csv, save_mel_npz)

    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_extract_one_file, job) for job in jobs]
        for fut in tqdm(as_completed(futures), total=len(futures), desc=desc):
            record, mel, label, err = fut.result()
            if err:
                errors.append(err)
                continue
            records.append(record)
            if save_mel_npz and mel is not None:
                mel_list.append(mel)
                labels_list.append(int(label))

    if errors:
        print(f"[FeatureExtractor] {len(errors)} dosya atlandi.")
        for e in errors[:5]:
            print(f"  -> {e}")

    return _save_outputs(records, mel_list, labels_list, output_csv, save_mel_npz)


def extract_dataset_features(
    audio_dir: str,
    protocol_path: str,
    output_csv: str,
    max_samples: Optional[int] = None,
    save_mel_npz: Optional[str] = None,
    workers: int = 4,
) -> pd.DataFrame:
    """
    ASVspoof 2019 protokolü kullanarak ses klasöründen özellik çıkarır.
    Hem .flac hem .wav/.mp3/.ogg dosyalarını otomatik destekler.
    """
    protocol_df = parse_protocol_file(protocol_path)
    if max_samples:
        protocol_df = protocol_df.head(max_samples)

    audio_root = Path(audio_dir)
    want_mel = bool(save_mel_npz)
    jobs: List[Tuple[str, str, int, bool]] = []
    missing = 0
    for _, row in protocol_df.iterrows():
        file_path = _resolve_audio_file(audio_root, row["file_id"])
        if file_path is None:
            missing += 1
            continue
        jobs.append((str(row["file_id"]), str(file_path), int(row["label"]), want_mel))

    if missing:
        print(f"[FeatureExtractor] {missing} protokol kaydi icin ses dosyasi bulunamadi.")

    return _run_parallel_extraction(
        jobs, output_csv, save_mel_npz, desc="Ozellik cikarimi", workers=workers
    )


def discover_folder_dataset(dataset_dir: str) -> List[Tuple[Path, int]]:
    """
    Klasör tabanlı veri setindeki ses dosyalarını ve etiketlerini bulur.
    Örn: dataset_dir/dogal/*.wav (0) ve dataset_dir/yapay/*.wav (1)
    """
    root = Path(dataset_dir)
    if not root.exists():
        raise FileNotFoundError(f"Veri seti klasoru bulunamadi: {root}")

    items: List[Tuple[Path, int]] = []
    for subdir in sorted(root.iterdir()):
        if not subdir.is_dir():
            continue
        folder_name = subdir.name.strip().lower()
        if folder_name in NATURAL_FOLDER_NAMES:
            label = 0
        elif folder_name in AI_FOLDER_NAMES:
            label = 1
        else:
            continue

        for audio_file in sorted(subdir.rglob("*")):
            if audio_file.is_file() and audio_file.suffix.lower() in SUPPORTED_AUDIO_EXTS:
                items.append((audio_file, label))

    return items


def extract_from_folders(
    dataset_dir: str,
    output_csv: str,
    max_samples: Optional[int] = None,
    save_mel_npz: Optional[str] = None,
) -> pd.DataFrame:
    """
    Klasör yapısından (dogal/ vs yapay/ veya bonafide/ vs spoof/) özellik çıkarır.
    """
    items = discover_folder_dataset(dataset_dir)
    if not items:
        raise ValueError(
            f"'{dataset_dir}' icinde uygun alt klasor/ses dosyasi bulunamadi. "
            "Beklenen klasor isimleri: dogal/ (veya bonafide, real, human) "
            "ve yapay/ (veya spoof, fake, ai)."
        )

    if max_samples:
        items = items[:max_samples]

    records = []
    mel_list = []
    labels_list = []
    errors = []

    print(f"[FeatureExtractor] {len(items)} ses dosyasi bulundu ({dataset_dir}).")

    for audio_path, label in tqdm(items, desc="Klasor ozellik cikarimi"):
        try:
            feats = extract_full_features(str(audio_path))
            record = {"file_id": audio_path.stem, "label": int(label)}
            for i, v in enumerate(feats["mfcc_features"]):
                record[f"feat_{i}"] = float(v)
            records.append(record)

            if save_mel_npz:
                mel_list.append(feats["mel_fixed"])
                labels_list.append(int(label))
        except Exception as e:
            errors.append(f"{audio_path}: {e}")

    if errors:
        print(f"[FeatureExtractor] {len(errors)} dosya atlandi.")
        for e in errors[:5]:
            print(f"  -> {e}")

    return _save_outputs(records, mel_list, labels_list, output_csv, save_mel_npz)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="ASVspoof 2019 veya klasor veri setinden ozellik cikarimi"
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "asvspoof", "folder"],
        default="auto",
        help="Veri seti formati",
    )
    parser.add_argument("--audio-dir", default=None, help="Ses klasoru")
    parser.add_argument("--protocol", default=None, help="ASVspoof protokol dosyasi")
    parser.add_argument(
        "--output",
        default=str(PROCESSED_DIR / "features_train.csv"),
        help="Cikti CSV yolu",
    )
    parser.add_argument(
        "--mel-npz",
        default=str(PROCESSED_DIR / "mel_train.npz"),
        help="Mel Spectrogram NPZ cikti yolu",
    )
    parser.add_argument("--max-samples", type=int, default=None, help="Maksimum ornek")
    args = parser.parse_args()

    mode = args.mode
    if mode == "auto":
        asv_proto = (
            DATA_DIR
            / "LA"
            / "ASVspoof2019_LA_cm_protocols"
            / "ASVspoof2019.LA.cm.train.trn.txt"
        )
        if asv_proto.exists() and not args.audio_dir:
            mode = "asvspoof"
        else:
            mode = "folder"

    if mode == "asvspoof":
        audio_dir = args.audio_dir or str(DATA_DIR / "LA" / "ASVspoof2019_LA_train" / "flac")
        protocol = args.protocol or str(
            DATA_DIR
            / "LA"
            / "ASVspoof2019_LA_cm_protocols"
            / "ASVspoof2019.LA.cm.train.trn.txt"
        )
        extract_dataset_features(
            audio_dir=audio_dir,
            protocol_path=protocol,
            output_csv=args.output,
            max_samples=args.max_samples,
            save_mel_npz=args.mel_npz,
        )
    else:
        folder_dir = args.audio_dir or str(DATA_DIR)
        extract_from_folders(
            dataset_dir=folder_dir,
            output_csv=args.output,
            max_samples=args.max_samples,
            save_mel_npz=args.mel_npz,
        )
