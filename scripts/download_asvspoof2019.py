# -*- coding: utf-8 -*-
"""
scripts/download_asvspoof2019.py
Resmi ASVspoof 2019 Logical Access (LA) veri setini Edinburgh DataShare uzerinden
HTTP Range destegiyle indirir (7.64 GB'in tamamini indirmeden dengeli train+dev
alt kumesini veya --full ile tamamini cikarir).

Hedef klasor yapisi:
  data/raw/LA/
    ├── ASVspoof2019_LA_cm_protocols/
    ├── ASVspoof2019_LA_train/flac/*.flac
    ├── ASVspoof2019_LA_dev/flac/*.flac
    └── ASVspoof2019_LA_eval/flac/*.flac
"""

import argparse
import io
import struct
import threading
import zlib
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import requests
from tqdm import tqdm

ROOT = Path(__file__).parent.parent
DATA_RAW_LA = ROOT / "data" / "raw" / "LA"

ASVSPOOF_LA_URL = (
    "https://datashare.ed.ac.uk/bitstream/handle/10283/3336/LA.zip?sequence=1&isAllowed=y"
)


class HttpRangeFile(io.RawIOBase):
    """ZIP Central Directory okumak icin HTTP Range tabanli seekable dosya akisi."""

    def __init__(self, url: str, block_size: int = 512 * 1024):
        self.url = url
        self.block_size = block_size
        self.session = requests.Session()
        r = self.session.get(url, headers={"Range": "bytes=0-0"}, timeout=20)
        r.raise_for_status()
        cr = r.headers.get("Content-Range", "")
        if "/" not in cr:
            raise RuntimeError(f"Sunucu Range desteklemiyor: {cr}")
        self.size = int(cr.split("/")[-1])
        self.pos = 0
        self.cache: Dict[int, bytes] = {}

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def tell(self) -> int:
        return self.pos

    def _fetch_range(self, start: int, end: int) -> bytes:
        r = self.session.get(
            self.url,
            headers={"Range": f"bytes={start}-{end}"},
            timeout=30,
        )
        r.raise_for_status()
        return r.content

    def read(self, n: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        if n is None or n < 0:
            n = self.size - self.pos
        end_pos = min(self.size, self.pos + n)
        out = bytearray()
        while self.pos < end_pos:
            blk_idx = self.pos // self.block_size
            if blk_idx not in self.cache:
                blk_start = blk_idx * self.block_size
                blk_end = min(self.size - 1, blk_start + self.block_size - 1)
                self.cache[blk_idx] = self._fetch_range(blk_start, blk_end)
            blk = self.cache[blk_idx]
            offset_in_blk = self.pos % self.block_size
            take = min(end_pos - self.pos, len(blk) - offset_in_blk)
            out.extend(blk[offset_in_blk : offset_in_blk + take])
            self.pos += take
        return bytes(out)


_thread_local = threading.local()


def _get_session() -> requests.Session:
    if not hasattr(_thread_local, "session"):
        _thread_local.session = requests.Session()
    return _thread_local.session


def _extract_single_zip_entry(
    url: str,
    info: zipfile.ZipInfo,
    dest_path: Path,
) -> bool:
    """Tek bir ZIP girisini tek HTTP Range istegiyle indirip diske acar."""
    if dest_path.exists() and dest_path.stat().st_size == info.file_size:
        return True

    # Local header (30 byte) + filename + extra + compressed payload
    est_len = 30 + len(info.filename.encode("utf-8")) + 256 + info.compress_size
    start = info.header_offset
    end = start + est_len - 1

    sess = _get_session()
    r = sess.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=45)
    r.raise_for_status()
    raw = r.content

    if len(raw) < 30 or raw[:4] != b"PK\x03\x04":
        raise ValueError(f"Gecersiz local ZIP basligi: {info.filename}")

    _, _, _, _, _, _, _, _, _, fname_len, extra_len = struct.unpack("<IHHHHHIIIHH", raw[:30])
    data_start = 30 + fname_len + extra_len
    data_end = data_start + info.compress_size

    if data_end > len(raw):
        # Nadiren extra alani 256 byte'tan buyukse kalanini cek
        extra_needed = data_end - len(raw)
        r2 = sess.get(
            url,
            headers={"Range": f"bytes={end + 1}-{end + extra_needed}"},
            timeout=45,
        )
        r2.raise_for_status()
        raw = raw + r2.content

    comp_data = raw[data_start:data_end]
    if info.compress_type == zipfile.ZIP_STORED:
        plain = comp_data
    elif info.compress_type == zipfile.ZIP_DEFLATED:
        plain = zlib.decompress(comp_data, -zlib.MAX_WBITS)
    else:
        raise ValueError(f"Desteklenmeyen ZIP sikistirma: {info.compress_type}")

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    dest_path.write_bytes(plain)
    return True


def _select_balanced_entries(
    protocol_lines: List[str],
    n_bonafide: int,
    n_spoof: int,
) -> List[str]:
    """Protokol dosyasindan dengeli bonafide + her saldiri turunden spoof file_id secer."""
    bonafide_ids = []
    spoof_by_attack: Dict[str, List[str]] = defaultdict(list)

    for line in protocol_lines:
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        file_id = parts[1]
        attack = parts[3]
        label = parts[4].lower()
        if label == "bonafide":
            bonafide_ids.append(file_id)
        else:
            spoof_by_attack[attack].append(file_id)

    selected = bonafide_ids[:n_bonafide]

    attacks = sorted(spoof_by_attack.keys())
    if attacks:
        per_attack = max(1, n_spoof // len(attacks))
        spoof_selected = []
        for atk in attacks:
            spoof_selected.extend(spoof_by_attack[atk][:per_attack])
        # Eksik kalirsa round-robin tamamla
        if len(spoof_selected) < n_spoof:
            used = set(spoof_selected)
            for atk in attacks:
                for fid in spoof_by_attack[atk]:
                    if fid not in used:
                        spoof_selected.append(fid)
                        used.add(fid)
                        if len(spoof_selected) >= n_spoof:
                            break
                if len(spoof_selected) >= n_spoof:
                    break
        selected.extend(spoof_selected[:n_spoof])

    return selected


def download_asvspoof_subset(
    train_bonafide: int = 1000,
    train_spoof: int = 1000,
    dev_bonafide: int = 300,
    dev_spoof: int = 300,
    workers: int = 10,
):
    """ASVspoof 2019 LA protokollerini ve dengeli train+dev .flac alt kumesini indirir."""
    DATA_RAW_LA.mkdir(parents=True, exist_ok=True)
    print("[ASVspoof2019] Edinburgh DataShare ZIP dizini okunuyor...")
    rf = HttpRangeFile(ASVSPOOF_LA_URL)
    zf = zipfile.ZipFile(rf)

    info_by_name: Dict[str, zipfile.ZipInfo] = {i.filename: i for i in zf.infolist() if not i.is_dir()}
    print(f"[ASVspoof2019] Arsivde toplam {len(info_by_name)} dosya bulundu.")

    # 1. Protokol dosyalarini cikar
    proto_entries = [name for name in info_by_name if "ASVspoof2019_LA_cm_protocols/" in name]
    for pname in proto_entries:
        rel = pname.split("LA/", 1)[-1] if pname.startswith("LA/") else pname
        dest = DATA_RAW_LA / rel
        if not dest.exists():
            _extract_single_zip_entry(ASVSPOOF_LA_URL, info_by_name[pname], dest)
    print(f"[ASVspoof2019] {len(proto_entries)} protokol dosyasi hazirlandi.")

    # 2. Train ve Dev protokollerini oku
    train_proto = DATA_RAW_LA / "ASVspoof2019_LA_cm_protocols" / "ASVspoof2019.LA.cm.train.trn.txt"
    dev_proto = DATA_RAW_LA / "ASVspoof2019_LA_cm_protocols" / "ASVspoof2019.LA.cm.dev.trl.txt"

    train_ids = _select_balanced_entries(
        train_proto.read_text(encoding="utf-8").splitlines(),
        n_bonafide=train_bonafide,
        n_spoof=train_spoof,
    )
    dev_ids = _select_balanced_entries(
        dev_proto.read_text(encoding="utf-8").splitlines(),
        n_bonafide=dev_bonafide,
        n_spoof=dev_spoof,
    )

    jobs: List[Tuple[zipfile.ZipInfo, Path]] = []
    for fid in train_ids:
        zname = f"LA/ASVspoof2019_LA_train/flac/{fid}.flac"
        if zname in info_by_name:
            jobs.append((info_by_name[zname], DATA_RAW_LA / "ASVspoof2019_LA_train" / "flac" / f"{fid}.flac"))

    for fid in dev_ids:
        zname = f"LA/ASVspoof2019_LA_dev/flac/{fid}.flac"
        if zname in info_by_name:
            jobs.append((info_by_name[zname], DATA_RAW_LA / "ASVspoof2019_LA_dev" / "flac" / f"{fid}.flac"))

    total_mb = sum(j[0].compress_size for j in jobs) / 1e6
    print(f"[ASVspoof2019] {len(jobs)} adet .flac dosyasi indiriliyor (~{total_mb:.1f} MB)...")

    failed = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_extract_single_zip_entry, ASVSPOOF_LA_URL, info, dest) for info, dest in jobs]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="ASVspoof 2019 FLAC"):
            try:
                fut.result()
            except Exception:
                failed += 1

    n_train = len(list((DATA_RAW_LA / "ASVspoof2019_LA_train" / "flac").glob("*.flac")))
    n_dev = len(list((DATA_RAW_LA / "ASVspoof2019_LA_dev" / "flac").glob("*.flac")))
    print(f"\n[ASVspoof2019] Tamamlandi! Train: {n_train} FLAC | Dev: {n_dev} FLAC | Hata: {failed}")


def _count_flacs(split: str) -> int:
    folder = DATA_RAW_LA / f"ASVspoof2019_LA_{split}" / "flac"
    if not folder.exists():
        return 0
    return sum(1 for _ in folder.glob("*.flac"))


def download_zip_resumable(dest: Path, chunk_size: int = 1024 * 1024) -> Path:
    """LA.zip dosyasini HTTP Range ile kesintiden devam ederek indirir."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    existing = dest.stat().st_size if dest.exists() else 0
    headers = {"User-Agent": "voice-detector/1.0"}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"

    with requests.get(ASVSPOOF_LA_URL, headers=headers, stream=True, timeout=60) as r:
        if existing > 0 and r.status_code == 200:
            print("[ASVspoof2019] Sunucu resume desteklemedi, bastan indiriliyor...")
            existing = 0
        elif r.status_code not in (200, 206):
            r.raise_for_status()

        total = existing
        cr = r.headers.get("Content-Range", "")
        if "/" in cr:
            total = int(cr.split("/")[-1])
        elif r.headers.get("Content-Length"):
            total = existing + int(r.headers["Content-Length"])

        mode = "ab" if existing > 0 and r.status_code == 206 else "wb"
        if mode == "wb":
            existing = 0

        print(f"[ASVspoof2019] LA.zip indiriliyor -> {dest} ({total / 1e9:.2f} GB)")
        with open(dest, mode) as f, tqdm(
            total=total,
            initial=existing,
            unit="B",
            unit_scale=True,
            desc="LA.zip",
        ) as bar:
            for chunk in r.iter_content(chunk_size=chunk_size):
                if not chunk:
                    continue
                f.write(chunk)
                bar.update(len(chunk))

    print(f"[ASVspoof2019] Indirme tamam: {dest.stat().st_size / 1e9:.2f} GB")
    return dest


def extract_full_archive(zip_path: Path):
    """LA.zip icindeki train/dev/eval FLAC ve protokol dosyalarini acar."""
    extract_root = DATA_RAW_LA.parent  # data/raw  (zip koku: LA/...)
    extract_root.mkdir(parents=True, exist_ok=True)
    print(f"[ASVspoof2019] Arsiv aciliyor: {zip_path}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.infolist()
        to_extract = []
        for info in members:
            if info.is_dir():
                continue
            dest = extract_root / info.filename
            if dest.exists() and dest.stat().st_size == info.file_size:
                continue
            to_extract.append(info)

        print(f"[ASVspoof2019] {len(to_extract)} / {len(members)} dosya cikarilacak.")
        for info in tqdm(to_extract, desc="ZIP extract"):
            zf.extract(info, path=extract_root)

    n_train = _count_flacs("train")
    n_dev = _count_flacs("dev")
    n_eval = _count_flacs("eval")
    print(
        f"[ASVspoof2019] Tam veri: Train={n_train} | Dev={n_dev} | Eval={n_eval} FLAC"
    )


def download_asvspoof_full():
    """ASVspoof 2019 LA arsivinin tamamini indirir ve cikarir."""
    zip_path = DATA_RAW_LA.parent / "LA.zip"
    download_zip_resumable(zip_path)
    extract_full_archive(zip_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ASVspoof 2019 LA indirici")
    parser.add_argument("--full", action="store_true", help="Tum LA.zip (train+dev+eval) indir")
    parser.add_argument("--train-bonafide", type=int, default=1000)
    parser.add_argument("--train-spoof", type=int, default=1000)
    parser.add_argument("--dev-bonafide", type=int, default=300)
    parser.add_argument("--dev-spoof", type=int, default=300)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    if args.full:
        download_asvspoof_full()
    else:
        download_asvspoof_subset(
            train_bonafide=args.train_bonafide,
            train_spoof=args.train_spoof,
            dev_bonafide=args.dev_bonafide,
            dev_spoof=args.dev_spoof,
            workers=args.workers,
        )
