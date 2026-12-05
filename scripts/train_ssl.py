# -*- coding: utf-8 -*-
"""
scripts/train_ssl.py
WavLM Base+ gömmeleri üzerinde Doğal Ses / Yapay Ses sınıflandırıcısı eğitir.

Veri: ASVspoof 2019 LA (kısmi) + data/extra (FLEURS-TR, neural/SAPI TTS,
      telefon/mp3/gürültü/yankı/Opus bozulmuş kopyalar — iki sınıfa eşit).
Değerlendirme: eğitimde hiç olmayan kaynaklar (FLEURS test konuşmacıları,
      Brian TTS sesi, ayrılmış ASVspoof dosyaları) + bunların bozulmuş halleri.

Önce: python scripts/build_extra_data.py all
Kullanım:
  python scripts/train_ssl.py extract   # gömmeleri çıkar (uzun sürer, devam ettirilebilir)
  python scripts/train_ssl.py train     # sınıflandırıcıyı seç, eğit, kaydet
"""

import json
import random
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

PROCESSED = ROOT / "data" / "processed"
CACHE = PROCESSED / "ssl_cache"
EXTRA = ROOT / "data" / "extra"
LA = ROOT / "data" / "raw" / "LA"
MODELS_DIR = ROOT / "models" / "saved"
LIST_CSV = PROCESSED / "ssl_files.csv"
CHUNK = 256

TRAIN_CAPS = {"fleurs": 1500, "aug_fleurs": 1000, "aug_tts": 800}
EVAL_CAPS = {"fleurs": 400, "aug_fleurs": 300, "opus_fleurs": 400}


def _group_of(stem: str) -> str:
    m = re.match(r"^(aug_|opus_)?(fleurs|tts|sapi|asv)", stem)
    return (m.group(1) or "") + m.group(2) if m else "other"


def _base_id(stem: str) -> str:
    """Bozulmuş kopyayı aslıyla aynı gruba koymak için temel kimlik."""
    s = re.sub(r"^(aug_|opus_)", "", stem)
    return re.sub(r"^asv_", "", s)


def build_file_list() -> pd.DataFrame:
    rnd = random.Random(42)
    rows = []

    # ASVspoof: augment/opus için kullanılan dosyalar eval'e girmez
    used = {_base_id(p.stem) for p in EXTRA.rglob("*asv_*.wav")}
    proto = pd.read_csv(LA / "ASVspoof2019_LA_cm_protocols" / "ASVspoof2019.LA.cm.train.trn.txt", sep=" ", header=None)
    flac = LA / "ASVspoof2019_LA_train" / "flac"
    proto = proto[[(flac / f"{f}.flac").exists() for f in proto[1]]]
    for lab, label in [("bonafide", 0), ("spoof", 1)]:
        ids = proto[proto[4] == lab][1].tolist()
        free = [i for i in ids if i not in used]
        ev = set(rnd.sample(free, 300))
        tr = [i for i in ids if i not in ev]
        if label == 1:  # yapay: saldırı tiplerine dengeli 1500 örnek
            sub = proto[(proto[4] == "spoof") & proto[1].isin(tr)]
            tr = sub.groupby(3, group_keys=False).sample(n=250, random_state=0)[1].tolist()
        for split, lst in [("eval", ev), ("train", tr)]:
            rows += [{"path": str(flac / f"{i}.flac"), "label": label, "split": split, "group": "asv", "base": i} for i in lst]

    for split, caps in [("train", TRAIN_CAPS), ("eval", EVAL_CAPS)]:
        for cls, label in [("dogal", 0), ("yapay", 1)]:
            by_group = {}
            for f in sorted((EXTRA / split / cls).glob("*.wav")):
                by_group.setdefault(_group_of(f.stem), []).append(f)
            for g, files in by_group.items():
                if g in caps and len(files) > caps[g]:
                    files = rnd.sample(files, caps[g])
                rows += [{"path": str(f), "label": label, "split": split, "group": g, "base": _base_id(f.stem)} for f in files]

    df = pd.DataFrame(rows).reset_index(drop=True)
    return df


def _load(path):
    from ssl_features import load_clip

    try:
        return load_clip(path)
    except Exception as e:
        print("  yukleme hatasi:", path, e)
        return None


def extract():
    from ssl_features import embed_arrays

    CACHE.mkdir(parents=True, exist_ok=True)
    if LIST_CSV.exists():
        df = pd.read_csv(LIST_CSV)
    else:
        df = build_file_list()
        df.to_csv(LIST_CSV, index=False)
    print(df.groupby(["split", "label", "group"]).size().to_string())
    n_chunks = (len(df) + CHUNK - 1) // CHUNK
    print(f"[SSL] {len(df)} dosya, {n_chunks} parca")

    import time

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=4) as ex:
        for c in range(n_chunks):
            out = CACHE / f"chunk_{c:04d}.npz"
            if out.exists():
                continue
            paths = df["path"].iloc[c * CHUNK : (c + 1) * CHUNK].tolist()
            clips = list(ex.map(_load, paths, chunksize=8))
            ok = np.array([x is not None for x in clips])
            emb = np.zeros((len(paths), 13, 768), dtype=np.float16)
            if ok.any():
                emb[ok] = embed_arrays([x for x in clips if x is not None]).astype(np.float16)
            np.savez(out, emb=emb, ok=ok)
            el = time.time() - t0
            print(f"  parca {c + 1}/{n_chunks}  ({el / 60:.1f} dk)", flush=True)


def load_all():
    df = pd.read_csv(LIST_CSV)
    embs, oks = [], []
    for c in range((len(df) + CHUNK - 1) // CHUNK):
        z = np.load(CACHE / f"chunk_{c:04d}.npz")
        embs.append(z["emb"]); oks.append(z["ok"])
    emb = np.concatenate(embs).astype(np.float32)
    ok = np.concatenate(oks)
    return df[ok].reset_index(drop=True), emb[ok]


def train():
    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score, roc_auc_score, roc_curve
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from ssl_features import SSL_MODEL_NAME, select_layers

    df, emb = load_all()
    tr = (df.split == "train").values
    ev = (df.split == "eval").values
    y = df.label.values
    groups = df.base.values
    print(f"[SSL] egitim={tr.sum()} degerlendirme={ev.sum()}")

    specs = {
        "L1-4 ort": {"mode": "avg", "layers": [1, 2, 3, 4]},
        "L5-8 ort": {"mode": "avg", "layers": [5, 6, 7, 8]},
        "L9-12 ort": {"mode": "avg", "layers": [9, 10, 11, 12]},
        "L0-12 ort": {"mode": "avg", "layers": list(range(13))},
        "L3+L6+L9": {"mode": "concat", "layers": [3, 6, 9]},
    }
    Cs = [0.003, 0.03, 0.3]

    # Gruplu 4-kat CV (aynı cümlenin bozulmuş kopyaları aynı katta)
    cv = GroupKFold(n_splits=4)
    results = []
    for name, spec in specs.items():
        X = select_layers(emb[tr], spec)
        for C in Cs:
            aucs = []
            for a, b in cv.split(X, y[tr], groups[tr]):
                m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))
                m.fit(X[a], y[tr][a])
                aucs.append(roc_auc_score(y[tr][b], m.predict_proba(X[b])[:, 1]))
            results.append((np.mean(aucs), name, C))
            print(f"  CV  {name:10s} C={C:<6} AUC={np.mean(aucs):.4f}")
    best_auc, best_name, best_C = max(results)
    spec = specs[best_name]
    print(f"[SSL] secilen: {best_name} C={best_C} (CV AUC={best_auc:.4f})")

    X_tr = select_layers(emb[tr], spec)
    scaler = StandardScaler().fit(X_tr)
    clf = LogisticRegression(C=best_C, max_iter=5000, class_weight="balanced").fit(scaler.transform(X_tr), y[tr])

    p = clf.predict_proba(scaler.transform(select_layers(emb[ev], spec)))[:, 1]
    y_ev = y[ev]
    fpr, tpr, _ = roc_curve(y_ev, p)
    eer = float(fpr[np.nanargmin(np.abs((1 - tpr) - fpr))])
    pred = (p >= 0.5).astype(int)
    metrics = {
        "accuracy": float((pred == y_ev).mean()),
        "f1_score": float(f1_score(y_ev, pred)),
        "roc_auc": float(roc_auc_score(y_ev, p)),
        "eer": eer,
    }
    print("\n[SSL] Gorulmemis kaynaklarda sonuc:", {k: round(v, 4) for k, v in metrics.items()})
    d = df[ev].assign(dogru=(pred == y_ev))
    print(d.groupby(["group", "label"]).dogru.agg(["mean", "count"]).round(3).to_string())

    bundle = {"scaler": scaler, "clf": clf, "layer_spec": spec, "ssl_model": SSL_MODEL_NAME,
              "cv_auc": float(best_auc), "eval_metrics": metrics}
    joblib.dump(bundle, MODELS_DIR / "ssl_model.joblib")
    print(f"[SSL] kaydedildi -> {MODELS_DIR / 'ssl_model.joblib'}")

    meta_path = MODELS_DIR / "model_comparison.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    meta.setdefault("comparison", {})["WavLM + LogReg"] = {
        "accuracy": metrics["accuracy"], "precision": 0.0, "recall": 0.0,
        "f1_score": metrics["f1_score"], "roc_auc": metrics["roc_auc"], "eer": metrics["eer"],
    }
    meta.update({
        "dataset_label": "ASVspoof 2019 LA + FLEURS-TR + Neural TTS (+telefon/mp3/Opus augmentasyon)",
        "best_model": "WavLM + LogReg",
        "n_samples": int(tr.sum()),
        "n_natural": int((y[tr] == 0).sum()),
        "n_ai": int((y[tr] == 1).sum()),
    })
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    if step in ("extract", "all"):
        extract()
    if step in ("train", "all"):
        train()
