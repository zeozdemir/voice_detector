"""
app.py  –  Voice Detector Streamlit Uygulaması
Doğal ve yapay sesleri ayırt eden makine öğrenmesi arayüzü.
"""

import os
import sys
import tempfile
from pathlib import Path

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# src klasörünü path'e ekle
ROOT_DIR = Path(__file__).parent
SRC_DIR = ROOT_DIR / "src"
sys.path.insert(0, str(SRC_DIR))

from audio_processor import (  # noqa: E402
    extract_mel_spectrogram,
    extract_mfcc,
    load_audio,
)
from feature_extractor import (  # noqa: E402
    PROCESSED_DIR,
    SUPPORTED_AUDIO_EXTS,
    discover_folder_dataset,
    extract_from_folders,
)

MIN_FILES_PER_CLASS = 50
from model_trainer import run_training_pipeline  # noqa: E402
from predictor import (  # noqa: E402
    DemoPredictor,
    get_available_models,
    get_predictor,
    load_model_metadata,
)


# ─── Sayfa Ayarları ──────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Voice Detector – Ses Analiz Sistemi",
    page_icon="🎙️",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ─── Robot Kafası Animasyonu ─────────────────────────────────────────────────
st.markdown("""
<canvas id="robotCanvas" style="
    position: fixed; top: 0; left: 0;
    width: 100vw; height: 100vh;
    z-index: 0; pointer-events: none;
"></canvas>

<script>
(function() {
  const canvas = document.getElementById('robotCanvas');
  const ctx = canvas.getContext('2d');

  function resize() {
    canvas.width  = window.innerWidth;
    canvas.height = window.innerHeight;
  }
  resize();
  window.addEventListener('resize', resize);

  const SCALE = 1.0;
  const GRID  = 38 * SCALE;

  const rawPieces = [
    {c:4,  r:-3, cs:2, rs:1, type:'antenna'},
    {c:1,  r:-2, cs:8, rs:1, type:'head'},
    {c:0,  r:-1, cs:10,rs:1, type:'head'},
    {c:0,  r:0,  cs:10,rs:1, type:'head'},
    {c:0,  r:1,  cs:10,rs:1, type:'head'},
    {c:1,  r:-1, cs:3, rs:2, type:'eye'},
    {c:6,  r:-1, cs:3, rs:2, type:'eye'},
    {c:4,  r:0,  cs:2, rs:1, type:'nose'},
    {c:1,  r:2,  cs:8, rs:1, type:'mouth'},
    {c:1,  r:3,  cs:8, rs:1, type:'chin'},
    {c:-1, r:-1, cs:1, rs:3, type:'ear'},
    {c:10, r:-1, cs:1, rs:3, type:'ear'},
    {c:3,  r:4,  cs:4, rs:1, type:'chin'},
  ];

  const COLOR = {
    antenna: '#00ff99',
    head:    '#00e5ff',
    eye:     '#aaff00',
    nose:    '#00bfff',
    mouth:   '#ff4fc8',
    chin:    '#7b61ff',
    ear:     '#00e5ff',
  };

  const pieces = rawPieces.map((p) => ({
    ...p,
    glow:     0,
    target:   0,
    speed:    0.03 + Math.random() * 0.04,
    timer:    Math.random() * 300,
    duration: 60 + Math.random() * 120,
    phase:    'idle',
  }));

  let frame = 0;

  function pickRandom() {
    const n = 1 + Math.floor(Math.random() * 3);
    const shuffled = [...pieces].sort(() => Math.random() - 0.5);
    for (let i = 0; i < n; i++) {
      if (shuffled[i].phase === 'idle') {
        shuffled[i].phase    = 'in';
        shuffled[i].target   = 0.4 + Math.random() * 0.6;
        shuffled[i].duration = 50 + Math.random() * 100;
        shuffled[i].timer    = 0;
      }
    }
  }

  function draw() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const cx = canvas.width  / 2;
    const cy = canvas.height / 2;

    pieces.forEach(p => {
      p.timer++;
      if (p.phase === 'idle') {
        p.glow = Math.max(0, p.glow - p.speed * 0.5);
        return;
      }
      if (p.phase === 'in') {
        p.glow += p.speed;
        if (p.glow >= p.target) { p.glow = p.target; p.phase = 'hold'; p.timer = 0; }
      } else if (p.phase === 'hold') {
        if (p.timer > p.duration) { p.phase = 'out'; }
      } else if (p.phase === 'out') {
        p.glow -= p.speed * 0.7;
        if (p.glow <= 0) { p.glow = 0; p.phase = 'idle'; p.timer = 0; }
      }
    });

    if (frame % 80 === 0) pickRandom();

    pieces.forEach(p => {
      const x = cx + p.c * GRID;
      const y = cy + p.r * GRID;
      const w = p.cs * GRID - 3;
      const h = p.rs * GRID - 3;

      const baseAlpha  = 0.08;
      const glowAlpha  = p.glow;
      const color      = COLOR[p.type] || '#00e5ff';

      ctx.save();
      ctx.globalAlpha = baseAlpha + glowAlpha * 0.15;
      ctx.fillStyle   = color;
      roundRect(ctx, x, y, w, h, 6);
      ctx.fill();
      ctx.restore();

      ctx.save();
      ctx.globalAlpha = 0.15 + glowAlpha * 0.5;
      ctx.strokeStyle = color;
      ctx.lineWidth   = 1.5;
      roundRect(ctx, x, y, w, h, 6);
      ctx.stroke();
      ctx.restore();

      if (p.glow > 0.05) {
        ctx.save();
        ctx.globalAlpha = glowAlpha * 0.7;
        const grad = ctx.createRadialGradient(
          x + w/2, y + h/2, 0,
          x + w/2, y + h/2, Math.max(w, h) * 0.9
        );
        grad.addColorStop(0,   color);
        grad.addColorStop(0.4, color + '88');
        grad.addColorStop(1,   color + '00');
        ctx.fillStyle = grad;
        roundRect(ctx, x - 10, y - 10, w + 20, h + 20, 10);
        ctx.fill();
        ctx.restore();

        ctx.save();
        ctx.globalAlpha = glowAlpha;
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth   = 1;
        roundRect(ctx, x + 3, y + 3, w - 6, h - 6, 4);
        ctx.stroke();
        ctx.restore();
      }
    });

    frame++;
    requestAnimationFrame(draw);
  }

  function roundRect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.lineTo(x + w - r, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + r);
    ctx.lineTo(x + w, y + h - r);
    ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
    ctx.lineTo(x + r, y + h);
    ctx.quadraticCurveTo(x, y + h, x, y + h - r);
    ctx.lineTo(x, y + r);
    ctx.quadraticCurveTo(x, y, x + r, y);
    ctx.closePath();
  }

  draw();
})();
</script>
""", unsafe_allow_html=True)

# ─── Özel CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Deploy butonu ve toolbar gizle */
[data-testid="stToolbar"],
[data-testid="stDecoration"],
[data-testid="stStatusWidget"],
header[data-testid="stHeader"] { visibility: hidden; height: 0; }
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }

/* Genel arka plan */
.stApp { background: linear-gradient(135deg, #0f0c29, #302b63, #24243e); }

/* İçerik canvas'ın üstünde kalsın */
.main .block-container { position: relative; z-index: 1; }

/* Başlık */
h1 {
    color: #ffffff !important;
    text-align: center;
    font-size: 2.4rem !important;
    font-weight: 800 !important;
    text-shadow: 0 0 20px rgba(100,180,255,0.5);
    margin-bottom: 0.2rem !important;
}
h3 { color: #c9d1d9 !important; }

/* Sonuç kartları */
.result-card {
    border-radius: 16px;
    padding: 28px;
    text-align: center;
    margin: 10px 0;
    backdrop-filter: blur(10px);
    border: 1px solid rgba(255,255,255,0.1);
    transition: transform 0.2s;
}
.result-card:hover { transform: translateY(-3px); }

.natural-card {
    background: linear-gradient(135deg, rgba(16,185,129,0.3), rgba(5,150,105,0.4));
    border-color: rgba(16,185,129,0.5) !important;
    box-shadow: 0 8px 32px rgba(16,185,129,0.2);
}
.ai-card {
    background: linear-gradient(135deg, rgba(239,68,68,0.3), rgba(220,38,38,0.4));
    border-color: rgba(239,68,68,0.5) !important;
    box-shadow: 0 8px 32px rgba(239,68,68,0.2);
}

.card-label {
    font-size: 1.0rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 8px;
}
.card-pct {
    font-size: 3.2rem;
    font-weight: 900;
    line-height: 1.1;
}
.natural-card .card-label { color: #6ee7b7; }
.natural-card .card-pct { color: #10b981; }
.ai-card .card-label { color: #fca5a5; }
.ai-card .card-pct { color: #ef4444; }

/* Verdict banner */
.verdict-banner {
    border-radius: 12px;
    padding: 16px;
    text-align: center;
    font-size: 1.3rem;
    font-weight: 700;
    margin: 16px 0;
    letter-spacing: 0.04em;
}
.verdict-natural {
    background: rgba(16,185,129,0.2);
    color: #34d399;
    border: 1px solid rgba(16,185,129,0.4);
}
.verdict-ai {
    background: rgba(239,68,68,0.2);
    color: #f87171;
    border: 1px solid rgba(239,68,68,0.4);
}

/* Demo uyarısı */
.demo-badge {
    background: rgba(245,158,11,0.2);
    color: #fbbf24;
    border: 1px solid rgba(245,158,11,0.4);
    border-radius: 8px;
    padding: 8px 14px;
    font-size: 0.85rem;
    text-align: center;
    margin-bottom: 12px;
}

.uploadedFile { border-radius: 10px !important; }

/* Uploader içindeki 200MB ve format kısıt yazılarını gizle */
[data-testid="stFileUploaderDropzoneInstructions"] div small { display: none; }

.disclaimer {
    font-size: 0.75rem;
    color: rgba(255,255,255,0.4);
    text-align: center;
    margin-top: 20px;
}

div[data-testid="stProgress"] > div { background: rgba(255,255,255,0.1); border-radius: 999px; }
</style>
""", unsafe_allow_html=True)


# ─── Model Seçimi & Yükleme ──────────────────────────────────────────────────

@st.cache_resource(show_spinner="Model yükleniyor...")
def load_predictor(model_prefix: str = "best_model"):
    return get_predictor(model_prefix=model_prefix)


available_models = get_available_models()
if available_models:
    selected_model_label = st.sidebar.selectbox(
        "Kullanılacak Model",
        options=list(available_models.keys()),
        index=0,
    )
    selected_prefix = available_models[selected_model_label]
else:
    selected_prefix = "rf_model"

predictor = load_predictor(selected_prefix)
demo_mode = isinstance(predictor, DemoPredictor)


# ─── Görselleştirme Fonksiyonları ────────────────────────────────────────────

def plot_waveform(y: np.ndarray, sr: int) -> plt.Figure:
    """Ses dalga formu grafiği."""
    fig, ax = plt.subplots(figsize=(8, 2.5))
    fig.patch.set_facecolor("none")
    ax.set_facecolor("none")
    times = np.linspace(0, len(y) / sr, len(y))
    ax.plot(times, y, color="#60a5fa", linewidth=0.6, alpha=0.9)
    ax.set_xlabel("Süre (sn)", color="white", fontsize=9)
    ax.set_ylabel("Genlik", color="white", fontsize=9)
    ax.set_title("Ses Dalga Formu", color="white", fontsize=11, fontweight="bold")
    ax.tick_params(colors="white", labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor((1.0, 1.0, 1.0, 0.2))
    plt.tight_layout()
    return fig


def plot_mel_spectrogram(y: np.ndarray, sr: int) -> plt.Figure:
    """Mel Spectrogram görselleştirme."""
    mel = extract_mel_spectrogram(y, sr)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    fig.patch.set_facecolor("none")
    ax.set_facecolor("none")
    img = librosa.display.specshow(
        mel, sr=sr, hop_length=512, x_axis="time", y_axis="mel",
        cmap="magma", ax=ax
    )
    cbar = plt.colorbar(img, ax=ax, format="%+2.0f dB")
    cbar.set_label("dB", color="white")
    cbar.ax.tick_params(colors="white", labelsize=8)
    ax.set_title("Mel Spectrogram", color="white", fontsize=11, fontweight="bold")
    ax.tick_params(colors="white", labelsize=8)
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    for spine in ax.spines.values():
        spine.set_edgecolor((1.0, 1.0, 1.0, 0.2))
    plt.tight_layout()
    return fig


def plot_mfcc_profile(y: np.ndarray, sr: int) -> plt.Figure:
    """MFCC katsayı profili görselleştirme."""
    mfcc_vec = extract_mfcc(y, sr)[:40]
    fig, ax = plt.subplots(figsize=(8, 2.8))
    fig.patch.set_facecolor("none")
    ax.set_facecolor("none")
    colors = ["#10b981" if v >= 0 else "#60a5fa" for v in mfcc_vec]
    ax.bar(np.arange(len(mfcc_vec)), mfcc_vec, color=colors, alpha=0.85)
    ax.set_title("MFCC Ortalama Katsayı Profili (40 Bant)", color="white", fontsize=11, fontweight="bold")
    ax.set_xlabel("MFCC İndeksi", color="white", fontsize=9)
    ax.set_ylabel("Ortalama Değer", color="white", fontsize=9)
    ax.tick_params(colors="white", labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor((1.0, 1.0, 1.0, 0.2))
    plt.tight_layout()
    return fig


def result_cards_html(natural_pct: float, ai_pct: float) -> str:
    return f"""
    <div style="display:flex; gap:16px; justify-content:center; flex-wrap:wrap;">
        <div class="result-card natural-card" style="flex:1; min-width:160px;">
            <div class="card-label">🌿 Doğal Ses</div>
            <div class="card-pct">%{natural_pct}</div>
        </div>
        <div class="result-card ai-card" style="flex:1; min-width:160px;">
            <div class="card-label">🤖 Yapay Ses</div>
            <div class="card-pct">%{ai_pct}</div>
        </div>
    </div>
    """


def verdict_html(verdict: str, confidence: str) -> str:
    is_natural = "Doğal" in verdict
    css_class = "verdict-natural" if is_natural else "verdict-ai"
    icon = "✅" if is_natural else "⚠️"
    return f"""
    <div class="verdict-banner {css_class}">
        {icon} {verdict} &nbsp;·&nbsp; Güven: {confidence}
    </div>
    """


# ─── Ana Başlık ──────────────────────────────────────────────────────────────

st.markdown("# 🎙️ Voice Detector")
st.markdown(
    "<p style='text-align:center; color:#94a3b8; font-size:1.05rem;'>"
    "Ses dosyanızı analiz ederek Doğal Ses ya da Yapay Ses olduğunu tespit eder."
    "</p>",
    unsafe_allow_html=True,
)

if demo_mode:
    st.markdown(
        "<div class='demo-badge'>⚡ Demo Modu — Gerçek model eğitildikten sonra bu uyarı kaybolacak.</div>",
        unsafe_allow_html=True,
    )

# ─── Sekmeler ────────────────────────────────────────────────────────────────
tab_single, tab_batch, tab_train = st.tabs([
    "🎙️ Ses Analizi",
    "📂 Toplu / Veri Seti Analizi",
    "🧠 Model & Eğitim",
])

# ═════════════════════════════════════════════════════════════════════════════
# SEKME 1: TEKLİ SES ANALİZİ
# ═════════════════════════════════════════════════════════════════════════════
with tab_single:
    uploaded_file = st.file_uploader(
        "Ses dosyanızı şimdi analiz edin",
        type=["wav", "mp3", "flac", "ogg"],
        label_visibility="visible",
    )

    if uploaded_file is not None:
        suffix = Path(uploaded_file.name).suffix
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name

        st.audio(uploaded_file, format=f"audio/{suffix.lstrip('.')}")

        with st.spinner("🔍 Ses analiz ediliyor..."):
            try:
                result = predictor.predict(tmp_path)
                y, sr = load_audio(tmp_path)
                analysis_ok = True
            except Exception as e:
                st.error(f"❌ Analiz hatası: {e}")
                analysis_ok = False
            finally:
                try:
                    os.unlink(tmp_path)
                except Exception:
                    pass

        if analysis_ok:
            st.markdown("### 📊 Ses Analiz Sonucu")
            st.markdown("*Ses dosyası analiz edildi*")

            natural_pct = result.get("natural_pct", result.get("human_pct", 50.0))
            ai_pct = result["ai_pct"]

            st.markdown(
                result_cards_html(natural_pct, ai_pct),
                unsafe_allow_html=True,
            )
            st.markdown(
                verdict_html(result["verdict"], result["confidence"]),
                unsafe_allow_html=True,
            )

            col1, col2 = st.columns(2)
            with col1:
                st.caption("Doğal Ses")
                st.progress(natural_pct / 100.0)
            with col2:
                st.caption("Yapay Ses")
                st.progress(ai_pct / 100.0)

            st.divider()

            with st.expander("📈 Ses Görselleştirme", expanded=True):
                v_tab1, v_tab2, v_tab3 = st.tabs(["Dalga Formu", "Mel Spectrogram", "MFCC Profili"])
                with v_tab1:
                    st.pyplot(plot_waveform(y, sr))
                with v_tab2:
                    st.pyplot(plot_mel_spectrogram(y, sr))
                with v_tab3:
                    st.pyplot(plot_mfcc_profile(y, sr))

            with st.expander("🔬 Teknik Detaylar"):
                col_a, col_b, col_c = st.columns(3)
                col_a.metric("Süre", f"{result['duration_sec']:.2f} sn")
                col_b.metric("Doğal Ses Skoru", f"{result['raw_proba'][0]:.4f}")
                col_c.metric("Yapay Ses Skoru", f"{result['raw_proba'][1]:.4f}")
                st.caption(f"Aktif Model: `{result.get('model_name', 'rf_model')}`")

            st.markdown(
                "<div class='disclaimer'>"
                "⚠️ Bu sistem istatistiksel bir analiz aracıdır. Sonuçlar kesin doğruluk garantisi vermez.<br>"
                "Kritik kararlar için uzman değerlendirmesi gereklidir."
                "</div>",
                unsafe_allow_html=True,
            )


# ═════════════════════════════════════════════════════════════════════════════
# SEKME 2: TOPLU / VERİ SETİ ANALİZİ
# ═════════════════════════════════════════════════════════════════════════════
with tab_batch:
    st.markdown("### 📂 Birden Fazla Ses Dosyasını veya Klasörü Analiz Et")
    st.markdown(
        "Veri setinizdeki her ses kaydını **Doğal Ses** veya **Yapay Ses** olarak sınıflandırır."
    )

    batch_files = st.file_uploader(
        "Toplu analiz için ses dosyalarını seçin",
        type=["wav", "mp3", "flac", "ogg"],
        accept_multiple_files=True,
        key="batch_uploader",
    )

    default_sample_dir = str(ROOT_DIR / "data" / "demo_samples")
    folder_input = st.text_input(
        "Veya bilgisayardaki ses klasörü yolunu girin:",
        value=default_sample_dir if Path(default_sample_dir).exists() else "",
        placeholder=r"Örn: C:\Users\...\veriseti",
    )

    col_b1, col_b2 = st.columns(2)
    run_uploaded_batch = col_b1.button("📤 Yüklenen Dosyaları Analiz Et", use_container_width=True)
    run_folder_batch = col_b2.button("📁 Klasörü Analiz Et", use_container_width=True)

    batch_results = []
    if run_uploaded_batch and batch_files:
        temp_paths = []
        name_map = {}
        for uf in batch_files:
            sfx = Path(uf.name).suffix
            with tempfile.NamedTemporaryFile(delete=False, suffix=sfx) as tmp:
                tmp.write(uf.read())
                temp_paths.append(tmp.name)
                name_map[tmp.name] = uf.name

        with st.spinner(f"🔍 {len(temp_paths)} ses dosyası analiz ediliyor..."):
            raw_res = predictor.predict_batch(temp_paths)
            for item in raw_res:
                item["Dosya"] = name_map.get(item.get("file_path", ""), item.get("file_name"))
                batch_results.append(item)
        for p in temp_paths:
            try:
                os.unlink(p)
            except Exception:
                pass

    elif run_folder_batch and folder_input.strip():
        target_dir = Path(folder_input.strip())
        if not target_dir.exists():
            st.error(f"Klasör bulunamadı: {target_dir}")
        else:
            audio_paths = [
                str(p)
                for p in sorted(target_dir.rglob("*"))
                if p.is_file() and p.suffix.lower() in SUPPORTED_AUDIO_EXTS
            ]
            if not audio_paths:
                st.warning("Bu klasörde desteklenen ses dosyası (.wav, .flac, .mp3, .ogg) bulunamadı.")
            else:
                with st.spinner(f"🔍 {len(audio_paths)} ses dosyası analiz ediliyor..."):
                    raw_res = predictor.predict_batch(audio_paths[:200])
                    for item in raw_res:
                        item["Dosya"] = str(Path(item["file_path"]).relative_to(target_dir))
                        batch_results.append(item)

    if batch_results:
        df_batch = pd.DataFrame([
            {
                "Dosya": r["Dosya"],
                "Sınıf": r["verdict"],
                "Doğal Ses (%)": r.get("natural_pct"),
                "Yapay Ses (%)": r.get("ai_pct"),
                "Güven": r.get("confidence"),
            }
            for r in batch_results
        ])
        n_nat = int((df_batch["Sınıf"] == "Doğal Ses").sum())
        n_ai = int((df_batch["Sınıf"] == "Yapay Ses").sum())

        m1, m2, m3 = st.columns(3)
        m1.metric("Toplam Analiz", len(df_batch))
        m2.metric("🌿 Doğal Ses", n_nat)
        m3.metric("🤖 Yapay Ses", n_ai)

        st.dataframe(df_batch, use_container_width=True)
        csv_bytes = df_batch.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "⬇️ Sonuçları CSV Olarak İndir",
            data=csv_bytes,
            file_name="ses_analiz_sonuclari.csv",
            mime="text/csv",
        )


# ═════════════════════════════════════════════════════════════════════════════
# SEKME 3: MODEL PERFORMANSI & ÖZEL VERİ SETİ İLE EĞİTİM
# ═════════════════════════════════════════════════════════════════════════════
with tab_train:
    st.markdown("### 🧠 Model Değerlendirme ve Yeni Veri Setiyle Eğitim")

    meta = load_model_metadata()
    if meta:
        st.success(
            f"Aktif Veri Seti: **{meta.get('dataset_label', 'Bilinmiyor')}** | "
            f"En İyi Model: **{meta.get('best_model', 'Random Forest')}** | "
            f"Toplam Örnek: **{meta.get('n_samples', 0)}** "
            f"(Doğal: {meta.get('n_natural', 0)}, Yapay: {meta.get('n_ai', 0)})"
        )

        comp = meta.get("comparison", {})
        if comp:
            comp_rows = []
            for m_name, m_vals in comp.items():
                comp_rows.append({
                    "Model": m_name,
                    "Accuracy": round(m_vals.get("accuracy", 0), 4),
                    "Precision": round(m_vals.get("precision", 0), 4),
                    "Recall": round(m_vals.get("recall", 0), 4),
                    "F1-Score": round(m_vals.get("f1_score", 0), 4),
                    "ROC-AUC": round(m_vals.get("roc_auc", 0), 4),
                    "EER": round(m_vals.get("eer", 0), 4),
                })
            st.dataframe(pd.DataFrame(comp_rows), use_container_width=True)

        assets_dir = ROOT_DIR / "assets"
        comp_img = assets_dir / "model_comparison.png"
        cm_img = assets_dir / "confusion_matrix_random_forest.png"
        roc_img = assets_dir / "roc_random_forest.png"

        img_cols = st.columns(2)
        if cm_img.exists():
            img_cols[0].image(str(cm_img), caption="Confusion Matrix (Doğal Ses vs Yapay Ses)")
        if roc_img.exists():
            img_cols[1].image(str(roc_img), caption="ROC Eğrisi")
        if comp_img.exists():
            st.image(str(comp_img), caption="Modeller Arası Performans Karşılaştırması")
    else:
        st.info("Henüz kaydedilmiş model karşılaştırma raporu bulunamadı.")

    st.divider()
    st.markdown("#### 🎯 Kendi Veri Setinle Modeli Eğit")
    st.markdown(
        "İçinde **`dogal/`** (veya `bonafide/`) ve **`yapay/`** (veya `spoof/`) alt klasörleri bulunan "
        "bir veri seti klasörü verirsen model bu veri setini öğrenir ve tüm tahminleri buna göre yapar."
    )

    st.caption(
        "ℹ️ Bu buton yalnızca MFCC tabanlı modelleri (RF / GB / MLP) yeniden eğitir; "
        "önerilen **WavLM** modeli etkilenmez. Her sınıfta en az "
        f"{MIN_FILES_PER_CLASS} ses dosyası gerekir."
    )
    train_folder = st.text_input(
        "Eğitim veri seti klasör yolu:",
        value="",
        placeholder=r"Örn: C:\Users\...\veriseti  (içinde dogal\ ve yapay\ klasörleri)",
        key="train_folder_input",
    )
    train_label = st.text_input("Veri seti adı:", value="Özel Ses Veri Seti")

    if st.button("🚀 Bu Veri Seti İle Modeli Eğit", use_container_width=True):
        found = (
            discover_folder_dataset(train_folder.strip())
            if train_folder.strip() and Path(train_folder.strip()).exists()
            else []
        )
        n_nat = sum(1 for _, lab in found if lab == 0)
        n_ai = sum(1 for _, lab in found if lab == 1)
        if not train_folder.strip() or not Path(train_folder.strip()).exists():
            st.error("Geçerli bir klasör yolu girin.")
        elif min(n_nat, n_ai) < MIN_FILES_PER_CLASS:
            st.error(
                f"Veri seti çok küçük (Doğal: {n_nat}, Yapay: {n_ai}). Her sınıfta en az "
                f"{MIN_FILES_PER_CLASS} dosya olmalı; aksi halde model ezber yapar ve "
                "mevcut iyi modelin üzerine yazılır."
            )
        else:
            with st.spinner("⚙️ Özellikler çıkarılıyor ve modeller eğitiliyor..."):
                try:
                    out_csv = str(PROCESSED_DIR / "features_custom.csv")
                    out_mel = str(PROCESSED_DIR / "mel_custom.npz")
                    extract_from_folders(
                        dataset_dir=train_folder.strip(),
                        output_csv=out_csv,
                        save_mel_npz=out_mel,
                    )
                    _, _, new_meta = run_training_pipeline(
                        out_csv,
                        mel_npz_path=out_mel,
                        dataset_label=train_label.strip() or "Özel Veri Seti",
                    )
                    st.cache_resource.clear()
                    st.success(
                        f"✅ Eğitim tamamlandı! En iyi model: **{new_meta['best_model']}**. "
                        "Sayfayı yenileyerek yeni modelle analiz yapabilirsiniz."
                    )
                except Exception as e:
                    st.error(f"❌ Eğitim hatası: {e}")


# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛠️ Hakkında")
    st.markdown("""
**Voice Detector v2.0**

Bu uygulama, ses dosyalarını analiz ederek:
- **Doğal Ses** (Bonafide / Gerçek)
- **Yapay Ses** (Spoof / Klonlanmış)

olarak sınıflandırır.

**Kullanılan Teknolojiler:**
- 🎵 Librosa – Ses işleme (MFCC + Mel Spectrogram)
- 🤖 Scikit-learn – Random Forest, Gradient Boosting, MLP
- 📊 Streamlit – Web Arayüzü

**Veri Seti:** ASVspoof 2019 / Özel Veri Seti
    """)

    st.markdown("---")
    st.markdown("### 📂 Model Durumu")
    if demo_mode:
        st.warning("⚠️ Demo Modu\nModel eğitilmedi.")
    else:
        st.success(f"✅ Aktif Model: `{selected_prefix}`")
