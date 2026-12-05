"""
tests/test_pipeline.py
Voice Detector uçtan uca test paketi:
- Ses ön işleme & MFCC/Mel çıkarımı
- Klasör ve ASVspoof protokol tabanlı özellik çıkarımı
- Model eğitimi ve metrik hesaplama
- Tahmin çıktıları (Doğal Ses / Yapay Ses, toplam %100)
- Grafik fonksiyonlarının (Matplotlib) hatasız çalışması
"""

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import cnn_model
import model_trainer
import predictor as predictor_mod
from audio_processor import FEATURE_DIM, SAMPLE_RATE, extract_full_features, load_audio
from feature_extractor import extract_dataset_features, extract_from_folders
from model_trainer import compute_eer, run_training_pipeline
from predictor import LABEL_AI, LABEL_NATURAL, VoicePredictor


class TestVoiceDetectorPipeline(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="vd_test_"))
        self.orig_mt_models = model_trainer.MODELS_DIR
        self.orig_mt_assets = model_trainer.ASSETS_DIR
        self.orig_cnn_models = cnn_model.MODELS_DIR
        self.orig_pred_models = predictor_mod.MODELS_DIR

        test_models = self.tmp_dir / "models"
        test_assets = self.tmp_dir / "assets"
        test_models.mkdir(parents=True, exist_ok=True)
        test_assets.mkdir(parents=True, exist_ok=True)
        model_trainer.MODELS_DIR = test_models
        model_trainer.ASSETS_DIR = test_assets
        cnn_model.MODELS_DIR = test_models
        predictor_mod.MODELS_DIR = test_models

        self.dogal_dir = self.tmp_dir / "dogal"
        self.yapay_dir = self.tmp_dir / "yapay"
        self.dogal_dir.mkdir(parents=True)
        self.yapay_dir.mkdir(parents=True)

        sr = SAMPLE_RATE
        t = np.linspace(0, 2.0, sr * 2, endpoint=False)
        rng = np.random.default_rng(123)

        # 6 Doğal + 6 Yapay örnek WAV/FLAC oluştur
        for i in range(6):
            nat = (
                0.5 * np.sin(2 * np.pi * (130 + i * 10) * t)
                + 0.25 * np.sin(2 * np.pi * (260 + i * 20) * t)
                + 0.05 * rng.standard_normal(len(t))
            )
            sf.write(self.dogal_dir / f"nat_{i}.wav", nat.astype(np.float32), sr)

            ai = (
                0.6 * np.sin(2 * np.pi * (200 + i * 15) * t)
                + 0.2 * np.sin(2 * np.pi * 3500 * t)
            )
            sf.write(self.yapay_dir / f"ai_{i}.wav", ai.astype(np.float32), sr)

    def tearDown(self):
        model_trainer.MODELS_DIR = self.orig_mt_models
        model_trainer.ASSETS_DIR = self.orig_mt_assets
        cnn_model.MODELS_DIR = self.orig_cnn_models
        predictor_mod.MODELS_DIR = self.orig_pred_models
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_audio_feature_shapes(self):
        sample = self.dogal_dir / "nat_0.wav"
        y, sr = load_audio(str(sample))
        self.assertEqual(sr, SAMPLE_RATE)
        self.assertEqual(len(y), int(SAMPLE_RATE * 4.0))

        feats = extract_full_features(str(sample))
        self.assertEqual(feats["mfcc_features"].shape, (FEATURE_DIM,))
        self.assertEqual(feats["mel_fixed"].shape, (128, 128))

    def test_asvspoof_protocol_supports_flac_and_wav(self):
        proto_dir = self.tmp_dir / "asv"
        audio_dir = proto_dir / "flac"
        audio_dir.mkdir(parents=True)

        sr = SAMPLE_RATE
        sig = 0.4 * np.sin(2 * np.pi * 180 * np.linspace(0, 1.0, sr))
        sf.write(audio_dir / "LA_0001.flac", sig.astype(np.float32), sr)
        sf.write(audio_dir / "LA_0002.wav", sig.astype(np.float32), sr)

        proto_file = proto_dir / "proto.txt"
        proto_file.write_text(
            "SPK1 LA_0001 - - bonafide\nSPK2 LA_0002 - A01 spoof\n",
            encoding="utf-8",
        )

        out_csv = self.tmp_dir / "asv_feats.csv"
        df = extract_dataset_features(str(audio_dir), str(proto_file), str(out_csv))
        self.assertEqual(len(df), 2)
        self.assertListEqual(df["label"].tolist(), [0, 1])

    def test_folder_extraction_training_and_prediction(self):
        out_csv = self.tmp_dir / "folder_feats.csv"
        out_mel = self.tmp_dir / "folder_mel.npz"
        df = extract_from_folders(str(self.tmp_dir), str(out_csv), save_mel_npz=str(out_mel))
        self.assertEqual(len(df), 12)

        model, scaler, meta = run_training_pipeline(
            str(out_csv),
            test_size=0.25,
            mel_npz_path=str(out_mel),
            dataset_label="Unit Test Veri Seti",
        )
        self.assertIsNotNone(model)
        self.assertIn("comparison", meta)
        self.assertIn("Random Forest", meta["comparison"])

        predictor = VoicePredictor(model_prefix="best_model")
        res = predictor.predict(str(self.dogal_dir / "nat_0.wav"))
        self.assertAlmostEqual(res["natural_pct"] + res["ai_pct"], 100.0, places=1)
        self.assertIn(res["verdict"], [LABEL_NATURAL, LABEL_AI])

        batch = predictor.predict_batch([
            str(self.dogal_dir / "nat_0.wav"),
            str(self.yapay_dir / "ai_0.wav"),
        ])
        self.assertEqual(len(batch), 2)
        self.assertEqual(batch[0]["status"], "ok")

    def test_compute_eer(self):
        y_true = np.array([0, 0, 1, 1])
        y_prob = np.array([0.1, 0.2, 0.8, 0.9])
        eer = compute_eer(y_true, y_prob)
        self.assertLessEqual(eer, 0.05)

    def test_app_plotting_functions_do_not_crash(self):
        # Matplotlib rgba renk hatasının düzeltildiğini doğrula
        import app as streamlit_app

        y, sr = load_audio(str(self.dogal_dir / "nat_0.wav"))
        fig1 = streamlit_app.plot_waveform(y, sr)
        fig2 = streamlit_app.plot_mel_spectrogram(y, sr)
        fig3 = streamlit_app.plot_mfcc_profile(y, sr)
        plt.close(fig1)
        plt.close(fig2)
        plt.close(fig3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
