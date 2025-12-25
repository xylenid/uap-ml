from __future__ import annotations
import base64
import re
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import joblib

import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# =========================================================
# PATH
# =========================================================
ROOT = Path(__file__).resolve().parent

MODELS_DIR = ROOT / "models"
DATA_DIR   = ROOT / "dataset"
ASSETS_DIR = ROOT / "assets"

DATA_PATH    = DATA_DIR / "dataset_strava_review.csv"
METRICS_PATH = MODELS_DIR / "metrics.json"

PLOTS_DIR = MODELS_DIR / "plots"

# =========================================================
# CONFIG
# =========================================================
st.set_page_config(
    page_title="Strava Review Classifier | UAP ML",
    page_icon = "C:\\uap-ml\\src\\assets\\strava_logo_icon_147232.png",
    layout="wide"
)

# =========================================================
# CUSTOM CSS
# =========================================================
st.markdown(
    """
    <style>
    [data-testid="stSidebar"] {
        background: linear-gradient(135deg, #0f172a, #1e293b) !important;
    }
    [data-testid="stSidebar"] * {
        color: white !important;
    }

    .stApp { background-color: #f5f7fb; }
    h1, h2, h3 { color: #111827; font-weight: 800; }
    
    .hero {
        background: linear-gradient(135deg, #0f172a, #1e293b);
        padding: 40px;
        border-radius: 24px;
        margin-bottom: 30px;
    }
    .stApp { background-color: #f5f7fb; }

    h1, h2, h3 { color: #111827; font-weight: 800; }
    p, li { color: #374151; font-size: 16px; }

    .hero {
        background: linear-gradient(135deg, #0f172a, #1e293b);
        padding: 40px;
        border-radius: 24px;
        margin-bottom: 30px;
    }
    .hero h1 { color: white; font-size: 42px; }
    .hero p { color: #cbd5f5; font-size: 18px; }

    .card {
        background: white;
        padding: 24px;
        border-radius: 20px;
        box-shadow: 0 10px 25px rgba(0,0,0,0.06);
        margin-bottom: 24px;
    }

    .metric-card {
        padding: 26px;
        border-radius: 20px;
        color: white;
        text-align: center;
        box-shadow: 0 12px 30px rgba(0,0,0,0.15);
    }

    .metric-total { background: linear-gradient(135deg, #2563eb, #1e40af); }
    .metric-positive { background: linear-gradient(135deg, #16a34a, #15803d); }
    .metric-neutral { background: linear-gradient(135deg, #f59e0b, #d97706); }
    .metric-negative { background: linear-gradient(135deg, #dc2626, #991b1b); }
    .metric-best { background: linear-gradient(135deg, #9333ea, #6b21a8); }

    .section-title {
        font-size: 26px;
        font-weight: 800;
        margin-bottom: 12px;
        color: #0f172a;
    }

    .result-positive {
        background: linear-gradient(135deg, #16a34a, #15803d);
        color: white;
        padding: 28px;
        border-radius: 22px;
        text-align: center;
        margin-bottom: 24px;
    }
    .result-neutral {
        background: linear-gradient(135deg, #f59e0b, #d97706);
        color: white;
        padding: 28px;
        border-radius: 22px;
        text-align: center;
        margin-bottom: 24px;
    }
    .result-negative {
        background: linear-gradient(135deg, #dc2626, #991b1b);
        color: white;
        padding: 28px;
        border-radius: 22px;
        text-align: center;
        margin-bottom: 24px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# =========================================================
# HELPERS
# =========================================================
def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = text.encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^a-z0-9\s]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def softmax_np(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / (e.sum() + 1e-12)

def score_to_label(s: int) -> str:
    if s <= 2: return "negative"
    if s == 3: return "neutral"
    return "positive"

# =========================================================
# LOAD DATA & ARTIFACTS
# =========================================================
df = pd.read_csv(DATA_PATH)
df = df.dropna(subset=["content", "score"]).copy()
df["label"] = df["score"].apply(score_to_label)

le = joblib.load(MODELS_DIR / "label_encoder.pkl")
meta = json.loads((MODELS_DIR / "meta.json").read_text())
MAX_LEN = int(meta.get("max_len_lstm", 120))

metrics = json.loads(METRICS_PATH.read_text())

PLOT_MAP = {
    "bilstm": {
        "loss": "lstm_loss.png",
        "acc":  "lstm_acc.png",
        "cm":   "cm_lstm.png"
    },
    "distilbert": {
        "loss": "distilbert_train_loss.png",
        "acc":  "distilbert_eval_acc.png",
        "cm":   "cm_distilbert.png"
    },
    "indobert": {
        "loss": "indobert_train_loss.png",
        "acc":  "indobert_eval_acc.png",
        "cm":   "cm_indobert.png"
    }
}

BALANCE_INFO_PATH = MODELS_DIR / "balance_info.json"
balance_info = json.loads(BALANCE_INFO_PATH.read_text())

# Model terbaik berdasarkan accuracy
best_key = max(metrics, key=lambda k: metrics[k]["accuracy"])
best_model = metrics[best_key]

# =========================================================
# SIDEBAR
# =========================================================
st.sidebar.title("📌 Navigation")
page = st.sidebar.radio("", ["🏠 Home", "🔮 Prediksi"])

try:
    with open(r"C:\uap-ml\src\assets\Logo_Strava.png", "rb") as f:
        logo_data = base64.b64encode(f.read()).decode()
except:
    logo_data = ""
# =========================================================
# HOME PAGE
# =========================================================
if page == "🏠 Home":
    # HERO
    st.markdown(
        f"""
        <div class="hero">
            <div style="display: flex; align-items: center; gap: 15px;">
                <img src="data:image/png;base64,{logo_data}" width="300">
                <h1 style="margin: 0; color: white; font-size: 32px;">Review Classification</h1>
            </div>
            <p style="margin-top: 10px; color: #cbd5f5;">Dashboard analisis dan evaluasi model klasifikasi sentimen.</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # ROADMAP
    st.markdown(
        """
        <div class="card">
            <div class="section-title">🧭 Roadmap Penelitian</div>
            <ul>
                <li>Dataset Collection</li>
                <li>Text Cleaning & Preprocessing</li>
                <li>Modeling</li>
                <li>Evaluation</li>
                <li>Deployment</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True
    )

    # ================= DATASET OVERVIEW =================
    st.markdown('<div class="section-title">📁 Dataset Overview</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown(f'<div class="metric-card metric-total"><span>Total Data</span><h2>{len(df)}</h2></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="metric-card metric-positive"><span>Positive</span><h2>{(df.label=="positive").sum()}</h2></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="metric-card metric-neutral"><span>Neutral</span><h2>{(df.label=="neutral").sum()}</h2></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="metric-card metric-negative"><span>Negative</span><h2>{(df.label=="negative").sum()}</h2></div>', unsafe_allow_html=True)

    st.markdown('<div class="card"><div class="section-title">📊 Distribusi Label</div></div>', unsafe_allow_html=True)
    st.bar_chart(df["label"].value_counts())

    st.markdown('<div class="section-title">⚖️ Dataset Setelah Balancing</div>', unsafe_allow_html=True)
    
    # ================= DATASET BALANCING =================
    b1, b2, b3, b4 = st.columns(4)

    with b1:
        st.markdown(
            f'<div class="metric-card metric-total"><span>Total Data</span>'
            f'<h2>{balance_info["balanced_total"]}</h2></div>',
            unsafe_allow_html=True
        )

    with b2:
        st.markdown(
            f'<div class="metric-card metric-positive"><span>Positive</span>'
            f'<h2>{balance_info["balanced_distribution"].get("positive",0)}</h2></div>',
            unsafe_allow_html=True
        )

    with b3:
        st.markdown(
            f'<div class="metric-card metric-neutral"><span>Neutral</span>'
            f'<h2>{balance_info["balanced_distribution"].get("neutral",0)}</h2></div>',
            unsafe_allow_html=True
        )

    with b4:
        st.markdown(
            f'<div class="metric-card metric-negative"><span>Negative</span>'
            f'<h2>{balance_info["balanced_distribution"].get("negative",0)}</h2></div>',
            unsafe_allow_html=True
        )


    # ================= CONTOH DATASET =================
    st.markdown(
        """
        <div class="card">
            <div class="section-title">📄 Contoh Data (Sample Dataset)</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.dataframe(
        df[["content", "score", "label"]].head(5),
        use_container_width=True
    )

        # ================= MODEL TERBAIK =================
    st.markdown('<div class="section-title">🏆 Model Terbaik</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="metric-card metric-best">
            <span>Best Model</span>
            <h2>{best_model["name"]}</h2>
            <p>Accuracy: {best_model["accuracy"]:.3f}</p>
        </div>
        """,
        unsafe_allow_html=True
    )

        # ================= PERBANDINGAN MODEL =================
    st.markdown('<div class="section-title">📈 Perbandingan Model</div>', unsafe_allow_html=True)

    comp_path = MODELS_DIR / "model_comparison.csv"
    if comp_path.exists():
        comp_df = pd.read_csv(comp_path)
        st.dataframe(comp_df, use_container_width=True)
    else:
        st.warning("File perbandingan model tidak ditemukan")

        # ================= MODEL EVALUATION =================
    st.markdown('<div class="section-title">📊 Evaluasi Model</div>', unsafe_allow_html=True)

    PLOTS_DIR = MODELS_DIR / "plots"

    PLOT_MAP = {
        "bilstm": {
            "loss": "lstm_loss.png",
            "acc": "lstm_acc.png",
            "cm": "cm_lstm.png"
        },
        "distilbert": {
            "loss": "distilbert_train_loss.png",
            "acc": "distilbert_eval_acc.png",
            "cm": "cm_distilbert.png"
        },
        "indobert": {
            "loss": "indobert_train_loss.png",
            "acc": "indobert_eval_acc.png",
            "cm": "cm_indobert.png"
        }
    }

    for key, val in metrics.items():
        with st.expander(f"📌 {val['name']}"):

            # ===== ACCURACY CARD =====
            st.markdown(
                f"""
                <div class="metric-card metric-total">
                    <span>Accuracy</span>
                    <h2>{val["accuracy"]:.3f}</h2>
                </div>
                """,
                unsafe_allow_html=True
            )

            # ===== PATH GAMBAR =====
            loss_path = PLOTS_DIR / PLOT_MAP[key]["loss"]
            acc_path  = PLOTS_DIR / PLOT_MAP[key]["acc"]
            cm_path   = PLOTS_DIR / PLOT_MAP[key]["cm"]

            # ===== 3 GAMBAR DALAM 1 BARIS =====
            c1, c2, c3 = st.columns([1.2, 1.2, 1.6])

            with c1:
                st.markdown("**Loss Curve**")
                if loss_path.exists():
                    st.image(loss_path, use_container_width=True)
                else:
                    st.warning("Loss curve tidak ditemukan")

            with c2:
                st.markdown("**Accuracy Curve**")
                if acc_path.exists():
                    st.image(acc_path, use_container_width=True)
                else:
                    st.warning("Accuracy curve tidak ditemukan")

            with c3:
                st.markdown("**Confusion Matrix**")
                if cm_path.exists():
                    st.image(cm_path, use_container_width=True)
                else:
                    st.warning("Confusion matrix tidak ditemukan")

            # ===== CLASSIFICATION REPORT =====
            st.subheader("📊 Classification Report")
            report_df = pd.DataFrame(val["classification_report"]).T
            st.dataframe(
                report_df.style.format("{:.3f}"),
                use_container_width=True
            )

            # ===== CONTOH PREDIKSI =====
            st.subheader("🧪 Contoh Prediksi (Actual vs Predicted)")

            SAMPLE_MAP = {
                "bilstm": "lstm",
                "distilbert": "distilbert",
                "indobert": "indobert"
            }

            sample_name = SAMPLE_MAP.get(key)
            sample_path = MODELS_DIR / f"sample_pred_{sample_name}.csv"

            if sample_path.exists():
                sample_df = pd.read_csv(sample_path).head(5)

                # 🔧 UBAH BOOLEAN → IKON (WAJIB)
                sample_df["correct"] = sample_df["correct"].map({
                    True: "✔",
                    False: "✘"
                })

                # 🎨 Styling HANYA kolom `correct`
                def highlight_correct(val):
                    if val == "✔":
                        return (
                            "background-color: #22c55e;"
                            "color: white;"
                            "font-weight: bold;"
                            "text-align: center;"
                        )
                    elif val == "✘":
                        return (
                            "background-color: #ef4444;"
                            "color: white;"
                            "font-weight: bold;"
                            "text-align: center;"
                        )
                    return ""

                styled_df = sample_df.style.applymap(
                    highlight_correct,
                    subset=["correct"]
                )

                st.dataframe(
                    styled_df,
                    use_container_width=True
                )

            else:
                st.warning(f"Sample prediction tidak ditemukan: {sample_path.name}")

    # WORDCLOUD
    st.markdown('<div class="card"><div class="section-title">☁️ Wordcloud per Sentimen</div></div>', unsafe_allow_html=True)
    cols = st.columns(3)
    for col, lbl in zip(cols, ["negative", "neutral", "positive"]):
        wc = ASSETS_DIR / "wordcloud" / f"{lbl}.png"
        with col:
            st.subheader(lbl.capitalize())
            if wc.exists():
                st.image(wc)
            else:
                st.info("Belum tersedia")

# =========================================================
# PREDICTION PAGE
# =========================================================
else: # <--- ELSE INI SEKARANG SEJAJAR DENGAN 'if page == "🏠 Home"'
    st.markdown(
        f"""
        <div class="hero">
            <div style="display: flex; align-items: center; gap: 20px;">
                <img src="data:image/png;base64,{logo_data}" width="300">
                <div>
                    <h1 style="margin: 0; color: white;">Sentiment Prediction</h1>
                    <p style="margin: 0; color: #cbd5f5;">Pilih satu atau lebih model untuk melihat hasil.</p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # --- MODIFIKASI: Pilihan Model Menggunakan Checkbox ---
    st.markdown('<div class="section-title">1. Pilih Model</div>', unsafe_allow_html=True)
    col_cb1, col_cb2, col_cb3 = st.columns(3)
    
    with col_cb1:
        use_bilstm = st.checkbox("Bi-LSTM (Non-Pretrained)", value=True)
    with col_cb2:
        use_distilbert = st.checkbox("DistilBERT Multilingual")
    with col_cb3:
        use_indobert = st.checkbox("IndoBERT Base P2")

    # List untuk menampung model yang dipilih
    selected_models = []
    if use_bilstm: selected_models.append("bilstm")
    if use_distilbert: selected_models.append("distilbert")
    if use_indobert: selected_models.append("indobert")

    st.markdown("---")
    review = st.text_area("2. Masukkan Review", height=160, placeholder="Contoh: Aplikasi ini sangat membantu dalam mencatat aktivitas lari saya!")
    do_clean = st.checkbox("Apply text cleaning", value=True)

    if st.button("🚀 Jalankan Prediksi"):
        if not selected_models:
            st.error("Silakan pilih minimal satu model untuk melakukan prediksi.")
        elif not review.strip():
            st.warning("Silakan masukkan teks review terlebih dahulu.")
        else:
            text = clean_text(review) if do_clean else review.strip()
            
            # Container untuk menampilkan hasil secara kolom jika model > 1
            cols_result = st.columns(len(selected_models))
            
            for idx, m_key in enumerate(selected_models):
                with cols_result[idx]:
                    st.subheader(f"🤖 {m_key.upper()}")
                    
                    with st.spinner(f"Memproses {m_key}..."):
                        try:
                            # LOGIKA PREDIKSI
                            if m_key == "bilstm":
                                tok = joblib.load(MODELS_DIR / "lstm_tokenizer.pkl")
                                mdl = tf.keras.models.load_model(MODELS_DIR / "lstm_model.keras")
                                seq = pad_sequences(tok.texts_to_sequences([text]), maxlen=MAX_LEN, padding="post")
                                probs = mdl.predict(seq, verbose=0)[0]
                            
                            else:
                                model_dir = MODELS_DIR / (
                                    "distilbert_model" if m_key == "distilbert" else "indobert_model"
                                )
                                tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
                                mdl = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True)
                                
                                with torch.no_grad():
                                    inputs = tok(text, return_tensors="pt", truncation=True, padding=True)
                                    logits = mdl(**inputs).logits[0].numpy()
                                    probs = softmax_np(logits)

                            # TAMPILKAN HASIL
                            label_idx = int(np.argmax(probs))
                            label = le.inverse_transform([label_idx])[0]

                            st.markdown(
                                f"""
                                <div class="result-{label}" style="padding: 15px; border-radius: 15px;">
                                    <p style="margin:0; font-size: 14px; color: #eee;">Sentimen</p>
                                    <h2 style="margin:0; color: white;">{label.upper()}</h2>
                                </div>
                                """,
                                unsafe_allow_html=True
                            )

                            # Tabel Probabilitas
                            prob_df = pd.DataFrame({
                                "Label": le.classes_,
                                "Prob": probs
                            }).sort_values("Prob", ascending=False)
                            
                            st.dataframe(
                                prob_df.style.format({"Prob": "{:.3f}"}), 
                                use_container_width=True,
                                hide_index=True
                            )
                        
                        except Exception as e:
                            st.error(f"Gagal memuat model {m_key}: {e}")
