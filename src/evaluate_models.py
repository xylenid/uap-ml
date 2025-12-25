# src/evaluate_models.py
from __future__ import annotations

import json
import numpy as np
import pandas as pd
from pathlib import Path

import joblib
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# =========================================================
# PATH
# =========================================================
ROOT = Path(__file__).resolve().parent

DATA_DIR   = ROOT / "dataset"
MODELS_DIR = ROOT / "models"

DATA_PATH = DATA_DIR / "dataset_strava_review.csv"
METRICS_OUT = MODELS_DIR / "metrics.json"

# =========================================================
# HELPERS
# =========================================================
def clean_text(text: str) -> str:
    import re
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
# LOAD DATA
# =========================================================
df = pd.read_csv(DATA_PATH)
df = df.dropna(subset=["content", "score"]).copy()
df["label"] = df["score"].apply(score_to_label)
df["text"] = df["content"].astype(str).apply(clean_text)

# label encoder
le = joblib.load(MODELS_DIR / "label_encoder.pkl")
y = le.transform(df["label"])
X = df["text"]

# SAME SPLIT AS TRAINING (WAJIB SAMA)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# meta
meta = json.loads((MODELS_DIR / "meta.json").read_text())
MAX_LEN = int(meta.get("max_len_lstm", 120))

metrics = {}

# =========================================================
# 1️⃣ BiLSTM
# =========================================================
print("▶ Evaluating BiLSTM...")

tokenizer = joblib.load(MODELS_DIR / "lstm_tokenizer.pkl")
model = tf.keras.models.load_model(MODELS_DIR / "lstm_model.keras")

seq = pad_sequences(
    tokenizer.texts_to_sequences(X_test),
    maxlen=MAX_LEN,
    padding="post",
    truncating="post"
)

y_pred = np.argmax(model.predict(seq, verbose=0), axis=1)

metrics["bilstm"] = {
    "name": "BiLSTM (Non-pretrained)",
    "accuracy": float(accuracy_score(y_test, y_pred)),
    "classification_report": classification_report(
        y_test,
        y_pred,
        target_names=le.classes_,
        output_dict=True
    )
}

# =========================================================
# 2️⃣ DistilBERT Multilingual
# =========================================================
print("▶ Evaluating DistilBERT Multilingual...")

tok = AutoTokenizer.from_pretrained(
    MODELS_DIR / "distilbert_model",
    local_files_only=True
)
mdl = AutoModelForSequenceClassification.from_pretrained(
    MODELS_DIR / "distilbert_model",
    local_files_only=True
)

preds = []
for text in X_test:
    inputs = tok(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )
    with torch.no_grad():
        logits = mdl(**inputs).logits.cpu().numpy()[0]
    preds.append(int(np.argmax(logits)))

metrics["distilbert"] = {
    "name": "DistilBERT Multilingual",
    "accuracy": float(accuracy_score(y_test, preds)),
    "classification_report": classification_report(
        y_test,
        preds,
        target_names=le.classes_,
        output_dict=True
    )
}

# =========================================================
# 3️⃣ IndoBERT Base Phase-2
# =========================================================
print("▶ Evaluating IndoBERT Base P2...")

tok = AutoTokenizer.from_pretrained(
    MODELS_DIR / "indobert_model",
    local_files_only=True
)
mdl = AutoModelForSequenceClassification.from_pretrained(
    MODELS_DIR / "indobert_model",
    local_files_only=True
)

preds = []
for text in X_test:
    inputs = tok(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )
    with torch.no_grad():
        logits = mdl(**inputs).logits.cpu().numpy()[0]
    preds.append(int(np.argmax(logits)))

metrics["indobert"] = {
    "name": "IndoBERT Base Phase-2",
    "accuracy": float(accuracy_score(y_test, preds)),
    "classification_report": classification_report(
        y_test,
        preds,
        target_names=le.classes_,
        output_dict=True
    )
}

# =========================================================
# SAVE METRICS
# =========================================================
with open(METRICS_OUT, "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2)

print("✅ Evaluation selesai")
print(f"📄 Metrics saved to: {METRICS_OUT}")
