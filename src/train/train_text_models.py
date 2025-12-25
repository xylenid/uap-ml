# src/train/train_text_models.py
# =========================================================
# UAP - Text Classification: Strava Review Sentiment
# 3 models:
# 1) Non-pretrained: BiLSTM (RNN/LSTM/GRU allowed)
# 2) Pretrained 1: DistilBERT multilingual
# 3) Pretrained 2: IndoBERT base p2
#
# Evaluations:
# - Classification Report
# - Confusion Matrix
# - Loss & Accuracy plots
#
# Output saved to: src/models/
# =========================================================

from __future__ import annotations

import re
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, accuracy_score, f1_score
import joblib

# ---------------------------
# Paths (relative, aman Windows)
# ---------------------------
ROOT = Path(__file__).resolve().parents[2]        
DATA_PATH = ROOT / "src" / "dataset" / "dataset_strava_review.csv"
MODELS_DIR = ROOT / "src" / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

PLOTS_DIR = MODELS_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------
# 1) Load data
# ---------------------------
df = pd.read_csv(DATA_PATH)
# dataset punya kolom penting: content, score
df = df.dropna(subset=["content", "score"]).copy()
df["content"] = df["content"].astype(str)
df["score"] = df["score"].astype(int)

print("Loaded:", df.shape)
print("Columns:", df.columns.tolist())

# ---------------------------
# 2) Clean text
# ---------------------------
def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = text.encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^a-z0-9\s]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["text"] = df["content"].astype(str).apply(clean_text)
df = df[df["text"].str.len() >= 3]
df = df.drop_duplicates(subset="text")

# ---------------------------
# 3) Labeling (3 kelas)
# ---------------------------
def score_to_label(s: int) -> str:
    if s <= 2:
        return "negative"
    if s == 3:
        return "neutral"
    return "positive"

df["label"] = df["score"].apply(score_to_label)

print("\nLabel distribution (cleaned):")
print(df["label"].value_counts())

# ---------------------------
# 4) BALANCED AUGMENTATION (WAJIB 5000 DATA)
# ---------------------------
TARGET_TOTAL = 5000
N_CLASS = 3
TARGET_PER_CLASS = TARGET_TOTAL // N_CLASS  # ~1666

dfs = []

for label in df["label"].unique():
    df_label = df[df["label"] == label]

    if len(df_label) >= TARGET_PER_CLASS:
        df_sampled = df_label.sample(TARGET_PER_CLASS, random_state=42)
    else:
        df_sampled = df_label.sample(
            TARGET_PER_CLASS,
            replace=True,
            random_state=42
        )

    dfs.append(df_sampled)

df_use = pd.concat(dfs).sample(frac=1, random_state=42).reset_index(drop=True)

balance_info = {
    "original_total": int(len(df)),
    "original_distribution": df["label"].value_counts().to_dict(),
    "balanced_total": int(len(df_use)),
    "balanced_distribution": df_use["label"].value_counts().to_dict()
}

with open(MODELS_DIR / "balance_info.json", "w", encoding="utf-8") as f:
    json.dump(balance_info, f, indent=2, ensure_ascii=False)


print("\nBalanced dataset distribution:")
print(df_use["label"].value_counts())
print("Total data:", len(df_use))

# ---------------------------
# 5) Split + Encode label
# ---------------------------
X = df_use["text"].values
y = df_use["label"].values

le = LabelEncoder()
y_enc = le.fit_transform(y)

joblib.dump(le, MODELS_DIR / "label_encoder.pkl")

X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc,
    test_size=0.2,
    random_state=42,
    stratify=y_enc
)

def save_sample_predictions(name: str, X_test, y_test, y_pred, le, out_dir: Path, n: int = 25):
    out_dir.mkdir(parents=True, exist_ok=True)

    n = min(n, len(X_test))
    df_sample = pd.DataFrame({
        "text": X_test[:n],
        "actual": le.inverse_transform(y_test[:n]),
        "predicted": le.inverse_transform(y_pred[:n]),
    })
    df_sample["correct"] = df_sample["actual"] == df_sample["predicted"]

    out_path = out_dir / f"sample_pred_{name}.csv"
    df_sample.to_csv(out_path, index=False, encoding="utf-8")
    print("Saved sample predictions:", out_path)

print("\nClasses:", list(le.classes_))
print("Train:", len(X_train), "Test:", len(X_test))


# =========================================================
# MODEL 1) Non-pretrained: BiLSTM
# =========================================================
print("\n==============================")
print("MODEL 1: BiLSTM (non-pretrained)")
print("==============================")

import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

MAX_WORDS = 20000
MAX_LEN = 120

tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
tokenizer.fit_on_texts(X_train)

X_train_seq = pad_sequences(tokenizer.texts_to_sequences(X_train), maxlen=MAX_LEN, padding="post", truncating="post")
X_test_seq  = pad_sequences(tokenizer.texts_to_sequences(X_test),  maxlen=MAX_LEN, padding="post", truncating="post")

model_lstm = tf.keras.Sequential([
    tf.keras.layers.Embedding(MAX_WORDS, 128, input_length=MAX_LEN),
    tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(64)),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dense(len(le.classes_), activation="softmax"),
])

model_lstm.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

history = model_lstm.fit(
    X_train_seq, y_train,
    validation_split=0.1,
    epochs=6,
    batch_size=64,
    verbose=1
)

# Save LSTM model + tokenizer
model_lstm.save(MODELS_DIR / "lstm_model.keras")
joblib.dump(tokenizer, MODELS_DIR / "lstm_tokenizer.pkl")

# Evaluate LSTM
y_pred_lstm = np.argmax(model_lstm.predict(X_test_seq, verbose=0), axis=1)

save_sample_predictions(
    name="lstm",
    X_test=X_test,
    y_test=y_test,
    y_pred=y_pred_lstm,
    le=le,
    out_dir=MODELS_DIR
)

print("\n--- LSTM Classification Report ---")
print(classification_report(y_test, y_pred_lstm, target_names=le.classes_))

cm_lstm = confusion_matrix(y_test, y_pred_lstm)
disp = ConfusionMatrixDisplay(cm_lstm, display_labels=le.classes_)
disp.plot(values_format="d")
plt.title("Confusion Matrix - LSTM")
plt.savefig(PLOTS_DIR / "cm_lstm.png", dpi=160, bbox_inches="tight")
plt.close()

# Plot loss/acc
plt.figure()
plt.plot(history.history["loss"])
plt.plot(history.history["val_loss"])
plt.title("LSTM Loss")
plt.legend(["train_loss", "val_loss"])
plt.savefig(PLOTS_DIR / "lstm_loss.png", dpi=160, bbox_inches="tight")
plt.close()

plt.figure()
plt.plot(history.history["accuracy"])
plt.plot(history.history["val_accuracy"])
plt.title("LSTM Accuracy")
plt.legend(["train_acc", "val_acc"])
plt.savefig(PLOTS_DIR / "lstm_acc.png", dpi=160, bbox_inches="tight")
plt.close()

# =========================================================
# MODEL 2) Pretrained 1: DistilBERT multilingual
# =========================================================
print("\n==============================")
print("MODEL 2: DistilBERT (pretrained 1)")
print("==============================")

import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)

MODEL_NAME_1 = "distilbert-base-multilingual-cased"
DISTIL_DIR = MODELS_DIR / "distilbert_model"

train_ds = Dataset.from_dict({"text": X_train.tolist(), "label": y_train.tolist()})
test_ds  = Dataset.from_dict({"text": X_test.tolist(),  "label": y_test.tolist()})

tok1 = AutoTokenizer.from_pretrained(MODEL_NAME_1)

def tok_fn_1(batch):
    return tok1(batch["text"], truncation=True, padding="max_length", max_length=128)

train_tok1 = train_ds.map(tok_fn_1, batched=True)
test_tok1  = test_ds.map(tok_fn_1, batched=True)

train_tok1 = train_tok1.remove_columns(["text"]).with_format("torch")
test_tok1  = test_tok1.remove_columns(["text"]).with_format("torch")

m1 = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME_1, num_labels=len(le.classes_))

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {"accuracy": float((preds == labels).mean())}

args1 = TrainingArguments(
    output_dir=str(MODELS_DIR / "distilbert_ckpt"),
    eval_strategy="epoch",        
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=2,
    weight_decay=0.01,
    logging_steps=50,
    load_best_model_at_end=True,
    report_to="none"
)

trainer1 = Trainer(
    model=m1,
    args=args1,
    train_dataset=train_tok1,
    eval_dataset=test_tok1,
    tokenizer=tok1,
    compute_metrics=compute_metrics
)

trainer1.train()

# Save model + tokenizer
trainer1.save_model(str(DISTIL_DIR))
tok1.save_pretrained(str(DISTIL_DIR))

pred1 = trainer1.predict(test_tok1)
y_pred_distil = np.argmax(pred1.predictions, axis=1)

save_sample_predictions(
    name="distilbert",
    X_test=X_test,
    y_test=y_test,
    y_pred=y_pred_distil,
    le=le,
    out_dir=MODELS_DIR
)

print("\n--- DistilBERT Classification Report ---")
print(classification_report(y_test, y_pred_distil, target_names=le.classes_))

cm_distil = confusion_matrix(y_test, y_pred_distil)
ConfusionMatrixDisplay(cm_distil, display_labels=le.classes_).plot(values_format="d")
plt.title("Confusion Matrix - DistilBERT")
plt.savefig(PLOTS_DIR / "cm_distilbert.png", dpi=160, bbox_inches="tight")
plt.close()

# Plot DistilBERT logs (loss & accuracy)
log_hist_1 = trainer1.state.log_history
# ambil train loss per step dan eval_accuracy per epoch
train_loss_steps = [(x["step"], x["loss"]) for x in log_hist_1 if "loss" in x and "eval_loss" not in x]
eval_acc_epochs  = [(x.get("epoch", None), x["eval_accuracy"]) for x in log_hist_1 if "eval_accuracy" in x]

if train_loss_steps:
    plt.figure()
    plt.plot([s for s, _ in train_loss_steps], [v for _, v in train_loss_steps])
    plt.title("DistilBERT Train Loss (by step)")
    plt.xlabel("step")
    plt.ylabel("loss")
    plt.savefig(PLOTS_DIR / "distilbert_train_loss.png", dpi=160, bbox_inches="tight")
    plt.close()

if eval_acc_epochs:
    plt.figure()
    plt.plot([e for e, _ in eval_acc_epochs], [v for _, v in eval_acc_epochs], marker="o")
    plt.title("DistilBERT Eval Accuracy (by epoch)")
    plt.xlabel("epoch")
    plt.ylabel("accuracy")
    plt.savefig(PLOTS_DIR / "distilbert_eval_acc.png", dpi=160, bbox_inches="tight")
    plt.close()

# =========================================================
# MODEL 3) Pretrained 2: IndoBERT p2
# =========================================================
print("\n==============================")
print("MODEL 3: IndoBERT (pretrained 2)")
print("==============================")

MODEL_NAME_2 = "indobenchmark/indobert-base-p2"
INDO_DIR = MODELS_DIR / "indobert_model"

tok2 = AutoTokenizer.from_pretrained(MODEL_NAME_2)

def tok_fn_2(batch):
    return tok2(batch["text"], truncation=True, padding="max_length", max_length=128)

train_tok2 = train_ds.map(tok_fn_2, batched=True)
test_tok2  = test_ds.map(tok_fn_2, batched=True)

train_tok2 = train_tok2.remove_columns(["text"]).with_format("torch")
test_tok2  = test_tok2.remove_columns(["text"]).with_format("torch")

m2 = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME_2, num_labels=len(le.classes_))

args2 = TrainingArguments(
    output_dir=str(MODELS_DIR / "indobert_ckpt"),
    eval_strategy="epoch",          
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=2,
    weight_decay=0.01,
    logging_steps=50,
    load_best_model_at_end=True,
    report_to="none"
)

trainer2 = Trainer(
    model=m2,
    args=args2,
    train_dataset=train_tok2,
    eval_dataset=test_tok2,
    tokenizer=tok2,
    compute_metrics=compute_metrics
)

trainer2.train()

trainer2.save_model(str(INDO_DIR))
tok2.save_pretrained(str(INDO_DIR))

pred2 = trainer2.predict(test_tok2)
y_pred_indo = np.argmax(pred2.predictions, axis=1)

save_sample_predictions(
    name="indobert",
    X_test=X_test,
    y_test=y_test,
    y_pred=y_pred_indo,
    le=le,
    out_dir=MODELS_DIR
)

print("\n--- IndoBERT Classification Report ---")
print(classification_report(y_test, y_pred_indo, target_names=le.classes_))

cm_indo = confusion_matrix(y_test, y_pred_indo)
ConfusionMatrixDisplay(cm_indo, display_labels=le.classes_).plot(values_format="d")
plt.title("Confusion Matrix - IndoBERT")
plt.savefig(PLOTS_DIR / "cm_indobert.png", dpi=160, bbox_inches="tight")
plt.close()

# Plot IndoBERT logs
log_hist_2 = trainer2.state.log_history
train_loss_steps_2 = [(x["step"], x["loss"]) for x in log_hist_2 if "loss" in x and "eval_loss" not in x]
eval_acc_epochs_2  = [(x.get("epoch", None), x["eval_accuracy"]) for x in log_hist_2 if "eval_accuracy" in x]

if train_loss_steps_2:
    plt.figure()
    plt.plot([s for s, _ in train_loss_steps_2], [v for _, v in train_loss_steps_2])
    plt.title("IndoBERT Train Loss (by step)")
    plt.xlabel("step")
    plt.ylabel("loss")
    plt.savefig(PLOTS_DIR / "indobert_train_loss.png", dpi=160, bbox_inches="tight")
    plt.close()

if eval_acc_epochs_2:
    plt.figure()
    plt.plot([e for e, _ in eval_acc_epochs_2], [v for _, v in eval_acc_epochs_2], marker="o")
    plt.title("IndoBERT Eval Accuracy (by epoch)")
    plt.xlabel("epoch")
    plt.ylabel("accuracy")
    plt.savefig(PLOTS_DIR / "indobert_eval_acc.png", dpi=160, bbox_inches="tight")
    plt.close()

# =========================================================
# 6) Summary table for README
# =========================================================
summary = pd.DataFrame([
    {
        "Model": "BiLSTM (Non-Pretrained)",
        "Accuracy": accuracy_score(y_test, y_pred_lstm),
        "F1_macro": f1_score(y_test, y_pred_lstm, average="macro"),
        "Catatan": "Cepat & ringan di CPU, tapi bisa kalah dari Transformer."
    },
    {
        "Model": "DistilBERT Multilingual (Pretrained-1)",
        "Accuracy": accuracy_score(y_test, y_pred_distil),
        "F1_macro": f1_score(y_test, y_pred_distil, average="macro"),
        "Catatan": "Bagus untuk teks campuran ID/EN, lebih cepat dari BERT besar."
    },
    {
        "Model": "IndoBERT Base P2 (Pretrained-2)",
        "Accuracy": accuracy_score(y_test, y_pred_indo),
        "F1_macro": f1_score(y_test, y_pred_indo, average="macro"),
        "Catatan": "Cenderung unggul jika dominan Bahasa Indonesia."
    },
])

summary_path = MODELS_DIR / "model_comparison.csv"
summary.to_csv(summary_path, index=False)
print("\nSaved comparison:", summary_path)

# also save small JSON for app metadata
meta = {
    "classes": list(le.classes_),
    "max_len_lstm": MAX_LEN
}
with open(MODELS_DIR / "meta.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2, ensure_ascii=False)

print("\nDONE. Models & plots saved in:", MODELS_DIR)
print("Plots saved in:", PLOTS_DIR)
