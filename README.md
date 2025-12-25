# 📊 Strava Review Sentiment Classification (UAP Pembelajaran Mesin)

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/) 

## 📝 Deskripsi Proyek
Proyek ini membangun sistem klasifikasi sentimen review aplikasi Strava berbasis data teks. Sistem ini membandingkan performa antara model arsitektur kustom **Bi-LSTM** dengan dua model Transformer **Pre-trained** (DistilBERT & IndoBERT) untuk menentukan model terbaik dalam mengklasifikasikan sentimen pengguna ke dalam tiga kelas: **Negatif, Netral, dan Positif**.

## 📁 Struktur Folder
Berdasarkan struktur repositori `UAP-ML`:
* `src/app.py`: Aplikasi utama dashboard Streamlit.
* `src/assets/`: Aset gambar dan logo aplikasi.
* `src/dataset/`: Dataset review Strava dalam format CSV & JSON.
* `src/models/`: Artifact model (`.keras`, `.pkl`), metadata, dan hasil evaluasi.
* `src/models/plots/`: Grafik visualisasi Loss, Accuracy, dan Confusion Matrix.
* `src/train/`: Script untuk pemrosesan data dan proses pelatihan model.

## ⚙️ Preprocessing & Dataset
* **Dataset**: Dataset review Strava (min. 5000 data setelah teknik augmentasi/oversampling).
* **Labeling**: 
  - **Negative**: Rating 1-2
  - **Neutral**: Rating 3
  - **Positive**: Rating 4-5
* **Cleaning**: Case folding (lowercase), penghapusan URL, simbol non-alfanumerik, dan normalisasi spasi.
* **Splitting**: Pembagian data menggunakan rasio **80% Train** dan **20% Test** secara Stratified.

## 🤖 Perbandingan Model
Proyek ini menggunakan tiga pendekatan model yang berbeda:
1. **Bi-LSTM (Non-Pretrained)**: Arsitektur Bidirectional LSTM kustom.
2. **DistilBERT Multilingual (Pretrained)**: Fine-tuning DistilBERT untuk klasifikasi teks.
3. **IndoBERT Base P2 (Pretrained)**: Model BERT spesifik Bahasa Indonesia untuk akurasi lebih tinggi.



## 📊 Hasil Evaluasi Akhir
Ringkasan performa model berdasarkan pengujian pada data uji (Test Set):

| Model | Accuracy | F1-Score (Macro) | Analisis Singkat |
| :--- | :---: | :---: | :--- |
| **IndoBERT Base P2** | **0.916** | **0.915** | **Terbaik.** Sangat unggul dalam memahami nuansa Bahasa Indonesia. |
| **Bi-LSTM (Custom)** | 0.914 | 0.913 | Sangat kompetitif, cepat, dan efisien dijalankan pada CPU lokal. |
| **DistilBERT Multilingual** | 0.870 | 0.869 | Stabil untuk teks campuran (ID/EN), akurasi di bawah model spesifik Indonesia. |

## 🚀 Cara Menjalankan Secara Lokal

### 1. Instalasi Dependensi
Pastikan Anda memiliki Python 3.9+ dan jalankan:
```bash
pip install -r requirements.txt