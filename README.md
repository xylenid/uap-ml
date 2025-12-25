# 📊 Strava Review Sentiment Classification System

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://strava-sentiment-analysis.streamlit.app/)

Sistem klasifikasi sentimen ulasan pengguna aplikasi **Strava** berbasis **Natural Language Processing (NLP)** dan **Deep Learning**, yang diimplementasikan dalam bentuk **dashboard interaktif menggunakan Streamlit**.

---

## 📑 Table of Contents
1. [Deskripsi Proyek](#-deskripsi-proyek)
2. [Sumber Dataset](#-sumber-dataset)
3. [Preprocessing Data](#-preprocessing-data)
4. [Arsitektur Pemodelan](#-arsitektur-pemodelan)
5. [Hasil Evaluasi & Analisis](#-hasil-evaluasi--analisis)
6. [Langkah Instalasi & Penggunaan](#-langkah-instalasi--penggunaan)
7. [Tampilan Website](#-tampilan-website)
8. [Demo Aplikasi](#-demo-aplikasi)
9. [Catatan](#-catatan)
10. [Author](#-author)

---

## 📝 Deskripsi Proyek

### Latar Belakang
Strava merupakan platform pelacak aktivitas fisik global dengan basis pengguna yang besar di Indonesia. Ulasan pengguna pada Google Play Store menjadi sumber informasi penting untuk mengevaluasi kualitas layanan aplikasi.

Namun, volume ulasan yang sangat besar serta variasi bahasa (formal, slang, dan campuran bahasa) membuat analisis manual menjadi tidak efisien. Oleh karena itu, proyek ini mengembangkan sistem klasifikasi sentimen otomatis berbasis NLP untuk membantu analisis opini pengguna secara cepat dan objektif.

### Status Kategori Sentimen
Sistem mengklasifikasikan ulasan ke dalam tiga kelas:
- **Positive**: kepuasan pengguna terhadap fitur dan layanan.
- **Neutral**: pertanyaan teknis atau saran tanpa emosi dominan.
- **Negative**: keluhan bug, sinkronisasi, atau kebijakan langganan.

### Tujuan Pengembangan
1. Menyediakan dashboard prediksi sentimen berbasis web menggunakan Streamlit.
2. Mengimplementasikan satu model neural network non-pretrained dan dua model pretrained.
3. Membandingkan performa ketiga model berdasarkan metrik evaluasi klasifikasi.

---

## 💾 Sumber Dataset

- **Dataset**: Strava Reviews  
- **Author**: A. Ginanjar  
- **Platform**: Kaggle  
- **Link**: https://www.kaggle.com/datasets/aginanjar/strava-reviews  

Dataset terdiri dari **4317 ulasan pengguna** aplikasi Strava yang diambil dari Google Play Store.

Karena jumlah data belum mencapai batas minimal 5.000 data, dilakukan **strategi balancing dan resampling pada tahap pelatihan** untuk menjaga proporsi kelas sentimen (positive, neutral, dan negative).

Fitur utama:
- `content` : teks ulasan pengguna  
- `score` : rating bintang (1–5) yang kemudian dipetakan menjadi label sentimen  

---

## 🛠 Preprocessing Data

Tahapan preprocessing yang dilakukan:
1. Case folding (mengubah teks menjadi lowercase)
2. Pembersihan teks (menghapus angka, tanda baca, URL, dan karakter non-alfabet)
3. Tokenization dan padding
4. Penggunaan tokenizer khusus Transformer (HuggingFace) untuk model pretrained

---

## 🧠 Arsitektur Pemodelan

### 1. Bi-LSTM (Non-Pretrained)
Model **Bidirectional LSTM** dibangun dan dilatih dari awal tanpa bobot pretrained.
Model ini digunakan sebagai baseline neural network untuk data teks.

### 2. DistilBERT Multilingual (Pretrained)
Model Transformer pretrained dengan pendekatan transfer learning.
Digunakan untuk membandingkan performa model pretrained ringan.

### 3. IndoBERT Base Phase-2 (Pretrained)
Model BERT yang dilatih khusus pada korpus Bahasa Indonesia.
Model ini memberikan performa terbaik pada teks berbahasa Indonesia.

---

## 📊 Hasil Evaluasi & Analisis

Evaluasi dilakukan menggunakan data uji (*test set*) dengan metrik:
- Accuracy
- Precision
- Recall
- F1-Score

Perhitungan metrik dilakukan menggunakan `sklearn.metrics.classification_report`.
Proses evaluasi dijalankan melalui script `src/evaluate_models.py`.

### Ringkasan Hasil Evaluasi

| Model | Accuracy | Precision | Recall | F1-Score |
|------|:-------:|:---------:|:------:|:--------:|
| IndoBERT Base P2 | 91.6% | 0.91 | 0.91 | 0.91 |
| Bi-LSTM | 91.4% | 0.90 | 0.91 | 0.91 |
| DistilBERT | 87.0% | 0.86 | 0.86 | 0.86 |

Visualisasi **confusion matrix** serta **grafik training & validation loss/accuracy**
ditampilkan pada notebook pelatihan dan evaluasi (`.ipynb`) yang tersedia di repository GitHub.

---

## 🚀 Langkah Instalasi & Penggunaan

### Clone Repository
```
git clone https://github.com/xylenid/uap-ml.git
cd uap-ml
```

### Install Dependencies
```
pip install -r requirements.txt
```

### Menjalankan Aplikasi
```
streamlit run src/app.py
```

Akses melalui browser:
```
http://localhost:8501
```

---

## 🖼️ Tampilan Website

### Homepage
![Homepage](src/assets/homepage.png)

### Model & Evaluasi
![Model](src/assets/model.png)

### Prediksi Sentimen
![Prediksi](src/assets/prediksi.png)

---

## 🌐 Demo Aplikasi
https://strava-sentiment-analysis.streamlit.app/

---

## 📌 Catatan
- Proyek ini dikembangkan untuk **Ujian Akhir Praktikum (UAP)**.
- Seluruh source code, notebook pelatihan, dan evaluasi tersedia di repository GitHub.

---

## ✍️ Author

**Febri Bagus Triwibowo**  
Teknik Informatika – Data Science  
Universitas Muhammadiyah Malang
