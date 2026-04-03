# 🐾 Animal-Check AI

> **UTS Praktikum Kecerdasan Buatan**  
> Nadya Lahfah — 241712051

Sistem klasifikasi wajah hewan berbasis Deep Learning menggunakan PyTorch CNN yang dioptimasi untuk mengatasi overfitting.

---

## 📌 Deskripsi

Aplikasi ini mengklasifikasikan gambar wajah hewan ke dalam 3 kelas:

| Kelas | Nama Ilmiah | Keterangan |
|-------|-------------|------------|
| 🐱 **Cat** | *Felis catus* | Hewan peliharaan yang mandiri, anggun, dan lincah |
| 🐶 **Dog** | *Canis lupus familiaris* | Sahabat setia manusia yang penuh kasih dan protektif |
| 🦁 **Wild** | Satwa Liar | Hidup bebas di habitat aslinya, bukan hewan peliharaan |

**Dataset:** [Animal Faces (AFHQ) — Kaggle](https://www.kaggle.com/datasets/andrewmvd/animal-faces)

---

## 🚀 Cara Menjalankan Website

### 1. Install dependensi
```bash
pip install -r requirements.txt
```

### 2. Latih model (di Google Colab)
Jalankan notebook `241712051_Nadya_Lahfah_Responsi_AI.ipynb` di Google Colab, lalu download file `animal_classifier_best.pth` ke folder ini.

### 3. Jalankan website
```bash
streamlit run app.py
```

Buka browser di `http://localhost:8501`

---

## 🧠 Teknik Optimasi Anti-Overfitting

| Teknik | Keterangan |
|--------|-----------|
| **Data Augmentation** | RandomFlip, Rotation ±15°, ColorJitter, Normalize |
| **Batch Normalization** | Normalisasi output setiap Conv layer |
| **Dropout** | 25% di Conv layers, 50% di Fully Connected layer |
| **Early Stopping** | Hentikan training otomatis (patience=7) |
| **LR Scheduler** | ReduceLROnPlateau — kurangi LR saat stagnan |
| **Stratified Split** | 70:15:15 dengan distribusi kelas merata |

---

## 📁 Struktur File

```
Responsi_AI/
├── 241712051_Nadya_Lahfah_Responsi_AI.ipynb  # Notebook training (dioptimasi)
├── animal_classifier.ipynb                    # Notebook versi awal
├── app.py                                     # Website Streamlit
├── requirements.txt                           # Dependensi Python
└── README.md
```

> **Catatan:** File model `animal_classifier_best.pth` tidak ter-include karena ukurannya >50MB.  
> Download dan letakkan di folder yang sama setelah training.

---

## 🛠️ Tech Stack

- **Framework ML:** PyTorch
- **Web App:** Streamlit
- **Dataset:** AFHQ (Animal Faces-HQ) dari Kaggle
- **Bahasa:** Python 3.10+
