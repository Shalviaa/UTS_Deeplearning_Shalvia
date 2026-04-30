# Titanic: Machine Learning from Disaster

**Binary Classification Task** - Prediksi keselamatan penumpang Titanic menggunakan metode ML konvensional dan Deep Learning.

---

## Analisis Komprehensif - Deep Learning vs Conventional Methods

### 📊 Perbandingan Model Lengkap

#### **1. Tabel Performa Model**

| Model | Val Accuracy | CV Accuracy | Val AUC | Training Time | Iterations/Epochs |
|-------|-------------|-------------|---------|---------------|-------------------|
| **SVM (RBF)** | **0.8380** | 0.8202 | **0.8592** | **0.61s** | - |
| Logistic Regression | 0.8101 | 0.8006 | 0.8540 | **0.11s** | 1000 max |
| MLP (Deep Learning) | 0.8101 | - | 0.8364 | ~3.2s | 27 epochs |
| Random Forest | 0.7933 | **0.8287** | 0.8451 | 5.80s | 200 trees |

#### **2. Detail Hyperparameter**

| Model | Key Hyperparameters | Jumlah Parameter |
|-------|---------------------|------------------|
| SVM | `C=1.0`, `gamma='scale'`, `kernel='rbf'` | ~712 support vectors |
| Logistic Regression | `C=1.0`, `solver='liblinear'` | 14 weights + 1 bias |
| Random Forest | `n_estimators=200`, `max_depth=10` | 200 trees × ~100 nodes |
| MLP | `(128,64,32,16)`, `alpha=0.001`, `batch_size=32` | **14,721** (trainable) |

#### **3. Confusion Matrix Summary (Validation Set - 179 samples)**

| Model | True Negative | False Positive | False Negative | True Positive | Precision (1) | Recall (1) |
|-------|---------------|----------------|----------------|---------------|---------------|------------|
| SVM | 98 | 12 | 17 | 52 | 0.81 | 0.75 |
| Logistic Regression | 97 | 13 | 21 | 48 | 0.79 | 0.70 |
| MLP | 91 | 19 | 15 | 54 | 0.74 | 0.78 |
| Random Forest | 95 | 15 | 22 | 47 | 0.76 | 0.68 |

*Note: TN=benar tidak selamat, FP=salah prediksi selamat, FN=salah prediksi tidak selamat, TP=benar selamat*

**4. Kenapa ML Konvensional Lebih Unggul?**

- **Dataset kecil** (891 sampel): Tree-based model dan SVM lebih efisien dengan data terbatas
- **Feature engineering kuat**: Title, FamilySize, AgeBin sudah informatif
- **Tidak overfit**: Regularisasi L2 di Logistic Regression dan margin maximization di SVM mencegah overfitting
- **Interpretable**: Feature importance dari Random Forest memberikan insight domain

**5. Kenapa Deep Learning Kalah?**

- **Overfitting**: MLP dengan ribuan parameter terhadap 891 sampel menyebabkan overfitting
- **Insufficient data**: Deep learning membutuhkan ribuan hingga jutaan sampel untuk belajar representasi yang optimal
- **Tidak ada struktur spasial**: Data tabular tidak memiliki pattern spasial seperti gambar atau temporal seperti teks
- **Training time lebih lama**: Konvergensi lebih lambat dibanding model konvensional

**6. Rekomendasi:**

> Model berbasis machine learning konvensional seperti SVM dan Random Forest menunjukkan performa yang lebih baik dibandingkan deep learning (MLP) pada dataset Titanic. Hal ini disebabkan oleh ukuran dataset yang kecil dan sifat data tabular yang lebih cocok ditangani oleh model berbasis pohon keputusan atau margin-based classifier. Deep learning cenderung membutuhkan data dalam jumlah besar dan struktur data yang kompleks (seperti gambar atau teks) untuk dapat belajar representasi yang optimal.

**7. Feature Importance (Top 5):**
1. **Sex** - Gender paling deterministik untuk survival
2. **Fare** - Proxy untuk kelas sosial-ekonomi
3. **Title** - Mengandung informasi gender dan status sosial
4. **Age** - Anak-anak dan lansia memiliki survival rate berbeda
5. **Pclass** - Kelas penumpang berkorelasi dengan survival

### 🎯 Kapan Menggunakan Deep Learning?
- Dataset besar (ribuan+ sampel)
- Raw data seperti gambar, audio, atau teks
- Pola hirarki kompleks yang sulit diekstrak manual
- Multi-modal data integration

---

## Cara Menjalankan

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Buka notebook:
```bash
jupyter notebook "Kasus 1 — Data Tabular Titanic Machine Learning from Disaster/titanic_solution.ipynb"
```

3. Run all cells

## Struktur Project

```
UTS/
├── dataset/
│   ├── train (1).csv
│   ├── test.csv
│   └── gender_submission.csv
├── Kasus 1 — Data Tabular Titanic Machine Learning from Disaster/
│   └── titanic_solution.ipynb
├── requirements.txt
└── README.md
```
