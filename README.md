# UTS Deep Learning: Conventional ML vs Deep Learning

Repositori ini berisi analisis komprehensif perbandingan metode Machine Learning Konvensional dan Deep Learning pada tiga tipe data berbeda:
- **Kasus 1**: Data Tabular (Titanic)
- **Kasus 2**: Data Image (MNIST)
- **Kasus 3**: Data Text (Disaster Tweets)

---

## 📋 Requirements

- Python 3.8+
- pip atau conda
- RAM minimal 4GB (8GB recommended untuk MNIST)
- Storage minimal 500MB

---

## 🚀 Quick Start

### 1. Clone Repository

```bash
git clone <repository-url>
cd "UTS"
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Download Dataset

**PENTING**: Dataset tidak disertakan di repository. Download dari Kaggle:

| Kasus | Dataset | Download Link |
|-------|---------|---------------|
| Kasus 1 (Titanic) | train.csv, test.csv | https://www.kaggle.com/c/titanic/data |
| Kasus 2 (MNIST) | train.csv, test.csv | https://www.kaggle.com/c/digit-recognizer/data |
| Kasus 3 (Disaster Tweets) | train.csv, test.csv | https://www.kaggle.com/c/nlp-getting-started/data |

### 4. Struktur Folder Dataset

Setelah download, letakkan file di folder `dataset/` masing-masing kasus:

```
UTS/
├── Kasus 1 — Data Tabular Titanic Machine Learning from Disaster/
│   ├── dataset/
│   │   ├── train.csv              # Rename dari train (1).csv
│   │   └── test.csv
│   └── titanic_solution.ipynb
│
├── Kasus 2 — Data Image Digit Recognizer (MNIST)/
│   ├── dataset/
│   │   ├── train.csv
│   │   └── test.csv
│   └── mnist_solution.ipynb
│
├── Kasus 3 — Data Text Natural Language Processing with Disaster Tweets/
│   ├── dataset/
│   │   ├── train.csv
│   │   └── test.csv
│   └── disaster_tweets_solution.ipynb
│
├── requirements.txt
└── README.md
```

**Catatan**: Untuk Kasus 1, rename file `train (1).csv` menjadi `train.csv` agar kompatibel dengan notebook.

---

## 📊 Cara Menjalankan

### Jupyter Notebook (Recommended)

```bash
# Kasus 1: Titanic
jupyter notebook "Kasus 1 — Data Tabular Titanic Machine Learning from Disaster/titanic_solution.ipynb"

# Kasus 2: MNIST
jupyter notebook "Kasus 2 — Data Image Digit Recognizer (MNIST)/mnist_solution.ipynb"

# Kasus 3: Disaster Tweets
jupyter notebook "Kasus 3 — Data Text Natural Language Processing with Disaster Tweets/disaster_tweets_solution.ipynb"
```

Lalu di Jupyter: **Cell → Run All**

### Python Script (Alternative)

Jika ada file `.py`:

```bash
python "Kasus 1 — Data Tabular Titanic Machine Learning from Disaster/build_titanic.py"
```

---

## 🔄 Reproducibility

### Random Seeds
Semua notebook sudah di-set dengan random seed untuk reproducibility:

```python
np.random.seed(42)
random_state=42  # untuk sklearn models
```

**Catatan**: Hasil mungkin sedikit berbeda antar platform/OS karena:
- Floating point precision
- Library version differences
- Hardware differences

### Library Versions
Gunakan exact versions di `requirements.txt` untuk hasil identik:

```bash
pip install -r requirements.txt
```

---

## 📁 Struktur Project

```
UTS/
├── README.md                                    # File ini
├── README_ANALISIS_LENGKAP.md                   # Dokumen analisis lengkap
├── requirements.txt                             # Dependencies
│
├── Kasus 1 — Data Tabular Titanic/
│   ├── README.md                               # README khusus kasus 1
│   ├── titanic_solution.ipynb                 # Notebook utama
│   ├── build_titanic.py                        # Script Python (optional)
│   └── dataset/
│       ├── train.csv
│       └── test.csv
│
├── Kasus 2 — Data Image MNIST/
│   ├── README.md                               # README khusus kasus 2
│   ├── mnist_solution.ipynb                     # Notebook utama
│   └── dataset/
│       ├── train.csv
│       └── test.csv
│
└── Kasus 3 — Data Text Disaster Tweets/
    ├── README.md                               # README khusus kasus 3
    ├── disaster_tweets_solution.ipynb           # Notebook utama
    └── dataset/
        ├── train.csv
        └── test.csv
```

---

## ⏱️ Estimasi Waktu Running

| Kasus | Dataset Size | Training Time | Total Runtime |
|-------|-------------|---------------|---------------|
| Kasus 1 (Titanic) | 891 samples | ~7 detik | ~30 detik |
| Kasus 2 (MNIST) | 42,000 samples | ~2 jam (MLP) | ~2.5 jam |
| Kasus 3 (Disaster Tweets) | 7,613 samples | ~2 menit | ~5 menit |

**Note**: Kasus 2 memerlukan waktu paling lama karena MLP training (~112 menit).

---

## 🐛 Troubleshooting

### Error: FileNotFoundError
```
FileNotFoundError: [Errno 2] No such file or directory: 'dataset/train.csv'
```
**Solusi**: Pastikan dataset sudah di-download dan diletakkan di folder `dataset/` yang benar. Periksa penamaan file (terutama untuk Kasus 1: rename `train (1).csv` → `train.csv`).

### Error: ModuleNotFoundError
```
ModuleNotFoundError: No module named 'sklearn'
```
**Solusi**: Install dependencies:
```bash
pip install -r requirements.txt
```

### Error: NLTK data not found (Kasus 3)
```
Resource stopwords not found
```
**Solusi**: Download NLTK data:
```python
import nltk
nltk.download('stopwords')
nltk.download('punkt')
```

### Error: PyTorch DLL load failed (Kasus 3)
```
OSError: [WinError 126] The specified module could not be found
```
**Solusi**: Notebook akan otomatis fallback ke scikit-learn MLP. Untuk BiLSTM, install PyTorch sesuai platform:
```bash
# Windows dengan CPU
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

---

## 📊 Hasil Ekspektasi

| Kasus | Best Model | Metric | Value |
|-------|-----------|--------|-------|
| Kasus 1 (Titanic) | SVM | Accuracy | 0.8380 |
| Kasus 2 (MNIST) | MLP | Accuracy | 0.9817 |
| Kasus 3 (Disaster Tweets) | MLP | F1-Score | 0.7934 |

Lihat `README_ANALISIS_LENGKAP.md` untuk analisis detail.

---

## 📝 Notebook Checklist

Sebelum running, pastikan:

- [ ] Dataset sudah di-download dan diletakkan di folder `dataset/`
- [ ] Dependencies sudah di-install (`pip install -r requirements.txt`)
- [ ] Folder structure sesuai dengan yang dijelaskan di atas
- [ ] Cukup RAM dan storage tersedia

---

## 📚 Referensi

- [Titanic Dataset](https://www.kaggle.com/c/titanic)
- [MNIST Dataset](https://www.kaggle.com/c/digit-recognizer)
- [Disaster Tweets Dataset](https://www.kaggle.com/c/nlp-getting-started)
- [Scikit-learn Documentation](https://scikit-learn.org/)

---

**Dibuat untuk UTS Deep Learning - April 2026**
