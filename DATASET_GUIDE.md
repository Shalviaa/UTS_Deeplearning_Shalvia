# Panduan Download Dataset

Dataset untuk project ini **TIDAK** disertakan di repository karena size dan lisensi. Ikuti panduan berikut untuk download.

---

## 📥 Download dari Kaggle

### Opsi 1: Manual Download (Recommended)

1. **Buat akun Kaggle** (gratis): https://www.kaggle.com/
2. **Accept competition rules** untuk setiap dataset
3. **Download dataset** dan extract ke folder yang sesuai

---

## 📂 Kasus 1: Titanic

**URL**: https://www.kaggle.com/c/titanic/data

**File yang diperlukan**:
- `train.csv`
- `test.csv`

**Cara download**:
1. Login ke Kaggle
2. Klik "Download All"
3. Extract zip file
4. Copy `train.csv` dan `test.csv` ke:
   ```
   Kasus 1 — Data Tabular Titanic Machine Learning from Disaster/dataset/
   ```

**Catatan**: Jika file train bernama `train (1).csv`, **rename** menjadi `train.csv`

**Expected size**: ~60 KB

---

## 📂 Kasus 2: MNIST

**URL**: https://www.kaggle.com/c/digit-recognizer/data

**File yang diperlukan**:
- `train.csv`
- `test.csv`

**Cara download**:
1. Login ke Kaggle
2. Klik "Download All"
3. Extract zip file
4. Copy file ke:
   ```
   Kasus 2 — Data Image Digit Recognizer (MNIST)/dataset/
   ```

**Expected size**: ~90 MB (compressed: ~20 MB)

**Catatan penting**: 
- Dataset besar, download memerlukan waktu
- File `train.csv` berisi 42,000 rows × 785 columns
- Pastikan cukup RAM (minimal 4GB)

---

## 📂 Kasus 3: Disaster Tweets

**URL**: https://www.kaggle.com/c/nlp-getting-started/data

**File yang diperlukan**:
- `train.csv`
- `test.csv`

**Cara download**:
1. Login ke Kaggle
2. Klik "Download All"
3. Extract zip file
4. Copy file ke:
   ```
   Kasus 3 — Data Text Natural Language Processing with Disaster Tweets/dataset/
   ```

**Expected size**: ~1 MB

---

## 🔧 Opsi 2: Download via Kaggle API

Jika sudah install Kaggle API:

```bash
# Install Kaggle API
pip install kaggle

# Setup API credentials (https://github.com/Kaggle/kaggle-api)
# Download kaggle.json dari Kaggle → Account → API → Create New Token
# Letakkan di ~/.kaggle/kaggle.json (Linux/Mac) atau C:\Users\<user>\.kaggle\kaggle.json (Windows)

# Download Titanic
kaggle competitions download -c titanic
unzip titanic.zip -d "Kasus 1 — Data Tabular Titanic Machine Learning from Disaster/dataset/"

# Download MNIST
kaggle competitions download -c digit-recognizer
unzip digit-recognizer.zip -d "Kasus 2 — Data Image Digit Recognizer (MNIST)/dataset/"

# Download Disaster Tweets
kaggle competitions download -c nlp-getting-started
unzip nlp-getting-started.zip -d "Kasus 3 — Data Text Natural Language Processing with Disaster Tweets/dataset/"
```

---

## ✅ Verifikasi Dataset

Setelah download, pastikan struktur folder benar:

```bash
# Check Kasus 1
ls "Kasus 1 — Data Tabular Titanic Machine Learning from Disaster/dataset/"
# Expected: train.csv, test.csv

# Check Kasus 2
ls "Kasus 2 — Data Image Digit Recognizer (MNIST)/dataset/"
# Expected: train.csv, test.csv

# Check Kasus 3
ls "Kasus 3 — Data Text Natural Language Processing with Disaster Tweets/dataset/"
# Expected: train.csv, test.csv
```

---

## 🚨 Troubleshooting

### "403 Forbidden" saat download
- Pastikan sudah login Kaggle
- Accept competition rules (buka competition page → Rules → I Understand and Accept)

### File tidak ditemukan setelah extract
- Pastikan extract ke folder yang benar
- Periksa apakah ada subfolder di dalam zip

### Dataset size berbeda
- MNIST: train.csv seharusnya ~73 MB, test.csv ~48 MB
- Jika size sangat berbeda, mungkin download tidak lengkap

---

## 📊 Dataset Statistics

| Kasus | Train Size | Test Size | Features | Classes |
|-------|-----------|-----------|----------|---------|
| Titanic | 891 | 418 | 12 | 2 (Survived/Not) |
| MNIST | 42,000 | 28,000 | 784 (pixels) | 10 (digits 0-9) |
| Disaster Tweets | 7,613 | 3,263 | 4 (text, keyword, etc) | 2 (Disaster/Not) |

---

**Catatan**: Semua dataset dari Kaggle Competition adalah public dan free untuk educational use.
