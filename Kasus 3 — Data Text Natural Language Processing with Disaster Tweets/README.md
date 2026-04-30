# Kasus 3: Natural Language Processing with Disaster Tweets

## 📋 Overview
Binary classification task untuk memprediksi apakah sebuah tweet membicarakan bencana nyata (1) atau tidak (0).

**Dataset**: [Kaggle NLP Getting Started](https://www.kaggle.com/c/nlp-getting-started)

---

## 📁 Struktur Folder

```
Kasus 3 — Data Text Natural Language Processing with Disaster Tweets/
├── dataset/
│   ├── train.csv          # 7,613 training samples dengan labels
│   └── test.csv           # 3,263 test samples tanpa labels
├── disaster_tweets_solution.ipynb  # Complete solution notebook
└── README.md              # Dokumentasi ini
```

---

## 🎯 Task Requirements

### 1. Baseline Methods (TF-IDF + Traditional ML)
- **TF-IDF Unigram + Bigram** dengan 10,000 fitur
- **3 Kombinasi Model**:
  - Logistic Regression
  - Multinomial Naive Bayes
  - Linear SVM
- **Hyperparameter Tuning** dengan GridSearchCV:
  - Logistic Regression: C=[0.1, 1.0, 10.0]
  - Linear SVM: C=[0.1, 0.5, 1.0, 2.0]
- **Text Preprocessing**:
  - Lowercasing
  - URL/Mention removal
  - Hashtag cleaning
  - Stopword removal
  - Punctuation cleaning

### Bonus: Ensemble/Stacking (+5 poin)
- **Voting Classifier**: Soft voting dari LR, NB, SVM
- **Stacking Classifier**: Meta-learner (LR) dengan base models (LR, NB, SVM)

### 2. Deep Learning Approach
**Pilihan Arsitektur**: **Embedding + BiLSTM (Bidirectional LSTM)**

**Justifikasi**:
- ✅ Menangkap konteks temporal dari sequence kata
- ✅ Bidirectional processing memahami konteks dari kedua arah
- ✅ Lebih mampu menangani sarkasme dan figurative language
- ✅ Efisien secara komputasi untuk dataset menengah

**Arsitektur**:
```
Embedding (128-dim) 
  → SpatialDropout1D(0.3)
  → BiLSTM(128, return_sequences=True)
  → BiLSTM(64, return_sequences=False)
  → Dense(64) + Dropout(0.5)
  → Dense(32) + Dropout(0.3)
  → Dense(1, sigmoid)
```

### 3. Evaluation & Reproducibility
- **Metric**: F1-Score (official competition metric)
- **Validation**: 80/20 train-validation split dengan stratification
- **Random Seed**: 42 (konsisten untuk semua eksperimen)
- **Cross-Validation**: 3-fold CV untuk hyperparameter tuning

### 4. Error Analysis
- Analisis misclassified examples per model
- Perbandingan TF-IDF vs Deep Learning
- Identifikasi kasus sarkasme/ambiguous context

---

## 📊 Dataset Characteristics

| Property | Value |
|----------|-------|
| Training samples | 7,613 |
| Test samples | 3,263 |
| Features | id, keyword, location, text, target |
| Class distribution | ~57% Non-Disaster, ~43% Disaster |
| Text length (avg) | ~100 characters |
| Word count (avg) | ~15 words |

---

## 🚀 Cara Menjalankan

### 1. Install Dependencies
```bash
pip install torch scikit-learn pandas numpy matplotlib seaborn wordcloud nltk tqdm
```

### 2. Download NLTK Data
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
```

### 3. Run Notebook
```bash
jupyter notebook disaster_tweets_solution.ipynb
```

---

## 📈 Expected Results

### Model Comparison (Typical F1-Scores)

| Model | Validation F1 | Validation Accuracy |
|-------|---------------|---------------------|
| TF-IDF + Logistic Regression | ~0.78-0.80 | ~0.79-0.81 |
| TF-IDF + Multinomial NB | ~0.76-0.78 | ~0.77-0.79 |
| TF-IDF + Linear SVM | ~0.79-0.81 | ~0.80-0.82 |
| Voting Ensemble (LR+NB+SVM) | ~0.79-0.81 | ~0.80-0.82 |
| Stacking Ensemble | ~0.80-0.82 | ~0.81-0.83 |
| **Embedding + BiLSTM/MLP** | **~0.81-0.84** | **~0.82-0.85** |

### Key Findings dari Error Analysis

1. **TF-IDF Limitations**:
   - Bergantung pada keyword presence
   - Sulit menangkap konteks sarkasme
   - Contoh: *"Haha South Tampa is getting flooded"* (actual: disaster)

2. **BiLSTM Advantages**:
   - Memahami sequence context
   - Menangkap nuansa dari kata sebelum/sesudah
   - Lebih baik untuk figurative language

3. **Challenging Cases**:
   - Sarkasme dan ironi
   - Ambiguous keywords ("ablaze", "crashed")
   - Short tweets dengan konteks minimal

---

## 🔍 Error Analysis Examples

### Case 1: Sarkasme (TF-IDF salah, BiLSTM benar)
```
Text: "Haha South Tampa is getting flooded hah- WAIT A SECOND I LIVE 
        IN SOUTH TAMPA WHAT AM I GONNA DO"
Actual: 1 (Disaster)
TF-IDF: 0 (Salah - melihat "haha" sebagai non-disaster)
BiLSTM: 1 (Benar - memahami konteks fear/panic)
```

### Case 2: Ambiguous Keywords (TF-IDF benar, BiLSTM salah)
```
Text: "That set the internet ablaze yesterday"
Actual: 0 (Non-Disaster - figurative)
TF-IDF: 0 (Benar - pattern kata yang umum)
BiLSTM: 1 (Salah - "ablaze" terlalu kuat)
```

---

## 🛠️ Implementation Details

### Preprocessing Pipeline
```python
def preprocess_text(text):
    # 1. Lowercase
    # 2. Remove URLs, mentions
    # 3. Clean hashtags
    # 4. Remove HTML entities
    # 5. Tokenize
    # 6. Remove stopwords (optional)
    # 7. Stemming (optional)
    return processed_text
```

### BiLSTM Configuration
- **Vocabulary Size**: 10,000
- **Embedding Dimension**: 128
- **Max Sequence Length**: 50
- **LSTM Units**: 128 → 64
- **Dropout**: 0.3-0.5
- **Optimizer**: Adam (lr=0.001)
- **Batch Size**: 32
- **Early Stopping**: patience=5

---

## 📚 Referensi

1. [Kaggle NLP Getting Started Competition](https://www.kaggle.com/c/nlp-getting-started)
2. [Understanding LSTM Networks](https://colah.github.io/posts/2015-08-Understanding-LSTMs/)
3. [Bidirectional RNN](https://www.tensorflow.org/api_docs/python/tf/keras/layers/Bidirectional)

---

## ✅ Checklist

- [x] TF-IDF + Logistic Regression
- [x] TF-IDF + Multinomial Naive Bayes
- [x] TF-IDF + Linear SVM
- [x] Text preprocessing pipeline
- [x] Embedding + BiLSTM implementation
- [x] F1-Score evaluation on validation set
- [x] Error analysis with examples
- [x] Comparison analysis between methods
- [x] Hyperparameter tuning (GridSearchCV)
- [x] Ensemble/Stacking models
- [x] Reproducibility (random seed 42)

---

**Author**: Deep Learning Course Assignment
**Date**: April 2026
