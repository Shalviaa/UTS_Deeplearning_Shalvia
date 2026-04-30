# Kasus 2 — MNIST Digit Recognizer: Conventional ML vs Deep Learning

## 📋 Overview

Solusi untuk klasifikasi multi-class handwritten digits (0-9) menggunakan dataset MNIST dari Kaggle. Implementasi membandingkan pendekatan **Conventional Machine Learning** dengan **Deep Learning**.

---

## 📁 Dataset

| File | Description |
|------|-------------|
| `train.csv` | 42,000 training samples (784 pixel features + 1 label) |
| `test.csv` | 28,000 test samples (784 pixel features) |
| `sample_submission.csv` | Format submission untuk Kaggle |

---

## 🔧 Implemented Approaches

### 1. Conventional ML (Baseline)

| Combination | Feature Extraction | Classifier |
|-------------|-------------------|------------|
| HOG + SVM | Histogram of Oriented Gradients | Support Vector Machine |
| HOG + RF | Histogram of Oriented Gradients | Random Forest |
| PCA + SVM | Principal Component Analysis | Support Vector Machine |

### 2. Deep Learning

| Model | Architecture | Key Features |
|-------|--------------|--------------|
| MLP | 3 Hidden Layers [512, 256, 128] | ReLU activation, Dropout, Early stopping |

**MLP (Multi-Layer Perceptron) Architecture:**
- Input: 784 pixels (28x28 flattened)
- Hidden Layer 1: 512 neurons → ReLU → Dropout
- Hidden Layer 2: 256 neurons → ReLU → Dropout
- Hidden Layer 3: 128 neurons → ReLU → Dropout
- Output: 10 neurons → SoftMax
- Optimizer: Adam (adaptive learning rate)

---

## 📊 Evaluation Metrics

- **Accuracy**: Overall classification accuracy
- **Confusion Matrix**: Detailed per-class performance
- **Classification Report**: Precision, Recall, F1-score per digit
- **Training Time**: Duration for model training
- **Inference Time**: Duration for prediction

---

## 🎯 Key Analysis

### Expected Performance Comparison

| Model | Expected Accuracy | Training Time | Inference Time |
|-------|------------------|---------------|----------------|
| **MLP (Neural Network)** | **~97-98%** | **~60-120s** | **~1-2s** |
| HOG + SVM | ~96-97% | ~50-100s | ~5-10s |
| HOG + RF | ~92-93% | ~30-60s | ~2-5s |
| PCA + SVM | ~95-96% | ~40-80s | ~3-6s |

### Why Neural Network (MLP) Excels on Image Data

1. **Non-linear Pattern Learning**: MLP dapat belajar pola non-linear kompleks dari 784 pixel
2. **Hierarchical Feature Learning**: Layer-by-layer feature abstraction
3. **End-to-End Learning**: Tidak perlu manual feature extraction seperti HOG/PCA
4. **Universal Approximation**: Neural networks dapat approximate complex functions
5. **Better than Manual Features**: Mengungguli HOG/PCA karena belajar dari raw pixels

### Limitations of Conventional ML on Images

- **HOG**: Hand-crafted features tidak adaptif untuk variasi tulisan tangan
- **PCA**: Kehilangan informasi spatial saat mengubah ke lower dimensions
- **Flattening**: SVM/RF tidak memanfaatkan struktur 2D gambar secara native

### Common Misclassification Patterns

**HOG + SVM struggles with:**
- 4 vs 9 (similar top loop)
- 3 vs 8 (similar curves)
- 5 vs 6 (similar orientation)
- Digits with non-standard rotation/position

**MLP struggles with:**
- Very noisy or blurred digits
- Highly non-standard handwriting
- Digits requiring spatial understanding (limitation of fully-connected layers)

### Trade-offs

| Aspect | MLP (Neural Network) | Conventional ML |
|--------|---------------------|-----------------|
| **Accuracy** | ⭐⭐⭐⭐ Higher | ⭐⭐⭐ Lower |
| **Training Speed** | Slower | Faster |
| **Inference Speed** | Comparable | Comparable |
| **Interpretability** | Lower (black box) | Higher (feature importance) |
| **Deployment** | Lightweight (sklearn) | Lightweight (sklearn) |
| **Environment** | CPU-only | CPU-only |

---

## 🚀 How to Run

### 1. Install Dependencies
```bash
pip install pandas numpy matplotlib seaborn scikit-learn scikit-image
```

### 2. Run the Notebook
```bash
jupyter notebook mnist_solution.ipynb
```

---

## 📈 Results Summary

### Model Comparison

Notebook ini menampilkan:
- Training dan inference time untuk semua model
- Accuracy comparison chart
- Confusion matrix untuk setiap model
- Visualisasi contoh misclassification
- Perbandingan pola kesalahan HOG+SVM vs MLP

### Key Insights

1. **MLP (Neural Network) unggul** pada image classification karena dapat belajar non-linear patterns dari raw pixels
2. **Conventional ML** masih dapat digunakan sebagai baseline cepat atau deployment ringan
3. **Feature extraction manual (HOG/PCA)** membantu ML konvensional tapi ada information loss
4. **Berbeda dengan tabular data** (Titanic case) dimana ML konvensional bisa unggul!

---

## 📝 Kaggle Submission

Untuk generate submission file:
```python
# MLP (best model) digunakan untuk final prediction
submission = pd.DataFrame({
    'ImageId': range(1, len(predictions) + 1),
    'Label': predictions
})
submission.to_csv('submission.csv', index=False)
```

---

## 🔍 Conclusion

| Scenario | Recommended Approach |
|----------|---------------------|
| **Maximum Accuracy (CPU only)** | MLP (Neural Network) |
| **Quick Baseline** | HOG + SVM |
| **Resource Constrained** | HOG + Random Forest |
| **Maximum Accuracy (GPU available)** | CNN (TensorFlow/PyTorch) |
| **Interpretability Priority** | HOG + SVM dengan feature analysis |

---

## 📚 References

- [Kaggle Digit Recognizer Competition](https://www.kaggle.com/c/digit-recognizer)
- [MNIST Dataset](http://yann.lecun.com/exdb/mnist/)
- HOG: Dalal & Triggs (2005)
- CNN for MNIST: LeCun et al. (1998)
