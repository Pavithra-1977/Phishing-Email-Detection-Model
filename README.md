# Phishing Email Detection Model

A machine learning model built with **Scikit-learn** that classifies emails as **Phishing** or **Safe (Legitimate)** using a combination of TF-IDF text features and handcrafted email-specific features.

---

## Features

| Feature Type | Details |
|---|---|
| **TF-IDF (1–2 grams)** | 3,000 top n-gram features from email text |
| **URL count** | Number of hyperlinks in the email |
| **Suspicious TLD** | Flags `.xyz`, `.ml`, `.tk`, `.cc`, etc. |
| **Phishing keywords** | Count of known phishing terms (urgent, verify, suspended…) |
| **Urgency phrases** | "act now", "expires in 24 hours", "immediately" etc. |
| **Dollar mentions** | Currency amounts used as bait |
| **Uppercase ratio** | SHOUTING = urgency signal |
| **Exclamation count** | `!!!` intensity |
| **IP address URLs** | Raw IPs in URLs (common in phishing) |
| **Text / word length** | Email length patterns |

---

## Model

- **Algorithm**: Random Forest Classifier (200 trees, balanced class weights)
- **Validation**: 5-fold cross-validation on training set
- **Outputs**: Accuracy, ROC-AUC, Classification Report, Confusion Matrix, ROC Curve, Feature Importance chart

---

## Project Structure

```
Phishing Email Detection Model/
├── dataset.py        # Synthetic dataset generator (phishing + legitimate emails)
├── features.py       # Feature extraction (TF-IDF + handcrafted)
├── model.py          # Training, evaluation, and saving
├── main.py           # Entry point — train + demo + interactive mode
├── requirements.txt  # Python dependencies
└── outputs/          # Generated after training
    ├── phishing_model.pkl
    ├── feature_extractor.pkl
    ├── confusion_matrix.png
    ├── roc_curve.png
    └── feature_importance.png
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train and evaluate the model
```bash
python main.py
```

### 3. Interactive email classification
```bash
python main.py --interactive
```

---

## Example Output

```
============================================================
  PHISHING EMAIL DETECTION MODEL
============================================================

[1/5] Generating dataset...
      Total samples  : 1200
      Phishing (1)   : 600
      Legitimate (0) : 600

[2/5] Split: 960 train / 240 test

[3/5] Extracting features...
      Feature matrix shape: (960, 3010)

[4/5] Training Random Forest classifier...
      5-Fold CV Accuracy: 0.9958 ± 0.0021

[5/5] Evaluating on test set...

============================================================
  TEST ACCURACY : 99.58%
  ROC-AUC SCORE : 1.0000
============================================================

Classification Report:
              precision    recall  f1-score   support
  Legitimate       1.00      0.99      1.00       120
    Phishing       0.99      1.00      1.00       120
    accuracy                           1.00       240
```

---

## Tech Stack

- Python 3.8+
- scikit-learn
- pandas, numpy
- matplotlib, seaborn
- scipy

---

## Author

**Pavithra-1977** · Built with ❤️ and Scikit-learn
