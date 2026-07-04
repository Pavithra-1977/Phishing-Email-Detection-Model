"""
model.py - Train, evaluate, and save the phishing email detection model.

Trains a Random Forest classifier on combined TF-IDF + handcrafted features,
then evaluates it with accuracy, classification report, and confusion matrix.
"""

import os
import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for saving figures
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

from dataset import generate_dataset
from features import PhishingFeatureExtractor

# ── Configuration ──────────────────────────────────────────────────────────────

OUTPUT_DIR = "outputs"
MODEL_PATH = os.path.join(OUTPUT_DIR, "phishing_model.pkl")
EXTRACTOR_PATH = os.path.join(OUTPUT_DIR, "feature_extractor.pkl")
CONFUSION_MATRIX_PATH = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
ROC_CURVE_PATH = os.path.join(OUTPUT_DIR, "roc_curve.png")
FEATURE_IMPORTANCE_PATH = os.path.join(OUTPUT_DIR, "feature_importance.png")

RANDOM_STATE = 42
TEST_SIZE = 0.2
N_PHISHING = 600
N_LEGITIMATE = 600


# ── Training ───────────────────────────────────────────────────────────────────

def train_model():
    """Full training pipeline: load data → extract features → train → evaluate → save."""

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── 1. Load dataset ────────────────────────────────────────────────────────
    print("=" * 60)
    print("  PHISHING EMAIL DETECTION MODEL")
    print("=" * 60)
    print("\n[1/5] Generating dataset...")
    df = generate_dataset(n_phishing=N_PHISHING, n_legitimate=N_LEGITIMATE)
    print(f"      Total samples  : {len(df)}")
    print(f"      Phishing (1)   : {(df['label'] == 1).sum()}")
    print(f"      Legitimate (0) : {(df['label'] == 0).sum()}")

    # ── 2. Train/test split ────────────────────────────────────────────────────
    X_text = df["text"]
    y = df["label"]
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X_text, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"\n[2/5] Split: {len(X_train_text)} train / {len(X_test_text)} test")

    # ── 3. Feature extraction ──────────────────────────────────────────────────
    print("\n[3/5] Extracting features...")
    extractor = PhishingFeatureExtractor(max_tfidf_features=3000, ngram_range=(1, 2))
    X_train = extractor.fit_transform(X_train_text)
    X_test = extractor.transform(X_test_text)
    print(f"      Feature matrix shape: {X_train.shape}")

    # ── 4. Train model ─────────────────────────────────────────────────────────
    print("\n[4/5] Training Random Forest classifier...")
    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features="sqrt",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced",
    )
    clf.fit(X_train, y_train)

    # Cross-validation score
    cv_scores = cross_val_score(clf, X_train, y_train, cv=5, scoring="accuracy")
    print(f"      5-Fold CV Accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # ── 5. Evaluation ──────────────────────────────────────────────────────────
    print("\n[5/5] Evaluating on test set...")
    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)

    print("\n" + "=" * 60)
    print(f"  TEST ACCURACY : {acc * 100:.2f}%")
    print(f"  ROC-AUC SCORE : {roc_auc:.4f}")
    print("=" * 60)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Legitimate", "Phishing"]))

    # ── Confusion Matrix ───────────────────────────────────────────────────────
    cm = confusion_matrix(y_test, y_pred)
    _plot_confusion_matrix(cm)

    # ── ROC Curve ─────────────────────────────────────────────────────────────
    _plot_roc_curve(y_test, y_prob, roc_auc)

    # ── Feature Importance ─────────────────────────────────────────────────────
    _plot_feature_importance(clf, extractor)

    # ── Save artifacts ─────────────────────────────────────────────────────────
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(clf, f)
    with open(EXTRACTOR_PATH, "wb") as f:
        pickle.dump(extractor, f)
    print(f"\nModel saved      → {MODEL_PATH}")
    print(f"Extractor saved  → {EXTRACTOR_PATH}")
    print(f"Confusion matrix → {CONFUSION_MATRIX_PATH}")
    print(f"ROC curve        → {ROC_CURVE_PATH}")
    print(f"Feature chart    → {FEATURE_IMPORTANCE_PATH}")

    return clf, extractor, acc, roc_auc


# ── Plot helpers ───────────────────────────────────────────────────────────────

def _plot_confusion_matrix(cm: np.ndarray):
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Legitimate", "Phishing"],
        yticklabels=["Legitimate", "Phishing"],
        ax=ax,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
    )
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title("Confusion Matrix — Phishing Email Detection", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PATH, dpi=150)
    plt.close()
    print(f"\nConfusion Matrix:\n{cm}")


def _plot_roc_curve(y_true, y_prob, auc: float):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="#2563EB", lw=2, label=f"AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], color="gray", lw=1, linestyle="--", label="Random Classifier")
    ax.fill_between(fpr, tpr, alpha=0.1, color="#2563EB")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curve — Phishing Email Detection", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=11)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    plt.tight_layout()
    plt.savefig(ROC_CURVE_PATH, dpi=150)
    plt.close()


def _plot_feature_importance(clf: RandomForestClassifier, extractor: PhishingFeatureExtractor):
    importances = clf.feature_importances_
    feature_names = extractor.feature_names

    # Top 20 features
    indices = np.argsort(importances)[::-1][:20]
    top_names = [feature_names[i] for i in indices]
    top_vals = importances[indices]

    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.barh(range(20), top_vals[::-1], color="#2563EB", alpha=0.85)
    ax.set_yticks(range(20))
    ax.set_yticklabels(top_names[::-1], fontsize=9)
    ax.set_xlabel("Feature Importance (Gini)", fontsize=11)
    ax.set_title("Top 20 Most Important Features", fontsize=13, fontweight="bold")
    ax.bar_label(bars, fmt="%.4f", padding=2, fontsize=7)
    plt.tight_layout()
    plt.savefig(FEATURE_IMPORTANCE_PATH, dpi=150, bbox_inches="tight")
    plt.close()


# ── Inference helper ───────────────────────────────────────────────────────────

def predict_email(text: str, clf=None, extractor=None) -> dict:
    """
    Classify a single email string.

    Args:
        text: Raw email body string.
        clf: Trained classifier (loaded from disk if None).
        extractor: Fitted feature extractor (loaded from disk if None).

    Returns:
        dict with keys: label, confidence, class_name
    """
    if clf is None:
        with open(MODEL_PATH, "rb") as f:
            clf = pickle.load(f)
    if extractor is None:
        with open(EXTRACTOR_PATH, "rb") as f:
            extractor = pickle.load(f)

    import pandas as pd
    X = extractor.transform(pd.Series([text]))
    label = clf.predict(X)[0]
    prob = clf.predict_proba(X)[0]
    confidence = prob[label]
    class_name = "🚨 PHISHING" if label == 1 else "✅ SAFE (Legitimate)"
    return {"label": label, "confidence": float(confidence), "class_name": class_name}


if __name__ == "__main__":
    train_model()
