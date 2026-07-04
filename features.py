"""
features.py - Feature extraction for phishing email detection.

Extracts both handcrafted features and TF-IDF text features, then
combines them into a unified feature matrix for model training.
"""

import re
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

# ── Suspicious keyword lists ───────────────────────────────────────────────────

PHISHING_KEYWORDS = [
    "urgent", "verify", "suspended", "click here", "confirm", "update",
    "account", "password", "login", "secure", "bank", "paypal", "billing",
    "credit card", "free", "winner", "prize", "congratulations", "claim",
    "refund", "reward", "gift", "lottery", "selected", "expire", "immediately",
    "act now", "limited time", "alert", "warning", "unusual activity",
    "access", "identity", "ssn", "social security", "personal information",
]

URGENCY_PHRASES = [
    "act now", "immediately", "urgent", "expire", "24 hours", "do not ignore",
    "respond immediately", "limited time", "act fast", "asap", "right away",
]

# ── Handcrafted feature extraction ────────────────────────────────────────────

def count_urls(text: str) -> int:
    """Count the number of URLs in the email text."""
    url_pattern = re.compile(
        r"http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+"
    )
    return len(url_pattern.findall(text))


def has_suspicious_tld(text: str) -> int:
    """Return 1 if any URL uses a suspicious TLD (.xyz, .ml, .tk, .cc, .net variants)."""
    suspicious_tlds = r"\.(xyz|ml|tk|cc|top|gq|ga|cf|pw|click|download|stream)\b"
    return int(bool(re.search(suspicious_tlds, text, re.IGNORECASE)))


def count_phishing_keywords(text: str) -> int:
    """Count occurrences of known phishing keywords."""
    text_lower = text.lower()
    return sum(1 for kw in PHISHING_KEYWORDS if kw in text_lower)


def count_urgency_phrases(text: str) -> int:
    """Count urgency-inducing phrases."""
    text_lower = text.lower()
    return sum(1 for ph in URGENCY_PHRASES if ph in text_lower)


def has_ip_address_url(text: str) -> int:
    """Return 1 if any URL contains a raw IP address (common in phishing)."""
    ip_url_pattern = re.compile(r"https?://\d{1,3}(?:\.\d{1,3}){3}")
    return int(bool(ip_url_pattern.search(text)))


def dollar_mention_count(text: str) -> int:
    """Count dollar/currency amounts mentioned (free money bait)."""
    return len(re.findall(r"[\$€£]\s?\d+(?:,\d{3})*(?:\.\d{2})?|\d+\s?(?:dollars|euros)", text, re.IGNORECASE))


def exclamation_count(text: str) -> int:
    """Count exclamation marks (urgency signal)."""
    return text.count("!")


def uppercase_ratio(text: str) -> float:
    """Ratio of uppercase letters (shouting = urgency signal)."""
    if not text:
        return 0.0
    alpha_chars = [c for c in text if c.isalpha()]
    if not alpha_chars:
        return 0.0
    return sum(1 for c in alpha_chars if c.isupper()) / len(alpha_chars)


def text_length(text: str) -> int:
    """Total character length of the email."""
    return len(text)


def word_count(text: str) -> int:
    """Number of words in the email."""
    return len(text.split())


# ── Feature pipeline ──────────────────────────────────────────────────────────

HANDCRAFTED_FEATURE_NAMES = [
    "url_count",
    "has_suspicious_tld",
    "phishing_keyword_count",
    "urgency_phrase_count",
    "has_ip_address_url",
    "dollar_mention_count",
    "exclamation_count",
    "uppercase_ratio",
    "text_length",
    "word_count",
]


def extract_handcrafted_features(texts: pd.Series) -> np.ndarray:
    """
    Extract handcrafted numeric features for each email text.

    Args:
        texts: Series of raw email strings.

    Returns:
        2D numpy array of shape (n_samples, n_features).
    """
    features = []
    for text in texts:
        features.append([
            count_urls(text),
            has_suspicious_tld(text),
            count_phishing_keywords(text),
            count_urgency_phrases(text),
            has_ip_address_url(text),
            dollar_mention_count(text),
            exclamation_count(text),
            uppercase_ratio(text),
            text_length(text),
            word_count(text),
        ])
    return np.array(features, dtype=float)


class PhishingFeatureExtractor:
    """
    Combines TF-IDF text features with handcrafted features into one matrix.

    Usage:
        extractor = PhishingFeatureExtractor()
        X_train = extractor.fit_transform(train_texts)
        X_test  = extractor.transform(test_texts)
    """

    def __init__(self, max_tfidf_features: int = 3000, ngram_range: tuple = (1, 2)):
        self.tfidf = TfidfVectorizer(
            max_features=max_tfidf_features,
            ngram_range=ngram_range,
            sublinear_tf=True,
            stop_words="english",
            analyzer="word",
        )
        self.max_tfidf_features = max_tfidf_features

    def fit_transform(self, texts: pd.Series) -> csr_matrix:
        tfidf_matrix = self.tfidf.fit_transform(texts)
        handcrafted = extract_handcrafted_features(texts)
        handcrafted_sparse = csr_matrix(handcrafted)
        return hstack([tfidf_matrix, handcrafted_sparse])

    def transform(self, texts: pd.Series) -> csr_matrix:
        tfidf_matrix = self.tfidf.transform(texts)
        handcrafted = extract_handcrafted_features(texts)
        handcrafted_sparse = csr_matrix(handcrafted)
        return hstack([tfidf_matrix, handcrafted_sparse])

    @property
    def feature_names(self) -> list:
        tfidf_names = self.tfidf.get_feature_names_out().tolist()
        return tfidf_names + HANDCRAFTED_FEATURE_NAMES


if __name__ == "__main__":
    # Quick smoke test
    sample_texts = pd.Series([
        "URGENT: Verify your account at http://phishing-site.xyz immediately!",
        "Hi team, the meeting is at 3 PM tomorrow in the main conference room.",
    ])
    extractor = PhishingFeatureExtractor(max_tfidf_features=100)
    X = extractor.fit_transform(sample_texts)
    print(f"Feature matrix shape: {X.shape}")
    hc = extract_handcrafted_features(sample_texts)
    print("\nHandcrafted features:")
    for name, phish_val, legit_val in zip(HANDCRAFTED_FEATURE_NAMES, hc[0], hc[1]):
        print(f"  {name:30s} phishing={phish_val:.2f}  legitimate={legit_val:.2f}")
