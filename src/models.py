"""Four smishing detection models + train-only vocabulary + explainability helpers.

Models:
  1. Logistic Regression (Baseline): TF-IDF (word 1-2 grams, max_features=5000) + L2 LR Pipeline.
     (Optional `analyzer="char_wb"` with 2-5 char n-grams.)
  2. MLP (Non-linear, No Word Order): TF-IDF (5000) -> Dense(128, ReLU) -> Dropout(0.5) -> Sigmoid.
  3. SimpleRNN (Sequential): Token IDs -> Embedding(64) -> Bidirectional(SimpleRNN(64)) -> Sigmoid.
  4. BI-LSTM (Gated Sequential): Token IDs -> Embedding(64) -> Bidirectional(LSTM(64)) -> Sigmoid.

Explainability:
  - Logistic Regression: exact per-feature log-odds contribution = tf-idf value * coefficient.
  - Neural models (MLP, SimpleRNN, BI-LSTM): batched leave-one-word-out occlusion.
"""
from __future__ import annotations

import json
import os
import random
import re
from collections import Counter
from typing import Dict, List, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data import anonymize_text

TOKEN_RE = re.compile(r"\b\w+\b")
PAD_TOKEN = "<PAD>"
OOV_TOKEN = "<OOV>"
MAX_FEATURES = 5000
MAX_SEQ_LEN = 80
EMBED_DIM = 64
RNN_UNITS = 64


def set_global_seed(seed: int) -> None:
    """Fix Python, NumPy, and TensorFlow random seeds for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)


def tokenize_text(text: str) -> List[str]:
    """Lowercase word tokenization that keeps anonymized placeholder tokens (url, money, num)."""
    return TOKEN_RE.findall(text.lower())


class WordVocab:
    """Minimal, transparent word-level tokenizer fitted strictly on the TRAIN split."""

    def __init__(self, max_vocab: int = 8000, min_freq: int = 2, max_len: int = MAX_SEQ_LEN):
        self.max_vocab = max_vocab
        self.min_freq = min_freq
        self.max_len = max_len
        self.word2idx: Dict[str, int] = {PAD_TOKEN: 0, OOV_TOKEN: 1}
        self.fitted: bool = False

    @property
    def vocab_size(self) -> int:
        return len(self.word2idx)

    def fit(self, texts: List[str]) -> "WordVocab":
        counts: Counter[str] = Counter()
        for t in texts:
            counts.update(tokenize_text(t))
        self.word2idx = {PAD_TOKEN: 0, OOV_TOKEN: 1}
        for word, freq in counts.most_common():
            if freq < self.min_freq:
                break
            if len(self.word2idx) >= self.max_vocab:
                break
            self.word2idx[word] = len(self.word2idx)
        self.fitted = True
        return self

    def encode(self, texts: List[str]) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("WordVocab must be fitted on training texts before encoding.")
        arr = np.zeros((len(texts), self.max_len), dtype=np.int32)
        oov_idx = self.word2idx[OOV_TOKEN]
        for i, t in enumerate(texts):
            toks = tokenize_text(t)[: self.max_len]
            for j, tok in enumerate(toks):
                arr[i, j] = self.word2idx.get(tok, oov_idx)
        return arr

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "max_vocab": self.max_vocab,
                    "min_freq": self.min_freq,
                    "max_len": self.max_len,
                    "word2idx": self.word2idx,
                },
                f,
                indent=2,
            )

    @classmethod
    def load(cls, path: str) -> "WordVocab":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        obj = cls(
            max_vocab=data["max_vocab"],
            min_freq=data["min_freq"],
            max_len=data["max_len"],
        )
        obj.word2idx = data["word2idx"]
        obj.fitted = True
        return obj


def build_tfidf_vectorizer(
    max_features: int = MAX_FEATURES,
    analyzer: str = "word",
) -> TfidfVectorizer:
    """Create TF-IDF vectorizer (to be fitted on TRAIN split only)."""
    if analyzer == "word":
        return TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            max_features=max_features,
            min_df=2,
            sublinear_tf=True,
            token_pattern=r"(?u)\b\w+\b",
        )
    elif analyzer == "char_wb":
        return TfidfVectorizer(
            lowercase=True,
            analyzer="char_wb",
            ngram_range=(2, 5),
            max_features=max_features,
            min_df=3,
            sublinear_tf=True,
        )
    raise ValueError(f"Unsupported analyzer: {analyzer}")


def build_lr_pipeline(
    max_features: int = MAX_FEATURES,
    analyzer: str = "word",
    C: float = 3.0,
    seed: int = 42,
) -> Pipeline:
    """L2-regularized Logistic Regression baseline inside a scikit-learn Pipeline."""
    vec = build_tfidf_vectorizer(max_features=max_features, analyzer=analyzer)
    clf = LogisticRegression(
        penalty="l2",
        C=C,
        max_iter=1000,
        random_state=seed,
    )
    return Pipeline([("tfidf", vec), ("clf", clf)])


def build_mlp_model(input_dim: int, lr: float = 1e-3):
    """MLP: TF-IDF -> Dense(128, ReLU) -> Dropout(0.5) -> Dense(1, Sigmoid)."""
    import tensorflow as tf
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(input_dim,), name="tfidf_input"),
            tf.keras.layers.Dense(128, activation="relu", name="dense_128"),
            tf.keras.layers.Dropout(0.5, name="dropout_05"),
            tf.keras.layers.Dense(1, activation="sigmoid", name="output"),
        ],
        name="mlp_tfidf",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="binary_crossentropy",
        metrics=[tf.keras.metrics.AUC(curve="PR", name="pr_auc")],
    )
    return model


def build_simplernn_model(vocab_size: int, max_len: int = MAX_SEQ_LEN, lr: float = 1e-3):
    """SimpleRNN: Token IDs -> Embedding(64) -> Bidirectional(SimpleRNN(64)) -> Dense(1, Sigmoid)."""
    import tensorflow as tf
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(max_len,), dtype="int32", name="token_ids"),
            tf.keras.layers.Embedding(input_dim=vocab_size, output_dim=EMBED_DIM, name="embedding"),
            tf.keras.layers.Bidirectional(
                tf.keras.layers.SimpleRNN(RNN_UNITS),
                name="bi_simplernn",
            ),
            tf.keras.layers.Dense(1, activation="sigmoid", name="output"),
        ],
        name="bi_simplernn_model",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="binary_crossentropy",
        metrics=[tf.keras.metrics.AUC(curve="PR", name="pr_auc")],
    )
    return model


def build_bilstm_model(vocab_size: int, max_len: int = MAX_SEQ_LEN, lr: float = 1e-3):
    """BI-LSTM: Token IDs -> Embedding(64) -> Bidirectional(LSTM(64)) -> Dense(1, Sigmoid)."""
    import tensorflow as tf
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(max_len,), dtype="int32", name="token_ids"),
            tf.keras.layers.Embedding(input_dim=vocab_size, output_dim=EMBED_DIM, name="embedding"),
            tf.keras.layers.Bidirectional(
                tf.keras.layers.LSTM(RNN_UNITS),
                name="bi_lstm",
            ),
            tf.keras.layers.Dense(1, activation="sigmoid", name="output"),
        ],
        name="bi_lstm_model",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="binary_crossentropy",
        metrics=[tf.keras.metrics.AUC(curve="PR", name="pr_auc")],
    )
    return model


# ──────────────────────────────────────────────────────────────────────────────
# Explainability helpers
# ──────────────────────────────────────────────────────────────────────────────

def lr_feature_contributions(pipe: Pipeline, raw_text: str) -> Dict[str, float]:
    """Exact per-feature log-odds contribution = tf-idf value * coefficient.
    Positive values push toward smishing (class 1); negative push toward ham (class 0).
    """
    cleaned = anonymize_text(raw_text)
    vec = pipe.named_steps["tfidf"]
    clf = pipe.named_steps["clf"]
    X = vec.transform([cleaned])
    names = vec.get_feature_names_out()
    row = X.tocoo()
    contrib = {str(names[j]): float(v * clf.coef_[0][j]) for j, v in zip(row.col, row.data)}
    return dict(sorted(contrib.items(), key=lambda kv: -abs(kv[1])))


def lr_word_weights(pipe: Pipeline, raw_text: str) -> List[Tuple[str, float]]:
    """Return [(token, unigram_log_odds_contrib), ...] for each word in the anonymized text."""
    cleaned = anonymize_text(raw_text)
    contrib = lr_feature_contributions(pipe, raw_text)
    tokens = TOKEN_RE.findall(cleaned)
    return [(tok, contrib.get(tok.lower(), 0.0)) for tok in tokens]


def occlusion_explanation(
    score_fn,
    raw_text: str,
) -> Tuple[float, List[Tuple[str, float]]]:
    """Batched leave-one-word-out occlusion explanation for any neural model.

    Args:
        score_fn: callable accepting List[str] (already anonymized texts) -> np.ndarray of scores in [0, 1].
        raw_text: original user message.

    Returns:
        (base_score, [(word, delta_score), ...]) where delta_score = base_score - score_without_word.
        Positive delta -> removing the word LOWERS smishing probability (word pushes toward SMISHING).
        Negative delta -> removing the word RAISES smishing probability (word pushes toward HAM/LEGIT).
    """
    cleaned = anonymize_text(raw_text)
    words = cleaned.split()
    if not words:
        return 0.0, []

    batch_texts = [cleaned]
    for i in range(len(words)):
        perturbed = words[:i] + words[i + 1 :]
        batch_texts.append(" ".join(perturbed) if perturbed else "")

    scores = np.asarray(score_fn(batch_texts), dtype=float).ravel()
    base_score = float(scores[0])
    deltas = [(words[i], float(base_score - scores[i + 1])) for i in range(len(words))]
    return base_score, deltas
