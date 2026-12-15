"""Lab 04 – Phish or Legit? (Reproducible 4-Model Smishing Detection Study — Real Data Only)

Run from 04_phish_or_legit/:
    streamlit run app.py
"""
from __future__ import annotations

import html
import json
import os
import re

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import precision_recall_curve

from src.data import PROJECT_ROOT, anonymize_text
from src.models import (
    WordVocab,
    lr_feature_contributions,
    lr_word_weights,
    occlusion_explanation,
)

ARTIFACTS_DIR = os.path.join(PROJECT_ROOT, "artifacts")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

MODEL_NAMES = ["Logistic Regression", "MLP", "SimpleRNN", "BI-LSTM"]
MODEL_DESC = {
    "Logistic Regression": "TF-IDF (word 1-2 grams, 5k) + L2 Logistic Regression (linear baseline)",
    "MLP": "TF-IDF (5k) -> Dense(128, ReLU) -> Dropout(0.5) -> Sigmoid (non-linear, order-invariant)",
    "SimpleRNN": "Embedding(64) -> Bidirectional SimpleRNN(64) -> Sigmoid (sequential)",
    "BI-LSTM": "Embedding(64) -> Bidirectional LSTM(64) -> Sigmoid (gated sequential)",
}
ETHICS_NOTICE = (
    "This tool supports a human decision and does not block messages by itself. "
    "Models are trained on historical SMS phishing data (Mendeley, CC BY 4.0)."
)

# ──────────────────────────────────────────────────────────────────────────────
# Page config & dark theme CSS
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Phish or Legit? — 4-Model Smishing Study",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: #0d1117;
    color: #c9d1d9;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #161b22 0%, #0d1117 100%);
    border-right: 1px solid #30363d;
}
[data-testid="stSidebar"] label { color: #8b949e !important; }
h1 { color: #f0f6fc !important; letter-spacing: -0.4px; }
h2, h3, h4 { color: #e6edf3 !important; }

.card {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 12px;
    padding: 18px 22px;
    margin-bottom: 14px;
}
.card-blue { border-left: 4px solid #388bfd; }

.verdict-phish {
    background: linear-gradient(135deg, #3d1a1a, #2d1010);
    border: 1px solid #f85149;
    border-radius: 10px;
    padding: 16px 22px;
    text-align: center;
}
.verdict-legit {
    background: linear-gradient(135deg, #0f2d1a, #0a1f12);
    border: 1px solid #3fb950;
    border-radius: 10px;
    padding: 16px 22px;
    text-align: center;
}
.verdict-label { font-size: 1.55rem; font-weight: 700; margin-bottom: 4px; }
.verdict-score { font-size: 0.9rem; color: #8b949e; font-family: 'JetBrains Mono', monospace; }

.meter-wrap { background: #21262d; border-radius: 8px; height: 12px; overflow: hidden; margin: 8px 0 4px; }
.meter-fill-phish { background: linear-gradient(90deg, #da3633, #f85149); height: 100%; border-radius: 8px; }
.meter-fill-legit { background: linear-gradient(90deg, #238636, #3fb950); height: 100%; border-radius: 8px; }

.pill {
    display: inline-block; padding: 3px 10px; border-radius: 20px;
    font-size: 0.8rem; font-family: 'JetBrains Mono', monospace; margin: 2px 3px; font-weight: 600;
}
.pill-phish { background: rgba(248,81,73,0.15); border: 1px solid #f85149; color: #f85149; }
.pill-legit { background: rgba(63,185,80,0.15); border: 1px solid #3fb950; color: #3fb950; }

.msg-highlight {
    font-family: 'JetBrains Mono', monospace; font-size: 0.92rem; line-height: 1.9;
    background: #0d1117; border: 1px solid #30363d; border-radius: 8px;
    padding: 14px 16px; word-break: break-word;
}
.tok-phish { border-radius: 4px; padding: 2px 4px; font-weight: 600; color: #ffdcd7; }
.tok-legit { border-radius: 4px; padding: 2px 4px; font-weight: 600; color: #aff5b4; }
.tok-neutral { padding: 2px 2px; color: #c9d1d9; }

.notice-bar {
    background: #272115; border: 1px solid #d29922; border-radius: 8px;
    padding: 10px 14px; font-size: 0.84rem; color: #e3b341;
}

.stButton button {
    background: #21262d !important; color: #c9d1d9 !important; border: 1px solid #30363d !important;
    border-radius: 8px !important; font-size: 0.82rem !important; width: 100% !important;
}
.stButton button:hover { background: #2d333b !important; border-color: #388bfd !important; }

div[data-testid="stButton"] > button[kind="primary"] {
    background: linear-gradient(135deg, #1f6feb, #388bfd) !important;
    border: none !important; color: #fff !important; font-weight: 600 !important;
}
textarea {
    background: #0d1117 !important; color: #c9d1d9 !important; border: 1px solid #30363d !important;
    border-radius: 8px !important; font-family: 'JetBrains Mono', monospace !important;
}
</style>
""",
    unsafe_allow_html=True,
)


# ──────────────────────────────────────────────────────────────────────────────
# Cached artifact loader
# ──────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading trained models and validation curves...")
def load_artifacts():
    required = [
        "lr_model.joblib",
        "vectorizer.joblib",
        "vocab.json",
        "mlp_model.keras",
        "simplernn_model.keras",
        "bilstm_model.keras",
        "thresholds.json",
        "examples.json",
        "val_curves_data.npz",
    ]
    missing = [f for f in required if not os.path.exists(os.path.join(ARTIFACTS_DIR, f))]
    if missing:
        raise FileNotFoundError(
            f"Missing trained artifacts: {missing}. Run `python -m src.train_and_eval` first."
        )

    import tensorflow as tf

    lr_pipe = joblib.load(os.path.join(ARTIFACTS_DIR, "lr_model.joblib"))
    tfidf_vec = joblib.load(os.path.join(ARTIFACTS_DIR, "vectorizer.joblib"))
    vocab = WordVocab.load(os.path.join(ARTIFACTS_DIR, "vocab.json"))
    mlp_model = tf.keras.models.load_model(os.path.join(ARTIFACTS_DIR, "mlp_model.keras"))
    rnn_model = tf.keras.models.load_model(os.path.join(ARTIFACTS_DIR, "simplernn_model.keras"))
    lstm_model = tf.keras.models.load_model(os.path.join(ARTIFACTS_DIR, "bilstm_model.keras"))

    with open(os.path.join(ARTIFACTS_DIR, "thresholds.json"), "r", encoding="utf-8") as f:
        thresholds = json.load(f)
    with open(os.path.join(ARTIFACTS_DIR, "examples.json"), "r", encoding="utf-8") as f:
        examples = json.load(f)

    npz = np.load(os.path.join(ARTIFACTS_DIR, "val_curves_data.npz"))
    y_val = npz["y_val"]
    val_probs = {
        "Logistic Regression": npz["p_va_lr"],
        "MLP": npz["p_va_mlp"],
        "SimpleRNN": npz["p_va_rnn"],
        "BI-LSTM": npz["p_va_lstm"],
    }
    pr_curves = {}
    for m_name, pv in val_probs.items():
        prec, rec, thr = precision_recall_curve(y_val, pv)
        pr_curves[m_name] = (prec, rec, thr)

    metrics = None
    metrics_path = os.path.join(RESULTS_DIR, "metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics = json.load(f)

    return {
        "lr_pipe": lr_pipe,
        "tfidf_vec": tfidf_vec,
        "vocab": vocab,
        "mlp": mlp_model,
        "rnn": rnn_model,
        "lstm": lstm_model,
        "thresholds": thresholds,
        "examples": examples,
        "pr_curves": pr_curves,
        "metrics": metrics,
    }


def make_score_fn(art: dict, model_name: str):
    """Return a batched callable mapping anonymized texts -> probability array [0, 1]."""
    if model_name == "Logistic Regression":
        return lambda texts: art["lr_pipe"].predict_proba(texts)[:, 1]
    if model_name == "MLP":
        def _mlp(texts):
            X = art["tfidf_vec"].transform(texts).toarray().astype(np.float32)
            return art["mlp"].predict(X, verbose=0).ravel()
        return _mlp
    if model_name == "SimpleRNN":
        def _rnn(texts):
            X = art["vocab"].encode(texts)
            return art["rnn"].predict(X, verbose=0).ravel()
        return _rnn
    if model_name == "BI-LSTM":
        def _lstm(texts):
            X = art["vocab"].encode(texts)
            return art["lstm"].predict(X, verbose=0).ravel()
        return _lstm
    raise ValueError(model_name)


def run_prediction_and_explain(art: dict, model_name: str, raw_text: str) -> dict:
    """Compute probability score and model-appropriate explanation."""
    if not raw_text or not raw_text.strip():
        raise ValueError("Please enter an SMS message before classifying.")

    cleaned = anonymize_text(raw_text)
    if model_name == "Logistic Regression":
        score = float(art["lr_pipe"].predict_proba([cleaned])[0][1])
        feat_contribs = lr_feature_contributions(art["lr_pipe"], raw_text)
        word_scores = lr_word_weights(art["lr_pipe"], raw_text)
        method = "Exact log-odds contribution (TF-IDF × coefficient)"
    else:
        score_fn = make_score_fn(art, model_name)
        score, word_scores = occlusion_explanation(score_fn, raw_text)
        # Rank unique words by largest absolute occlusion shift
        best_by_word = {}
        for w, d in word_scores:
            wl = w.lower()
            if wl not in best_by_word or abs(d) > abs(best_by_word[wl]):
                best_by_word[wl] = d
        feat_contribs = dict(sorted(best_by_word.items(), key=lambda kv: -abs(kv[1])))
        method = "Leave-one-word-out occlusion (Δ probability = P(full) − P(without word))"

    return {
        "model_name": model_name,
        "cleaned_text": cleaned,
        "score": score,
        "feat_contribs": feat_contribs,
        "word_scores": word_scores,
        "method": method,
    }


def render_highlighted_tokens(word_scores: list[tuple[str, float]]) -> str:
    """Render colored inline tokens with intensity proportional to |weight|."""
    if not word_scores:
        return "<div class='msg-highlight'>No tokens found.</div>"
    max_abs = max((abs(v) for _, v in word_scores), default=0.0)
    spans = []
    for tok, val in word_scores:
        esc = html.escape(tok)
        if max_abs > 1e-9 and abs(val) > max_abs * 0.08:
            alpha = min(0.75, 0.16 + 0.59 * (abs(val) / max_abs))
            if val > 0:
                spans.append(
                    f"<span class='tok-phish' style='background:rgba(248,81,73,{alpha:.2f});' "
                    f"title='Impact: {val:+.4f} (toward smishing)'>{esc}</span>"
                )
            else:
                spans.append(
                    f"<span class='tok-legit' style='background:rgba(63,185,80,{alpha:.2f});' "
                    f"title='Impact: {val:+.4f} (toward ham)'>{esc}</span>"
                )
        else:
            spans.append(f"<span class='tok-neutral'>{esc}</span>")
    return "<div class='msg-highlight'>" + " ".join(spans) + "</div>"


# ──────────────────────────────────────────────────────────────────────────────
# Load artifacts
# ──────────────────────────────────────────────────────────────────────────────
try:
    art = load_artifacts()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

EXAMPLES = art["examples"]
THRESHOLDS = art["thresholds"]
