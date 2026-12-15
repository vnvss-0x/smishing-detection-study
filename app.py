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

# Session state initialization
if "text" not in st.session_state:
    st.session_state.text = EXAMPLES[0]["text"]
if "active_model" not in st.session_state:
    st.session_state.active_model = MODEL_NAMES[0]
if "threshold_slider" not in st.session_state:
    st.session_state.threshold_slider = float(THRESHOLDS[MODEL_NAMES[0]])
if "result" not in st.session_state:
    st.session_state.result = None

# ──────────────────────────────────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Model & Threshold")
    selected_model = st.selectbox(
        "Model selector",
        options=MODEL_NAMES,
        index=MODEL_NAMES.index(st.session_state.active_model),
        help="Switch between all 4 models trained on real Mendeley SMS data.",
    )
    if selected_model != st.session_state.active_model:
        st.session_state.active_model = selected_model
        # Initialize live threshold slider to the newly selected model's validation-tuned threshold
        st.session_state.threshold_slider = float(THRESHOLDS[selected_model])
        st.session_state.result = None
        st.rerun()

    val_th = float(THRESHOLDS[selected_model])
    st.caption(f"Validation F2-tuned threshold: **`{val_th:.3f}`**")

    threshold = st.slider(
        "Live decision threshold",
        min_value=0.0,
        max_value=1.0,
        step=0.01,
        key="threshold_slider",
        help="Score ≥ threshold → SMISHING. Move the slider to observe the verdict change live.",
    )

    st.markdown("---")
    st.markdown("### 📩 Real Test Examples")
    st.caption("Selected strictly from the held-out real test split:")
    for idx, ex in enumerate(EXAMPLES):
        badge = "🎣" if ex["true_label"] == "smishing" else "✅"
        if ex["tag"] == "misclassified":
            badge = "⚠️"
        elif ex["tag"] == "disagreement":
            badge = "🔀"
        if st.button(f"{badge} {ex['title']}", key=f"ex_btn_{idx}"):
            st.session_state.text = ex["text"]
            st.session_state.result = None
            st.rerun()

    st.markdown("---")
    st.markdown(f"<div class='notice-bar'>⚠️ {ETHICS_NOTICE}</div>", unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────────────────────
# Header
# ──────────────────────────────────────────────────────────────────────────────
st.markdown(
    f"""
<div style="display:flex;align-items:center;gap:14px;margin-bottom:6px">
  <span style="font-size:2.4rem">🛡️</span>
  <div>
    <h1 style="margin:0;font-size:1.95rem">Phish or Legit? — Smishing Detection Study</h1>
    <p style="margin:0;color:#8b949e;font-size:0.9rem">
      Logistic Regression · MLP · SimpleRNN · BI-LSTM — <strong>Real SMS Data Only</strong> (Mendeley Dataset_5971)
    </p>
  </div>
</div>
<div class="notice-bar" style="margin-bottom:20px">⚠️ {ETHICS_NOTICE}</div>
""",
    unsafe_allow_html=True,
)

# ──────────────────────────────────────────────────────────────────────────────
# Main layout
# ──────────────────────────────────────────────────────────────────────────────
col_in, col_out = st.columns([1.0, 1.15], gap="large")

with col_in:
    st.markdown("### ✉️ Message Input")
    st.caption(f"Active model: **{selected_model}** — {MODEL_DESC[selected_model]}")
    text_input = st.text_area(
        "SMS message",
        value=st.session_state.text,
        height=160,
        label_visibility="collapsed",
        placeholder="Paste an SMS message to inspect...",
    )
    st.session_state.text = text_input

    classify_clicked = st.button("🔍 Classify", type="primary", use_container_width=True)
    if classify_clicked:
        try:
            with st.spinner(f"Scoring and explaining with {selected_model}..."):
                st.session_state.result = run_prediction_and_explain(art, selected_model, text_input)
        except ValueError as err:
            st.error(str(err))
            st.session_state.result = None

    with st.expander("View anonymized model input", expanded=False):
        st.code(anonymize_text(text_input), language=None)
        st.caption("URLs → `URL`, currency/amounts → `MONEY`, numbers/phones → `NUM`.")

    # Quick cross-model comparison for the selected real example if it matches
    matching = [ex for ex in EXAMPLES if ex["text"] == text_input.strip()]
    if matching:
        ex_m = matching[0]
        st.markdown("#### Ground-truth & all-model scores (test sample)")
        st.caption(f"True label: **`{ex_m['true_label']}`** ({ex_m['title']})")
        score_rows = [
            {
                "Model": m,
                "Score": f"{ex_m['scores'][m]:.4f}",
                "Val Th": f"{THRESHOLDS[m]:.3f}",
                "Pred": "smishing" if ex_m["scores"][m] >= THRESHOLDS[m] else "ham",
            }
            for m in MODEL_NAMES
        ]
        st.dataframe(pd.DataFrame(score_rows), hide_index=True, use_container_width=True)

with col_out:
    result = st.session_state.result
    if result is not None and result["model_name"] == selected_model:
        score = result["score"]
        label = "smishing" if score >= threshold else "ham"
        pct = max(0, min(100, int(round(score * 100))))
        verdict_cls = "verdict-phish" if label == "smishing" else "verdict-legit"
        meter_cls = "meter-fill-phish" if label == "smishing" else "meter-fill-legit"
        verdict_text = "⚠️ SMISHING (PHISHING SMS)" if label == "smishing" else "✅ HAM (LEGITIMATE SMS)"
        verdict_color = "#f85149" if label == "smishing" else "#3fb950"

        st.markdown(
            f"""
<div class="{verdict_cls}">
  <div class="verdict-label" style="color:{verdict_color}">{verdict_text}</div>
  <div class="verdict-score">
    probability = <strong>{score:.4f}</strong> &nbsp;|&nbsp;
    threshold = <strong>{threshold:.2f}</strong> &nbsp;|&nbsp;
    model = <strong>{selected_model}</strong>
  </div>
</div>
<div style="margin:12px 0 10px">
  <div style="display:flex;justify-content:space-between;font-size:0.78rem;color:#8b949e;margin-bottom:3px">
    <span>Ham (0.0)</span><span>Threshold ({threshold:.2f})</span><span>Smishing (1.0)</span>
  </div>
  <div class="meter-wrap"><div class="{meter_cls}" style="width:{pct}%"></div></div>
</div>
""",
            unsafe_allow_html=True,
        )

        tab_exp, tab_hi, tab_pr = st.tabs(
            ["📊 Explainability", "🔆 Highlighted Text", "📈 Validation PR / Threshold"]
        )

        with tab_exp:
            st.caption(f"Method: **{result['method']}**")
            items = list(result["feat_contribs"].items())
            pos_items = [(k, v) for k, v in items if v > 0][:8]
            neg_items = [(k, v) for k, v in items if v < 0][:8]
            unit_lbl = "log-odds" if selected_model == "Logistic Regression" else "Δ score"

            fc1, fc2 = st.columns(2)
            with fc1:
                st.markdown("<p style='color:#f85149;font-weight:600'>🔴 Pushes toward SMISHING</p>", unsafe_allow_html=True)
                if pos_items:
                    st.markdown(
                        " ".join(f"<span class='pill pill-phish'>{html.escape(k)} {v:+.3f}</span>" for k, v in pos_items),
                        unsafe_allow_html=True,
                    )
                    st.dataframe(
                        pd.DataFrame({"token / feature": [k for k, _ in pos_items], unit_lbl: [round(v, 4) for _, v in pos_items]}),
                        hide_index=True,
                        use_container_width=True,
                    )
                else:
                    st.caption("No strong smishing-pushing words.")

            with fc2:
                st.markdown("<p style='color:#3fb950;font-weight:600'>🟢 Pushes toward HAM</p>", unsafe_allow_html=True)
                if neg_items:
                    st.markdown(
                        " ".join(f"<span class='pill pill-legit'>{html.escape(k)} {v:+.3f}</span>" for k, v in neg_items),
                        unsafe_allow_html=True,
                    )
                    st.dataframe(
                        pd.DataFrame({"token / feature": [k for k, _ in neg_items], unit_lbl: [round(v, 4) for _, v in neg_items]}),
                        hide_index=True,
                        use_container_width=True,
                    )
                else:
                    st.caption("No strong ham-pushing words.")

        with tab_hi:
            st.markdown(render_highlighted_tokens(result["word_scores"]), unsafe_allow_html=True)
            st.caption("🔴 Red = pushes toward smishing/phishing · 🟢 Green = pushes toward ham/legit. Hover a word for its exact attribution.")

        with tab_pr:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            prec, rec, thr = art["pr_curves"][selected_model]
            thr_ext = np.append(thr, 1.0)
            fig, ax = plt.subplots(figsize=(5.8, 3.6), facecolor="#161b22")
            ax.set_facecolor("#0d1117")
            ax.tick_params(colors="#8b949e")
            for sp in ax.spines.values():
                sp.set_edgecolor("#30363d")
            ax.plot(thr_ext, prec, color="#388bfd", lw=2, label="Precision")
            ax.plot(thr_ext, rec, color="#3fb950", lw=2, label="Recall")
            ax.axvline(threshold, color="#d29922", ls="--", lw=1.6, label=f"Live threshold={threshold:.2f}")
            ax.axvline(val_th, color="#f85149", ls=":", lw=1.3, label=f"Val F2-tuned={val_th:.3f}")
            ax.set_xlabel("Decision Threshold", color="#8b949e")
            ax.set_ylabel("Score (Validation Set)", color="#8b949e")
            ax.set_title(f"Precision / Recall vs. Threshold — {selected_model}", color="#e6edf3", fontsize=10)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.03)
            ax.legend(fontsize=8, facecolor="#21262d", labelcolor="#c9d1d9", edgecolor="#30363d")
            ax.grid(alpha=0.18)
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
            st.caption("Computed strictly on the validation set (never test).")
    else:
        st.markdown(
            """
<div class="card card-blue" style="text-align:center;padding:42px 24px;color:#8b949e">
  <div style="font-size:2.8rem;margin-bottom:10px">🔍</div>
  <div style="font-size:1.05rem;font-weight:600;color:#e6edf3">Ready to classify</div>
  <div style="font-size:0.86rem;margin-top:6px">
    Pick a real test example from the sidebar or paste an SMS on the left, then click <strong style="color:#388bfd">Classify</strong>.
  </div>
</div>
""",
            unsafe_allow_html=True,
        )

# ──────────────────────────────────────────────────────────────────────────────
# Study results expander
# ──────────────────────────────────────────────────────────────────────────────
if art["metrics"] is not None:
    st.markdown("---")
    with st.expander("📊 Study Benchmark: 4-Model Test Results & Word-Order Experiment", expanded=False):
        m_data = art["metrics"]
        summary_rows = []
        for m_name in MODEL_NAMES:
            s = m_data["summary"][m_name]
            is_lr = m_name == "Logistic Regression"
            def _fmt(key, dec=3):
                mu = s[key]["mean"]
                sd = s[key]["std"]
                return f"{mu:.{dec}f}" if is_lr else f"{mu:.{dec}f} ± {sd:.{dec}f}"
            summary_rows.append({
                "Model": m_name,
                "Val Th": f"{s['threshold']['mean']:.3f}",
                "Precision": _fmt("precision"),
                "Recall": _fmt("recall"),
                "F1-score": _fmt("f1"),
                "PR-AUC": _fmt("pr_auc"),
                "Brier Score": _fmt("brier", dec=4),
            })
        st.dataframe(pd.DataFrame(summary_rows), hide_index=True, use_container_width=True)
        st.caption(
            f"Neural models reported as mean ± std across {len(m_data['neural_seeds'])} random seeds. "
            f"Threshold policy: {m_data['threshold_policy']}. "
            f"Majority baseline accuracy (always ham): {m_data['majority_baseline_accuracy']:.2%}."
        )
        wo_img = os.path.join(RESULTS_DIR, "word_order_experiment.png")
        comp_img = os.path.join(RESULTS_DIR, "model_comparison.png")
        c1, c2 = st.columns(2)
        if os.path.exists(comp_img):
            c1.image(comp_img, caption="4-Model Test Comparison (mean ± std)")
        if os.path.exists(wo_img):
            c2.image(wo_img, caption="Does word order matter? (MLP vs. SimpleRNN vs. BI-LSTM)")
