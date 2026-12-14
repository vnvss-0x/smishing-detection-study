"""End-to-end leakage-free training, evaluation, and artifact generation for Lab 04.

Run from 04_phish_or_legit/:
    python -m src.train_and_eval
"""
from __future__ import annotations

import json
import os
import random
import time
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf

from src.data import (
    PROJECT_ROOT,
    SEED,
    load_spam_probe,
    prepare_binary_dataset,
    split_dataset,
)
from src.models import (
    MAX_FEATURES,
    MAX_SEQ_LEN,
    WordVocab,
    build_bilstm_model,
    build_lr_pipeline,
    build_mlp_model,
    build_simplernn_model,
    build_tfidf_vectorizer,
    set_global_seed,
)

SEEDS = [42, 43, 44, 45, 46]
ARTIFACTS_DIR = os.path.join(PROJECT_ROOT, "artifacts")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
SPLITS_DIR = os.path.join(ARTIFACTS_DIR, "splits")


def tune_threshold_f2(y_val: np.ndarray, p_val: np.ndarray) -> float:
    """Tune decision threshold on VALIDATION set ONLY by maximizing F2-score.

    Policy rationale: In smishing detection, missing a phishing SMS (false negative) can lead
    to credential theft or financial loss, whereas flagging a legitimate SMS (false positive)
    only triggers a brief human review.  F2 weights recall 4x as heavily as precision.
    """
    best_th, best_f2 = 0.50, -1.0
    for th in np.linspace(0.05, 0.95, 181):
        pred = (p_val >= th).astype(int)
        pr, rc, _, _ = precision_recall_fscore_support(y_val, pred, average="binary", zero_division=0)
        denom = (4.0 * pr + rc)
        f2 = (5.0 * pr * rc / denom) if denom > 0 else 0.0
        if f2 > best_f2:
            best_f2 = f2
            best_th = float(th)
    return round(best_th, 3)


def compute_metrics(y_true: np.ndarray, p_pred: np.ndarray, threshold: float) -> Dict[str, float]:
    pred = (p_pred >= threshold).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(y_true, pred, average="binary", zero_division=0)
    return {
        "threshold": float(threshold),
        "precision": float(pr),
        "recall": float(rc),
        "f1": float(f1),
        "pr_auc": float(average_precision_score(y_true, p_pred)),
        "brier": float(brier_score_loss(y_true, p_pred)),
        "accuracy": float((pred == y_true).mean()),
    }


def summarize_seed_metrics(rows: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    keys = ["threshold", "precision", "recall", "f1", "pr_auc", "brier", "accuracy"]
    summary = {}
    for k in keys:
        vals = np.array([r[k] for r in rows], dtype=float)
        summary[k] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0}
    return summary


def train_neural_5seeds(
    name: str,
    build_fn,
    X_tr,
    y_tr: np.ndarray,
    X_va,
    y_va: np.ndarray,
    X_te,
    y_te: np.ndarray,
    epochs: int = 20,
    batch_size: int = 32,
    save_path: str | None = None,
) -> Tuple[List[Dict[str, float]], np.ndarray, np.ndarray, float, Any]:
    """Train a Keras model across 5 random seeds with early stopping on val_loss.
    Returns (per_seed_test_metrics, best_val_probs, best_test_probs, best_threshold, best_model).
    """
    seed_metrics: List[Dict[str, float]] = []
    best_val_pr_auc = -1.0
    best_bundle = None

    print(f"\n--- Training {name} across {len(SEEDS)} seeds ---")
    for seed in SEEDS:
        set_global_seed(seed)
        model = build_fn()
        early_stop = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
            verbose=0,
        )
        hist = model.fit(
            X_tr,
            y_tr,
            validation_data=(X_va, y_va),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stop],
            verbose=0,
        )
        epochs_run = len(hist.history["loss"])
        p_val = model.predict(X_va, verbose=0).ravel()
        val_pr_auc = float(average_precision_score(y_va, p_val))
        th = tune_threshold_f2(y_va, p_val)

        # Evaluate on test ONLY after fitting, early stopping, and threshold tuning are locked
        p_test = model.predict(X_te, verbose=0).ravel()
        m = compute_metrics(y_te, p_test, th)
        m["seed"] = seed
        m["epochs"] = epochs_run
        m["val_pr_auc"] = val_pr_auc
        seed_metrics.append(m)

        print(
            f"  seed={seed} | ep={epochs_run:2d} | val_PR-AUC={val_pr_auc:.4f} | "
            f"th={th:.3f} | test P={m['precision']:.3f} R={m['recall']:.3f} "
            f"F1={m['f1']:.3f} PR-AUC={m['pr_auc']:.3f} Brier={m['brier']:.4f}"
        )

        # Keep representative model selected purely by VALIDATION PR-AUC (never test!)
        if val_pr_auc > best_val_pr_auc:
            best_val_pr_auc = val_pr_auc
            best_bundle = (p_val, p_test, th, model, seed)

    best_p_val, best_p_test, best_th, best_model, best_seed = best_bundle
    if save_path:
        best_model.save(save_path)
        print(f"  -> Saved representative model (seed={best_seed}, val_PR-AUC={best_val_pr_auc:.4f}) to {save_path}")

    return seed_metrics, best_p_val, best_p_test, best_th, best_model


def plot_val_pr_threshold(val_probs_map: Dict[str, np.ndarray], y_val: np.ndarray, thresholds_map: Dict[str, float]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True, sharey=True)
    axes = axes.ravel()
    colors = {"Logistic Regression": "#1f77b4", "MLP": "#ff7f0e", "SimpleRNN": "#2ca02c", "BI-LSTM": "#d62728"}
    for ax, (name, p_val) in zip(axes, val_probs_map.items()):
        prec, rec, thr = precision_recall_curve(y_val, p_val)
        thr_ext = np.append(thr, 1.0)
        th_sel = thresholds_map[name]
        ax.plot(thr_ext, prec, lw=2, color="#2563eb", label="Precision")
        ax.plot(thr_ext, rec, lw=2, color="#16a34a", label="Recall")
        ax.axvline(th_sel, color="#dc2626", ls="--", lw=1.6, label=f"F2-tuned th={th_sel:.2f}")
        ax.set_title(name, fontsize=11, fontweight="bold", color=colors.get(name, "#111"))
        ax.grid(alpha=0.25)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.03)
        ax.legend(fontsize=8, loc="lower left")
    fig.supxlabel("Decision Threshold", fontsize=11)
    fig.supylabel("Score (Validation Set)", fontsize=11)
    fig.suptitle("Precision / Recall vs. Threshold on Validation Set (All 4 Models)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0.02, 1, 0.96])
    fig.savefig(os.path.join(RESULTS_DIR, "pr_threshold_curves.png"), dpi=160)
    plt.close(fig)


def plot_model_comparison(summary_map: Dict[str, Dict[str, Dict[str, float]]]) -> None:
    models = list(summary_map.keys())
    metrics = [("f1", "F1-score"), ("recall", "Recall"), ("pr_auc", "PR-AUC"), ("brier", "Brier Score (lower=better)")]
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.2))
    palette = ["#2563eb", "#f59e0b", "#10b981", "#ef4444"]
    x = np.arange(len(models))
    for ax, (mkey, mtitle) in zip(axes, metrics):
        means = [summary_map[m][mkey]["mean"] for m in models]
        stds = [summary_map[m][mkey]["std"] for m in models]
        bars = ax.bar(x, means, yerr=stds, capsize=4, color=palette, alpha=0.88, edgecolor="#1f2937", lw=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels(["LR", "MLP", "SimpleRNN", "BI-LSTM"], fontsize=9)
        ax.set_title(mtitle, fontsize=10, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        for bar, mu in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2, mu, f"{mu:.3f}", ha="center", va="bottom", fontsize=8)
    fig.suptitle("Test-Set Performance Across 4 Models (mean ± std over 5 seeds for neural models)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(os.path.join(RESULTS_DIR, "model_comparison.png"), dpi=160)
    plt.close(fig)


def run_word_order_experiment(
    test_df: pd.DataFrame,
    tfidf_vec,
    vocab: WordVocab,
    mlp_model,
    rnn_model,
    lstm_model,
    n_samples: int = 100,
) -> Dict[str, Any]:
    """Perturb test messages by reversing and shuffling word order and measure score shifts."""
    rng = random.Random(SEED)
    # Sample balanced subset: up to 50 smishing + 50 ham with >= 5 words
    eligible = test_df[test_df["text"].str.split().str.len() >= 5].copy()
    smish_sub = eligible[eligible["y"] == 1].head(n_samples // 2)
    ham_sub = eligible[eligible["y"] == 0].head(n_samples // 2)
    sample_df = pd.concat([smish_sub, ham_sub], ignore_index=True)

    orig_texts = sample_df["text"].tolist()
    rev_texts = [" ".join(t.split()[::-1]) for t in orig_texts]
    shuf_texts = []
    for t in orig_texts:
        ws = t.split()
        ws_copy = ws[:]
        rng.shuffle(ws_copy)
        shuf_texts.append(" ".join(ws_copy))

    def score_all(texts: List[str]) -> Dict[str, np.ndarray]:
        X_tf = tfidf_vec.transform(texts).toarray().astype(np.float32)
        X_seq = vocab.encode(texts)
        return {
            "MLP": mlp_model.predict(X_tf, verbose=0).ravel(),
            "SimpleRNN": rnn_model.predict(X_seq, verbose=0).ravel(),
            "BI-LSTM": lstm_model.predict(X_seq, verbose=0).ravel(),
        }

    s_orig = score_all(orig_texts)
    s_rev = score_all(rev_texts)
    s_shuf = score_all(shuf_texts)

    summary = {}
    for m in ("MLP", "SimpleRNN", "BI-LSTM"):
        d_rev = np.abs(s_rev[m] - s_orig[m])
        d_shuf = np.abs(s_shuf[m] - s_orig[m])
        summary[m] = {
            "reverse_mean_abs_shift": float(d_rev.mean()),
            "reverse_max_abs_shift": float(d_rev.max()),
            "shuffle_mean_abs_shift": float(d_shuf.mean()),
            "shuffle_max_abs_shift": float(d_shuf.max()),
        }

    # Pick 4 illustrative smishing examples with largest BI-LSTM shift
    lstm_shift = np.abs(s_shuf["BI-LSTM"] - s_orig["BI-LSTM"])
    top_idx = np.argsort(-lstm_shift)[:4].tolist()
    examples = []
    for i in top_idx:
        examples.append({
            "label": sample_df.iloc[i]["label"],
            "original": orig_texts[i],
            "reversed": rev_texts[i],
            "shuffled": shuf_texts[i],
            "scores": {
                m: {
                    "orig": round(float(s_orig[m][i]), 4),
                    "rev": round(float(s_rev[m][i]), 4),
                    "shuf": round(float(s_shuf[m][i]), 4),
                }
                for m in ("MLP", "SimpleRNN", "BI-LSTM")
            },
        })

    # Plot word-order shift comparison
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    models = ["MLP", "SimpleRNN", "BI-LSTM"]
    x = np.arange(len(models))
    w = 0.34
    rev_vals = [summary[m]["reverse_mean_abs_shift"] for m in models]
    shuf_vals = [summary[m]["shuffle_mean_abs_shift"] for m in models]
    b1 = ax.bar(x - w / 2, rev_vals, width=w, label="Reversed words", color="#3b82f6", alpha=0.9)
    b2 = ax.bar(x + w / 2, shuf_vals, width=w, label="Shuffled words", color="#f97316", alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=10, fontweight="bold")
    ax.set_ylabel("Mean |Δ probability score|", fontsize=10)
    ax.set_title(f"Does Word Order Matter? (n={len(sample_df)} real test messages)", fontsize=12, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h, f"{h:.4f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "word_order_experiment.png"), dpi=160)
    plt.close(fig)

    return {"n_samples": len(sample_df), "summary": summary, "examples": examples}


def select_app_examples(
    test_df: pd.DataFrame,
    test_probs: Dict[str, np.ndarray],
    thresholds: Dict[str, float],
) -> List[Dict[str, Any]]:
    """Select 5 real test examples:
      - 2 smishing (including 1 misclassified or hard smishing if available)
      - 2 ham (including 1 clearly legitimate and 1 false positive or borderline)
      - 1 clear disagreement across the 4 models
    """
    preds = {m: (test_probs[m] >= thresholds[m]).astype(int) for m in test_probs}
    y = test_df["y"].to_numpy()
    chosen_idx: List[int] = []
    out: List[Dict[str, Any]] = []

    def add_ex(idx: int, tag: str, title: str):
        chosen_idx.append(idx)
        row = test_df.iloc[idx]
        out.append({
            "tag": tag,
            "title": title,
            "true_label": row["label"],
            "text": row["text"],
            "scores": {m: round(float(test_probs[m][idx]), 4) for m in test_probs},
        })

    # 1. Clear smishing (high average score)
    avg_p = np.mean([test_probs[m] for m in test_probs], axis=0)
    smish_idx = np.where(y == 1)[0]
    clear_smish = int(smish_idx[np.argmax(avg_p[smish_idx])])
    add_ex(clear_smish, "smishing", "Smishing (clear detection)")

    # 2. Misclassified smishing (false negative by BI-LSTM or LR)
    fn_candidates = [
        i for i in smish_idx
        if i not in chosen_idx and (preds["BI-LSTM"][i] == 0 or preds["Logistic Regression"][i] == 0)
    ]
    if fn_candidates:
        fn_i = int(min(fn_candidates, key=lambda i: avg_p[i]))
        add_ex(fn_i, "misclassified", "Smishing (misclassified — false negative)")
    else:
        rem = [i for i in smish_idx if i not in chosen_idx]
        add_ex(int(rem[0]), "smishing", "Smishing (real test sample)")

    # 3. Clear ham (low average score)
    ham_idx = np.where(y == 0)[0]
    clear_ham = int(ham_idx[np.argmin(avg_p[ham_idx])])
    add_ex(clear_ham, "ham", "Ham (clear legitimate)")

    # 4. Model disagreement example (some predict 1, some predict 0)
    disagree = [
        i for i in range(len(y))
        if i not in chosen_idx and len(set(preds[m][i] for m in preds)) == 2
    ]
    if disagree:
        # pick the one with largest score spread
        dis_i = int(max(disagree, key=lambda i: max(test_probs[m][i] for m in test_probs) - min(test_probs[m][i] for m in test_probs)))
        true_lbl = test_df.iloc[dis_i]["label"]
        add_ex(dis_i, "disagreement", f"Model disagreement (true: {true_lbl})")
    else:
        rem_ham = [i for i in ham_idx if i not in chosen_idx]
        add_ex(int(rem_ham[0]), "ham", "Ham (real test sample)")

    # 5. Another ham (prefer false positive if exists, else moderate score)
    fp_candidates = [
        i for i in ham_idx
        if i not in chosen_idx and any(preds[m][i] == 1 for m in preds)
    ]
    if fp_candidates:
        fp_i = int(max(fp_candidates, key=lambda i: avg_p[i]))
        add_ex(fp_i, "misclassified", "Ham (misclassified — false positive)")
    else:
        rem_ham = [i for i in ham_idx if i not in chosen_idx]
        add_ex(int(rem_ham[np.argmax(avg_p[rem_ham])]), "ham", "Ham (harder legitimate)")

    return out


def main() -> None:
    t0 = time.time()
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(SPLITS_DIR, exist_ok=True)

    print("=== Lab 04: Reproducible 4-Model Smishing Detection Study (Real Data Only) ===")
    clean_df, data_stats = prepare_binary_dataset()
    train_df, val_df, test_df = split_dataset(clean_df, seed=SEED)

    # Save splits for full reproducibility
    train_df.to_csv(os.path.join(SPLITS_DIR, "train.csv"), index=False)
    val_df.to_csv(os.path.join(SPLITS_DIR, "val.csv"), index=False)
    test_df.to_csv(os.path.join(SPLITS_DIR, "test.csv"), index=False)

    # Explicit zero-overlap checks
    assert len(set(train_df["text"]) & set(val_df["text"])) == 0
    assert len(set(train_df["text"]) & set(test_df["text"])) == 0
    assert len(set(val_df["text"]) & set(test_df["text"])) == 0

    X_tr_txt = train_df["text"].tolist()
    y_tr = train_df["y"].to_numpy()
    X_va_txt = val_df["text"].tolist()
    y_va = val_df["y"].to_numpy()
    X_te_txt = test_df["text"].tolist()
    y_te = test_df["y"].to_numpy()

    print(f"Dataset: {data_stats['final_total']} unique binary SMS "
          f"({data_stats['final_ham']} ham, {data_stats['final_smishing']} smishing)")
    print(f"Splits: train={len(train_df)} ({y_tr.mean():.2%}), "
          f"val={len(val_df)} ({y_va.mean():.2%}), test={len(test_df)} ({y_te.mean():.2%})")
    print(f"Majority-class baseline accuracy (always ham): {(1 - y_te.mean()):.2%}")

    # ── 1. Logistic Regression (Baseline, Pipeline) ───────────────────────────
    lr_pipe = build_lr_pipeline(max_features=MAX_FEATURES, analyzer="word", C=3.0, seed=SEED)
    lr_pipe.fit(X_tr_txt, y_tr)
    p_va_lr = lr_pipe.predict_proba(X_va_txt)[:, 1]
    th_lr = tune_threshold_f2(y_va, p_va_lr)
    p_te_lr = lr_pipe.predict_proba(X_te_txt)[:, 1]
    m_lr = compute_metrics(y_te, p_te_lr, th_lr)
    joblib.dump(lr_pipe, os.path.join(ARTIFACTS_DIR, "lr_model.joblib"))
    print(f"\n[Logistic Regression] th={th_lr:.3f} | test P={m_lr['precision']:.3f} R={m_lr['recall']:.3f} "
          f"F1={m_lr['f1']:.3f} PR-AUC={m_lr['pr_auc']:.3f} Brier={m_lr['brier']:.4f}")

    # Optional char_wb 2-5 baseline probe
    lr_char = build_lr_pipeline(max_features=MAX_FEATURES, analyzer="char_wb", C=3.0, seed=SEED)
    lr_char.fit(X_tr_txt, y_tr)
    th_lr_char = tune_threshold_f2(y_va, lr_char.predict_proba(X_va_txt)[:, 1])
    m_lr_char = compute_metrics(y_te, lr_char.predict_proba(X_te_txt)[:, 1], th_lr_char)
    print(f"[LR char_wb 2-5 (opt)] th={th_lr_char:.3f} | test P={m_lr_char['precision']:.3f} "
          f"R={m_lr_char['recall']:.3f} F1={m_lr_char['f1']:.3f} PR-AUC={m_lr_char['pr_auc']:.3f}")

    # ── Shared train-only TF-IDF (for MLP) & train-only WordVocab (for RNN/LSTM) ──
    tfidf_vec = build_tfidf_vectorizer(max_features=MAX_FEATURES, analyzer="word")
    X_tr_tf = tfidf_vec.fit_transform(X_tr_txt).toarray().astype(np.float32)
    X_va_tf = tfidf_vec.transform(X_va_txt).toarray().astype(np.float32)
    X_te_tf = tfidf_vec.transform(X_te_txt).toarray().astype(np.float32)
    joblib.dump(tfidf_vec, os.path.join(ARTIFACTS_DIR, "vectorizer.joblib"))
    assert X_tr_tf.shape[1] <= MAX_FEATURES

    vocab = WordVocab(max_vocab=8000, min_freq=2, max_len=MAX_SEQ_LEN).fit(X_tr_txt)
    vocab.save(os.path.join(ARTIFACTS_DIR, "vocab.json"))
    X_tr_seq = vocab.encode(X_tr_txt)
    X_va_seq = vocab.encode(X_va_txt)
    X_te_seq = vocab.encode(X_te_txt)
    print(f"\nLeakage-free feature dims: TF-IDF={X_tr_tf.shape[1]}, WordVocab={vocab.vocab_size}, max_len={MAX_SEQ_LEN}")

    # ── 2. MLP (5 seeds) ──────────────────────────────────────────────────────
    mlp_seeds, p_va_mlp, p_te_mlp, th_mlp, mlp_model = train_neural_5seeds(
        name="MLP (TF-IDF -> Dense 128 -> Dropout 0.5 -> Sigmoid)",
        build_fn=lambda: build_mlp_model(input_dim=X_tr_tf.shape[1]),
        X_tr=X_tr_tf, y_tr=y_tr,
        X_va=X_va_tf, y_va=y_va,
        X_te=X_te_tf, y_te=y_te,
        epochs=20, batch_size=32,
        save_path=os.path.join(ARTIFACTS_DIR, "mlp_model.keras"),
    )

    # ── 3. SimpleRNN (5 seeds) ────────────────────────────────────────────────
    rnn_seeds, p_va_rnn, p_te_rnn, th_rnn, rnn_model = train_neural_5seeds(
        name="SimpleRNN (Embedding 64 -> Bi-SimpleRNN 64 -> Sigmoid)",
        build_fn=lambda: build_simplernn_model(vocab_size=vocab.vocab_size, max_len=MAX_SEQ_LEN),
        X_tr=X_tr_seq, y_tr=y_tr,
        X_va=X_va_seq, y_va=y_va,
        X_te=X_te_seq, y_te=y_te,
        epochs=15, batch_size=32,
        save_path=os.path.join(ARTIFACTS_DIR, "simplernn_model.keras"),
    )

    # ── 4. BI-LSTM (5 seeds) ──────────────────────────────────────────────────
    lstm_seeds, p_va_lstm, p_te_lstm, th_lstm, lstm_model = train_neural_5seeds(
        name="BI-LSTM (Embedding 64 -> Bi-LSTM 64 -> Sigmoid)",
        build_fn=lambda: build_bilstm_model(vocab_size=vocab.vocab_size, max_len=MAX_SEQ_LEN),
        X_tr=X_tr_seq, y_tr=y_tr,
        X_va=X_va_seq, y_va=y_va,
        X_te=X_te_seq, y_te=y_te,
        epochs=15, batch_size=32,
        save_path=os.path.join(ARTIFACTS_DIR, "bilstm_model.keras"),
    )

    # ── Summaries & Tables ────────────────────────────────────────────────────
    summary_map = {
        "Logistic Regression": summarize_seed_metrics([m_lr]),
        "MLP": summarize_seed_metrics(mlp_seeds),
        "SimpleRNN": summarize_seed_metrics(rnn_seeds),
        "BI-LSTM": summarize_seed_metrics(lstm_seeds),
    }
    thresholds_map = {
        "Logistic Regression": th_lr,
        "MLP": th_mlp,
        "SimpleRNN": th_rnn,
        "BI-LSTM": th_lstm,
    }
    val_probs_map = {
        "Logistic Regression": p_va_lr,
        "MLP": p_va_mlp,
        "SimpleRNN": p_va_rnn,
        "BI-LSTM": p_va_lstm,
    }
    test_probs_map = {
        "Logistic Regression": p_te_lr,
        "MLP": p_te_mlp,
        "SimpleRNN": p_te_rnn,
        "BI-LSTM": p_te_lstm,
    }

    print("\n=== UNIFIED TEST-SET COMPARISON TABLE (mean ± std over 5 seeds for neural models) ===")
    print(f"{'Model':<22}{'Th':>7}{'Precision':>14}{'Recall':>14}{'F1-score':>14}{'PR-AUC':>14}{'Brier':>14}")
    for m_name, s in summary_map.items():
        if m_name == "Logistic Regression":
            print(
                f"{m_name:<22}{s['threshold']['mean']:>7.3f}"
                f"{s['precision']['mean']:>14.3f}{s['recall']['mean']:>14.3f}"
                f"{s['f1']['mean']:>14.3f}{s['pr_auc']['mean']:>14.3f}{s['brier']['mean']:>14.4f}"
            )
        else:
            print(
                f"{m_name:<22}{s['threshold']['mean']:>7.3f}"
                f"{s['precision']['mean']:>7.3f}±{s['precision']['std']:.3f}"
                f"{s['recall']['mean']:>7.3f}±{s['recall']['std']:.3f}"
                f"{s['f1']['mean']:>7.3f}±{s['f1']['std']:.3f}"
                f"{s['pr_auc']['mean']:>7.3f}±{s['pr_auc']['std']:.3f}"
                f"{s['brier']['mean']:>7.4f}±{s['brier']['std']:.4f}"
            )

    # ── Plots ─────────────────────────────────────────────────────────────────
    plot_val_pr_threshold(val_probs_map, y_va, thresholds_map)
    plot_model_comparison(summary_map)

    # ── Exploratory Spam Probe (held-out, never trained on) ───────────────────
    spam_df = load_spam_probe()
    p_spam_lr = lr_pipe.predict_proba(spam_df["text_clean"].tolist())[:, 1]
    spam_probe = {
        "n_spam_messages": int(len(spam_df)),
        "lr_flagged_as_smishing_rate": float((p_spam_lr >= th_lr).mean()),
        "lr_mean_score": float(p_spam_lr.mean()),
    }
    print(f"\nExploratory held-out SPAM probe (n={spam_probe['n_spam_messages']}): "
          f"LR mean score={spam_probe['lr_mean_score']:.3f}, "
          f"flagged as smishing={spam_probe['lr_flagged_as_smishing_rate']:.1%}")

    # ── Word-Order Experiment ─────────────────────────────────────────────────
    word_order = run_word_order_experiment(
        test_df=test_df,
        tfidf_vec=tfidf_vec,
        vocab=vocab,
        mlp_model=mlp_model,
        rnn_model=rnn_model,
        lstm_model=lstm_model,
        n_samples=100,
    )
    print("\n=== 'Does word order matter?' Experiment (n=100 test messages) ===")
    for m, d in word_order["summary"].items():
        print(
            f"  {m:<12} | Reverse mean|Δ|={d['reverse_mean_abs_shift']:.4f} (max={d['reverse_max_abs_shift']:.4f}) | "
            f"Shuffle mean|Δ|={d['shuffle_mean_abs_shift']:.4f} (max={d['shuffle_max_abs_shift']:.4f})"
        )

    # ── Save Validation Curves + Thresholds + Real Test Examples for App ──────
    np.savez(
        os.path.join(ARTIFACTS_DIR, "val_curves_data.npz"),
        y_val=y_va,
        p_va_lr=p_va_lr,
        p_va_mlp=p_va_mlp,
        p_va_rnn=p_va_rnn,
        p_va_lstm=p_va_lstm,
    )
    with open(os.path.join(ARTIFACTS_DIR, "thresholds.json"), "w", encoding="utf-8") as f:
        json.dump(thresholds_map, f, indent=2)

    examples = select_app_examples(test_df, test_probs_map, thresholds_map)
    with open(os.path.join(ARTIFACTS_DIR, "examples.json"), "w", encoding="utf-8") as f:
        json.dump(examples, f, indent=2)

    # ── Save Full Metrics JSON ────────────────────────────────────────────────
    full_results = {
        "seed": SEED,
        "neural_seeds": SEEDS,
        "threshold_policy": "Maximize F2-score on validation set (recall weighted 4x precision)",
        "dataset_stats": data_stats,
        "splits": {
            "train": {"n": int(len(train_df)), "smishing_rate": float(y_tr.mean())},
            "val": {"n": int(len(val_df)), "smishing_rate": float(y_va.mean())},
            "test": {"n": int(len(test_df)), "smishing_rate": float(y_te.mean())},
        },
        "majority_baseline_accuracy": float(1.0 - y_te.mean()),
        "summary": summary_map,
        "per_seed": {
            "Logistic Regression": [m_lr],
            "MLP": mlp_seeds,
            "SimpleRNN": rnn_seeds,
            "BI-LSTM": lstm_seeds,
        },
        "optional_lr_char_wb": m_lr_char,
        "confusion_matrices_representative": {
            m: confusion_matrix(y_te, (test_probs_map[m] >= thresholds_map[m]).astype(int)).tolist()
            for m in test_probs_map
        },
        "thresholds_representative": thresholds_map,
        "spam_probe": spam_probe,
        "word_order_experiment": word_order,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(RESULTS_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(full_results, f, indent=2)

    print(f"\nDone in {time.time() - t0:.1f}s. Artifacts saved to artifacts/ and results/.")


if __name__ == "__main__":
    main()
