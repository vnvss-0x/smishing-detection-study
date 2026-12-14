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


