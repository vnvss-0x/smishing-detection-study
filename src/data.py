"""Leakage-free loading, anonymization, deduplication, and splitting for Mendeley Dataset_5971.csv.

Source: Mishra & Soni (2022), "SMS Phishing Dataset for Machine Learning and Pattern Recognition",
Mendeley Data, DOI: 10.17632/f45bkkt8pr.1 (CC BY 4.0).

Binary task: ham (0) vs. smishing (1).  Spam messages are excluded from train/val/test and may be
loaded separately via `load_spam_probe()` as an exploratory out-of-distribution check.
"""
from __future__ import annotations

import os
import re
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CSV_PATH = os.path.join(PROJECT_ROOT, "data", "Dataset_5971.csv")

# Regexes ordered carefully: URLs first, then currency/amounts, then phone numbers, then numbers.
URL_RE = re.compile(
    r"(?:https?://|www\.)\S+"
    r"|\b[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)*\.(?:com|org|net|info|io|co|uk|do|ly|me|biz|tv|cc|tk|xyz|app|site|online|link|top|ru|de|fr)\b(?:/\S*)?",
    re.IGNORECASE,
)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", re.IGNORECASE)
# Covers £, $, €, ¥, ₹, replacement char  (common UTF-8 artifact for £ in this CSV), Rs/INR/USD/GBP/EUR
MONEY_RE = re.compile(
    r"(?:[£$€¥₹\ufffd]\s*\d[\d,]*(?:\.\d{1,2})?)"
    r"|(?:\b(?:rs\.?|inr|usd|gbp|eur)\s*\d[\d,]*(?:\.\d{1,2})?)"
    r"|(?:\b\d[\d,]*(?:\.\d{1,2})?\s*(?:usd|gbp|eur|inr|rs\.?|dollars?|pounds?|euros?|quid|pence|cents?)\b)",
    re.IGNORECASE,
)
# International & local phone numbers (7+ digits with optional separators/country code)
PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?\d[\d\s\-().]{6,}\d)(?!\w)"
)
# Any remaining standalone or embedded digit sequences
NUM_RE = re.compile(r"\d+(?:[.,]\d+)?")
# Safety check pattern: detect any remaining raw phone-like sequence (7+ consecutive digits)
RAW_PHONE_CHECK_RE = re.compile(r"(?:\d[\s\-().]*){7,}")


def anonymize_text(text: str) -> str:
    """Replace URLs -> URL, emails -> URL/email token, currency/amounts -> MONEY,
    and phone numbers / numeric tokens -> NUM.  Preserves word order and punctuation spacing."""
    if not isinstance(text, str):
        return ""
    s = text.strip()
    # Fix common replacement-char artifact when immediately before digits (e.g., 305.96 -> MONEY)
    s = URL_RE.sub(" URL ", s)
    s = EMAIL_RE.sub(" URL ", s)
    s = MONEY_RE.sub(" MONEY ", s)
    s = PHONE_RE.sub(" NUM ", s)
    s = NUM_RE.sub(" NUM ", s)
    # Collapse repeated whitespace
    s = re.sub(r"\s+", " ", s).strip()
    return s


def normalize_for_dedup(text: str) -> str:
    """Canonical lowercase key used strictly for duplicate detection before splitting."""
    s = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return re.sub(r"\s+", " ", s).strip()


def load_raw_dataset(csv_path: str = DEFAULT_CSV_PATH) -> pd.DataFrame:
    """Load Dataset_5971.csv and normalize label casing."""
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    required = {"LABEL", "TEXT"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing required columns: {missing}")
    df = df.copy()
    df["label_norm"] = df["LABEL"].astype(str).str.strip().str.lower()
    df["TEXT"] = df["TEXT"].astype(str)
    return df


def load_spam_probe(csv_path: str = DEFAULT_CSV_PATH) -> pd.DataFrame:
    """Return held-out `spam` messages (never used in train/val/test) for exploratory probing."""
    raw = load_raw_dataset(csv_path)
    spam_df = raw[raw["label_norm"] == "spam"].copy().reset_index(drop=True)
    spam_df["text_clean"] = spam_df["TEXT"].apply(anonymize_text)
    return spam_df


def prepare_binary_dataset(csv_path: str = DEFAULT_CSV_PATH) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Load real ham/smishing rows, anonymize, deduplicate (exact + anonymized template),
    and assert zero raw phone numbers remain.

    Returns (clean_df, stats_dict).
    """
    raw = load_raw_dataset(csv_path)
    stats: Dict[str, int] = {
        "raw_total": int(len(raw)),
        "raw_ham": int((raw["label_norm"] == "ham").sum()),
        "raw_smishing": int((raw["label_norm"] == "smishing").sum()),
        "raw_spam_excluded": int((raw["label_norm"] == "spam").sum()),
    }

    df = raw[raw["label_norm"].isin(["ham", "smishing"])].copy()
    df["y"] = (df["label_norm"] == "smishing").astype(int)
    stats["binary_before_dedup"] = int(len(df))

    # 1. Remove exact raw text duplicates
    df["raw_key"] = df["TEXT"].str.strip().str.lower().str.replace(r"\s+", " ", regex=True)
    before = len(df)
    df = df.drop_duplicates(subset=["raw_key"], keep="first")
    stats["removed_exact_dupes"] = int(before - len(df))

    # 2. Anonymize text BEFORE near-duplicate template grouping
    df["text_clean"] = df["TEXT"].apply(anonymize_text)
    # Drop any empty rows after cleaning
    df = df[df["text_clean"].str.len() > 0].copy()

    # 3. Group/remove near-duplicates that collapse to the same anonymized template
    #    (catches smishing campaigns differing only by tracking URL or phone number)
    df["dedup_key"] = df["text_clean"].apply(normalize_for_dedup)
    # Guard against any conflicting labels on identical anonymized text: keep smishing if conflict
    conflict_count = int((df.groupby("dedup_key")["y"].nunique() > 1).sum())
    stats["template_label_conflicts"] = conflict_count
    if conflict_count > 0:
        df = df.sort_values("y", ascending=False)

    before = len(df)
    df = df.drop_duplicates(subset=["dedup_key"], keep="first")
    stats["removed_anonymized_dupes"] = int(before - len(df))

    # 4. Assert zero raw phone numbers remain in anonymized text
    leaked_phones = df["text_clean"].apply(lambda s: bool(RAW_PHONE_CHECK_RE.search(s))).sum()
    assert leaked_phones == 0, f"Anonymization failed: {leaked_phones} rows still contain phone-like numbers!"
    stats["remaining_raw_phones"] = int(leaked_phones)

    df = df[["text_clean", "TEXT", "y", "label_norm"]].rename(
        columns={"text_clean": "text", "TEXT": "text_raw", "label_norm": "label"}
    ).reset_index(drop=True)

    stats["final_total"] = int(len(df))
    stats["final_ham"] = int((df["y"] == 0).sum())
    stats["final_smishing"] = int((df["y"] == 1).sum())
    return df, stats


def split_dataset(
    df: pd.DataFrame,
    seed: int = SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified 70 / 15 / 15 train / validation / test split with fixed seed."""
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        stratify=df["y"],
        random_state=seed,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df["y"],
        random_state=seed,
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


if __name__ == "__main__":
    clean_df, st_info = prepare_binary_dataset()
    tr, va, te = split_dataset(clean_df)
    print("Dataset stats:", st_info)
    print(f"Splits: train={len(tr)} ({tr['y'].mean():.2%} smish), "
          f"val={len(va)} ({va['y'].mean():.2%} smish), "
          f"test={len(te)} ({te['y'].mean():.2%} smish)")
    print("\nOverlap checks:")
    print("  train ∩ val:", len(set(tr["text"]) & set(va["text"])))
    print("  train ∩ test:", len(set(tr["text"]) & set(te["text"])))
    print("  val ∩ test:", len(set(va["text"]) & set(te["text"])))
