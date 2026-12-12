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


