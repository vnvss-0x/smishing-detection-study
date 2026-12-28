# Smishing Detection Study (Lab 04 — Phish or Legit?)

A reproducible NLP benchmark comparing four binary classification models for SMS phishing (*smishing*) detection on real-world data, paired with an interactive Streamlit app for live inspection and word-level explainability.

## Dataset

- **Real dataset:** Mishra & Soni (2022), *SMS Phishing Dataset for Machine Learning and Pattern Recognition* (Mendeley Data, DOI: `10.17632/f45bkkt8pr.1`, CC BY 4.0) — stored at `data/Dataset_5971.csv`.
- **Preprocessing (`src/data.py`):**
  - Excludes `spam` rows from train/val/test (kept separately as an out-of-distribution probe).
  - Anonymizes URLs/emails (`URL`), currency/amounts (`MONEY`), and phone numbers/numeric tokens (`NUM`).
  - Removes exact and anonymized near-duplicate templates before splitting to prevent data leakage.
  - Stratified `70 / 15 / 15` split (`seed=42`): **3,690 train / 791 validation / 791 test** messages (5,272 unique total: 4,826 ham, 446 smishing).
- **Baseline synthetic data:** `data/make_data.py` and `data/messages.csv` retain the earlier synthetic TF-IDF baseline (`src/pipeline.py`, `src/evaluate.py`).

## Models

All feature extractors (`TfidfVectorizer` and `WordVocab`) are fitted strictly on the training split. Decision thresholds are tuned on the validation set to maximize the **F2-score** (weighting recall 4x over precision).

| Model | Architecture | Threshold | Precision | Recall | F1 | PR-AUC | Brier |
|---|---|---|---|---|---|---|---|
| Logistic Regression | TF-IDF (word 1–2 grams, 5k) + L2 LR | 0.180 | 0.970 | 0.970 | 0.970 | 0.998 | 0.0082 |
| MLP | TF-IDF (5k) → Dense(128) → Dropout(0.5) → Sigmoid | 0.146 | 0.985 | 0.985 | 0.985 | 0.993 | 0.0033 |
| SimpleRNN | Embedding(64) → Bi-SimpleRNN(64) → Sigmoid | 0.378 | 0.985 | 0.934 | 0.959 | 0.983 | 0.0065 |
| BI-LSTM | Embedding(64) → Bi-LSTM(64) → Sigmoid | 0.297 | 0.994 | 0.940 | 0.966 | 0.987 | 0.0056 |

*Neural models report mean metrics across 5 seeds (`42–46`); LR is deterministic.*

## Project Structure

```text
.
├── app.py                    # Interactive Streamlit UI (4 models + explainability)
├── requirements.txt          # Python dependencies
├── data/
│   ├── Dataset_5971.csv      # Real Mendeley SMS phishing dataset
│   ├── make_data.py          # Synthetic SMS data generator (initial baseline)
│   └── messages.csv          # Generated synthetic messages
├── src/
│   ├── data.py               # Anonymization, deduplication, stratified splitting
│   ├── models.py             # WordVocab, TF-IDF/LR, MLP, SimpleRNN, BI-LSTM + explainers
│   ├── train_and_eval.py     # End-to-end training, F2 tuning, plots, word-order study
│   ├── pipeline.py           # Earlier synthetic baseline pipeline
│   └── evaluate.py           # Earlier synthetic baseline evaluation
├── artifacts/                # Saved models, vectorizer, vocab, splits, thresholds
└── results/                  # Metrics JSON, failure analysis, and evaluation charts
```

## Quickstart

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the full training and evaluation pipeline:

```bash
python -m src.train_and_eval
```

Launch the interactive Streamlit app:

```bash
streamlit run app.py
```

## Notes

- This project is intended as a human-in-the-loop educational study and should not be used to block messages automatically.
