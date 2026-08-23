"""
Confidence calibration via temperature scaling.

Softmax confidence from a raw neural net is typically overconfident and not
a true probability. Temperature scaling fits a single scalar T per task on
the held-out VALIDATION set (never the test set — that would leak) that
divides the logits before softmax: softmax(logits / T). T is fit by
minimizing negative log-likelihood, which pulls overconfident predictions
back toward their true accuracy without changing which class wins (argmax
is unaffected by T > 0, so this never changes predictions/F1 — only confidence).

Usage:
    python src/calibrate.py
"""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from scipy.optimize import minimize_scalar
from transformers import AutoTokenizer
import onnxruntime as ort

DATA_PATH = Path("data/processed/tickets_clean.csv")
LABEL_ENCODERS_PATH = Path("models/label_encoders.pkl")
ONNX_MODEL_PATH = Path("models/ticket_classifier.onnx")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

BASE_MODEL = "distilbert-base-uncased"
MAX_LENGTH = 256
RANDOM_STATE = 42
BATCH_SIZE = 32


def recreate_val_split(df: pd.DataFrame) -> pd.DataFrame:
    """Must exactly match train.py's split so this is the same validation
    set the model never trained on."""
    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df["category"], random_state=RANDOM_STATE
    )
    val_df, _ = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["category"], random_state=RANDOM_STATE
    )
    return val_df


def get_logits(session, texts, tokenizer, batch_size=BATCH_SIZE):
    all_cat_logits, all_urg_logits = [], []
    texts = list(texts)
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        inputs = tokenizer(batch, return_tensors="np", padding="max_length",
                            truncation=True, max_length=MAX_LENGTH)
        ort_inputs = {
            "input_ids": inputs["input_ids"].astype(np.int64),
            "attention_mask": inputs["attention_mask"].astype(np.int64),
        }
        cat_logits, urg_logits = session.run(None, ort_inputs)
        all_cat_logits.append(cat_logits)
        all_urg_logits.append(urg_logits)
    return np.concatenate(all_cat_logits), np.concatenate(all_urg_logits)


def softmax(logits, T=1.0):
    z = logits / T
    z = z - z.max(axis=1, keepdims=True)
    exp = np.exp(z)
    return exp / exp.sum(axis=1, keepdims=True)


def nll_for_temperature(T, logits, labels):
    if T <= 0:
        return 1e6
    probs = softmax(logits, T)
    true_probs = probs[np.arange(len(labels)), labels]
    true_probs = np.clip(true_probs, 1e-12, 1.0)
    return -np.log(true_probs).mean()


def fit_temperature(logits, labels) -> float:
    result = minimize_scalar(
        nll_for_temperature, bounds=(0.05, 10.0), method="bounded",
        args=(logits, labels),
    )
    return float(result.x)


def expected_calibration_error(probs, labels, n_bins=10) -> float:
    """Standard ECE metric: average gap between confidence and actual accuracy,
    bucketed into confidence bins. Lower is better (0 = perfectly calibrated)."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct = (predictions == labels).astype(float)

    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confidences > bins[i]) & (confidences <= bins[i + 1])
        if mask.sum() == 0:
            continue
        bin_confidence = confidences[mask].mean()
        bin_accuracy = correct[mask].mean()
        ece += (mask.sum() / len(labels)) * abs(bin_confidence - bin_accuracy)
    return float(ece)


def main():
    df = pd.read_csv(DATA_PATH)
    with open(LABEL_ENCODERS_PATH, "rb") as f:
        encoders = pickle.load(f)
    cat_encoder, urg_encoder = encoders["category"], encoders["urgency"]

    val_df = recreate_val_split(df)
    val_df = val_df.copy()
    val_df["category_enc"] = cat_encoder.transform(val_df["category"])
    val_df["urgency_enc"] = urg_encoder.transform(val_df["urgency"])
    print(f"Validation set: {len(val_df):,} examples")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    session = ort.InferenceSession(str(ONNX_MODEL_PATH), providers=["CPUExecutionProvider"])

    print("Running inference on validation set to collect logits...")
    cat_logits, urg_logits = get_logits(session, val_df["text"], tokenizer)
    cat_labels = val_df["category_enc"].values
    urg_labels = val_df["urgency_enc"].values

    print("\nFitting temperature for category head...")
    T_category = fit_temperature(cat_logits, cat_labels)
    print(f"  T_category = {T_category:.3f}")

    print("Fitting temperature for urgency head...")
    T_urgency = fit_temperature(urg_logits, urg_labels)
    print(f"  T_urgency = {T_urgency:.3f}")

    # Report calibration quality before vs after, using ECE
    ece_cat_before = expected_calibration_error(softmax(cat_logits, 1.0), cat_labels)
    ece_cat_after = expected_calibration_error(softmax(cat_logits, T_category), cat_labels)
    ece_urg_before = expected_calibration_error(softmax(urg_logits, 1.0), urg_labels)
    ece_urg_after = expected_calibration_error(softmax(urg_logits, T_urgency), urg_labels)

    print("\n" + "=" * 60)
    print("  CALIBRATION RESULTS (Expected Calibration Error, lower=better)")
    print("=" * 60)
    print(f"{'Task':<12}{'Before (T=1)':<15}{'After':<15}{'Temperature':<10}")
    print(f"{'Category':<12}{ece_cat_before:<15.4f}{ece_cat_after:<15.4f}{T_category:<10.3f}")
    print(f"{'Urgency':<12}{ece_urg_before:<15.4f}{ece_urg_after:<15.4f}{T_urgency:<10.3f}")

    with open(RESULTS_DIR / "calibration.json", "w") as f:
        json.dump({
            "T_category": T_category,
            "T_urgency": T_urgency,
            "ece_category_before": ece_cat_before,
            "ece_category_after": ece_cat_after,
            "ece_urgency_before": ece_urg_before,
            "ece_urgency_after": ece_urg_after,
        }, f, indent=2)
    print(f"\nSaved to {RESULTS_DIR / 'calibration.json'}")
    print("Copy this file's values into app/inference.py's TEMPERATURE_CATEGORY / TEMPERATURE_URGENCY.")


if __name__ == "__main__":
    main()