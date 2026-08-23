"""
Phase 4b: Accuracy-preservation check.

Runs both the FP32 and INT8 ONNX models on the same held-out test set used
during training, and compares macro-F1 for both tasks. Confirms quantization
didn't meaningfully hurt accuracy before shipping the INT8 model.

Uses the exact same train/val/test split (same RANDOM_STATE, same stratify
column) as train.py, so "test set" here means the same held-out examples
the PyTorch model was originally evaluated on.

Usage:
    python src/check_quantized_accuracy.py
"""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from transformers import AutoTokenizer
import onnxruntime as ort

DATA_PATH = Path("data/processed/tickets_clean.csv")
LABEL_ENCODERS_PATH = Path("models/label_encoders.pkl")
ONNX_FP32_PATH = Path("models/ticket_classifier.onnx")
ONNX_INT8_PATH = Path("models/ticket_classifier_quantized.onnx")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

BASE_MODEL = "distilbert-base-uncased"
MAX_LENGTH = 256
RANDOM_STATE = 42
BATCH_SIZE = 32


def recreate_test_split(df: pd.DataFrame) -> pd.DataFrame:
    """Must exactly match the split logic in train.py so this is a fair,
    apples-to-apples comparison against the original PyTorch test results."""
    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df["category"], random_state=RANDOM_STATE
    )
    _, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["category"], random_state=RANDOM_STATE
    )
    return test_df


def run_inference(session: ort.InferenceSession, texts, tokenizer, batch_size: int = BATCH_SIZE):
    all_cat_preds, all_urg_preds = [], []
    texts = list(texts)

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]
        inputs = tokenizer(
            batch_texts, return_tensors="np", padding="max_length",
            truncation=True, max_length=MAX_LENGTH,
        )
        ort_inputs = {
            "input_ids": inputs["input_ids"].astype(np.int64),
            "attention_mask": inputs["attention_mask"].astype(np.int64),
        }
        cat_logits, urg_logits = session.run(None, ort_inputs)
        all_cat_preds.extend(cat_logits.argmax(axis=1))
        all_urg_preds.extend(urg_logits.argmax(axis=1))

        if (i // batch_size) % 10 == 0:
            print(f"  {i + len(batch_texts)}/{len(texts)} processed")

    return np.array(all_cat_preds), np.array(all_urg_preds)


def main():
    df = pd.read_csv(DATA_PATH)
    with open(LABEL_ENCODERS_PATH, "rb") as f:
        encoders = pickle.load(f)
    cat_encoder, urg_encoder = encoders["category"], encoders["urgency"]

    test_df = recreate_test_split(df)
    test_df = test_df.copy()
    test_df["category_enc"] = cat_encoder.transform(test_df["category"])
    test_df["urgency_enc"] = urg_encoder.transform(test_df["urgency"])
    print(f"Test set: {len(test_df):,} examples (should match your training run's test size)")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    y_cat_true = test_df["category_enc"].values
    y_urg_true = test_df["urgency_enc"].values

    print("\nRunning FP32 ONNX inference...")
    fp32_session = ort.InferenceSession(str(ONNX_FP32_PATH), providers=["CPUExecutionProvider"])
    fp32_cat_preds, fp32_urg_preds = run_inference(fp32_session, test_df["text"], tokenizer)

    print("\nRunning INT8 (quantized) ONNX inference...")
    int8_session = ort.InferenceSession(str(ONNX_INT8_PATH), providers=["CPUExecutionProvider"])
    int8_cat_preds, int8_urg_preds = run_inference(int8_session, test_df["text"], tokenizer)

    fp32_cat_f1 = f1_score(y_cat_true, fp32_cat_preds, average="macro")
    fp32_urg_f1 = f1_score(y_urg_true, fp32_urg_preds, average="macro")
    int8_cat_f1 = f1_score(y_cat_true, int8_cat_preds, average="macro")
    int8_urg_f1 = f1_score(y_urg_true, int8_urg_preds, average="macro")

    # How often do FP32 and INT8 actually agree with each other, prediction-by-prediction?
    cat_agreement = (fp32_cat_preds == int8_cat_preds).mean()
    urg_agreement = (fp32_urg_preds == int8_urg_preds).mean()

    print("\n" + "=" * 60)
    print("  QUANTIZATION ACCURACY CHECK")
    print("=" * 60)
    print(f"{'Metric':<25}{'FP32':<12}{'INT8':<12}{'Delta':<10}")
    print(f"{'Category macro-F1':<25}{fp32_cat_f1:<12.4f}{int8_cat_f1:<12.4f}{int8_cat_f1 - fp32_cat_f1:+.4f}")
    print(f"{'Urgency macro-F1':<25}{fp32_urg_f1:<12.4f}{int8_urg_f1:<12.4f}{int8_urg_f1 - fp32_urg_f1:+.4f}")
    print(f"\nPrediction agreement (FP32 vs INT8):")
    print(f"  Category: {cat_agreement*100:.1f}% of predictions identical")
    print(f"  Urgency:  {urg_agreement*100:.1f}% of predictions identical")

    report = {
        "fp32_category_macro_f1": fp32_cat_f1,
        "int8_category_macro_f1": int8_cat_f1,
        "fp32_urgency_macro_f1": fp32_urg_f1,
        "int8_urgency_macro_f1": int8_urg_f1,
        "category_prediction_agreement": cat_agreement,
        "urgency_prediction_agreement": urg_agreement,
    }
    with open(RESULTS_DIR / "quantization_accuracy_check.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved report to {RESULTS_DIR / 'quantization_accuracy_check.json'}")


if __name__ == "__main__":
    main()