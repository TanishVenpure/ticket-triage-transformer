"""
Inference wrapper around the FP32 ONNX ticket classifier.

Loaded once at API startup (not per-request) — model, tokenizer, and label
encoders are all held in memory for the lifetime of the process. Confidence
scores are temperature-scaled using values fit by src/calibrate.py, so
"85% confident" actually means ~85% likely to be correct rather than raw,
overconfident softmax output.
"""

import json
import pickle
from pathlib import Path

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

BASE_MODEL = "distilbert-base-uncased"
MAX_LENGTH = 256

ONNX_MODEL_PATH = Path("models/ticket_classifier.onnx")
LABEL_ENCODERS_PATH = Path("models/label_encoders.pkl")
CALIBRATION_PATH = Path("results/calibration.json")

# Fallback temperatures (no scaling) if calibration.json hasn't been generated
# yet — run src/calibrate.py to produce real fitted values.
DEFAULT_TEMPERATURE = 1.0


class TicketClassifierService:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
        self.session = ort.InferenceSession(
            str(ONNX_MODEL_PATH), providers=["CPUExecutionProvider"]
        )

        with open(LABEL_ENCODERS_PATH, "rb") as f:
            encoders = pickle.load(f)
        self.category_classes = encoders["category"].classes_
        self.urgency_classes = encoders["urgency"].classes_

        self.temperature_category, self.temperature_urgency = self._load_calibration()

    @staticmethod
    def _load_calibration() -> tuple[float, float]:
        if CALIBRATION_PATH.exists():
            with open(CALIBRATION_PATH) as f:
                cal = json.load(f)
            return cal["T_category"], cal["T_urgency"]
        return DEFAULT_TEMPERATURE, DEFAULT_TEMPERATURE

    @staticmethod
    def _softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
        scaled = logits / temperature
        exp = np.exp(scaled - scaled.max(axis=1, keepdims=True))
        return exp / exp.sum(axis=1, keepdims=True)

    def predict(self, texts: list[str]) -> list[dict]:
        """Run inference on a batch of ticket texts. Returns one result dict
        per input, each with predicted category/urgency + confidence scores."""
        inputs = self.tokenizer(
            texts, return_tensors="np", padding="max_length",
            truncation=True, max_length=MAX_LENGTH,
        )
        ort_inputs = {
            "input_ids": inputs["input_ids"].astype(np.int64),
            "attention_mask": inputs["attention_mask"].astype(np.int64),
        }
        cat_logits, urg_logits = self.session.run(None, ort_inputs)

        cat_probs = self._softmax(cat_logits, self.temperature_category)
        urg_probs = self._softmax(urg_logits, self.temperature_urgency)

        cat_pred_idx = cat_probs.argmax(axis=1)
        urg_pred_idx = urg_probs.argmax(axis=1)

        results = []
        for i in range(len(texts)):
            results.append({
                "category": str(self.category_classes[cat_pred_idx[i]]),
                "category_confidence": float(cat_probs[i, cat_pred_idx[i]]),
                "urgency": str(self.urgency_classes[urg_pred_idx[i]]),
                "urgency_confidence": float(urg_probs[i, urg_pred_idx[i]]),
            })
        return results


# Single shared instance, created once when this module is first imported
# (i.e. once at API startup) — not recreated per-request.
classifier_service = TicketClassifierService()