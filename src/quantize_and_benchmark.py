"""
Phase 4: Quantize the final model for serving.

Steps:
  1. Load the trained PyTorch checkpoint (DistilBERT, LR=3e-5 — the chosen final model)
  2. Export to ONNX
  3. Apply dynamic quantization (INT8) to the ONNX model
  4. Benchmark: model size and CPU inference latency, before vs after quantization

Usage:
    python src/quantize_and_benchmark.py

Adjust CHECKPOINT_PATH / LABEL_ENCODERS_PATH below to match your actual
filenames — they depend on which naming convention was active when you
trained the final model (older runs used ticket_classifier_best.pt,
newer runs use ticket_classifier_<model-name>_best.pt).
"""

import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer
import onnx
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType
from onnxruntime.quantization.shape_inference import quant_pre_process

from model import TicketClassifier

# ---- Adjust these two paths to match your actual saved files ----
BASE_MODEL = "distilbert-base-uncased"
CHECKPOINT_PATH = Path("models/ticket_classifier_lr3e5.pt")
LABEL_ENCODERS_PATH = Path("models/label_encoders.pkl")
# -------------------------------------------------------------------

MAX_LENGTH = 256
MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")
MODELS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

ONNX_FP32_PATH = MODELS_DIR / "ticket_classifier.onnx"
ONNX_PREPROCESSED_PATH = MODELS_DIR / "ticket_classifier_preprocessed.onnx"
ONNX_INT8_PATH = MODELS_DIR / "ticket_classifier_quantized.onnx"

N_BENCHMARK_RUNS = 100


def load_pytorch_model():
    with open(LABEL_ENCODERS_PATH, "rb") as f:
        encoders = pickle.load(f)
    n_categories = len(encoders["category"].classes_)
    n_urgency = len(encoders["urgency"].classes_)

    model = TicketClassifier(n_categories, n_urgency, BASE_MODEL)
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location="cpu"))
    model.eval()
    return model, encoders


def export_to_onnx(model, tokenizer):
    dummy_text = "This is a sample support ticket for ONNX export tracing."
    dummy = tokenizer(
        dummy_text, return_tensors="pt", padding="max_length",
        truncation=True, max_length=MAX_LENGTH,
    )

    torch.onnx.export(
        model,
        (dummy["input_ids"], dummy["attention_mask"]),
        str(ONNX_FP32_PATH),
        input_names=["input_ids", "attention_mask"],
        output_names=["category_logits", "urgency_logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size"},
            "attention_mask": {0: "batch_size"},
            "category_logits": {0: "batch_size"},
            "urgency_logits": {0: "batch_size"},
        },
        opset_version=18,
        dynamo=False,  # use the legacy TorchScript-based exporter instead of the
                        # newer dynamo-based one — the dynamo path combined with
                        # an opset downgrade was corrupting output shape metadata
                        # (768 vs 9 mismatch), causing quantization to fail later.
    )
    try:
        onnx.checker.check_model(str(ONNX_FP32_PATH))
    except Exception as e:
        print(f"(Non-fatal) ONNX checker warning: {e}")
    print(f"Exported ONNX model to {ONNX_FP32_PATH}")


def quantize_onnx():
    # Preprocessing (shape inference) is optional — it can improve quantization
    # accuracy slightly, but isn't required for quantize_dynamic to work.
    # We try it, but fall back to quantizing the raw ONNX model directly if
    # it fails, rather than letting the whole pipeline crash on a nice-to-have step.
    preprocessed_ok = False
    try:
        print("Running shape-inference preprocessing (optional)...")
        quant_pre_process(
            input_model=str(ONNX_FP32_PATH),
            output_model_path=str(ONNX_PREPROCESSED_PATH),
            skip_symbolic_shape=True,
        )
        preprocessed_ok = True
    except Exception as e:
        print(f"(Non-fatal) Preprocessing failed, skipping it: {e}")

    quantize_input = str(ONNX_PREPROCESSED_PATH) if preprocessed_ok else str(ONNX_FP32_PATH)
    quantize_dynamic(
        model_input=quantize_input,
        model_output=str(ONNX_INT8_PATH),
        weight_type=QuantType.QInt8,
        per_channel=True,   # quantize each output channel separately — meaningfully
                             # better accuracy than a single scale for the whole tensor
        reduce_range=True,  # avoids int8 overflow/saturation on CPUs without
                             # AVX512-VNNI support — without this, accuracy can
                             # collapse badly on many consumer/laptop CPUs
    )
    print(f"Quantized model saved to {ONNX_INT8_PATH}")


def get_file_size_mb(path: Path) -> float:
    return path.stat().st_size / (1024 * 1024)


def benchmark_onnx(model_path: Path, tokenizer, n_runs: int = N_BENCHMARK_RUNS) -> dict:
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])

    sample_text = (
        "The application keeps crashing when I try to export a report to PDF. "
        "This started after the latest update and is blocking my work."
    )
    inputs = tokenizer(
        sample_text, return_tensors="np", padding="max_length",
        truncation=True, max_length=MAX_LENGTH,
    )
    ort_inputs = {
        "input_ids": inputs["input_ids"].astype(np.int64),
        "attention_mask": inputs["attention_mask"].astype(np.int64),
    }

    # warmup
    for _ in range(10):
        session.run(None, ort_inputs)

    latencies = []
    for _ in range(n_runs):
        start = time.perf_counter()
        session.run(None, ort_inputs)
        latencies.append((time.perf_counter() - start) * 1000)  # ms

    latencies = np.array(latencies)
    return {
        "mean_ms": float(latencies.mean()),
        "p50_ms": float(np.percentile(latencies, 50)),
        "p95_ms": float(np.percentile(latencies, 95)),
        "p99_ms": float(np.percentile(latencies, 99)),
    }


def main():
    print("Loading PyTorch model...")
    model, encoders = load_pytorch_model()
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    print("\nExporting to ONNX...")
    export_to_onnx(model, tokenizer)

    print("\nQuantizing (dynamic INT8)...")
    quantize_onnx()

    # --- Size comparison ---
    pytorch_size = get_file_size_mb(CHECKPOINT_PATH)
    onnx_fp32_size = get_file_size_mb(ONNX_FP32_PATH)
    onnx_int8_size = get_file_size_mb(ONNX_INT8_PATH)

    print("\n" + "=" * 60)
    print("  MODEL SIZE COMPARISON")
    print("=" * 60)
    print(f"PyTorch (.pt):            {pytorch_size:.1f} MB")
    print(f"ONNX FP32:                {onnx_fp32_size:.1f} MB")
    print(f"ONNX INT8 (quantized):    {onnx_int8_size:.1f} MB")
    print(f"Size reduction (FP32->INT8): {(1 - onnx_int8_size/onnx_fp32_size)*100:.1f}%")

    # --- Latency comparison ---
    print("\nBenchmarking ONNX FP32 (this takes a moment)...")
    fp32_latency = benchmark_onnx(ONNX_FP32_PATH, tokenizer)
    print("Benchmarking ONNX INT8...")
    int8_latency = benchmark_onnx(ONNX_INT8_PATH, tokenizer)

    print("\n" + "=" * 60)
    print("  LATENCY COMPARISON (CPU, single request)")
    print("=" * 60)
    print(f"{'Metric':<10}{'FP32 (ms)':<15}{'INT8 (ms)':<15}{'Speedup':<10}")
    for metric in ["mean_ms", "p50_ms", "p95_ms", "p99_ms"]:
        speedup = fp32_latency[metric] / int8_latency[metric]
        print(f"{metric:<10}{fp32_latency[metric]:<15.2f}{int8_latency[metric]:<15.2f}{speedup:<10.2f}x")

    # Save everything to a report file
    report = {
        "size_mb": {
            "pytorch": pytorch_size,
            "onnx_fp32": onnx_fp32_size,
            "onnx_int8": onnx_int8_size,
            "size_reduction_pct": (1 - onnx_int8_size / onnx_fp32_size) * 100,
        },
        "latency_ms": {
            "fp32": fp32_latency,
            "int8": int8_latency,
        },
    }
    with open(RESULTS_DIR / "quantization_benchmark.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved full report to {RESULTS_DIR / 'quantization_benchmark.json'}")


if __name__ == "__main__":
    main()