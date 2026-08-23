import json
from pathlib import Path

import matplotlib.pyplot as plt

RESULTS_DIR = Path("results")
SUMMARY_PATH = RESULTS_DIR / "finetuned_summary.json"
OUT_PATH = RESULTS_DIR / "training_curves.png"


def main():
    with open(SUMMARY_PATH) as f:
        summary = json.load(f)

    history = summary["history"]
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_cat_f1 = [h["val_cat_macro_f1"] for h in history]
    val_urg_f1 = [h["val_urg_macro_f1"] for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Panel 1: training loss
    axes[0].plot(epochs, train_loss, marker="o", color="#c0392b")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Train Loss")
    axes[0].set_title("Training Loss Over Epochs")
    axes[0].grid(alpha=0.3)

    # Panel 2: validation macro-F1 for both tasks
    axes[1].plot(epochs, val_cat_f1, marker="o", label="Category macro-F1", color="#2980b9")
    axes[1].plot(epochs, val_urg_f1, marker="o", label="Urgency macro-F1", color="#27ae60")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation Macro-F1")
    axes[1].set_title("Validation Performance Over Epochs")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    axes[1].set_ylim(0, 1)

    plt.tight_layout()
    plt.savefig(OUT_PATH, dpi=150)
    plt.close()
    print(f"Saved training curves to {OUT_PATH}")


if __name__ == "__main__":
    main()