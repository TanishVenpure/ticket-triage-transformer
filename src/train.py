"""
Phase 3: Fine-tune the multi-task ticket classifier (base model set via BASE_MODEL below).

Custom training loop (not HF Trainer) so we can track both task losses
separately and combine them with a weighted sum.

Usage:
    python src/train.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
import matplotlib.pyplot as plt
import seaborn as sns

from model import TicketClassifier
from dataset import TicketDataset

DATA_PATH = Path("data/processed/tickets_clean.csv")
RESULTS_DIR = Path("results")
MODELS_DIR = Path("models")
RESULTS_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
BASE_MODEL = "roberta-base"   # swap back to "distilbert-base-uncased" to compare
MAX_LENGTH = 256
BATCH_SIZE = 16               # drop to 8 if roberta-base runs out of GPU memory
EPOCHS = 15
LR = 3e-5                     # your best DistilBERT LR — good starting point for RoBERTa too
URGENCY_LOSS_WEIGHT = 1.0    # weight for urgency loss in the combined loss
CATEGORY_LOSS_WEIGHT = 1.0   # weight for category loss in the combined loss
EARLY_STOPPING_PATIENCE = 2  # stop if val macro-F1 doesn't improve for N epochs

# Tag used in every saved filename so different base-model runs never overwrite
# each other. Change this whenever BASE_MODEL changes.
RUN_NAME = BASE_MODEL.replace("/", "-")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


def load_and_encode_labels(df: pd.DataFrame):
    cat_encoder = LabelEncoder()
    urg_encoder = LabelEncoder()
    df["category_enc"] = cat_encoder.fit_transform(df["category"])
    df["urgency_enc"] = urg_encoder.fit_transform(df["urgency"])
    return df, cat_encoder, urg_encoder


def get_class_weights(labels_encoded, n_classes) -> torch.Tensor:
    classes = np.arange(n_classes)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=labels_encoded)
    return torch.tensor(weights, dtype=torch.float)


def run_epoch(model, dataloader, optimizer, scheduler, cat_loss_fn, urg_loss_fn, train: bool):
    model.train() if train else model.eval()
    total_loss, total_cat_loss, total_urg_loss = 0.0, 0.0, 0.0

    with torch.set_grad_enabled(train):
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            category_label = batch["category_label"].to(device)
            urgency_label = batch["urgency_label"].to(device)

            category_logits, urgency_logits = model(input_ids, attention_mask)

            cat_loss = cat_loss_fn(category_logits, category_label)
            urg_loss = urg_loss_fn(urgency_logits, urgency_label)
            loss = CATEGORY_LOSS_WEIGHT * cat_loss + URGENCY_LOSS_WEIGHT * urg_loss

            if train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()

            total_loss += loss.item()
            total_cat_loss += cat_loss.item()
            total_urg_loss += urg_loss.item()

    n = len(dataloader)
    return total_loss / n, total_cat_loss / n, total_urg_loss / n


@torch.no_grad()
def evaluate(model, dataloader):
    model.eval()
    all_cat_preds, all_cat_labels = [], []
    all_urg_preds, all_urg_labels = [], []

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        category_label = batch["category_label"]
        urgency_label = batch["urgency_label"]

        category_logits, urgency_logits = model(input_ids, attention_mask)

        all_cat_preds.extend(category_logits.argmax(dim=1).cpu().numpy())
        all_cat_labels.extend(category_label.numpy())
        all_urg_preds.extend(urgency_logits.argmax(dim=1).cpu().numpy())
        all_urg_labels.extend(urgency_label.numpy())

    cat_macro_f1 = f1_score(all_cat_labels, all_cat_preds, average="macro")
    urg_macro_f1 = f1_score(all_urg_labels, all_urg_preds, average="macro")

    return {
        "cat_macro_f1": cat_macro_f1,
        "urg_macro_f1": urg_macro_f1,
        "cat_preds": all_cat_preds,
        "cat_labels": all_cat_labels,
        "urg_preds": all_urg_preds,
        "urg_labels": all_urg_labels,
    }


def save_confusion_matrix(labels, preds, class_names, title, path):
    cm = confusion_matrix(labels, preds, labels=list(range(len(class_names))))
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(title)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved confusion matrix to {path}")


def main():
    df = pd.read_csv(DATA_PATH)
    df, cat_encoder, urg_encoder = load_and_encode_labels(df)
    n_categories = len(cat_encoder.classes_)
    n_urgency = len(urg_encoder.classes_)
    print(f"Categories ({n_categories}): {list(cat_encoder.classes_)}")
    print(f"Urgency ({n_urgency}): {list(urg_encoder.classes_)}")

    # Same 70/15/15 split logic as the baseline, stratified on category
    # (the more granular label) so both tasks get reasonable class coverage.
    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df["category"], random_state=RANDOM_STATE
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["category"], random_state=RANDOM_STATE
    )
    print(f"train={len(train_df):,}  val={len(val_df):,}  test={len(test_df):,}")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    train_ds = TicketDataset(train_df["text"], train_df["category_enc"], train_df["urgency_enc"], tokenizer, MAX_LENGTH)
    val_ds = TicketDataset(val_df["text"], val_df["category_enc"], val_df["urgency_enc"], tokenizer, MAX_LENGTH)
    test_ds = TicketDataset(test_df["text"], test_df["category_enc"], test_df["urgency_enc"], tokenizer, MAX_LENGTH)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE * 2, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE * 2, shuffle=False)

    model = TicketClassifier(n_categories, n_urgency, BASE_MODEL).to(device)

    cat_weights = get_class_weights(train_df["category_enc"].values, n_categories).to(device)
    urg_weights = get_class_weights(train_df["urgency_enc"].values, n_urgency).to(device)
    cat_loss_fn = nn.CrossEntropyLoss(weight=cat_weights)
    urg_loss_fn = nn.CrossEntropyLoss(weight=urg_weights)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )

    best_val_f1 = -1.0
    epochs_no_improve = 0
    history = []

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_cat_loss, train_urg_loss = run_epoch(
            model, train_loader, optimizer, scheduler, cat_loss_fn, urg_loss_fn, train=True
        )
        val_metrics = evaluate(model, val_loader)
        avg_val_f1 = (val_metrics["cat_macro_f1"] + val_metrics["urg_macro_f1"]) / 2

        print(f"\nEpoch {epoch}/{EPOCHS}")
        print(f"  train_loss={train_loss:.4f} (cat={train_cat_loss:.4f} urg={train_urg_loss:.4f})")
        print(f"  val_cat_macro_f1={val_metrics['cat_macro_f1']:.4f}  val_urg_macro_f1={val_metrics['urg_macro_f1']:.4f}")

        history.append({
            "epoch": epoch, "train_loss": train_loss,
            "val_cat_macro_f1": val_metrics["cat_macro_f1"],
            "val_urg_macro_f1": val_metrics["urg_macro_f1"],
        })

        if avg_val_f1 > best_val_f1:
            best_val_f1 = avg_val_f1
            epochs_no_improve = 0
            torch.save(model.state_dict(), MODELS_DIR / f"ticket_classifier_{RUN_NAME}_best.pt")
            print("  -> new best model saved")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= EARLY_STOPPING_PATIENCE:
                print(f"  Early stopping (no improvement for {EARLY_STOPPING_PATIENCE} epochs)")
                break

    # Load best checkpoint before final test evaluation
    model.load_state_dict(torch.load(MODELS_DIR / f"ticket_classifier_{RUN_NAME}_best.pt"))
    test_metrics = evaluate(model, test_loader)

    print("\n" + "=" * 70)
    print("  FINAL TEST RESULTS")
    print("=" * 70)
    print(f"Category macro-F1: {test_metrics['cat_macro_f1']:.4f}")
    print(f"Urgency macro-F1:  {test_metrics['urg_macro_f1']:.4f}")

    print("\nCategory report:\n", classification_report(
        test_metrics["cat_labels"], test_metrics["cat_preds"],
        target_names=cat_encoder.classes_, zero_division=0
    ))
    print("\nUrgency report:\n", classification_report(
        test_metrics["urg_labels"], test_metrics["urg_preds"],
        target_names=urg_encoder.classes_, zero_division=0
    ))

    save_confusion_matrix(
        test_metrics["cat_labels"], test_metrics["cat_preds"], cat_encoder.classes_,
        f"Fine-tuned {BASE_MODEL} — Category", RESULTS_DIR / f"finetuned_confusion_matrix_category_{RUN_NAME}.png"
    )
    save_confusion_matrix(
        test_metrics["urg_labels"], test_metrics["urg_preds"], urg_encoder.classes_,
        f"Fine-tuned {BASE_MODEL} — Urgency", RESULTS_DIR / f"finetuned_confusion_matrix_urgency_{RUN_NAME}.png"
    )

    # Save label encoders (needed at inference time to map predictions back to strings)
    import pickle
    with open(MODELS_DIR / f"label_encoders_{RUN_NAME}.pkl", "wb") as f:
        pickle.dump({"category": cat_encoder, "urgency": urg_encoder}, f)

    with open(RESULTS_DIR / f"finetuned_summary_{RUN_NAME}.json", "w") as f:
        json.dump({
            "test_category_macro_f1": test_metrics["cat_macro_f1"],
            "test_urgency_macro_f1": test_metrics["urg_macro_f1"],
            "history": history,
        }, f, indent=2)

    print(f"\nDone. Best model: models/ticket_classifier_{RUN_NAME}_best.pt")
    print(f"Label encoders: models/label_encoders_{RUN_NAME}.pkl")


if __name__ == "__main__":
    main()