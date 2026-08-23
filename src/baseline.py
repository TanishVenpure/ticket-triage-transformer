import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    f1_score,
    confusion_matrix,
)

DATA_PATH = Path("data/processed/tickets_clean.csv")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df):,} rows")
    return df


def split_data(df: pd.DataFrame, label_col: str):
    """70/15/15 stratified split by the given label column."""
    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df[label_col], random_state=RANDOM_STATE
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df[label_col], random_state=RANDOM_STATE
    )
    print(f"  train={len(train_df):,}  val={len(val_df):,}  test={len(test_df):,}")
    return train_df, val_df, test_df


def train_and_eval(df: pd.DataFrame, label_col: str, tag: str) -> dict:
    print(f"\n{'='*70}\n  {label_col.upper()} MODEL\n{'='*70}")

    train_df, val_df, test_df = split_data(df, label_col)

    # Fit TF-IDF on train only (never fit on val/test — avoids leakage)
    vectorizer = TfidfVectorizer(
        max_features=20000,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
    )
    X_train = vectorizer.fit_transform(train_df["text"])
    X_val = vectorizer.transform(val_df["text"])
    X_test = vectorizer.transform(test_df["text"])

    y_train = train_df[label_col]
    y_val = val_df[label_col]
    y_test = test_df[label_col]

    # class_weight='balanced' compensates for the imbalance we found in EDA
    clf = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    clf.fit(X_train, y_train)

    # Validation metrics (use these to catch overfitting before touching test set)
    val_preds = clf.predict(X_val)
    val_macro_f1 = f1_score(y_val, val_preds, average="macro")
    print(f"\nValidation macro-F1: {val_macro_f1:.4f}")

    # Final test set metrics — only look at this once, at the end
    test_preds = clf.predict(X_test)
    test_macro_f1 = f1_score(y_test, test_preds, average="macro")
    test_weighted_f1 = f1_score(y_test, test_preds, average="weighted")

    print(f"\nTest macro-F1:    {test_macro_f1:.4f}")
    print(f"Test weighted-F1: {test_weighted_f1:.4f}")
    print("\nPer-class report:\n")
    report = classification_report(y_test, test_preds, zero_division=0)
    print(report)

    # Confusion matrix -> saved as an image for the README / error analysis
    labels_sorted = sorted(y_test.unique())
    cm = confusion_matrix(y_test, test_preds, labels=labels_sorted)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=labels_sorted, yticklabels=labels_sorted,
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Baseline Confusion Matrix — {label_col}")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    cm_path = RESULTS_DIR / f"baseline_confusion_matrix_{tag}.png"
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"Saved confusion matrix to {cm_path}")

    # Save misclassified examples for the error-analysis section of the README
    test_df = test_df.copy()
    test_df["predicted"] = test_preds
    misclassified = test_df[test_df[label_col] != test_df["predicted"]]
    misclassified_sample = misclassified.sample(
        min(15, len(misclassified)), random_state=RANDOM_STATE
    )[["text", label_col, "predicted"]]
    misclassified_path = RESULTS_DIR / f"baseline_misclassified_{tag}.csv"
    misclassified_sample.to_csv(misclassified_path, index=False)
    print(f"Saved {len(misclassified_sample)} misclassified examples to {misclassified_path}")

    return {
        "label": label_col,
        "val_macro_f1": val_macro_f1,
        "test_macro_f1": test_macro_f1,
        "test_weighted_f1": test_weighted_f1,
        "classification_report": report,
    }


def main():
    df = load_data()

    results = {}
    results["category"] = train_and_eval(df, "category", tag="category")
    results["urgency"] = train_and_eval(df, "urgency", tag="urgency")

    # Save a combined summary for quick reference / README table
    summary_path = RESULTS_DIR / "baseline_summary.json"
    with open(summary_path, "w") as f:
        json.dump(
            {
                k: {
                    "val_macro_f1": v["val_macro_f1"],
                    "test_macro_f1": v["test_macro_f1"],
                    "test_weighted_f1": v["test_weighted_f1"],
                }
                for k, v in results.items()
            },
            f,
            indent=2,
        )
    print(f"\nSaved summary to {summary_path}")

    print("\n" + "=" * 70)
    print("  BASELINE SUMMARY (record these — this is your comparison table)")
    print("=" * 70)
    for k, v in results.items():
        print(f"{k:12s}  test macro-F1={v['test_macro_f1']:.4f}  test weighted-F1={v['test_weighted_f1']:.4f}")


if __name__ == "__main__":
    main()