import pandas as pd
from pathlib import Path



DATA_PATH = Path("data/processed/tickets_clean.csv")

LABELS_TO_CHECK = [
    "Technical Support",
    "IT Support",
    "Product Support"
]

SAMPLES_PER_LABEL = 15
RANDOM_STATE = 42

OUTPUT_PATH = Path(
    "data/processed/support_label_samples.csv"
)



def load_data(path: Path) -> pd.DataFrame:

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path.resolve()}"
        )

    df = pd.read_csv(path)

    print(f"Loaded {len(df):,} tickets")
    print(f"Columns: {list(df.columns)}")

    return df


def inspect_labels(df: pd.DataFrame):

    print("\nAvailable category labels:")
    print("-" * 40)

    print(
        df["category"]
        .value_counts()
        .to_string()
    )

    print("\n")



def sample_labels(
    df: pd.DataFrame,
    labels: list[str],
    samples_per_label: int = 15
) -> pd.DataFrame:

    sampled_groups = []

    for label in labels:

        label_df = df[
            df["category"].astype(str).str.strip().str.lower()
            == label.lower()
        ]

        print(
            f"{label}: {len(label_df):,} tickets available"
        )

        if len(label_df) == 0:
            print(
                f"WARNING: No tickets found for '{label}'"
            )
            continue

        n = min(samples_per_label, len(label_df))

        sample = label_df.sample(
            n=n,
            random_state=RANDOM_STATE
        ).copy()

        sampled_groups.append(sample)

    if not sampled_groups:
        raise ValueError(
            "None of the requested labels were found."
        )

    return pd.concat(
        sampled_groups,
        ignore_index=True
    )

def display_samples(samples: pd.DataFrame):

    pd.set_option(
        "display.max_colwidth",
        500
    )

    pd.set_option(
        "display.width",
        200
    )

    for label in LABELS_TO_CHECK:

        label_samples = samples[
            samples["category"].str.lower()
            == label.lower()
        ]

        if label_samples.empty:
            continue

        print("\n")
        print("=" * 100)
        print(f"  {label.upper()}")
        print("=" * 100)

        for i, (_, row) in enumerate(
            label_samples.iterrows(),
            start=1
        ):

            print(f"\n--- Example {i} ---")
            print(f"Urgency: {row.get('urgency', 'N/A')}")
            print(f"Text: {row['text']}")


def save_samples(
    samples: pd.DataFrame,
    path: Path
):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Add a manual-review column
    samples = samples.copy()

    samples["human_review"] = ""
    samples["label_correct"] = ""
    samples["review_notes"] = ""

    samples.to_csv(
        path,
        index=False
    )

    print(
        f"\nSaved samples for manual review to:\n"
        f"{path}"
    )




def main():

    df = load_data(DATA_PATH)

    inspect_labels(df)

    samples = sample_labels(
        df,
        LABELS_TO_CHECK,
        SAMPLES_PER_LABEL
    )

    display_samples(samples)

    save_samples(
        samples,
        OUTPUT_PATH
    )


if __name__ == "__main__":
    main()