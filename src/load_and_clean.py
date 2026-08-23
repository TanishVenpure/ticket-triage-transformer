import re
import pandas as pd
from pathlib import Path

RAW_PATH = Path("data/raw/multilingual_tickets.csv")
OUT_PATH = Path("data/processed/tickets_clean.csv")
REPORT_PATH = Path("data/processed/cleaning_report.md")


def load_raw(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"Loaded {len(df):,} rows, {len(df.columns)} columns")
    print("Columns:", list(df.columns))
    return df


def filter_english(df: pd.DataFrame, lang_col: str = "language") -> pd.DataFrame:
    """Keep only English-language tickets. Adjust lang_col name if the
    actual column differs — check df.columns after first load."""
    if lang_col not in df.columns:
        print(f"WARNING: '{lang_col}' column not found, skipping language filter. "
              f"Available columns: {list(df.columns)}")
        return df

    before = len(df)
    df = df[df[lang_col].str.lower().isin(["en", "english"])].copy()
    print(f"Filtered to English: {before:,} -> {len(df):,} rows")
    return df


def basic_clean_text(text: str) -> str:
    """Light cleaning — don't over-clean, transformers handle raw text well.
    Just strip obvious junk (HTML tags, excessive whitespace, boilerplate)."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"<[^>]+>", " ", text)          # strip HTML tags
    text = re.sub(r"http\S+|www\.\S+", " ", text)  # strip URLs
    text = re.sub(r"\s+", " ", text).strip()        # collapse whitespace
    return text


def combine_subject_body(df: pd.DataFrame, subject_col: str, body_col: str) -> pd.Series:
    """Combine subject + body into one text field for the model input."""
    subj = df[subject_col].fillna("").astype(str)
    body = df[body_col].fillna("").astype(str)
    return (subj + ". " + body).str.strip()


def drop_bad_rows(df: pd.DataFrame, text_col: str) -> tuple[pd.DataFrame, dict]:
    """Remove rows that are empty, too short, or too long to be a real ticket.
    Returns cleaned df + a dict of removal counts for the report."""
    stats = {}
    before = len(df)


    df = df[df[text_col].str.len() > 15].copy()
    stats["dropped_too_short"] = before - len(df)
    before = len(df)


    df = df.drop_duplicates(subset=[text_col])
    stats["dropped_duplicates"] = before - len(df)
    before = len(df)

    q99 = df[text_col].str.len().quantile(0.99)
    df = df[df[text_col].str.len() <= q99].copy()
    stats["dropped_length_outliers"] = before - len(df)

    return df, stats


def write_report(stats: dict, final_count: int, path: Path):
    lines = ["# Data Cleaning Report\n"]
    for k, v in stats.items():
        lines.append(f"- {k.replace('_', ' ')}: {v:,}")
    lines.append(f"\n**Final row count: {final_count:,}**\n")
    path.write_text("\n".join(lines))
    print(f"Wrote cleaning report to {path}")


def main():
    df = load_raw(RAW_PATH)


    SUBJECT_COL = "subject"
    BODY_COL = "body"
    LANG_COL = "language"
    CATEGORY_COL = "queue"     
    PRIORITY_COL = "priority"  

    df = filter_english(df, lang_col=LANG_COL)

    df["text"] = combine_subject_body(df, SUBJECT_COL, BODY_COL)
    df["text"] = df["text"].apply(basic_clean_text)

    df, stats = drop_bad_rows(df, text_col="text")

    # keep only the columns we need going forward
    keep_cols = ["text", CATEGORY_COL, PRIORITY_COL]
    keep_cols = [c for c in keep_cols if c in df.columns]
    df_final = df[keep_cols].rename(columns={CATEGORY_COL: "category", PRIORITY_COL: "urgency"})

    df_final = df_final.dropna(subset=["category", "urgency"])

    merge_into_other = ["Human Resources", "General Inquiry"]
    df_final["category"] = df_final["category"].replace(
        {cls: "Other/General" for cls in merge_into_other}
    )

    print("\nCategory distribution:\n", df_final["category"].value_counts())
    print("\nUrgency distribution:\n", df_final["urgency"].value_counts())

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_final.to_csv(OUT_PATH, index=False)
    print(f"\nSaved cleaned dataset to {OUT_PATH} ({len(df_final):,} rows)")

    write_report(stats, len(df_final), REPORT_PATH)


if __name__ == "__main__":
    main()