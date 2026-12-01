"""Data loading, cleaning, and feature-schema utilities for TextLift.

Loads the Women's Clothing E-Commerce Reviews CSV, enforces deliberate
feature exclusions, removes rows missing Review Text so baseline and
text-augmented models share an identical sample, and saves the cleaned
dataset to data/processed/.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

# --- Paths ---
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_PATH = REPO_ROOT / "data" / "raw" / "Womens Clothing E-Commerce Reviews.csv"
DEFAULT_PROCESSED_PATH = REPO_ROOT / "data" / "processed" / "reviews_clean.parquet"

# --- Column Schema ---
TARGET_COL = "recommended_ind"
TEXT_COL = "review_text"
TITLE_COL = "title"
EXCLUDED_TAUTOLOGY_COL = "rating"  # Deliberately excluded from baseline features
RETROSPECTIVE_COL = "positive_feedback_count"  # Judgment-call feature

NUMERIC_BASE_FEATURES = ["age"]
CATEGORICAL_FEATURES = ["division_name", "department_name", "class_name"]

COLUMN_RENAME_MAP = {
    "Clothing ID": "clothing_id",
    "Age": "age",
    "Title": "title",
    "Review Text": "review_text",
    "Rating": "rating",
    "Recommended IND": "recommended_ind",
    "Positive Feedback Count": "positive_feedback_count",
    "Division Name": "division_name",
    "Department Name": "department_name",
    "Class Name": "class_name",
}


def get_structured_feature_names(include_positive_feedback: bool = True) -> list[str]:
    """Return the structured baseline feature list under the chosen framing.

    Args:
        include_positive_feedback: If True, uses the 'retrospective analysis'
            framing (includes Positive Feedback Count). If False, uses the
            'predict at submission time' framing (excludes it because feedback
            accumulates after review submission).

    Returns:
        Ordered list of structured feature column names (Rating always excluded).
    """
    numeric = list(NUMERIC_BASE_FEATURES)
    if include_positive_feedback:
        numeric.append(RETROSPECTIVE_COL)
    return numeric + list(CATEGORICAL_FEATURES)


def load_raw_data(raw_path: Path | str = DEFAULT_RAW_PATH) -> pd.DataFrame:
    """Load the raw Kaggle CSV and drop the unnamed index artifact if present.

    Args:
        raw_path: Path to 'Womens Clothing E-Commerce Reviews.csv'.

    Returns:
        Raw DataFrame with original columns (minus 'Unnamed: 0').

    Raises:
        FileNotFoundError: If the raw CSV does not exist at raw_path.
    """
    path = Path(raw_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {path}. "
            "Download it from Kaggle (nicapotato/womens-ecommerce-clothing-reviews) "
            "and place it in data/raw/."
        )

    df = pd.read_csv(path)
    unnamed_cols = [c for c in df.columns if c.startswith("Unnamed:")]
    if unnamed_cols:
        df = df.drop(columns=unnamed_cols)
    return df


def clean_reviews(
    df: pd.DataFrame,
    drop_missing_text: bool = True,
) -> pd.DataFrame:
    """Clean column names, handle missing values, and enforce dtypes.

    Args:
        df: Raw reviews DataFrame from `load_raw_data`.
        drop_missing_text: If True (default), drops rows with null or
            whitespace-only Review Text so text vs. no-text comparisons use
            the exact same sample.

    Returns:
        Cleaned DataFrame with snake_case columns and reset integer index.
    """
    cleaned = df.rename(columns=COLUMN_RENAME_MAP).copy()

    # Normalize Review Text and drop empty rows for fair text-vs-no-text comparison
    cleaned[TEXT_COL] = cleaned[TEXT_COL].astype("string").str.strip()
    if drop_missing_text:
        valid_mask = cleaned[TEXT_COL].notna() & (cleaned[TEXT_COL] != "")
        cleaned = cleaned.loc[valid_mask].copy()

    # Fill missing titles with empty string and create a combined text helper
    cleaned[TITLE_COL] = cleaned[TITLE_COL].fillna("").astype("string").str.strip()
    cleaned["full_text"] = (
        cleaned[TITLE_COL].where(cleaned[TITLE_COL] == "", cleaned[TITLE_COL] + ". ")
        + cleaned[TEXT_COL].fillna("")
    ).str.strip()

    # Fill the 14 missing taxonomy values with 'Unknown' rather than dropping rows
    for col in CATEGORICAL_FEATURES:
        cleaned[col] = cleaned[col].fillna("Unknown").astype("category")

    # Enforce explicit numeric dtypes
    cleaned["clothing_id"] = cleaned["clothing_id"].astype("int64")
    cleaned["age"] = cleaned["age"].astype("int64")
    cleaned[RETROSPECTIVE_COL] = cleaned[RETROSPECTIVE_COL].astype("int64")
    cleaned[EXCLUDED_TAUTOLOGY_COL] = cleaned[EXCLUDED_TAUTOLOGY_COL].astype("int64")
    cleaned[TARGET_COL] = cleaned[TARGET_COL].astype("int64")

    # Add simple text-length metadata useful for EDA (not leaked into baseline)
    cleaned["review_char_len"] = cleaned[TEXT_COL].str.len().astype("int64")
    cleaned["review_word_count"] = (
        cleaned[TEXT_COL].str.split().str.len().astype("int64")
    )

    return cleaned.reset_index(drop=True)


def build_and_save_dataset(
    raw_path: Path | str = DEFAULT_RAW_PATH,
    processed_path: Path | str = DEFAULT_PROCESSED_PATH,
    drop_missing_text: bool = True,
) -> pd.DataFrame:
    """Run the full raw -> clean -> save pipeline and return the cleaned DataFrame.

    Args:
        raw_path: Path to the raw Kaggle CSV.
        processed_path: Destination Parquet path in data/processed/.
        drop_missing_text: Whether to exclude rows with empty Review Text.

    Returns:
        Cleaned DataFrame persisted to processed_path.
    """
    raw_df = load_raw_data(raw_path)
    clean_df = clean_reviews(raw_df, drop_missing_text=drop_missing_text)

    out_path = Path(processed_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_parquet(out_path, index=False)

    dropped = len(raw_df) - len(clean_df)
    pos_rate = clean_df[TARGET_COL].mean()
    print(
        f"Loaded {len(raw_df):,} raw rows -> kept {len(clean_df):,} clean rows "
        f"(dropped {dropped:,} empty-text rows)."
    )
    print(
        f"Target '{TARGET_COL}' positive rate: {pos_rate:.2%} "
        f"(minority class 0: {1 - pos_rate:.2%})."
    )
    print(f"Saved processed dataset to: {out_path}")
    return clean_df


def load_processed_data(
    processed_path: Path | str = DEFAULT_PROCESSED_PATH,
) -> pd.DataFrame:
    """Load the saved processed Parquet dataset.

    Args:
        processed_path: Path to reviews_clean.parquet.

    Returns:
        Cleaned DataFrame ready for EDA and modeling.
    """
    path = Path(processed_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at {path}. "
            "Run `build_and_save_dataset()` first."
        )
    return pd.read_parquet(path)


def get_train_test_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Create a reproducible stratified train/test split on Recommended IND.

    Args:
        df: Cleaned reviews DataFrame.
        test_size: Fraction of rows reserved for the held-out test set.
        random_state: Random seed for reproducibility.

    Returns:
        Tuple of (train_df, test_df) with preserved original indices so
        embeddings and topic features align cleanly by row index.
    """
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df[TARGET_COL],
        random_state=random_state,
    )
    return train_df, test_df


if __name__ == "__main__":
    build_and_save_dataset()
