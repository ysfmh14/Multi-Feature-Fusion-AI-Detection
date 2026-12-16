"""Dataset loading and label handling."""

from typing import Dict

import numpy as np
import pandas as pd

TEXT_COL = "text"
LABEL_COL = "label"

# Integer ids used throughout the project.
CLASS_NAMES = ["Human", "AI", "AI-Human"]

# Accepted string labels (case-insensitive) -> integer id.
# Adapt this mapping if your files use different label strings.
LABEL_MAPPING: Dict[str, int] = {
    "human": 0,
    "ai": 1,
    "ai-human": 2,
    "human-ai": 2,
    "mixed": 2,
}


def load_dataset(path: str) -> pd.DataFrame:
    """Load a .xlsx/.csv file with a text column and a label column.

    A `target` column is accepted as an alias for `label`. String labels are
    mapped to integers with LABEL_MAPPING. Each split receives an independent
    `text_id` (0..n-1).
    """
    df = pd.read_excel(path) if path.lower().endswith((".xlsx", ".xls")) else pd.read_csv(path)

    if "target" in df.columns and LABEL_COL not in df.columns:
        df = df.rename(columns={"target": LABEL_COL})
    if TEXT_COL not in df.columns or LABEL_COL not in df.columns:
        raise ValueError(f"{path} must contain '{TEXT_COL}' and '{LABEL_COL}' columns.")

    if df[LABEL_COL].dtype == "object":
        df[LABEL_COL] = df[LABEL_COL].astype(str).str.strip().str.lower().map(LABEL_MAPPING)

    df = df.dropna(subset=[LABEL_COL]).copy()
    df[LABEL_COL] = df[LABEL_COL].astype(int)
    df = df.reset_index(drop=True)
    df["text_id"] = np.arange(len(df))
    return df
